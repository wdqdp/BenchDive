import asyncio
import json
import re
import threading

import pytest
from aiohttp import WSServerHandshakeError
from aiohttp.test_utils import TestClient, TestServer

from mybench.__main__ import dataset_root, parser
from mybench.control_web import MAX_RESET_RESTARTS, SimulationProcess, create_control_app
from mybench.protocol import cases, schedule
from mybench.study import Briefing, Study, draw
from mybench.study_prompts import DESCRIPTIONS, HINTS, MODES, NEAR_SHELF, TASK_IDS, goal
from mybench.tutorials import LESSONS, checked_videos, digest


def test_unified_cli_random_draw_and_replay(tmp_path, monkeypatch):
    cli = parser()
    args = cli.parse_args(["study"])
    assert args.port == 18772 and args.order_seed is None and args.trials == 3
    for mode in MODES:
        assert cli.parse_args(["study", "--mode", mode]).mode == mode
    bank = set(schedule("ab20", 1000) + schedule("eval", 1000))
    assert {draw(t, n, 1)[0] for t in TASK_IDS for n in range(100)} == bank
    assert not {s.seed for s in bank} & {s.seed for s in schedule("tutorials")}
    seeds = iter(range(6))
    monkeypatch.setattr("mybench.study.secrets.randbits", lambda bits: next(seeds))
    for i, task in enumerate(TASK_IDS):
        a, b = [Study.create("text", task, None, tmp_path) for _ in range(2)]
        assert a.order_seed == 2*i and b.order_seed == 2*i+1
        assert a.directory != b.directory
        assert len(a.layouts) == 3 and a.layouts != b.layouts
        assert all(s.case.task == TASK_IDS[task] for s in a.layouts)
        for mode in MODES:
            same = Study.create(mode, task, a.order_seed, tmp_path)
            assert same.layouts == a.layouts and a.instructions()["prompt"] == same.instructions()["prompt"]
            if mode != "text":
                assert set(same.instructions()) == {"trial", "prompt"}
            else:
                assert same.instructions()["hint"] == HINTS[task]
                assert (NEAR_SHELF in HINTS[task]) == (task != "A")


@pytest.mark.parametrize("task", TASK_IDS)
def test_random_geometry_and_valid_goals_in_every_trial(task):
    draws = [draw(task, seed) for seed in range(100)]
    for group in draws:
        assert len({s.seed for s in group}) == 3
        assert all(1000 <= s.seed < 2**31 for s in group)
        assert len({s.pick for s in group}) == len({s.target for s in group}) == 3
    for position in zip(*draws):
        assert {s.case for s in position} == set(cases(TASK_IDS[task]))
        if task == "A":
            assert len({s.reference_order for s in position}) == 6
        else:
            assert len({s.support for s in position}) > 1
            assert all(not s.case.drop or s.case.com for s in position)
    with pytest.raises(ValueError):
        draw(task, 0, 0)


def test_goals_only_reveal_task_and_requested_outcome():
    for task in TASK_IDS.values():
        scenes = schedule(task)
        for s in scenes:
            prompt = goal(s.case)
            assert ("黄色条带" in prompt) == (task != "eval")
            assert ("自行掉落" in prompt) == s.case.drop
            assert ("保持稳定" in prompt) == (task != "A" and not s.case.drop)
            assert all(goal(other.case) == prompt for other in scenes if other.case.drop == s.case.drop)


def test_tutorial_content_and_missing_video(tmp_path):
    *a, stable, drop = schedule("tutorials")
    assert [s.case.com for s in a] == [-1, 0, 1]
    for label, position in zip(("A1", "A2", "A3"), ("重心偏左", "重心居中", "重心偏右")):
        assert position in DESCRIPTIONS[label]
    assert all(s.case.task == "A" for s in a)
    assert len({(s.seed, s.pick, s.reference_order, s.references) for s in a}) == 1
    assert len({s.target for s in a}) == 3
    assert stable.case.turn and not stable.case.drop and drop.case.drop and not drop.case.turn
    assert stable.pick == drop.pick and stable.target == drop.target and stable.seed == drop.seed
    assert all(s.case.task == "B" and s.case.com == -1 and s.case.side == 1 for s in (stable, drop))
    assert {*a, stable, drop} <= set(schedule("train104"))
    with pytest.raises(ValueError, match="Missing verified videos"):
        checked_videos(tmp_path)
    with pytest.raises(ValueError):
        schedule("tutorials", case_key="something")


def test_tutorials_match_collection_and_reject_edits(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cli = parser()
    root = cli.parse_args(["tutorials"]).input
    assert dataset_root(cli.parse_args(["collect", "--task", "tutorials"])) == str(root)
    assert cli.parse_args(["study", "--mode", "video"]).tutorials == root
    with pytest.raises(ValueError, match="600 g"):
        dataset_root(cli.parse_args(["collect", "--task", "tutorials", "--mass-g", "85"]))
    folder = root / LESSONS
    folder.mkdir(parents=True)
    videos = tuple(folder / f"{i}.mp4" for i in range(5))
    entries = []
    for i, (video, s) in enumerate(zip(videos, schedule("tutorials"))):
        video.write_bytes(bytes([i]))
        entries.append(dict(task=s.case.task, case=s.case.key, seed=s.seed, frames=5, sha256=digest(video)))
    monkeypatch.setattr("mybench.tutorials.check_video", lambda path, frames: None)
    manifest = folder / "manifest.json"
    manifest.write_text(json.dumps(entries))
    assert checked_videos(root) == videos
    videos[1].write_bytes(b"edited")
    with pytest.raises(ValueError, match="changed"):
        checked_videos(root)
    for wrong in (entries[::-1], entries[:1] + entries[3:], [entries[0]] * 3 + entries[3:],
                  entries[:3] + [dict(entries[3], case="B_+1_+1_stable"), entries[4]]):
        manifest.write_text(json.dumps(wrong))
        with pytest.raises(ValueError, match="three A centres of mass"):
            checked_videos(root)


def _block_on_reset(pipe, gpu, layout, study):
    pipe.send(dict(head="initial", wrist="initial"))
    pipe.recv()


def _warm_worker(pipe, gpu, layout, study):
    from mybench import control

    class Simulator:
        def initialize(self, scene):
            self.scene = scene

        def control(self, commands):
            pass

        def score(self):
            return dict(success=True, reason="private")

    control.camera_images = lambda env: dict(head=env.scene.case.task, wrist="frame")
    control.run_rounds(Simulator(), pipe, layout, study)


def test_single_scene_new_round_reuses_worker_or_starts_after_exit():
    async def check():
        layout = schedule("B")[0]
        sim = SimulationProcess(0, layout, target=_warm_worker)
        sim.start()
        try:
            first = await sim.next_images(timeout=10)
            pid = sim.worker.pid
            for cold in (False, True):
                frames = [item async for item in sim.execute("finish", 0)]
                assert len(frames) == 15
                if cold:
                    sim.parent.close()
                    sim.worker.join(timeout=5)
                    assert not sim.worker.is_alive()
                assert await asyncio.wait_for(sim.new_round(None), 10) == first
                assert (sim.worker.pid != pid) == cold
        finally:
            sim.close()
    asyncio.run(check())


def command(state, action, amount=0):
    return {key: state[key] for key in ("round", "frame", "seq")} | dict(action=action, amount=amount)


async def ready(ws):
    state = await ws.receive_json(timeout=10)
    while state["status"] in ("loading", "recovering"):
        state = await ws.receive_json(timeout=10)
    assert state["status"] == "ready"
    return state


def test_nine_choices_and_video_isolation(tmp_path):
    videos = tuple(tmp_path / f"{i}.mp4" for i in range(5))
    for i, path in enumerate(videos):
        path.write_bytes(bytes([i]))
    menu = Briefing(tmp_path, videos)
    draws = []

    async def new_round(study):
        draws.append(study)
        return {"head": "sample", "wrist": "sample"}

    async def execute(action, amount):
        assert (action, amount) == ("finish", 0)
        yield 1, 1, {"head": "final", "wrist": "final"}

    async def check():
        app = create_control_app("", None, execute, briefing=menu, new_round=new_round)
        async with TestClient(TestServer(app)) as client:
            origin = str(client.make_url("/")).rstrip("/")

            async def post(path, **fields):
                return await client.post(path, headers={"Origin": origin}, data=fields)

            assert (await client.post("/choose")).status == 403
            assert (await post("/start", token=menu.token)).status == 400
            assert (await post("/choose", token=menu.token, mode="bad", task="A")).status == 400
            assert (await post("/choose", token=menu.token, mode="video", task="eval")).status == 400
            await post("/choose", token=menu.token, mode="both", task="C")
            token = menu.token
            await post("/back", token=token)
            await post("/start", token=token)
            assert len(draws) == 1 and menu.task is None and not menu.started
            assert not draws[0].directory.exists()
            assert (await client.get(f"/demo/{token}/status")).status == 404
            previous = None
            a = [("A1", 0), ("A2", 1), ("A3", 2)]
            b = [("B1", 3), ("B2", 4)]
            for mode in MODES:
                for task, playlist in (("A", a), ("B", b), ("C", a+b)):
                    home = await (await client.get("/")).text()
                    assert "每轮测试 3 次" in home
                    assert home.count('name="task"') == home.count('name="mode"') == 3
                    assert "<video" not in home and "{{" not in home and "演示说明" not in home
                    with pytest.raises(WSServerHandshakeError):
                        await client.ws_connect("/ws", origin=origin)
                    before = len(draws)
                    old = menu.token
                    response = await post("/choose", token=old, mode=mode, task=task)
                    await post("/choose", token=old, mode="text", task="B")
                    prefix = f"/demo/{menu.token}/"
                    if mode != "text":
                        assert len(draws) == before+1 and not menu.started
                        assert not draws[-1].directory.exists()
                        assert await (await client.get(prefix+"status")).json() == {"status": "ready"}
                        demo = await response.text()
                        assert "<video" in demo and 'id="start" disabled' in demo and "{{" not in demo
                        assert ("演示说明" in demo) == (mode == "both")
                        clips = json.loads(re.search(r"const clips=(.*);", demo).group(1))
                        assert len(clips) == len(playlist)
                        for n, (label, i) in enumerate(playlist):
                            expected = dict(label=label, goal=goal(schedule("tutorials")[i].case))
                            if mode == "both":
                                expected.update(description=DESCRIPTIONS[label])
                            assert clips[n] == expected
                            assert await (await client.get(prefix+f"{n}.mp4")).read() == bytes([i])
                        assert (await client.get(prefix+f"{len(playlist)}.mp4")).status == 404
                        with pytest.raises(WSServerHandshakeError):
                            await client.ws_connect("/ws", origin=origin)
                        response = await post("/start", token=menu.token)
                    page = await response.text()
                    assert "机械臂控制" in page and "<video" not in page
                    assert "倾斜" not in page and "等待 0.5 秒" not in page
                    assert "抬升至少" not in page and NEAR_SHELF not in page
                    assert (await client.get(prefix+"0.mp4")).status == 404
                    assert (await client.get(prefix+"status")).status == 404
                    async with client.ws_connect("/ws", origin=origin) as ws:
                        state = await ready(ws)
                        assert len(draws) == before+1
                        study = draws[-1]
                        assert study.mode == mode and study.task == task
                        assert state["trial"] == {"mode": MODES[mode], "task": task, "number": 1, "total": 3}
                        assert state["prompt"] == goal(study.layout.case)
                        assert ("hint" in state) == ("tip" in state) == (mode == "text")
                        assert all(k not in str(state) for k in [study.layout.case.key, "success", "seed"])
                        assert state["count"] == state["frame"] == 0 and state["seq"] == 1
                        for msg in (previous, command(state, "tilt_left", 1), command(state, "wait"),
                                    command(state, "home", 1), command(state, "new_round")):
                            if msg:
                                await ws.send_json(msg)
                                assert await ws.receive_json(timeout=2) == dict(state, rejected=True)
                        previous = command(state, "home")
                        await ws.send_json(previous)
                        assert await ws.receive_json(timeout=2) == {"type": "busy"}
                        assert (await ws.receive(timeout=5)).data == 4001
                    assert not menu.started and menu.task is None
    asyncio.run(check())


def test_start_during_video_preload_joins_the_same_draw(tmp_path):
    async def check():
        menu = Briefing(tmp_path, (tmp_path / "a.mp4",))
        draws = []
        first_frame = asyncio.Event()

        async def load(study):
            draws.append(study)
            await first_frame.wait()
            return {"head": "camera", "wrist": "camera"}

        app = create_control_app("", None, None, briefing=menu, new_round=load)
        async with TestClient(TestServer(app)) as client:
            origin = str(client.make_url("/")).rstrip("/")
            headers = {"Origin": origin}
            await client.post("/choose", headers=headers, data=dict(token=menu.token, mode="video", task="A"))
            assert len(draws) == 1 and not menu.started
            token = menu.token
            assert (await client.get("/")).headers["X-BenchDive-Page"] == "briefing"
            assert await (await client.get(f"/demo/{token}/status")).json() == {"status": "loading"}
            with pytest.raises(WSServerHandshakeError):
                await client.ws_connect("/ws", origin=origin)
            await client.post("/start", headers=headers, data=dict(token=token))
            async with client.ws_connect("/ws", origin=origin) as ws:
                initial = await ws.receive_json(timeout=2)
                assert initial["status"] == "loading" and initial["images"] is None
                first_frame.set()
                state = await ready(ws)
                assert state["round"] == initial["round"] and state["images"]["head"] == "camera"
                assert state["count"] == state["frame"] == 0 and "hint" not in state
                assert len(draws) == 1 and not draws[0].directory.exists()
    asyncio.run(check())


def test_back_during_preload_isolates_late_frames(tmp_path):
    async def check():
        menu = Briefing(tmp_path, (tmp_path / "a.mp4",))
        cancelled = asyncio.Event()
        cleanup = asyncio.Event()
        loads = []

        async def load(study):
            loads.append(study.task)
            if study.task == "A":
                try:
                    await asyncio.Future()
                except asyncio.CancelledError:
                    cancelled.set()
                    await cleanup.wait()
            return {"head": study.task, "wrist": "camera"}

        app = create_control_app("", None, None, briefing=menu, new_round=load)
        async with TestClient(TestServer(app)) as client:
            origin = str(client.make_url("/")).rstrip("/")
            headers = {"Origin": origin}
            await client.post("/choose", headers=headers, data=dict(token=menu.token, mode="both", task="A"))
            old = menu.token
            await client.post("/back", headers=headers, data=dict(token=old))
            await asyncio.wait_for(cancelled.wait(), 2)
            await client.post("/choose", headers=headers, data=dict(token=menu.token, mode="text", task="B"))
            assert (await client.get(f"/demo/{old}/status")).status == 404
            async with client.ws_connect("/ws", origin=origin) as ws:
                assert (await ws.receive_json(timeout=2))["status"] == "loading"
                assert loads == ["A"]
                cleanup.set()
                state = await ready(ws)
                assert loads == ["A", "B"]
                assert state["images"]["head"] == state["trial"]["task"] == "B"
                assert not list(tmp_path.iterdir())
    asyncio.run(check())


def test_expired_preload_releases_worker_and_reloads_same_scene(tmp_path, monkeypatch):
    monkeypatch.setattr("mybench.control_web.PRELOAD_TIMEOUT", 0.05)

    async def check():
        menu = Briefing(tmp_path, (tmp_path / "a.mp4",))
        released = threading.Event()
        loads = []

        async def load(study):
            loads.append(study)
            return {"head": str(len(loads)), "wrist": "camera"}

        app = create_control_app("", None, None, briefing=menu, new_round=load, release=released.set)
        async with TestClient(TestServer(app)) as client:
            origin = str(client.make_url("/")).rstrip("/")
            headers = {"Origin": origin}
            await client.post("/choose", headers=headers, data=dict(token=menu.token, mode="video", task="A"))
            assert await asyncio.to_thread(released.wait, 3)
            assert await (await client.get(f"/demo/{menu.token}/status")).json() == {"status": "expired"}
            await client.post("/start", headers=headers, data=dict(token=menu.token))
            async with client.ws_connect("/ws", origin=origin) as ws:
                state = await ready(ws)
                assert state["images"]["head"] == "2" and loads[0] is loads[1]
                assert not loads[0].directory.exists()
    asyncio.run(check())


def test_saves_once_before_return_and_reuses_worker(tmp_path):
    async def check():
        sim = SimulationProcess(0, target=_warm_worker)
        menu = Briefing(tmp_path, (), trials=1)
        app = create_control_app("", None, sim.execute, briefing=menu, new_round=sim.new_round)
        try:
            async with TestClient(TestServer(app)) as client:
                origin = str(client.make_url("/")).rstrip("/")
                headers = {"Origin": origin}
                reports = {}
                pid = None
                for task in ("C", "B", "A"):
                    response = await client.post("/choose", headers=headers,
                                                 data=dict(token=menu.token, mode="text", task=task))
                    assert response.headers["X-BenchDive-Page"] == "control"
                    async with client.ws_connect("/ws", origin=origin) as ws:
                        first = await ready(ws)
                        assert first["images"]["head"] == TASK_IDS[task]
                        if pid:
                            assert sim.worker.pid == pid
                        pid = sim.worker.pid
                        direct = task == "B"
                        await ws.send_json(command(first, "home" if direct else "finish"))
                        assert await ws.receive_json(timeout=2) == {"type": "busy"}
                        for i in range(1, 15):
                            msg = await ws.receive_json(timeout=2)
                            assert msg["status"] == "busy" and msg["frame"] == i
                        if not direct:
                            end = await ws.receive_json(timeout=2)
                            assert end["status"] == "finished" and "private" not in str(end)
                            async with client.ws_connect("/ws", origin=origin) as tab:
                                assert await tab.receive_json(timeout=2) == end
                                await ws.send_json(command(end, "finish"))
                                assert (await ws.receive_json(timeout=2))["rejected"]
                                await ws.send_json(command(end, "home"))
                                assert (await tab.receive(timeout=5)).data == 4001
                        assert (await ws.receive(timeout=5)).data == 4001
                    path, = set(tmp_path.glob("*/report.json")) - set(reports)
                    reports[path] = path.read_bytes()
                    report = json.loads(reports[path])
                    assert report["complete"] and report["mode"] == "text" and report["task"] == task
                    row, = report["results"]
                    assert row["task"] == TASK_IDS[task] and row["prompt"] == first["prompt"]
                    assert row["case"] == draw(task, report["order_seed"], 1)[0].case.key
                    assert row["actions"] == [dict(action="finish", amount=0, frames=15)]
                    assert report["metrics"]["overall"] == dict(passed=1, total=1)
                    assert (await client.head("/")).headers["X-BenchDive-Page"] == "briefing"
                assert all(path.read_bytes() == data for path, data in reports.items())
        finally:
            sim.close()
    asyncio.run(check())


def test_worker_reset_timeout_reaps_blocked_process():
    async def check():
        sim = SimulationProcess(0, target=_block_on_reset)
        sim.start()
        try:
            await sim.next_images(timeout=10)
            with pytest.raises(TimeoutError):
                await sim.next_images(timeout=0.1)
            assert sim.worker is None and sim.parent is None
        finally:
            sim.close()
    asyncio.run(check())


def test_cancel_blocked_preload_then_replace_an_unstarted_scene(tmp_path):
    async def check():
        sim = SimulationProcess(0, target=_block_on_reset)
        sim.start()
        try:
            await sim.next_images(timeout=10)
            waiting = asyncio.create_task(sim.next_images())
            await asyncio.sleep(0)
            waiting.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(waiting, 10)
            assert sim.worker is sim.parent is None
            sim.target = _warm_worker
            for task in ("A", "C"):
                study = Study.create("both", task, 25, tmp_path)
                frames = await asyncio.wait_for(sim.new_round(study), 10)
                assert frames["head"] == TASK_IDS[task]
                if task == "A":
                    first = sim.worker
                else:
                    assert sim.worker is first
            assert not list(tmp_path.iterdir())
        finally:
            sim.close()
    asyncio.run(check())


@pytest.mark.parametrize("fail_all", [True, False])
def test_retry_same_selection_before_first_frame_only(tmp_path, fail_all):
    menu = Briefing(tmp_path, ())
    attempts = []
    commands = []

    async def check():
        release = asyncio.Event()

        async def load(study):
            await release.wait()
            attempts.append(study)
            if fail_all or len(attempts) == 1:
                raise EOFError
            return {"head": "frame", "wrist": "frame"}

        async def execute(action, amount):
            commands.append(action)
            raise EOFError
            yield

        app = create_control_app("", None, execute, briefing=menu, new_round=load)
        async with TestClient(TestServer(app)) as client:
            origin = str(client.make_url("/")).rstrip("/")
            await client.post("/choose", headers={"Origin": origin},
                              data=dict(token=menu.token, mode="text", task="C"))
            async with client.ws_connect("/ws", origin=origin) as ws:
                initial = await ws.receive_json(timeout=2)
                assert initial["status"] == "loading" and initial["images"] is None
                release.set()
                for i in range(MAX_RESET_RESTARTS if fail_all else 1):
                    msg = await ws.receive_json(timeout=2)
                    assert msg["status"] == "recovering" and msg["recovery"]["attempt"] == i+1
                    assert msg["round"] == initial["round"]
                if not fail_all:
                    state = await ready(ws)
                    assert "recovery" not in state
                    await ws.send_json(command(state, "home"))
                    assert await ws.receive_json(timeout=2) == {"type": "busy"}
                failed = await ws.receive_json(timeout=2)
                assert failed["status"] == "failed" and menu.started
                assert len(attempts) == (MAX_RESET_RESTARTS+1 if fail_all else 2)
                assert len(set(attempts)) == 1 and commands == ([] if fail_all else ["finish"])
                await ws.send_json(command(failed, "home"))
                assert (await ws.receive(timeout=5)).data == 4001
                assert not menu.started
    asyncio.run(check())


def _exit_on_second_scene(pipe, gpu, layout, study):
    """Mimic a native process that terminates during warm initialization."""
    from mybench.control import NewRound

    pipe.send({"head": study.task, "wrist": "camera"})
    assert isinstance(pipe.recv(), NewRound)
    raise SystemExit(73)


def test_native_reset_exit_replaces_worker_with_same_draw(tmp_path):
    async def check():
        sim = SimulationProcess(0, target=_exit_on_second_scene)
        menu = Briefing(tmp_path, (), order_seed=2048)
        loads = []

        async def load(study):
            loads.append(study)
            return await sim.new_round(study)

        try:
            prev = Study.create("text", "A", 1, tmp_path)
            assert (await sim.new_round(prev))["head"] == "A"
            pid = sim.worker.pid
            app = create_control_app("", None, sim.execute, briefing=menu, new_round=load)
            async with TestClient(TestServer(app)) as client:
                origin = str(client.make_url("/")).rstrip("/")
                await client.post("/choose", headers={"Origin": origin},
                                  data=dict(token=menu.token, mode="text", task="C"))
                async with client.ws_connect("/ws", origin=origin) as ws:
                    state = await ready(ws)
                    assert state["images"]["head"] == "C" and sim.worker.pid != pid
                    assert len(loads) == 2 and loads[0] == loads[1]
                    assert loads[0].layouts == draw("C", 2048)
                    assert state["seq"] == 1 and state["frame"] == state["count"] == 0
        finally:
            sim.close(force=True)
    asyncio.run(check())


def test_missing_clips_only_disable_video_modes(tmp_path):
    menu = Briefing(tmp_path, (), mode="both")
    assert 'value="text" checked' in menu.html
    for mode in ("video", "both"):
        assert f'value="{mode}" type="radio" disabled' in menu.html
    assert "演示视频尚未就绪" in menu.html


def test_private_reports_use_separate_directories_on_replay(tmp_path):
    reports = []
    for success in (True, False):
        study = Study.create("both", "C", 1000, tmp_path)
        layout = study.layout
        study.save(dict(case=layout.case.key, seed=layout.seed, task="eval", success=success))
        reports.append(study.directory / "report.json")
    assert reports[0] != reports[1]
    assert [json.loads(p.read_text())["results"][0]["success"] for p in reports] == [True, False]


@pytest.mark.parametrize("mode,labels", [
    ("text", []),
    ("video", ["A1", "A2", "A3", "B1", "B2"]),
    ("both", ["A1", "A2", "A3", "B1", "B2"]),
])
def test_teaching_conditions_are_consistent_across_three_trials(tmp_path, mode, labels):
    study = Study.create(mode, "C", 25, tmp_path)
    for number in (1, 2, 3):
        info = study.instructions()
        assert info["trial"]["number"] == number
        assert info["prompt"] == goal(study.layout.case)
        assert ("hint" in info) == ("tip" in info) == (mode == "text")
        study.save(dict(seed=study.layout.seed, case=study.layout.case.key, task="eval", success=True))
        report = json.loads((study.directory / "report.json").read_text())
        assert report["teaching"] == dict(clips=labels, descriptions=mode == "both", test_hints=mode == "text")
        study = study.next_trial()
    assert study is None


@pytest.mark.parametrize("task,stop_after", [("A", 3), ("B", 2), ("C", 3)])
def test_repeated_task_saves_each_trial_recovers_and_exits(tmp_path, task, stop_after):
    async def check():
        sim = SimulationProcess(0, target=_warm_worker)
        menu = Briefing(tmp_path, (), order_seed=25)
        loads = []
        layouts = draw(task, 25)

        async def load(study):
            loads.append(study)
            if len(loads) == 2:
                # Lose the first worker after its receipt. The same second
                # trial must be retried without replaying the submission.
                sim.close(force=True)
                raise EOFError
            return await sim.new_round(study)

        app = create_control_app("", None, sim.execute, briefing=menu, new_round=load)
        try:
            async with TestClient(TestServer(app)) as client:
                origin = str(client.make_url("/")).rstrip("/")
                await client.post("/choose", headers={"Origin": origin},
                                  data=dict(token=menu.token, mode="text", task=task))
                async with client.ws_connect("/ws", origin=origin) as ws:
                    previous = []
                    old = None
                    for number in range(1, stop_after+1):
                        state = await ready(ws)
                        assert state["trial"] == dict(mode=MODES["text"], task=task, number=number, total=3)
                        assert state["prompt"] == goal(layouts[number-1].case)
                        assert state["count"] == state["frame"] == 0 and state["seq"] == 1
                        assert state["last"] is None and "recovery" not in state
                        if old:
                            assert old["round"] != state["round"]
                            await ws.send_json(old)
                            assert (await ws.receive_json(timeout=2))["rejected"]
                            async with client.ws_connect("/ws", origin=origin) as tab:
                                assert await tab.receive_json(timeout=2) == state

                        leave = number == stop_after < 3
                        old = command(state, "home" if leave else "finish")
                        await ws.send_json(old)
                        assert await ws.receive_json(timeout=2) == {"type": "busy"}
                        for frame in range(1, 15):
                            msg = await ws.receive_json(timeout=2)
                            assert msg["frame"] == frame and msg["status"] == "busy"
                        if leave:
                            assert (await ws.receive(timeout=5)).data == 4001
                        else:
                            receipt = await ws.receive_json(timeout=2)
                            if number < 3:
                                assert receipt["status"] == "loading" and receipt["images"] is None
                                assert receipt["trial"]["number"] == number+1
                            else:
                                assert receipt["status"] == "finished"
                                await ws.send_json(command(receipt, "home"))
                                assert (await ws.receive(timeout=5)).data == 4001
                        path, = tmp_path.glob("*/report.json")
                        report = json.loads(path.read_text())
                        assert report["complete"] == (number == 3)
                        assert report["trials_per_task"] == 3 and report["task"] == task
                        assert report["metrics"]["overall"] == dict(passed=number, total=number)
                        rows = report["results"]
                        assert len(rows) == number and rows[:-1] == previous
                        assert rows[-1]["trial"] == number and rows[-1]["prompt"] == state["prompt"]
                        assert rows[-1]["seed"] == layouts[number-1].seed
                        assert rows[-1]["actions"] == [dict(action="finish", amount=0, frames=15)]
                        previous = rows
                assert not menu.started and menu.task is None
                assert len(loads) == stop_after+1 and loads[1] == loads[2]
                assert all(s.layouts == layouts for s in loads)
        finally:
            sim.close()
    asyncio.run(check())


def test_duplicate_trial_cannot_overwrite_previous_result(tmp_path):
    study = Study.create("text", "C", 25, tmp_path)
    row = dict(seed=study.layout.seed, case=study.layout.case.key, task="eval", success=False)
    study.save(row)
    with pytest.raises(ValueError):
        study.save(dict(row, success=True))
    assert json.loads((study.directory/"report.json").read_text())["results"][0]["success"] is False
