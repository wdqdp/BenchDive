import asyncio
import base64
from types import SimpleNamespace

from aiohttp import WSServerHandshakeError
from aiohttp.test_utils import TestClient, TestServer
import cv2
import numpy as np
import pytest

from mybench.__main__ import parser
from mybench.control import Controller, Pose, STEPS, camera_images
from mybench.control_web import create_control_app
from mybench.motion import (HAND_TO_PAD, HOME, HZ, QMAX, QMIN, STEP, VMAX,
                            _panda_frames, panda)
from mybench.protocol import schedule


class Robot:
    def __init__(self):
        self.frames = []

    def control(self, cmd):
        assert cmd.shape == (STEP, 8)
        self.frames.append(cmd.copy())


def test_cli_and_all_buttons_from_home():
    args = parser().parse_args(["control", "--gpu", "4", "--port", "18766"])
    assert args.task == "A" and args.gpu == 4 and args.port == 18766
    for name, amounts in STEPS.items():
        for amount in amounts:
            env = Robot()
            controller = Controller(env)
            frames = controller.execute(name, amount)
            assert frames == len(env.frames) > 0, (name, amount)
            q = np.vstack([panda(*HOME), *env.frames])
            assert np.all((q >= QMIN) & (q <= QMAX))
            assert np.all(abs(np.diff(q, axis=0)) * HZ <= VMAX * 1.00001)
            if name in ("wait", "finish"):
                assert frames * STEP == 60
                assert np.all(q == q[0])


def test_manual_tilt_turn_and_translation_in_world_axes():
    env = Robot()
    controller = Controller(env)

    def move(name, amount):
        assert controller.execute(name, amount) > 0
        p, r, _ = _panda_frames(controller.last[None], .107 + HAND_TO_PAD)
        return p[0], r[0]

    initial, rotation = move("tilt_left", 4)
    np.testing.assert_allclose(initial, HOME[:3], atol=1e-8)
    rotated, end = move("turn", 180)
    np.testing.assert_allclose(rotated, initial, atol=1e-8)
    np.testing.assert_allclose(end, np.diag([-1, -1, 1]) @ rotation, atol=1e-8)
    moved, _ = move("right", 10)
    np.testing.assert_allclose(moved-initial, [0, .01, 0], atol=1e-8)
    move("turn", 180)
    assert controller.pose.heading == 0
    assert controller.execute("close", 0)
    held = controller.last.copy()
    assert controller.execute("wait", 0) == 15
    assert np.all(np.vstack(env.frames[-15:]) == held)
    assert controller.execute("open", 0)
    assert controller.last[-1] == HOME[-1]


def test_limits_reject_whole_action():
    env = Robot()
    controller = Controller(env)
    assert controller.execute("down", 50)
    assert controller.execute("down", 50)
    assert controller.execute("ccw", 90)
    pose = controller.pose
    assert pose.z == 15
    n = len(env.frames)
    for bad in [("down", 1), ("ccw", 90), ("left", 51), ("left", True), ("unknown", 0)]:
        assert controller.execute(*bad) == 0
        assert controller.pose == pose and len(env.frames) == n
    assert controller.execute("up", 1)
    assert controller.pose.z == 16
    with pytest.raises(ValueError):
        Pose(tilt=8).moved("tilt_left", 1)


def packet(state, action="wait", amount=0):
    return dict(round=state["round"], frame=state["frame"], seq=state["seq"],
                action=action, amount=amount)


def sample_observation(frame):
    def rgb(h, w, channel):
        return np.full((h, w, 3), (frame, channel, 195), np.uint8)

    # Deliberately return extra fields and both fingers even for B. The
    # simulator-to-browser boundary must enforce the protocol independently.
    return {
        "observation": {"head": {"rgb": rgb(360, 640, 10)}, "wrist": {"rgb": rgb(270, 480, 20)}},
        "embodiment": {"joint": "private"},
        "tactile": {
            side + "_tactile": {
                "rgb_marker": rgb(240, 320, channel), "rgb": "unmarked", "press_depth": "private",
                "marker_2d": np.tile([100, 80, frame, -channel], (63, 1)).astype(np.float32),
            } for side, channel in (("left", 30), ("right", 40))
        },
    }


@pytest.mark.parametrize("task", ["A", "eval", "B"])
def test_websocket_observation_visibility_and_sync(task):
    calls = []

    def observe(*, markers_2d_only):
        assert markers_2d_only
        calls.append(len(calls))
        return sample_observation(calls[-1])

    env = SimpleNamespace(layout=schedule(task)[0], observe=observe)

    def check_image(src, size, frame, channel, *, lossless=False):
        encoded = base64.b64decode(src, validate=True)
        assert encoded.startswith(b"\x89PNG" if lossless else b"\xff\xd8")
        image = cv2.imdecode(np.frombuffer(encoded, np.uint8), cv2.IMREAD_COLOR)
        assert image.shape[:2] == size
        np.testing.assert_allclose(image[0, 0, ::-1], [frame, channel, 195],
                                   atol=0 if lossless else 3)

    def check_state(state, frame):
        assert state["frame"] == frame
        images = state["images"]
        check_image(images["head"], (360, 640), frame, 10)
        check_image(images["wrist"], (270, 480), frame, 20)
        if task == "B":
            assert set(images) == {"head", "wrist"}
            assert "tactile" not in state
            return
        assert set(images) == {"head", "wrist", "tactile"}
        assert set(images["tactile"]) == {"left", "right"}
        for side, channel in (("left", 30), ("right", 40)):
            finger = images["tactile"][side]
            assert set(finger) == {"rgb", "marker_2d"}
            check_image(finger["rgb"], (240, 320), frame, channel, lossless=True)
            assert finger["marker_2d"] == [[100, 80, frame, -channel]] * 63

    async def execute(action, amount):
        for index in range(1, 16):
            yield index, 15, camera_images(env)

    async def check():
        app = create_control_app(env.layout.prompt[0], camera_images(env), execute)
        async with TestClient(TestServer(app)) as client:
            origin = str(client.make_url("/")).rstrip("/")
            async with client.ws_connect("/ws", origin=origin) as ws:
                initial = await ws.receive_json(timeout=2)
                check_state(initial, 0)
                await ws.send_json(packet(initial))
                assert await ws.receive_json(timeout=2) == {"type": "busy"}
                for frame in range(1, 15):
                    progress = await ws.receive_json(timeout=2)
                    check_state(progress, frame)
                    assert progress["progress"] == dict(action="wait", amount=0, index=frame, total=15)
                    assert progress["status"] == "busy" and progress["count"] == 0
                    assert progress["seq"] == 2 and progress["last"] is None
                updated = await ws.receive_json(timeout=2)
                check_state(updated, 15)
                assert "progress" not in updated and updated["count"] == 1
                assert updated["status"] == "ready" and updated["last"]["frames"] == 15
                await ws.send_json(packet(initial))
                assert await ws.receive_json(timeout=2) == dict(updated, rejected=True)
            async with client.ws_connect("/ws", origin=origin) as ws:
                assert await ws.receive_json(timeout=2) == updated

    asyncio.run(check())
    assert calls == list(range(16))


@pytest.mark.parametrize("bad", [np.zeros((62, 4)), np.full((63, 4), np.nan)])
def test_partial_or_invalid_marker_grid_is_not_published(bad):
    obs = sample_observation(0)
    obs["tactile"]["right_tactile"]["marker_2d"] = bad
    env = SimpleNamespace(layout=schedule("A")[0], observe=lambda **kw: obs)
    with pytest.raises(ValueError, match="right finger"):
        camera_images(env)


async def roundtrip():
    release = asyncio.Event()
    calls = []

    async def execute(action, amount):
        calls.append((action, amount))
        if len(calls) == 1:
            yield 7, 15, {"head": "partial", "wrist": "partial"}
            await asyncio.wait_for(release.wait(), 5)
        if action == "down":
            yield 0, 0, None
        else:
            yield 15, 15, {"head": "new", "wrist": "new"}

    app = create_control_app("搬运", {"head": "initial", "wrist": "initial"}, execute)
    async with TestClient(TestServer(app)) as client:
        assert (await client.get("/")).status == 200
        with pytest.raises(WSServerHandshakeError):
            await client.ws_connect("/ws", origin="http://example.com")
        with pytest.raises(WSServerHandshakeError):
            await client.ws_connect("/ws")
        origin = str(client.make_url("/")).rstrip("/")
        async with client.ws_connect("/ws", origin=origin) as first:
            state = await first.receive_json(timeout=2)
            assert state["frame"] == state["count"] == 0
            assert set(state) == {"type", "round", "frame", "seq", "count", "prompt",
                                  "status", "images", "last"}
            cmd = packet(state)
            for patch in (dict(seq=True), dict(frame=False), dict(seq=2), dict(round="old"),
                          dict(action="joint"), dict(amount=1), dict(action=[]), dict(extra=1)):
                await first.send_json(cmd | patch)
                assert (await first.receive_json(timeout=2))["rejected"]
            assert not calls
            await first.send_json(cmd)
            assert (await first.receive_json(timeout=2))["type"] == "busy"
            partial = await first.receive_json(timeout=2)
            assert partial["frame"] == 7 and partial["status"] == "busy"
            assert partial["images"]["head"] == "partial"
            await first.send_json(cmd)
            assert (await first.receive_json(timeout=2))["rejected"]
        async with client.ws_connect("/ws", origin=origin) as second:
            busy = await second.receive_json(timeout=2)
            assert busy == partial
            await second.send_json(packet(busy))
            assert (await second.receive_json(timeout=2))["rejected"]
            release.set()
            done = await second.receive_json(timeout=2)
            assert done["status"] == "ready" and done["count"] == 1 and done["frame"] == 15
            assert done["images"]["head"] == "new"
            for patch in (cmd, dict(packet(done), seq=1), dict(packet(done), frame=0)):
                await second.send_json(patch)
                assert (await second.receive_json(timeout=2))["rejected"]
            assert calls == [("wait", 0)]
        async with client.ws_connect("/ws", origin=origin) as third:
            assert await third.receive_json(timeout=2) == done
            await third.send_json(packet(done, "down", 50))
            assert (await third.receive_json(timeout=2))["type"] == "busy"
            rejected = await third.receive_json(timeout=2)
            assert rejected["last"]["frames"] == 0 and rejected["frame"] == 15
            assert rejected["seq"] == done["seq"] + 1 and rejected["count"] == 1
            await third.send_json(packet(rejected, "finish"))
            assert (await third.receive_json(timeout=2))["type"] == "busy"
            end = await third.receive_json(timeout=2)
            assert end["status"] == "finished" and end["count"] == 2
            await third.send_json(packet(end))
            assert (await third.receive_json(timeout=2))["rejected"]
            assert calls == [("wait", 0), ("down", 50), ("finish", 0)]


def test_websocket_roundtrip():
    asyncio.run(roundtrip())


def test_single_task_new_round_rejects_duplicates_and_can_retry():
    attempts = []
    release = asyncio.Event()

    async def execute(action, amount):
        assert action == "finish"
        yield 15, 15, {"head": "end", "wrist": "end"}

    async def new_round(study):
        assert study is None
        attempts.append(study)
        if len(attempts) == 1:
            await asyncio.wait_for(release.wait(), 5)
            raise EOFError
        return {"head": "fresh", "wrist": "fresh"}

    async def check():
        app = create_control_app("单题", {}, execute, new_round=new_round)
        async with TestClient(TestServer(app)) as client:
            origin = str(client.make_url("/")).rstrip("/")
            async with client.ws_connect("/ws", origin=origin) as ws:
                first = await ws.receive_json(timeout=2)
                await ws.send_json(packet(first, "new_round"))
                assert (await ws.receive_json(timeout=2))["rejected"]
                await ws.send_json(packet(first, "finish"))
                assert await ws.receive_json(timeout=2) == {"type": "busy"}
                end = await ws.receive_json(timeout=2)
                assert end["status"] == "finished"
                await ws.send_json(packet(end, "new_round", 1))
                assert (await ws.receive_json(timeout=2))["rejected"]
                await ws.send_json(packet(end, "new_round"))
                loading = await ws.receive_json(timeout=2)
                assert loading["status"] == "restarting"
                for state in (end, loading):
                    await ws.send_json(packet(state, "new_round"))
                    assert (await ws.receive_json(timeout=2))["rejected"]
                release.set()
                failed = await ws.receive_json(timeout=2)
                assert failed["status"] == "restart_failed" and len(attempts) == 1
                await ws.send_json(packet(failed, "new_round"))
                assert (await ws.receive_json(timeout=2))["status"] == "restarting"
                fresh = await ws.receive_json(timeout=2)
                assert fresh["round"] != first["round"] and fresh["images"]["head"] == "fresh"
                assert fresh["status"] == "ready" and fresh["seq"] == 1 and fresh["prompt"] == "单题"
                assert fresh["frame"] == fresh["count"] == 0 and fresh["last"] is None
                await ws.send_json(packet(first, "finish"))
                assert await ws.receive_json(timeout=2) == dict(fresh, rejected=True)
                assert len(attempts) == 2

    asyncio.run(check())


def test_scene_sends_each_control_frame_once_and_pauses_between_actions(monkeypatch):
    from mybench.control import run_scene

    robot = Robot()
    seen, replies = [], []

    def observe(env):
        seen.append(len(env.frames))
        return {"head": "public", "wrist": "public"}

    monkeypatch.setattr("mybench.control.camera_images", observe)
    robot.initialize = lambda layout: None
    robot.score = lambda: {"reason": "private"}
    instructions = iter([("wait", 0), ("up", 11), ("finish", 0)])

    class Pipe:
        def recv(self):
            assert len(robot.frames) == seen[-1]
            return next(instructions)

        def send(self, value):
            replies.append(value)

    run_scene(robot, None, Pipe())
    assert seen == list(range(31))
    frames = [(i, 15) for i in range(1, 16)]
    assert [(i, n) for i, n, _ in replies[1:]] == frames + [(0, 0)] + frames
    assert replies[16][2] is None
    assert "private" not in str(replies)


def test_partial_failure_locks_the_round():
    calls = []

    async def fail(action, amount):
        calls.append(action)
        yield 1, 15, {"head": "last known frame"}
        raise RuntimeError("private simulation error")

    async def check():
        app = create_control_app("搬运", {}, fail)
        async with TestClient(TestServer(app)) as client:
            origin = str(client.make_url("/")).rstrip("/")
            async with client.ws_connect("/ws", origin=origin) as ws:
                await ws.send_json(packet(await ws.receive_json(timeout=2)))
                assert (await ws.receive_json(timeout=2))["type"] == "busy"
                assert (await ws.receive_json(timeout=2))["status"] == "busy"
                state = await ws.receive_json(timeout=2)
                assert state["status"] == "failed" and "private" not in str(state)
                assert "progress" not in state and state["frame"] == 1 and state["count"] == 0
                await ws.send_json(packet(state))
                assert (await ws.receive_json(timeout=2))["rejected"]
                assert calls == ["wait"]

    asyncio.run(check())
