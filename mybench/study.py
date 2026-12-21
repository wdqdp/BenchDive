"""One teaching session followed by repeated trials of the selected task."""
from dataclasses import dataclass, replace
import json
from pathlib import Path
import random
import secrets

from .metrics import summarize
from .protocol import Scene, cases, scene, schedule
from .study_prompts import DESCRIPTIONS, HINTS, MODES, OPERATING_TIP, TASK_IDS, goal

DEFAULT_TRIALS = 3


def lessons(mode, task):
    """Pair each public clip label with its index in the verified tutorial set."""
    if mode == "text":
        return ()
    a = (("A1", 0), ("A2", 1), ("A3", 2))
    b = (("B1", 3), ("B2", 4))
    return {"A": a, "B": b, "C": a + b}[task]


def draw(task, order_seed, trials=DEFAULT_TRIALS):
    """Keep the whole draw reproducible across modes, reconnects and worker failures."""
    if trials < 1:
        raise ValueError("--trials must be positive")
    internal = TASK_IDS[task]
    rng = random.Random(f"{order_seed}/{internal}")
    if trials == 1:
        # Preserve --trials 1 --order-seed N for reports from the single-trial site.
        bank = schedule("eval" if task == "C" else "ab20", 1000)
        pool = [s for s in bank if s.case.task == internal]
        rng.shuffle(pool)
        return (pool[0],)
    # Each geometry gets a fresh seed outside the training split. Sample valid
    # interventions independently: a centered block has no feasible drop case.
    seeds = rng.sample(range(1000, 2**31), trials)
    pool = cases(internal)
    return tuple(scene(rng.choice(pool), seed) for seed in seeds)


@dataclass(frozen=True)
class Study:
    mode: str
    task: str
    order_seed: int
    layouts: tuple[Scene, ...]
    directory: Path
    index: int = 0

    @classmethod
    def create(cls, mode, task, order_seed, output, trials=DEFAULT_TRIALS):
        if mode not in MODES or task not in TASK_IDS:
            raise ValueError("Invalid teaching mode or task")
        seed = secrets.randbits(32) if order_seed is None else order_seed
        layouts = draw(task, seed, trials)
        # Choosing a lesson may be followed by Back without a single action.
        directory = output / f"{mode}-{task}-{secrets.token_hex(8)}"
        return cls(mode, task, seed, layouts, directory)

    @property
    def layout(self):
        return self.layouts[self.index]

    def next_trial(self):
        if self.index + 1 < len(self.layouts):
            return replace(self, index=self.index + 1)
        return None

    def instructions(self):
        trial = dict(task=self.task, mode=MODES[self.mode], number=self.index + 1, total=len(self.layouts))
        fields = dict(trial=trial, prompt=goal(self.layout.case))
        if self.mode == "text":
            fields.update(hint=HINTS[self.task], tip=OPERATING_TIP)
        return fields

    def save(self, row):
        """Commit one result before acknowledging finish, even across worker restarts."""
        dest = self.directory / "report.json"
        if self.index == 0:
            self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
            print(f"[BenchDive] Private report: {dest}", flush=True)
        teaching = dict(clips=[label for label, _ in lessons(self.mode, self.task)],
                        descriptions=self.mode == "both", test_hints=self.mode == "text")
        config = dict(mode=self.mode, task=self.task, trials_per_task=len(self.layouts),
                      order_seed=self.order_seed, teaching=teaching)
        rows = []
        if self.index or dest.exists():
            previous = json.loads(dest.read_text())
            rows = previous["results"]
            if (previous["complete"] or len(rows) != self.index
                    or any(previous[key] != value for key, value in config.items())
                    or any(r["seed"] != s.seed or r["case"] != s.case.key
                           for r, s in zip(rows, self.layouts))):
                raise ValueError("Saved results do not match the current trial")
        rows.append(dict(row, trial=self.index + 1, prompt=goal(self.layout.case)))
        report = dict(config, complete=len(rows) == len(self.layouts), results=rows, metrics=summarize(rows))
        tmp = dest.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
        tmp.replace(dest)


class Briefing:
    """Gate camera access until a selection (and any lessons) is complete."""

    def __init__(self, output, videos, order_seed=None, mode="text", trials=DEFAULT_TRIALS):
        if trials < 1:
            raise ValueError("--trials must be positive")
        self.trials = trials
        self.output, self.videos, self.order_seed = output, videos, order_seed
        self.mode = mode if videos else "text"
        self.home = Path(__file__).with_name("briefing.html").read_text().replace("{{trials}}", str(trials))
        self.demo = Path(__file__).with_name("demonstrations.html").read_text().replace("{{trials}}", str(trials))
        self.reset()

    def reset(self):
        self.started = False
        self.task = None
        self.token = secrets.token_hex(16)

    @property
    def html(self):
        if self.task is None:
            return (self.home.replace("{{token}}", self.token)
                    .replace(f'value="{self.mode}"', f'value="{self.mode}" checked')
                    .replace("{{unavailable}}", "" if self.videos else "disabled")
                    .replace("{{notice}}", "hidden" if self.videos else ""))
        clips = []
        layouts = schedule("tutorials")
        for label, i in lessons(self.mode, self.task):
            clip = dict(label=label, goal=goal(layouts[i].case))
            if self.mode == "both":
                clip["description"] = DESCRIPTIONS[label]
            clips.append(clip)
        return (self.demo.replace("{{token}}", self.token)
                .replace("{{mode}}", MODES[self.mode]).replace("{{task}}", self.task)
                .replace("{{clips}}", json.dumps(clips, ensure_ascii=False).replace("<", "\\u003c"))
                .replace("{{description}}", '<h2>演示说明</h2><p id="caption"></p>'
                         if self.mode == "both" else ""))

    def attach(self, app):
        from aiohttp import web

        async def navigate(request):
            if not request.headers.get("Origin"):
                raise web.HTTPForbidden()
            data = await request.post()
            # Reserve the transition synchronously. A stale tab may only rejoin.
            if self.started or data.get("token") != self.token:
                raise web.HTTPSeeOther("/")
            if request.path == "/choose" and self.task is None:
                mode, task = data.get("mode"), data.get("task")
                if mode not in MODES or task not in TASK_IDS or (mode != "text" and not self.videos):
                    raise web.HTTPBadRequest()
                study = Study.create(mode, task, self.order_seed, self.output, self.trials)
                self.mode, self.task = mode, task
                self.token = secrets.token_hex(16)
                self.started = mode == "text"
                self.prepare(study)
            elif request.path == "/back" and self.task is not None:
                self.discard()
                self.reset()
            elif request.path == "/start" and self.task is not None:
                # Only open the gate. The test draw and its worker already exist.
                self.started = True
                self.begin()
            else:
                raise web.HTTPBadRequest()
            raise web.HTTPSeeOther("/")

        def check_lesson(request):
            if self.started or self.task is None or request.match_info["token"] != self.token:
                raise web.HTTPNotFound()

        async def status(request):
            check_lesson(request)
            # No test goal, hint, cameras or identifiers on the lesson page.
            return web.json_response({"status": self.preload_status()}, headers={"Cache-Control": "no-store"})

        async def video(request):
            check_lesson(request)
            index = int(request.match_info["index"])
            playlist = lessons(self.mode, self.task)
            if index >= len(playlist):
                raise web.HTTPNotFound()
            _, video_id = playlist[index]
            path = self.videos[video_id]
            return web.FileResponse(path, headers={"Cache-Control": "no-store"})

        for path in ("/choose", "/start", "/back"):
            app.router.add_post(path, navigate)
        app.router.add_get("/demo/{token}/status", status)
        app.router.add_get(r"/demo/{token}/{index:[0-9]}.mp4", video)
