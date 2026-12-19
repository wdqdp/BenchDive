"""Native episode collection, action replay and policy evaluation."""
import importlib
import json
import random
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np

from .dataset import Paths, Recorder
from .judge import judge, trace_arrays
from .metrics import summarize
from .motion import HZ, STEP, QMAX, QMIN, VMAX, plan
from .protocol import schedule
from .runtime import versions


def select(args):
    queue = schedule(args.task, args.seed, args.groups, args.shard, args.case)
    if args.command == "evaluate" and ":" in args.policy:
        # Keep the published plan order out of the model's decision process.
        # Use a separate generator so layout sampling and physics stay unchanged.
        random.Random(args.order_seed).shuffle(queue)
    return queue


def collect_one(env, layout, root, video, packages):
    trajectory = plan(layout, cargo_mass_g=env.cargo_mass_g)
    recorder = Recorder(layout)
    env.initialize(layout)
    for i, cmd in enumerate(trajectory.commands):
        if i % 60 == 0:
            print(f"  frame {i}/{len(trajectory.commands)}  {trajectory.phases[i]}")
        recorder.append(env.observe())
        env.control(cmd)
    trace = trace_arrays(env.trace)
    result = judge(layout, **trace)
    if result["success"]:
        recorder.commit(root, trajectory, trace, result, packages, video,
                        cargo_mass_g=env.cargo_mass_g)
    else:
        # Never add a failed sample to the public dataset.
        failure = root / "failures" / Paths.for_scene(root, layout).trace.name
        failure.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(failure, **trace)
    return result


def controller_targets(previous, action):
    """Interpolate a 30 Hz goal or bound a proposed 120 Hz chunk."""
    q = np.asarray(previous, dtype=float)
    a = np.asarray(action, dtype=float)
    if a.shape == (8,):
        a = np.linspace(q, a, STEP+1)[1:]
    if a.shape != (STEP, 8) or not np.isfinite(a).all():
        raise ValueError("Controller must return (8,) or (4,8) finite joint targets")
    targets = []
    for target in np.clip(a, QMIN, QMAX):
        q = q + np.clip(target-q, -VMAX/HZ, VMAX/HZ)
        targets.append(q)
    return np.array(targets)


def policy_rollout(env, layout, factory, limit, video_dir=None):
    """A factory creates a fresh controller, without receiving the scene object."""
    env.initialize(layout)
    act = factory()
    options = {"markers_2d_only": True} if getattr(act, "markers_2d_only", False) else {}
    recording = Recorder(layout, **options) if video_dir else None
    commands = []
    for i in range(limit):
        obs = env.observe(**options)
        if i == 0:
            last = obs["embodiment"]["joint"][:8].detach().cpu().numpy()
        obs["prompt"], obs["prompt_en"] = layout.prompt
        a = act(obs)
        if a is None:
            break
        if hasattr(a, "detach"):
            a = a.detach().cpu().numpy()
        cmd = controller_targets(last, a)
        if recording is not None:
            recording.append({k: v for k, v in obs.items() if k not in ("prompt", "prompt_en")})
            commands.append(cmd)
            if i % 60 == 0:
                print(f"[MyBench] policy frame {i}/{limit}", flush=True)
        env.control(cmd)
        last = cmd[-1]
    result = env.score()
    if recording is not None and commands:
        from .preview import render_video

        dest = Path(video_dir) / f"seed{layout.seed}_{layout.case.key}.mp4"
        # Keep policy outputs outside the demonstration dataset, including failed trials.
        with TemporaryDirectory(prefix="mybench-rollout-") as tmp:
            source = Path(tmp) / "eval.hdf5"
            recording._write(source, np.asarray(commands))
            render_video(source, dest)
        audit = dest.parent / "audit"
        audit.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(audit / (dest.stem + ".npz"), **trace_arrays(env.trace),
                            commands=commands, joint=recording.data["embodiment/joint"])
        result.update(video=dest.name, frames=len(commands), prompt_en=layout.prompt[1])
        metadata = audit / (dest.stem + ".json")
        metadata.with_suffix(".tmp").write_text(json.dumps(
            dict(seed=layout.seed, case=layout.case.key, **result), indent=2, allow_nan=False) + "\n")
        metadata.with_suffix(".tmp").replace(metadata)
    return result


def evaluate_one(env, layout, args):
    policy = args.policy
    if getattr(args, "resume_videos", False):
        from .preview import check_video
        dest = Path(args.video_dir) / f"seed{layout.seed}_{layout.case.key}.mp4"
        audit = dest.parent / "audit" / dest.stem
        if audit.with_suffix(".json").is_file():
            row = json.loads(audit.with_suffix(".json").read_text())
            if (row.pop("case") != layout.case.key or row.pop("seed") != layout.seed
                    or row["video"] != dest.name or row["frames"] != args.max_steps
                    or row["prompt_en"] != layout.prompt[1] or not audit.with_suffix(".npz").is_file()):
                raise ValueError(f"Unexpected previous trial for {dest}")
            check_video(dest, row["frames"], full=True)
            print("[MyBench] Using completed trial", dest.name)
            return row
    if policy == "replay":
        paths = Paths.for_scene(Path(args.output), layout)
        with h5py.File(paths.h5, "r") as f:
            commands = f["action_chunk"][()]
    elif policy in ("expert", "flip", "straight"):
        if policy == "flip" and (not layout.case.com or not layout.case.side):
            raise ValueError("The flip control requires lateral CoM and partial support.")
        turn = {"expert": layout.case.turn, "flip": not layout.case.turn, "straight": False}
        commands = plan(layout, turn=turn[policy], cargo_mass_g=env.cargo_mass_g).commands
    else:
        module, name = policy.split(":")
        return policy_rollout(env, layout, getattr(importlib.import_module(module), name),
                              args.max_steps, getattr(args, "video_dir", None))
    env.initialize(layout)
    for cmd in commands:
        env.control(cmd, render=False)
    return env.score()


def run(args, workspace):
    import cv2
    from .simulation import Task, make_config

    cv2.setNumThreads(1)
    packages = versions()
    print("[MyBench] Packages", packages)
    root = Path(args.output)
    queue = select(args)
    collecting = args.command == "collect"
    if collecting:
        queue = [s for s in queue if not Paths.for_scene(root, s).complete()]
    elif args.policy == "flip":
        queue = [s for s in queue if s.case.com and s.case.side]
        if not queue:
            raise ValueError("No lateral CoM cases with partial support.")
    print(f"[MyBench] Cargo mass: {args.mass_g} g")
    env = Task(make_config(workspace), cargo_mass_g=args.mass_g)
    env.monitor_reset = True
    results = []
    try:
        for i, layout in enumerate(queue, 1):
            label = f"[MyBench] {i}/{len(queue)} seed={layout.seed} {layout.case.key}"
            print(label, "START")
            start = time.monotonic()
            if collecting:
                result = collect_one(env, layout, root, not args.no_video, packages)
            else:
                result = evaluate_one(env, layout, args)
            print(label, result["reason"], f"{time.monotonic()-start:.1f}s")
            results.append({"seed": layout.seed, "case": layout.case.key, **result})
    finally:
        env.close()

    passed = sum(r["success"] for r in results)
    print(f"[MyBench] success {passed}/{len(results)}")
    if not collecting:
        report = Path(args.report)
        report.parent.mkdir(parents=True, exist_ok=True)
        data = {"policy": args.policy, "cargo_mass_g": env.cargo_mass_g,
                "metrics": summarize(results), "results": results}
        report.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n")
        print("[MyBench] Report", report)
    required = collecting or args.policy in ("expert", "replay")
    return int(required and passed != len(results))
