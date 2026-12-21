"""Entry point for ./bench and python -m mybench."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from . import DEFAULT_MASS_G, TASKS
from .runtime import versions
from .bundled import UNI, activate


def shard(value):
    try:
        i, n = map(int, value.split("/"))
        if 0 <= i < n:
            return i, n
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("Use a zero-based shard like 0/3, 1/3 or 2/3.")


def parser():
    p = argparse.ArgumentParser(prog="./bench", description="BenchDive | shelf placement with GelSight Mini")
    commands = p.add_subparsers(dest="command", required=True)
    commands.add_parser("doctor", help="inspect the environment, no simulator launch")
    link = commands.add_parser("connect", help="check HTTP and WebSocket over SSH, without simulation")
    link.add_argument("--port", type=int, default=8765, help="server loopback port (default 8765)")
    control = commands.add_parser("control", help="control one simulated Panda scene in the browser")
    control.add_argument("--port", type=int, default=18766)
    control.add_argument("--gpu", type=int, default=0)
    control.add_argument("--task", choices=TASKS, default="A")
    control.add_argument("--seed", type=int, default=0)
    control.add_argument("--case", help="one case key, otherwise select randomly within the task")
    tutorials = commands.add_parser("tutorials", help="verify and render three A lessons and both B goals")
    tutorials.add_argument("--input", type=Path, default=Path("data/tutorials"))
    study = commands.add_parser("study", help="choose a teaching mode and task A, B or C in the browser")
    study.add_argument("--mode", choices=("text", "video", "both"), default="text",
                       help="initial homepage selection, changeable in the browser")
    study.add_argument("--trials", type=int, default=3, help="trials per task selection (default 3)")
    study.add_argument("--order-seed", type=int, help="replay the same draw for each task across modes")
    study.add_argument("--port", type=int, default=18772)
    study.add_argument("--gpu", type=int, default=0)
    study.add_argument("--output", type=Path, default=Path("data/studies"))
    study.add_argument("--tutorials", type=Path, default=Path("data/tutorials"))
    export = commands.add_parser("assets", help="export the 250 mm USD assets without simulation")
    export.add_argument("--dest", default="assets/shelf-250")
    metrics = commands.add_parser("metrics", help="score paired trials across evaluation reports")
    metrics.add_argument("reports", nargs="+", help="non-overlapping JSON reports for one policy")
    overview = commands.add_parser("overview", help="make a review index and paired video")
    overview.add_argument("--output")
    overview.add_argument("--seed", type=int, default=0)
    probe = commands.add_parser("probe", help="check the tactile signal in A and eval offline")
    probe.add_argument("--output")
    probe.add_argument("--seed", type=int, default=0)
    probe.add_argument("--groups", type=int, default=1)
    for cmd, help_text in [
        ("plan", "list matched cases without starting the simulator"),
        ("collect", "collect successful expert demos with Isaac Sim"),
        ("evaluate", "score a controller or replay recorded commands in physics"),
        ("verify", "check saved observations, actions and physical outcomes offline"),
        ("preview", "render MP4 previews offline from public HDF5 streams"),
    ]:
        sub = commands.add_parser(cmd, help=help_text)
        choices = (*TASKS, "train", "train104", "all", "tutorials")
        if cmd in ("evaluate", "plan"):
            choices += ("ab20",)
        # Archived C can still be selected for offline inspection or replay.
        archived = ("C",) if cmd in ("verify", "preview", "evaluate") else ()
        sub.add_argument("--task", choices=choices + archived, metavar="{" + ",".join(choices) + "}",
                         default="eval" if cmd == "evaluate" else "all")
        sub.add_argument("--seed", type=int, default=0, help="first layout seed")
        sub.add_argument("--groups", type=int, default=1, help="number of complete groups")
        sub.add_argument("--case", help="single case key as printed by plan")
        sub.add_argument("--shard", type=shard, default=(0, 1), help="zero-based part/count")
        sub.add_argument("--output", help="dataset root (train104: data/shelf104, tutorials: data/tutorials)")
        if cmd in ("collect", "evaluate"):
            sub.add_argument("--gpu", type=int, help="physical GPU ordinal")
            sub.add_argument("--mass-g", type=int,
                             help="cargo mass in grams (default: existing dataset or 600)")
        if cmd == "collect":
            sub.add_argument("--no-video", action="store_true", help="omit MP4 previews")
        if cmd == "evaluate":
            sub.add_argument("--policy", default="replay",
                             help="replay, expert, flip, straight or module:factory")
            sub.add_argument("--report", default="data/evaluation.json")
            sub.add_argument("--video-dir", help="Record each external policy rollout, including failures")
            sub.add_argument("--resume-videos", action="store_true",
                             help="Reuse completed video audits from this run, including failures")
            sub.add_argument("--max-steps", type=int, default=360)
            sub.add_argument("--order-seed", type=int,
                             help="reproduce a custom policy's shuffled trial order")
        if cmd == "verify":
            sub.add_argument("--full", action="store_true", help="decode every sensor frame")
            sub.add_argument("--require-video", action="store_true")
    return p


def native(args):
    # Kit can exit(0) during shutdown even on an unhandled Python error.
    # Only a completed worker may signal success.
    for attempt in range(2):
        with tempfile.TemporaryDirectory(prefix="mybench-") as tmp:
            path = Path(tmp)
            (path/"args.json").write_text(json.dumps(vars(args)))
            result = subprocess.run([sys.executable, "-u", "-m", "mybench._worker", tmp])
            report = path / "reset-timeout.log"
            if report.exists() and report.stat().st_size:
                print(report.read_text(errors="replace"), file=sys.stderr)
                if not attempt:
                    print("[MyBench] Native reset timed out. Relaunching once.", file=sys.stderr)
                    if getattr(args, "video_dir", None):
                        args.resume_videos = True
                    continue
            if result.returncode or not (path/"status").exists():
                print(f"[MyBench] Native worker did not finish (exit {result.returncode}).",
                      file=sys.stderr)
                return 1
            return int((path/"status").read_text())


def dataset_root(args):
    """Keep recordings with different cargo dimensions or masses separate."""
    writing = args.command == "collect"
    reading = args.command in ("verify", "preview", "probe", "overview") or (
        args.command == "evaluate" and args.policy == "replay")
    task = getattr(args, "task", None)
    fixed = {"train104": "data/shelf104", "tutorials": "data/tutorials"}.get(task)
    default_g = DEFAULT_MASS_G
    requested = getattr(args, "mass_g", None)
    if requested is not None and requested <= 0:
        raise ValueError("--mass-g must be positive")
    if fixed and requested not in (None, default_g):
        raise ValueError(f"{task} requires {default_g} g cargo")
    current = Path(fixed or f"data/demos-v3-{requested or default_g}g")
    root = Path(args.output) if args.output else current
    mass_g = requested or default_g
    if reading or writing:
        # Summary files under audit/seed-* do not describe individual episodes.
        sample = next((p for split in ("train", "eval")
                       for p in (root / "audit" / split).rglob("*.json")), None)
        record = json.loads(sample.read_text()) if sample else {}
        if record.get("schema") == "mybench.shelf.v1":
            if writing:
                raise ValueError(f"{root} contains 148 mm assets. Use a separate 250 mm output path.")
            os.environ["MYBENCH_ARCHIVE_V1"] = "1"
            print(f"[MyBench] Reading 148 mm v1 archive at {root}", file=sys.stderr)
        if sample:
            # Before mass trials, both archives used 85 g without a mass field.
            mass_g = record.get("cargo_mass_g", 85)
            if requested is not None and requested != mass_g:
                raise ValueError(f"{root} contains {mass_g} g cargo. Use a different --output for {requested} g.")
            if record.get("schema") == "mybench.shelf.v2":
                if writing:
                    raise ValueError(f"{root} contains v2 recordings. Select a separate v3 output.")
                os.environ["MYBENCH_ARCHIVE_V2"] = "1"
            if fixed and mass_g != default_g:
                raise ValueError(f"{task} requires {default_g} g cargo")
    if hasattr(args, "mass_g"):
        args.mass_g = mass_g
    if getattr(args, "task", None) == "C" and os.environ.get("MYBENCH_ARCHIVE_V1") != "1":
        raise ValueError("C is only available for the v1 archive. Use B for the 250 mm shelf.")
    return str(root)


def main():
    p = parser()
    args = p.parse_args()
    os.environ.pop("MYBENCH_ARCHIVE_V1", None)
    os.environ.pop("MYBENCH_ARCHIVE_V2", None)
    if args.command == "connect":
        from .connection import serve
        try:
            serve(args.port)
        except (ValueError, OSError) as exc:
            p.error(str(exc))
        return 0
    if args.command == "tutorials":
        from .tutorials import render_tutorials
        try:
            render_tutorials(args.input)
        except (ValueError, OSError) as exc:
            p.error(str(exc))
        return 0
    if args.command in ("control", "study"):
        import secrets
        from .control_web import serve_control
        from .protocol import schedule

        if not 1 <= args.port <= 65535 or args.gpu < 0:
            p.error("Expected port 1..65535 and a nonnegative GPU ordinal")
        try:
            if not Path("/dev/nvidiactl").exists():
                p.error("Isaac Sim needs a GPU session with /dev/nvidia* visible")
            if args.command == "study":
                from .study import Briefing
                from .tutorials import checked_videos
                try:
                    videos = checked_videos(args.tutorials)
                except (ValueError, OSError) as exc:
                    print(f"[BenchDive] Video modes unavailable: {exc}", file=sys.stderr)
                    videos = ()
                menu = Briefing(args.output, videos, args.order_seed, args.mode, args.trials)
                serve_control(args.port, args.gpu, briefing=menu)
            else:
                layout = secrets.choice(schedule(args.task, args.seed, case_key=args.case))
                serve_control(args.port, args.gpu, layout)
        except (ValueError, OSError, RuntimeError) as exc:
            p.error(str(exc))
        return 0
    if args.command == "assets":
        from .asset_export import export_assets
        export_assets(Path(args.dest))
        return 0
    if hasattr(args, "output"):
        try:
            args.output = dataset_root(args)
        except ValueError as exc:
            p.error(str(exc))
        if args.command in ("preview", "probe", "overview", "verify") and not (
                Path(args.output) / "audit").exists():
            p.error(f"No recordings at {args.output}. Use --output to select an existing dataset "
                    "(data/demos for the 148 mm archive).")
    if args.command == "doctor":
        from imageio_ffmpeg import get_ffmpeg_exe
        print("Python", sys.executable)
        activate()
        print("Bundled UniVTAC", UNI)
        print("Packages", versions())
        print("FFmpeg", get_ffmpeg_exe())
        devices = sorted(map(str, Path("/dev").glob("nvidia[0-9]*")))
        print("GPU", devices or "unavailable in this shell; offline commands only")
        return 0

    if args.command == "overview":
        from .overview import overview
        overview(Path(args.output), args.seed)
        return 0
    if args.command == "metrics":
        from .metrics import reports
        try:
            summary = reports(args.reports)
        except (OSError, ValueError, TypeError, KeyError) as exc:
            p.error(str(exc))
        print(json.dumps(summary, indent=2))
        return 0
    if args.command == "probe":
        from .probe import probe
        probe(Path(args.output), args.seed, args.groups)
        return 0
    from .motion import plan
    from .protocol import schedule
    try:
        layouts = schedule(args.task, args.seed, args.groups, args.shard, args.case)
    except ValueError as exc:
        p.error(str(exc))
    if not layouts:
        p.error("No trials assigned to this shard")
    root = Path(args.output)
    if args.command == "plan":
        print("seed  case                     turn  frames  prompt")
        for s in layouts:
            print(f"{s.seed:4}  {s.case.key:24}  {180*int(s.case.turn):3}  "
                  f"{len(plan(s).phases):6}  {s.prompt[0]}")
        print(f"{len(layouts)} episodes")
        return 0

    from .dataset import Paths
    if args.command == "collect":
        missing = [s for s in layouts if not Paths.for_scene(root, s).complete()]
        print(f"[MyBench] {len(missing)} new, {len(layouts)-len(missing)} committed")
        if not args.no_video:
            from .preview import render_video
            for s in layouts:
                paths = Paths.for_scene(root, s)
                if paths.complete() and not paths.video.exists():
                    render_video(paths.h5, paths.video)
        if not missing:
            return 0
    if args.command == "evaluate":
        if args.resume_videos and not args.video_dir:
            p.error("--resume-videos requires --video-dir")
        if args.video_dir and ":" not in args.policy:
            p.error("--video-dir is for external policies (module:factory)")
        if args.max_steps <= 0:
            p.error("--max-steps must be positive")
        if args.policy not in ("replay", "expert", "straight", "flip") and args.policy.count(":") != 1:
            p.error("--policy expects a built-in name or module:factory")
        if args.policy == "replay" and any(not Paths.for_scene(root, s).complete() for s in layouts):
            p.error("Replay needs the selected demos. Run collect with the same options first.")
        if args.policy == "flip" and not any(s.case.side and s.case.com for s in layouts):
            p.error("The flip control needs offset cargo and partial support")
    if args.command in ("collect", "evaluate"):
        activate()
        if not Path("/dev/nvidiactl").exists():
            p.error("Isaac Sim needs a GPU session with /dev/nvidia* visible")
        if args.gpu is not None and args.gpu < 0:
            p.error("Expected a nonnegative GPU ordinal")
        return native(args)
    if args.command == "preview":
        from .preview import render_video
        for s in layouts:
            paths = Paths.for_scene(root, s)
            if not paths.complete():
                raise FileNotFoundError(f"No complete demo for {s.case.key} seed {s.seed}")
            render_video(paths.h5, paths.video)
            print(paths.video)
        return 0
    if args.command == "verify":
        from .verify import verify
        return verify(root, layouts, args.full, args.require_video, train104=args.task == "train104")


if __name__ == "__main__":
    sys.exit(main())
