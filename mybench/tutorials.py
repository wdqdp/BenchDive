"""Browser lessons built only from verified training demonstrations."""
import hashlib
import json
from pathlib import Path

import cv2
import h5py
import numpy as np

from . import DEFAULT_MASS_G
from .dataset import FINGERS, FPS, Paths, decode, marker_pair
from .motion import plan
from .preview import BG, MINT, MUTED, GOLD, PANEL, check_video, draw_image, text, write_movie
from .protocol import schedule
from .verify import verify_one

# Keep the previous three-clip set intact while rebuilding the five-clip set.
LESSONS = "lessons-neutral-v2"


def displacement(group, i):
    ref, pos = marker_pair(group, i)
    field = np.full((300, 400, 3), PANEL, np.uint8)
    for a, delta in zip(ref + [40, 30], 4*(pos-ref)):
        p = tuple(np.rint(a).astype(int))
        q = tuple(np.rint(a + delta).astype(int))
        cv2.arrowedLine(field, p, q, MINT, 3, cv2.LINE_AA, tipLength=.25)
        cv2.circle(field, p, 5, MUTED, -1, cv2.LINE_AA)
        cv2.circle(field, q, 4, GOLD, -1, cv2.LINE_AA)
    return field


def lesson_frame(f, i):
    """No joints, case keys, reference indices or hidden physics data in the video."""
    canvas = np.full((720, 1280, 3), BG, np.uint8)
    head, wrist = (decode(f[f"observation/{name}/rgb"][i]) for name in ("head", "wrist"))
    if "tactile" in f:
        text(canvas, "MAIN", (24, 42), .7, MINT, 2)
        text(canvas, "WRIST", (648, 42), .7, MINT, 2)
        draw_image(canvas, head, 24, 60, 608, 342)
        draw_image(canvas, wrist, 648, 60, 608, 342)
        for name, side, x in zip(FINGERS, ("LEFT", "RIGHT"), (24, 648)):
            group = f["tactile/" + name]
            text(canvas, side + " / GEL", (x, 441), .7, MINT, 2)
            text(canvas, side + " / MOTION 4x", (x+312, 441), .7, MINT, 2)
            draw_image(canvas, decode(group["rgb_marker"][i]), x, 458, 296, 222)
            draw_image(canvas, displacement(group, i), x+312, 458, 296, 222)
    else:
        draw_image(canvas, head, 24, 130, 832, 468)
        draw_image(canvas, wrist, 872, 130, 384, 216)
        draw_image(canvas, decode(f["observation/head/rgb"][0]), 872, 382, 384, 216)
        for title, xy in (("MAIN", (24, 118)), ("WRIST", (872, 118)), ("START", (872, 373))):
            text(canvas, title, xy, .6, MUTED, 2)
    canvas[699:705, 24:1256] = PANEL
    canvas[699:705, 24:24+round(1232*(i+1)/len(f["step"]))] = MINT
    return canvas


def lesson_frames(f, phases):
    # Slow the real frames down and hold the initial, observation and final views.
    sense = phases.index("sense") + phases.count("sense")
    for i in range(len(phases)):
        frame = lesson_frame(f, i)
        copies = 2 + (FPS if i == 0 else 2*FPS if i in (sense, len(phases)-1) else 0)
        for _ in range(copies):
            yield frame


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def render_tutorials(root: Path):
    dest = root / LESSONS
    entries = []
    for i, layout in enumerate(schedule("tutorials")):
        n = verify_one(root, layout, full=True, expected_mass=DEFAULT_MASS_G)
        video = dest / f"{i}.mp4"
        frames = 2*n + 5*FPS
        with h5py.File(Paths.for_scene(root, layout).h5, "r") as f:
            write_movie(lesson_frames(f, plan(layout).phases), frames, video)
        check_video(video, frames, full=True)
        entries.append(dict(task=layout.case.task, case=layout.case.key, seed=layout.seed,
                            frames=frames, sha256=digest(video)))
        print(f"Verified {video} ({frames / FPS:.1f}s)")
    tmp = dest / "manifest.tmp"
    tmp.write_text(json.dumps(entries, indent=2) + "\n")
    tmp.replace(dest / "manifest.json")


def checked_videos(root: Path):
    folder = root / LESSONS
    manifest = folder / "manifest.json"
    if not manifest.is_file():
        raise ValueError(f"Missing verified videos. Run ./bench tutorials --input {root}")
    entries = json.loads(manifest.read_text())
    layouts = schedule("tutorials")
    if (not isinstance(entries, list) or len(entries) != len(layouts)
            or any(not isinstance(e, dict) or e.get("task") != s.case.task
                   or e.get("case") != s.case.key or e.get("seed") != s.seed
                   or not isinstance(e.get("frames"), int) or not isinstance(e.get("sha256"), str)
                   for e, s in zip(entries, layouts))):
        raise ValueError("Expected all three A centres of mass and both B goals. Rebuild all five clips with "
                         f"./bench collect --task tutorials --no-video --output {root} "
                         f"and ./bench tutorials --input {root}")
    videos = tuple(folder / f"{i}.mp4" for i in range(len(entries)))
    for path, entry in zip(videos, entries):
        if digest(path) != entry["sha256"]:
            raise ValueError(f"Video changed after verification: {path}")
        check_video(path, entry["frames"])
    return videos
