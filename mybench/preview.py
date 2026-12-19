"""MP4 previews reconstructed from public streams, without any simulator state."""
import os
import textwrap
from pathlib import Path
from uuid import uuid4

import cv2
import h5py
import imageio_ffmpeg
import numpy as np

from .dataset import FINGERS, FPS, decode, marker_pair

SIZE = (1280, 720)
BG = (14, 23, 34)
PANEL = (22, 36, 50)
WHITE = (237, 244, 249)
MUTED = (170, 192, 206)
MINT = (96, 225, 192)
GOLD = (254, 189, 92)


def text(img, value, xy, size=0.50, color=WHITE, weight=1):
    cv2.putText(img, value, xy, cv2.FONT_HERSHEY_SIMPLEX, size, color, weight, cv2.LINE_AA)


def draw_image(canvas, rgb, x, y, width, height):
    canvas[y:y+height, x:x+width] = cv2.resize(rgb, (width, height),
                                               interpolation=cv2.INTER_AREA)


def chart(canvas, seq, i, x, y, low, high, color, label):
    width = 374
    text(canvas, label, (x, y), 0.46, MUTED)
    canvas[y+12:y+70, x:x+width] = PANEL
    xs = x + np.linspace(0, width-1, len(seq))
    ys = y+64 - 46 * np.clip((seq-low)/(high-low), 0, 1)
    points = np.round(np.column_stack((xs, ys))).astype(np.int32)
    cv2.polylines(canvas, [points[:i+1]], False, color, 2, cv2.LINE_AA)
    cv2.circle(canvas, tuple(points[i]), 4, color, -1, cv2.LINE_AA)


def dashboard(f, i, joints):
    """All arrays here use RGB, including the canvas passed to ffmpeg."""
    canvas = np.full((720, 1280, 3), BG, dtype=np.uint8)
    n = len(joints)
    text(canvas, "MyBench", (24, 35), 0.83, WHITE, 2)
    text(canvas, "D2.2    /    FRANKA   +   GELSIGHT MINI", (172, 34), 0.53, MINT)
    text(canvas, f"{i/FPS:05.2f} s     /     {n/FPS:05.2f} s", (1032, 33), 0.56, MUTED)
    prompt = str(f.attrs["prompt_en"]).replace("’", "'")
    for row, line in enumerate(textwrap.wrap(prompt, 126)):
        text(canvas, line, (24, 59 + 22 * row), 0.48)
    head = f["observation/head/rgb"]
    draw_image(canvas, decode(head[i]), 24, 94, 800, 450)
    draw_image(canvas, decode(f["observation/wrist/rgb"][i]), 848, 94, 408, 230)
    for x, title in [(24, "HEAD"), (848, "WRIST")]:
        canvas[94:121, x:x+79] = BG
        text(canvas, title, (x+9, 113), 0.47, WHITE)
    chart(canvas, joints[:, 7:9].mean(axis=1)*1000, i, 24, 588, 0, 40, MINT,
          "FINGER JOINT     /     mm")
    chart(canvas, joints[:, 6], i, 450, 588, -1.6, 3., GOLD, "JOINT 7     /     rad")
    text(canvas, f"{1000*joints[i, 7:9].mean():.1f}", (345, 588), 0.54, MINT)
    text(canvas, f"{joints[i, 6]:+.2f}", (762, 588), 0.54, GOLD)

    if "tactile" in f:
        for finger, x, side in zip(FINGERS, (848, 1058), ("LEFT", "RIGHT")):
            tactile = f["tactile/" + finger]
            text(canvas, side + " GEL", (x, 351), 0.45, MINT)
            depth = tactile["press_depth"][i].max()
            text(canvas, f"{depth:.2f} mm", (x+110, 351), 0.44, MUTED)
            draw_image(canvas, decode(tactile["rgb_marker"][i]), x, 361, 198, 149)
            field = np.full((300, 400, 3), PANEL, dtype=np.uint8)
            ref, pos = marker_pair(tactile, i)
            for a, b in zip(ref+[40, 30], ref+[40, 30]+4*(pos-ref)):
                p, q = tuple(np.rint(a).astype(int)), tuple(np.rint(b).astype(int))
                cv2.line(field, p, q, MINT, 2, cv2.LINE_AA)
                cv2.circle(field, p, 3, MUTED, -1, cv2.LINE_AA)
                cv2.circle(field, q, 3, GOLD, -1, cv2.LINE_AA)
            draw_image(canvas, field, x, 519, 198, 149)
        text(canvas, "MARKER DISPLACEMENT   /   4x", (848, 691), 0.43, MUTED)
    else:
        text(canvas, "INITIAL VIEW", (848, 362), 0.48, MINT)
        draw_image(canvas, decode(head[0]), 848, 375, 408, 230)
        text(canvas, "MARKED LOAD TRAINING", (848, 643), 0.49, GOLD)
        text(canvas, "Tactile observations withheld", (848, 673), 0.53, MUTED)
    canvas[708:713, 24:1256] = PANEL
    canvas[708:713, 24:24+round(1232*(i+1)/n)] = MINT
    return canvas


def check_video(path, n, full=False):
    cap = cv2.VideoCapture(str(path))
    try:
        actual = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        if (not cap.isOpened() or actual != SIZE or abs(cap.get(cv2.CAP_PROP_FPS)-FPS) > 0.01
                or int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) != n):
            raise ValueError(f"Corrupt video or wrong timing: {path}")
        if full:
            for i in range(n):
                if not cap.grab():
                    raise ValueError(f"Unreadable video frame {i} of {path}")
    finally:
        cap.release()


def write_movie(frames, n, dest: Path):
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.stem}-{uuid4().hex}.mp4")
    try:
        writer = imageio_ffmpeg.write_frames(
            str(tmp), SIZE, fps=FPS, codec="libx264", quality=None, macro_block_size=1,
            output_params=["-preset", "fast", "-crf", "19", "-threads", "3",
                           "-movflags", "+faststart"])
        writer.send(None)
        try:
            for rgb in frames:
                writer.send(rgb)
        finally:
            writer.close()
        check_video(tmp, n)
        os.replace(tmp, dest)
    finally:
        tmp.unlink(missing_ok=True)


def render_video(source: Path, dest: Path):
    with h5py.File(source, "r") as f:
        joints = f["embodiment/joint"][()]
        frames = (dashboard(f, i, joints) for i in range(len(joints)))
        write_movie(frames, len(joints), dest)
