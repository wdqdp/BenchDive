"""Human review only. Put all labelled material in the private audit tree."""
import json
import os
from pathlib import Path

import h5py
import numpy as np

from .dataset import FINGERS, FPS, Paths, decode
from .preview import BG, GOLD, MINT, MUTED, PANEL, draw_image, text, write_movie
from .protocol import Case, assets, schedule

LEGACY = assets.VERSION == 1

CHAPTERS = [
    ("Training    /    Picking and placing",
     (Case("A", -1), "A    Match the mass position", "Unmarked parcel, three marked references"),
     (Case("C"), "C    Place on the shelf", "Centered load, no markings") if LEGACY else
     (Case("B", 0, -1), "B    Place on the shelf", "Marked center load, left support")),
    ("Training    /    Same platform, different instructions" if LEGACY else
     "Training    /    Same shelf, different instructions",
     (Case("B", -1, -1), "B1    Keep stable", "Left load, left support, keep orientation"),
     (Case("B", -1, -1, True), "B2    Let fall after release", "Left load, left support, turn 180 degrees")),
    ("Evaluation    /    Same load, different support",
     (Case("eval", -1, -1), "Left support", "Hidden left load, keep orientation"),
     (Case("eval", -1, 1), "Right support", "Hidden left load, turn 180 degrees")),
]


def compare_frames(files):
    for chapter, (title, left, right) in enumerate(CHAPTERS, 1):
        with h5py.File(files[left[0]].h5, "r") as a, h5py.File(files[right[0]].h5, "r") as b:
            count = max(len(a["step"]), len(b["step"]))
            for i in range(count):
                board = np.full((720, 1280, 3), BG, np.uint8)
                text(board, "MyBench", (24, 42), 0.92, MINT, 2)
                text(board, "D2.2", (188, 41), 0.62, MUTED)
                text(board, title, (285, 41), 0.69)
                text(board, f"0{chapter}  /  03", (1153, 41), 0.55, MUTED)
                board[64:65, 24:-24] = PANEL
                for x, f, (_, label, description) in ((24, a, left), (648, b, right)):
                    t = min(i, len(f["step"])-1)
                    text(board, label, (x, 100), 0.68, MINT, 2)
                    text(board, description, (x, 128), 0.52, MUTED)
                    draw_image(board, decode(f["observation/head/rgb"][t]), x, 146, 608, 342)
                    if i != t:
                        text(board, "END", (x+550, 100), 0.48, GOLD)
                    text(board, "WRIST", (x, 515), 0.45, MUTED)
                    draw_image(board, decode(f["observation/wrist/rgb"][t]), x, 526, 240, 135)
                    if "tactile" in f:
                        for j, finger in enumerate(FINGERS):
                            fx = x + 248 + j * 184
                            text(board, ("LEFT GEL", "RIGHT GEL")[j], (fx, 515), 0.45, MUTED)
                            rgb = decode(f[f"tactile/{finger}/rgb_marker"][t])
                            draw_image(board, rgb, fx, 526, 176, 135)
                    else:
                        board[526:661, x+248:x+608] = PANEL
                        text(board, "VISION AND ROBOT STATE", (x+264, 580), 0.56, GOLD)
                        text(board, "Tactile observations withheld", (x+264, 614), 0.51, MUTED)
                board[687:692, 24:1256] = PANEL
                board[687:692, 24:24+round(1232*(i+1)/count)] = MINT
                yield board


def overview(root: Path, seed: int):
    target = root / "audit" / f"seed-{seed}"
    movie = target / "overview.mp4"
    index = target / "README.md"
    first_pair = "A 与 C" if LEGACY else "A 与居中重心的 B"
    rows = [f"# 货物上架演示 · 随机种子 {seed}", "",
            f"[并排回放](overview.mp4)依次展示 {first_pair}、同场景的 B1 与 B2、同一偏心方向的两种货架支撑。"
            "两侧同步开始，较短的演示结束后停在最后一帧。", "",
            "本页供人工检查，含重心、转向与结果。训练时只使用 train 下的 HDF5。", "",
            "| 任务 | 初始重心 | 支撑 | 转腕 | 结果 | 时长 | 文件 |",
            "|---|---|---|---:|---|---:|---|"]
    files, lengths = {}, {}
    for scene in schedule("all", seed):
        c = scene.case
        path = Paths.for_scene(root, scene)
        if not path.complete() or not path.video.exists():
            raise FileNotFoundError(f"Missing {c.key}. Run collect with videos first.")
        files[c] = path
        meta = json.loads(path.audit.read_text())
        lengths[c] = sum(n for _, n in meta["segments"])
        task = ("B2" if c.drop else "B1") if c.task == "B" else c.task
        com = {-1: "左", 0: "中", 1: "右"}[c.com]
        side = {-1: "左侧", 0: "全宽", 1: "右侧"}[scene.rack_side or c.side] if c.task != "A" else "桌面"
        outcome = "匹配" if c.task == "A" else "稳定" if meta["result"]["stable"] else "掉落"
        links = " · ".join(f"[{label}]({os.path.relpath(dest, target)})" for label, dest in (
            ("视频", path.video), ("HDF5", path.h5), ("判分", path.audit)))
        rows.append(f"| {task} | {com} | {side} | {int(c.turn)*180}° | {outcome} | "
                    f"{lengths[c]/FPS:.2f} s | {links} |")
    n = sum(max(lengths[left[0]], lengths[right[0]]) for _, left, right in CHAPTERS)
    write_movie(compare_frames(files), n, movie)
    index.write_text("\n".join(rows) + "\n", encoding="utf-8")
    print(index, movie, sep="\n")
