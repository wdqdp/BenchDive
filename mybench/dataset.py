"""A UniVTAC-style public rollout, and a separate private physics audit."""
import hashlib
import json
import os
from collections import defaultdict
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import h5py
import numpy as np

from . import DEFAULT_MASS_G
from .motion import HZ, STEP
from .protocol import DATA_VERSION, Scene

SCHEMA = f"mybench.shelf.v{DATA_VERSION}"
FPS = HZ // STEP
FINGERS = ("left_tactile", "right_tactile")
CAMERAS = {"observation/head/rgb": (360, 640, 3),
           "observation/wrist/rgb": (270, 480, 3)}
TACTILE_IMAGES = {f"tactile/{finger}/{key}": (240, 320, 3)
                  for finger in FINGERS for key in ("rgb", "rgb_marker")}
MARKERS = {"marker_2d": (63, 4), "marker_2d_depth": (63, 6), "marker_3d": (63, 6)}
STATE = {"embodiment/joint": (9,), "embodiment/ee": (7,)}


def obs_spec(with_touch, schema=SCHEMA):
    if not with_touch:
        return CAMERAS | STATE
    fields = dict(MARKERS) if schema == "mybench.shelf.v3" else {"marker": (2, 63, 2)}
    fields["press_depth"] = (240, 320)
    return {**CAMERAS, **STATE, **TACTILE_IMAGES,
            **{f"tactile/{finger}/{k}": v for finger in FINGERS for k, v in fields.items()}}


def marker_pair(group, i):
    if "marker_2d" in group:
        uv = group["marker_2d"][i]
        return uv[:, :2], uv[:, :2] + uv[:, 2:]
    return group["marker"][i]


def decode(data):
    """UniVTAC sends RGB directly to imencode, so the output is already RGB."""
    rgb = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if rgb is None:
        raise ValueError("Unreadable image")
    return rgb


def frame(file: h5py.File, i: int):
    """Public input only. The action at i follows (does not precede) this frame."""
    result = {"prompt": file.attrs["prompt"], "prompt_en": file.attrs["prompt_en"]}
    for path in obs_spec("tactile" in file, file.attrs["schema"]):
        value = file[path][i]
        if path in CAMERAS or path in TACTILE_IMAGES:
            value = decode(value)
        node = result
        *keys, leaf = path.split("/")
        for k in keys:
            node = node.setdefault(k, {})
        node[leaf] = value
    return result


def flatten(d, prefix=""):
    for k, v in d.items():
        if isinstance(v, dict):
            yield from flatten(v, prefix + k + "/")
        else:
            yield prefix + k, v


def episode_id(scene):
    # No label, seed or rotation appears in the filename or public attributes.
    identity = f"{SCHEMA}/{scene.seed}/{scene.case.key}"
    return hashlib.blake2s(identity.encode(), digest_size=8).hexdigest()


@dataclass(frozen=True)
class Paths:
    h5: Path
    video: Path
    trace: Path
    audit: Path

    @classmethod
    def for_scene(cls, root: Path, scene: Scene):
        task = scene.case.task
        split = Path("eval") if task == "eval" else Path("train") / task
        name = episode_id(scene)
        public = root / split
        private = root / "audit" / split
        return cls(public / "hdf5" / f"{name}.hdf5", public / "video" / f"{name}.mp4",
                   private / f"{name}.npz", private / f"{name}.json")

    def complete(self):
        return all(p.is_file() and p.stat().st_size for p in (self.h5, self.trace, self.audit))


class Recorder:
    """Buffer one episode. Encode RGB immediately and copy mutable Isaac buffers."""

    def __init__(self, scene, *, markers_2d_only=False):
        self.scene = scene
        self.spec = obs_spec(scene.case.with_touch)
        if markers_2d_only:
            self.spec = {k: v for k, v in self.spec.items()
                         if not k.endswith(("/marker_2d_depth", "/marker_3d"))}
        self.data = defaultdict(list)

    def append(self, obs):
        values = dict(flatten(obs))
        if values.keys() != self.spec.keys():
            raise ValueError(f"Unexpected observation keys: {values.keys() ^ self.spec.keys()}")
        for path, x in values.items():
            a = x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)
            if a.shape != self.spec[path]:
                raise ValueError(f"{path} has shape {a.shape}, expected {self.spec[path]}")
            if path in CAMERAS or path in TACTILE_IMAGES:
                if a.dtype != np.uint8:
                    raise TypeError(f"{path} has type {a.dtype}, need uint8")
                ok, encoded = cv2.imencode(".jpg", a, [cv2.IMWRITE_JPEG_QUALITY, 95])
                if not ok:
                    raise ValueError(f"JPEG encoding failed for {path}")
                self.data[path].append(encoded.tobytes())
            else:
                if not np.isfinite(a).all():
                    raise ValueError(f"Nonfinite value in {path}")
                self.data[path].append(a.astype(np.float32, copy=True))

    def _write(self, path, commands):
        n = len(commands)
        if not n or self.data.keys() != self.spec.keys() or any(len(v) != n for v in self.data.values()):
            raise ValueError("Frame/action count mismatch")
        with h5py.File(path, "w") as f:
            cn, en = self.scene.prompt
            f.attrs.update(schema=SCHEMA, prompt=cn, prompt_en=en, fps=FPS, physics_hz=HZ)
            f.create_dataset("step", data=np.arange(n, dtype=np.int32) * STEP)
            # action[t] is the final set point of the next control period.
            f.create_dataset("action_chunk", data=commands, dtype="f4")
            f.create_dataset("action", data=commands[:, -1], dtype="f4")
            for key, entries in self.data.items():
                if isinstance(entries[0], bytes):
                    f.create_dataset(key, data=np.asarray(entries, dtype=f"S{max(map(len, entries))}"))
                elif key.endswith("/press_depth"):
                    f.create_dataset(key, data=np.stack(entries), chunks=(1, *entries[0].shape),
                                     compression="lzf", shuffle=True)
                else:
                    f.create_dataset(key, data=np.stack(entries))

    def commit(self, root, trajectory, trace, result, versions, video=True, *,
               cargo_mass_g=DEFAULT_MASS_G):
        if not result["success"]:
            raise ValueError("Refusing to publish a failed rollout.")
        paths = Paths.for_scene(root, self.scene)
        if paths.complete():
            raise FileExistsError(f"Already committed: {paths.audit}")
        segments = [[k, sum(1 for _ in g)] for k, g in groupby(trajectory.phases)]
        metadata = dict(schema=SCHEMA, scene=self.scene.audit(), cargo_mass_g=cargo_mass_g, segments=segments,
                        result=result, versions=versions, video=video, camera_reset="head_cut")
        root.mkdir(parents=True, exist_ok=True)
        # Publish the audit JSON last. An interrupted run can resume a partial entry.
        with TemporaryDirectory(dir=root, prefix=".writing-") as tmp:
            tmp = Path(tmp)
            files = [paths.trace, paths.h5]
            self._write(tmp / paths.h5.name, trajectory.commands)
            np.savez_compressed(tmp / paths.trace.name, **trace)
            if video:
                from .preview import render_video
                render_video(tmp / paths.h5.name, tmp / paths.video.name)
                files.append(paths.video)
            (tmp / paths.audit.name).write_text(json.dumps(metadata, ensure_ascii=False,
                                                          allow_nan=False, indent=2) + "\n")
            for dest in files + [paths.audit]:
                dest.parent.mkdir(parents=True, exist_ok=True)
                os.replace(tmp / dest.name, dest)
        return paths
