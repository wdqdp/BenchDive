"""Read back selected HDF5 data and rescore private physics without Isaac Sim."""
import json
from collections import Counter
from pathlib import Path

import cv2
import h5py
import numpy as np

from .dataset import (CAMERAS, FINGERS, FPS, SCHEMA, TACTILE_IMAGES, Paths,
                      decode, marker_pair, obs_spec)
from .judge import judge
from .markers import sample_depth
from .motion import HZ, STEP, QMAX, QMIN, VMAX, plan
from .protocol import COM_OFFSET, DATA_VERSION


def require(ok, message):
    if not ok:
        raise ValueError(message)


def reference_counts(rgb):
    """Detect persistent blue reference images on the fixed wooden worktop.

    These two regions lie within the outer A references across layout seeds
    and outside all racks/platforms. Use only on the initial head frame.
    """
    return tuple(int((roi[:, :, 2] > roi[:, :, 0]).sum())
                 for roi in (rgb[289:356, 120:200], rgb[289:356, 440:520]))


def check_bands(rgb, scene):
    """Test actual first-frame markings independently of the USD layout record."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    yellow = cv2.inRange(hsv, (19, 115, 145), (40, 255, 255))
    _, _, boxes, centers = cv2.connectedComponentsWithStats(yellow)
    observed = sorted(c[0] for box, c in zip(boxes[1:], centers[1:]) if box[-1] > 50)
    marks = ([(scene.pick, scene.case.com)] if scene.case.marked else
             list(zip(scene.references, scene.reference_order)))
    # Project the center of each band using the fixed 640x360 head lens.
    # The yellow area also spans the front and top faces of the box.
    expected = []
    for (x, y, z), com in marks:
        depth = (.60*(1.045-x) + .55*(.652-z)) / np.hypot(.60, .55)
        expected.append(320 + (640*2.80/3.6)*(y+COM_OFFSET*com)/depth)
    require(len(observed) == len(expected) and np.allclose(observed, expected, atol=18, rtol=0),
            f"incorrect or missing CoM band: {observed} vs {expected}")


def check_markers(group, samples, sense):
    """Check each ID and map its 3D motion back to the two public 2D tracks."""
    uv = group["marker_2d"][()]
    uvd = group["marker_2d_depth"][()]
    xyz = group["marker_3d"][()]
    for points, k in ((uv, 2), (uvd, 3), (xyz, 3)):
        require((points[:, :, :k] == points[0, :, :k]).all(), "changing marker reference or ID")
        require(np.max(abs(points[0, :, k:])) < 1e-3, "nonzero initial displacement")
    require(np.unique(uv[0, :, :2], axis=0).shape[0] == 63, "duplicate marker")
    require(np.array_equal(uv, uvd[:, :, [0, 1, 3, 4]]), "inconsistent 2D tracks")
    # TacEx GS Mini intrinsics for 320x240, focal plane 28.3 mm, no distortion.
    position = xyz[:, :, :3] + xyz[:, :, 3:]
    require(((position[..., 2] > 20) & (position[..., 2] < 35)).all(),
            "invalid sensor-local z in mm")
    focal = np.array([320/26.6, 240/20.9]) * 28.3
    projected = position[..., :2] / position[..., 2:] * focal + [160, 120]
    observed = uv[..., :2] + uv[..., 2:]
    require(np.allclose(projected, observed, atol=1e-3, rtol=0), "3D/2D projection mismatch")
    for i in samples:
        d = sample_depth(group["press_depth"][i], observed[i])
        require(np.allclose(d, uvd[i, :, 2] + uvd[i, :, 5], atol=1e-4, rtol=0),
                f"incorrect marker indentation at frame {i}")
    require(uvd[sense, :, 5].max() > 0.1, "missing indentation on markers")


def check_public(file, scene, full, cargo_mass_g=600):
    with_touch = scene.case.with_touch
    cn, en = scene.prompt
    require(dict(file.attrs) == dict(schema=SCHEMA, prompt=cn, prompt_en=en,
                                     fps=FPS, physics_hz=HZ), "invalid public attributes")
    spec = obs_spec(with_touch)
    expected = {"step": (), "action": (8,), "action_chunk": (STEP, 8), **spec}
    public = set()

    def visit(path, node):
        require(not node.attrs, f"Unexpected metadata on {path}")
        if isinstance(node, h5py.Dataset):
            public.add(path)
        else:
            require(any(k.startswith(path+"/") for k in expected), f"Unknown group {path}")

    file.visititems(visit)
    require(public == set(expected), f"Unexpected keys {public ^ set(expected)}")
    n = len(file["step"])
    require(n > 0 and np.array_equal(file["step"][()], np.arange(n)*STEP), "wrong tick order")
    expert = plan(scene, cargo_mass_g=cargo_mass_g)
    require(len(expert.commands) == n, "trajectory length mismatch")
    # The first decision after the common diagnostic hold is recorded pre-action.
    sense = expert.phases.index("sense") + expert.phases.count("sense")
    samples = range(n) if full else (0, sense, n-1)
    for k, dims in expected.items():
        ds = file[k]
        if k in CAMERAS or k in TACTILE_IMAGES:
            require(ds.shape == (n,) and ds.dtype.kind == "S", f"not a JPEG stream: {k}")
            for i in samples:
                img = decode(ds[i])
                require(img.shape == dims and img.dtype == np.uint8, f"invalid {k} at {i}")
            require(ds[0] != ds[sense], f"no sensor variation in {k}")
        else:
            require(ds.shape == (n, *dims), f"incorrect {k} shape")
            if k.endswith("press_depth"):
                for i in samples:
                    frame = ds[i]
                    require(np.isfinite(frame).all() and frame.min() >= 0, f"invalid {k} at {i}")
                require(ds[0].max() < 0.12 and ds[sense].max() > 0.15
                        and ds[-1].max() < 0.12, f"missing press or release in {k}")
            else:
                require(np.isfinite(ds[()]).all(), f"nonfinite data in {k}")
    head = decode(file["observation/head/rgb"][0])
    if DATA_VERSION == 3:
        check_bands(head, scene)
    counts = reference_counts(head)
    if scene.case.task == "A":
        require(min(counts) > 300, f"missing outer reference blocks: {counts}")
    else:
        require(max(counts) < 100, f"possible stale A references on the worktop: {counts}")
    if with_touch:
        for finger in FINGERS:
            group = file[f"tactile/{finger}"]
            if DATA_VERSION == 3:
                check_markers(group, samples, sense)
            a, b = marker_pair(group, sense)
            require(np.linalg.norm(a-b, axis=1).mean() > 0.05,
                    f"no marker displacement for {finger}")

    chunk = file["action_chunk"][()]
    action = file["action"][()]
    require(np.array_equal(chunk[:, -1], action), "action_chunk and action mismatch")
    require(np.array_equal(chunk, expert.commands.astype(np.float32)), "wrong expert commands")
    require(np.all((chunk >= QMIN) & (chunk <= QMAX)), "joint target out of bounds")
    rate = np.abs(np.diff(chunk.reshape(-1, 8), axis=0)) * HZ
    require(np.all(rate <= VMAX+0.0001), "joint speed out of bounds")
    q = file["embodiment/joint"][()]
    require(np.allclose(q[0, :8], expert.start, atol=1e-4) and
            np.allclose(q[1:, :8], action[:-1], atol=1e-4) and
            np.allclose(q[:, 7], q[:, 8], atol=1e-4), "state/action misalignment")
    return n


def verify_one(root: Path, scene, full=False, require_video=False, expected_mass=None):
    paths = Paths.for_scene(root, scene)
    require(paths.complete(), f"incomplete demo {paths.h5}")
    metadata = json.loads(paths.audit.read_text())
    if expected_mass is not None:
        require(metadata.get("cargo_mass_g") == expected_mass, "unexpected cargo mass")
    require(metadata["schema"] == SCHEMA and
            metadata["scene"] == json.loads(json.dumps(scene.audit())), "wrong layout in audit")
    with h5py.File(paths.h5, "r") as f:
        n = check_public(f, scene, full, metadata.get("cargo_mass_g", 85))
    require(sum(count for _, count in metadata["segments"]) == n, "bad segments")
    with np.load(paths.trace, allow_pickle=False) as trace:
        require(len(trace["pose"]) == n * STEP, "incomplete physics")
        result = judge(scene, **trace)
    require(result == metadata["result"] and result["success"],
            f"physics mismatch: {result['reason']}")
    if paths.video.exists() or require_video or metadata["video"]:
        from .preview import check_video
        check_video(paths.video, n, full=full)
    return n


def verify(root, layouts, full=False, require_video=False, *, train104=False):
    counts = Counter()
    frames = 0
    for s in layouts:
        try:
            n = verify_one(root, s, full, require_video, expected_mass=600 if train104 else None)
            counts[s.case.task] += 1
            frames += n
            print(f"OK  {s.case.key}  seed={s.seed}  {n} frames")
        except (OSError, KeyError, ValueError, TypeError, RuntimeError) as e:
            print(f"FAIL  {s.case.key}  seed={s.seed}  {e}")
    print(f"Verified {sum(counts.values())}/{len(layouts)}  {dict(counts)}  "
          f"{frames} frames  {frames*STEP} physics ticks")
    if train104 and len(layouts) == 104:
        expected = {Paths.for_scene(root, s).h5 for s in layouts}
        unexpected = set(root.rglob("*.hdf5")) - expected
        if unexpected:
            print(f"FAIL  Unexpected HDF5 files: {sorted(unexpected)}")
            return 1
    return int(sum(counts.values()) != len(layouts))
