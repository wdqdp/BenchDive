"""Small offline sensor check. The statistic is not a measured object rotation."""
from pathlib import Path

import h5py
import numpy as np

from .dataset import FINGERS, Paths, marker_pair
from .motion import plan
from .protocol import COMS, schedule


def tangential_component(marker):
    """Fit the tangential term d = t + k * (-y,x) to a marker field."""
    ref, pos = np.asarray(marker, dtype=np.float64)
    xy = ref - ref.mean(axis=0)
    tangents = np.column_stack((-xy[:, 1], xy[:, 0]))
    return float(np.sum((pos-ref) * tangents) / np.sum(xy*xy))


def read_value(root, layout):
    path = Paths.for_scene(root, layout).h5
    # The same instant in every demonstration, before any turn or transport.
    phases = plan(layout, turn=False).phases
    index = phases.index("sense") + phases.count("sense") - 1
    with h5py.File(path, "r") as f:
        left, right = (tangential_component(marker_pair(f[f"tactile/{k}"], index)) for k in FINGERS)
    return 1000 * (left - right)


def probe(root: Path, seed, groups):
    """Fit three scalar prototypes on A only. Return measurements, not a model score."""
    calibration = schedule("A", seed, groups)
    samples = {c: [] for c in COMS}
    for s in calibration:
        samples[s.case.com].append(read_value(root, s))
    prototypes = np.array([np.mean(samples[c]) for c in COMS])
    print("A prototypes, 1000*(left-right), ordered left/center/right", prototypes.round(3))
    print("seed  case                   value   nearest A CoM")
    count = 0
    evaluation = schedule("eval", seed, groups)
    for s in evaluation:
        value = read_value(root, s)
        predicted = COMS[int(np.argmin(abs(value - prototypes)))]
        count += int(predicted == s.case.com)
        print(f"{s.seed:4}  {s.case.key:21} {value:+7.3f}   {predicted:+d}")
    print(f"Sensor check only: {count}/{len(evaluation)} matching CoM labels.")
