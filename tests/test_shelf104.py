from collections import Counter
from itertools import permutations

import numpy as np
import pytest

from mybench.dataset import episode_id
from mybench.markers import sample_depth
from mybench.protocol import COMS, schedule
from mybench.prompts import instruction


def test_paired_split_and_shards():
    trials = schedule("train104")
    shards = [schedule("train104", shard=(i, 8)) for i in range(8)]
    assert all(len(shard) == 13 for shard in shards)
    assert set(trials) == set().union(*shards)
    assert len(trials) == len(set(map(episode_id, trials))) == 104
    a = [s for s in trials if s.case.task == "A"]
    b = [s for s in trials if s.case.task == "B"]
    assert len(a) == 54 and len(b) == 50
    assert Counter(s.prompt for s in a) == {instruction("A", False, i): 18 for i in range(3)}
    for order in permutations(COMS):
        for com in COMS:
            group = [s for s in a if s.reference_order == order and s.case.com == com]
            assert len(group) == len({s.pick for s in group}) == len({s.prompt for s in group}) == 3
    for com in COMS:
        assert Counter(s.reference_order.index(com) for s in a if s.case.com == com) == {i: 6 for i in range(3)}
    for drop, n in [(False, 6), (True, 4)]:
        assert Counter(s.prompt for s in b if s.case.drop == drop) == {
            instruction("B", drop, i): n for i in range(5)}
    for case in {s.case for s in b}:
        assert len({s.prompt for s in b if s.case == case}) == 5
    assert sum(s.case.turn for s in b) == 20
    for seed in {s.seed for s in b}:
        group = [s for s in b if s.seed == seed]
        assert len(group) == 10 and len({s.pick for s in group}) == 1
        assert len({s.prompt[0].split("。")[0] for s in group}) == 1
    for trial in trials:
        assert trial.prompt == schedule(trial.case.task, trial.seed, case_key=trial.case.key)[0].prompt
        assert "黄" in trial.prompt[0] and "重心" in trial.prompt[0]
    for seed in range(32):
        for trial in schedule("eval", seed):
            assert trial.case.with_touch and not trial.case.marked
            assert "重心" not in trial.prompt[0] and "黄" not in trial.prompt[0]
            assert "mass" not in trial.prompt[1]


def test_bilinear_depth_order_and_boundaries():
    depth = np.arange(12).reshape(3, 4)
    uv = np.array([[0, 0], [3, 2], [1.5, 0.25], [0.5, 1.75]])
    np.testing.assert_allclose(sample_depth(depth, uv), [0, 11, 2.5, 7.5])
    with pytest.raises(ValueError):
        sample_depth(depth, [[-1, 0]])


def test_sag_correction_preserves_nominal_seat_and_lift():
    from mybench.motion import HAND_TO_PAD, _panda_frames, plan
    for s in schedule("B", 101):
        corrected = plan(s)
        baseline = plan(s, cargo_mass_g=85)
        i = corrected.phases.index("lower")
        np.testing.assert_array_equal(corrected.commands[:i], baseline.commands[:i])
        if s.case.drop:
            assert not np.array_equal(corrected.commands, baseline.commands)
            for path in (corrected, baseline):
                last = path.commands[path.phases.index("release") - 1, -1:]
                xyz, _, _ = _panda_frames(last, .107 + HAND_TO_PAD - .0128)
                np.testing.assert_allclose(xyz[0], s.target, atol=1e-8)
        else:
            np.testing.assert_array_equal(corrected.commands, baseline.commands)


def test_band_check_distinguishes_observed_and_hidden_com():
    from mybench.verify import check_bands
    rgb = np.zeros((360, 640, 3), np.uint8)
    marked = schedule("B", 101, case_key="B_-1_-1_stable")[0]
    hidden = schedule("eval", 101)[0]
    check_bands(rgb, hidden)
    with pytest.raises(ValueError, match="CoM band"):
        check_bands(rgb, marked)
    rgb[165:190, 273:281] = [255, 215, 0]
    check_bands(rgb, marked)
    with pytest.raises(ValueError, match="CoM band"):
        check_bands(rgb, hidden)


def test_check_markers_rejects_wrong_id_depth_and_projection():
    from mybench.verify import check_markers
    x, y = np.meshgrid(np.arange(9), np.arange(7))
    xyz = np.zeros((2, 63, 6), dtype=np.float32)
    xyz[:, :, :3] = np.column_stack((x.ravel()-4, y.ravel()-3, np.full(63, 28.3)))
    xyz[1, :, 3] = 0.2
    uv = xyz[:, :, [0, 1, 3, 4]] * np.array([320/26.6, 240/20.9]*2)
    uv[:, :, :2] += [160, 120]
    uvd = np.zeros_like(xyz)
    uvd[:, :, [0, 1, 3, 4]] = uv
    uvd[1, :, 5] = 0.5
    depth = np.zeros((2, 240, 320))
    depth[1] = 0.5
    group = dict(marker_2d=uv.astype(np.float32), marker_2d_depth=uvd,
                 marker_3d=xyz, press_depth=depth)
    check_markers(group, [0, 1], 1)
    for key, col, message in (("marker_3d", 0, "reference or ID"),
                              ("marker_3d", 3, "projection"),
                              ("marker_2d_depth", 5, "indentation")):
        broken = group[key].copy()
        broken[1, 0, col] += 1
        with pytest.raises(ValueError, match=message):
            check_markers({**group, key: broken}, [0, 1], 1)
