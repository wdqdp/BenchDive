"""Score known valid motions and common shortcut attempts without a GPU."""
import numpy as np
import pytest

from mybench.geometry import HEIGHT, LENGTH, TABLE
from mybench.judge import HOLD, bottom_gap, judge
from mybench.protocol import Case, scene


def rollout(s, drop=False):
    n = HOLD + 60
    p = np.repeat(np.eye(4)[None], n, axis=0)
    p[:, :3, 3] = np.array(s.target) + [0, 0, 0.00045]
    p[:8, :3, 3] = s.pick
    p[8:16, 2, 3] = 0.193
    gap = np.full((n, 2), 0.010)
    gap[5:30] = 0.0001
    height = np.full((n, 2), 0.23)
    height[:30] = 0.014
    if drop:
        # A 250 mm parcel standing on end would have its centre above the
        # shelf. The synthetic success fixture lies flat beyond its edge.
        p[47:, 1:3, 1:3] = [[-1., 0.], [0., -1.]]
        p[47:, 1, 3] -= s.case.side * (LENGTH / 2 + 0.055)
        p[47:, 2, 3] = TABLE + HEIGHT / 2 + 0.00045
    return p, gap, height


@pytest.mark.parametrize("case", [Case("A", -1), Case("B", 1, -1), Case("B", 0, 1),
                                  Case("eval", -1, 1), Case("B", 1, -1, True)])
def test_good_traces_and_release_time(case):
    s = scene(case, 0)
    result = judge(s, *rollout(s, case.drop))
    assert result["success"]
    assert result["release_tick"] == 30
    assert result["dropped"] == case.drop
    assert result["seat_gap_mm"] == pytest.approx(0.45)


def test_score_uses_outcome_even_if_choice_was_correct():
    keep = scene(Case("B", 1, 1), 3)
    drop = scene(Case("B", 1, 1, True), 3)
    assert judge(keep, *rollout(keep, True))["reason"] == "unstable"
    assert judge(drop, *rollout(drop, False))["reason"] == "did_not_fall"
    # The same end state for centered cargo is accepted in either orientation.
    s = scene(Case("eval", 0, -1), 8)
    trace = rollout(s)
    trace[0][:, :2, :2] *= -1
    assert judge(s, *trace)["success"]


@pytest.mark.parametrize("side", [-1, 1])
def test_falling_to_stand_on_end_is_a_drop_but_leaning_is_not(side):
    s = scene(Case("B", -side, side, True), 0)
    p, g, h = rollout(s)
    tail = p[-HOLD:]
    # A real end-first landing raises the centre of this 250 mm parcel.
    tail[:, 1:3, 1:3] = [[0, -side], [side, 0]]
    tail[:, 1, 3] -= side * 0.120
    tail[:, 2, 3] = TABLE + LENGTH/2 + 0.00048
    assert tail[-1, 2, 3] > s.target[2]
    result = judge(s, p, g, h)
    assert result["success"] and result["dropped"] and not result["stable"]
    # Leaving the shelf but still in mid-air cannot pass.
    tail[:, 2, 3] += 0.010
    assert judge(s, p, g, h)["reason"] == "did_not_fall"
    # A parcel bridging the table and deck has a low centre and touches
    # the table, but the opposite end remains on the rack.
    theta = np.deg2rad(25)
    c, q = np.cos(theta), side * np.sin(theta)
    tail[:, 1:3, 1:3] = [[c, -q], [q, c]]
    tail[:, 2, 3] = TABLE + abs(q)*LENGTH/2 + c*HEIGHT/2 + 0.00048
    tail[:, 1, 3] = s.target[1] - side * 0.083
    assert tail[-1, 2, 3] < s.target[2] - 0.020
    assert judge(s, p, g, h)["reason"] == "did_not_fall"


def test_no_midair_drop_or_throw():
    s = scene(Case("B", 1, -1, True), 5)
    p, g, h = rollout(s, True)
    p[26:31, 2, 3] += 0.00075
    assert judge(s, p, g, h)["reason"] == "released_before_support"
    p, g, h = rollout(s, True)
    p[26, 1, 3] += 0.004
    assert judge(s, p, g, h)["reason"] == "moving_at_release"
    p, g, h = rollout(s, True)
    g[50, 0] = 0.0002
    assert judge(s, p, g, h)["reason"] == "no_clean_withdrawal"


def test_no_bypass_by_translation_or_holding():
    s = scene(Case("eval", -1, 1), 1)
    p, g, h = rollout(s)
    p[:, 1, 3] += 0.028
    assert judge(s, p, g, h)["reason"] == "release_outside_bay"
    p, g, h = rollout(s)
    g[5:] = 0
    assert judge(s, p, g, h)["reason"] == "still_held"
    g[:, 1] = 0.005
    assert judge(s, p, g, h)["reason"] == "no_bilateral_lift"
    p, g, h = rollout(s)
    p[-20:, 0, 3] += 0.005
    assert judge(s, p, g, h)["reason"] == "unstable"
    p[-1, 0, 3] = np.nan
    assert judge(s, p, g, h)["reason"] == "incomplete_trace"


@pytest.mark.parametrize("drop", [True, False])
def test_b_requires_the_same_release_region_for_both_goals(drop):
    s = scene(Case("B", -1, 1, drop), 2)
    p, g, h = rollout(s, drop)
    p[16:31, 1, 3] += 0.107
    assert judge(s, p, g, h)["reason"] == "release_outside_bay"
    p, g, h = rollout(s, drop)
    p[16:31, :2, :2] = [[0, -1], [1, 0]]
    assert judge(s, p, g, h)["reason"] == "release_outside_bay"


def test_surface_distance_clips_the_overhang():
    s = scene(Case("eval", 0, -1), 0)
    p, _, _ = rollout(s)
    pose = p[22]
    theta = 0.016
    c, q = np.cos(theta), np.sin(theta)
    pose[1:3, 1:3] = [[c, q], [-q, c]]
    y_max = s.support_interval[1] - s.target[1]
    local_y = (y_max + HEIGHT/2*q) / c
    expect = HEIGHT/2*(1-c) + 0.00045 - local_y*q
    assert bottom_gap(pose, s) == pytest.approx(expect)
    pose[1, 3] += 0.5
    assert np.isinf(bottom_gap(pose, s))
