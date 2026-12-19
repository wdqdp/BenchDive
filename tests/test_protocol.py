import json
import zipfile
from itertools import product

import numpy as np
import pytest

from mybench.asset_export import export_assets
from mybench.geometry import (COM_OFFSET, DENSITY, HEIGHT, LENGTH, MASS, WIDTH, LEG,
                              END_CLEARANCE, STOP_THICKNESS, STOP_HEIGHT,
                              TABLE, FRICTION_GAP, cargo, rack, write_usda)
from mybench.judge import PRECISION
from mybench.motion import HZ, STEP, QMAX, QMIN, VMAX, plan
from mybench.protocol import (COMS, SIDES, SHELF_SIZE, SHELF_TOP,
                              TASKS, Case, cases, scene, schedule)


def outer_faces(mesh):
    tri = mesh.points[mesh.surface()]
    half = np.array([WIDTH, LENGTH, HEIGHT]) / 2
    flat = ((tri == half).all(axis=1) | (tri == -half).all(axis=1)).any(axis=1)
    return {tuple(sorted(map(tuple, t))) for t in tri[flat]}


def test_equal_weight_identical_exterior_real_offset(tmp_path):
    for com in COMS:
        mesh = cargo(com)
        volume, center = mesh.integrals
        assert volume * DENSITY == pytest.approx(MASS)
        np.testing.assert_allclose(center, [0, com * COM_OFFSET, 0], atol=1e-12)
        assert outer_faces(mesh) == outer_faces(cargo(0))
        assert len(outer_faces(mesh)) > 0
        usd = tmp_path / "cargo.usda"
        write_usda(usd, mesh, (1., 0., 0.))
        assert "tet_indices" in usd.read_text()
    assert LENGTH == 0.250 and WIDTH == 0.036 and HEIGHT == 0.050
    assert MASS == 0.085
    assert COM_OFFSET == pytest.approx(0.105)
    assert LENGTH/2 - COM_OFFSET == pytest.approx(0.020)


@pytest.mark.parametrize("side", [-1, 1])
def test_rack_full_deck_one_stop_and_four_legs(side):
    assert SHELF_SIZE == (0.133, 0.130, 0.012)
    mesh = rack(SHELF_SIZE, SHELF_TOP, side)
    depth, length, thick = SHELF_SIZE
    leg_height = SHELF_TOP - TABLE - thick - 2*FRICTION_GAP
    pts = mesh.points[mesh.tets]
    z = pts[:, :, 2].mean(axis=1)
    volumes = np.linalg.det(pts[:, 1:]-pts[:, :1])/6
    assert volumes.min() > 0
    assert volumes[abs(z) < thick/2].sum() == pytest.approx(depth*length*thick)
    assert volumes[z < -thick/2].sum() == pytest.approx(4 * LEG**2 * leg_height)
    assert volumes[z > thick/2].sum() == pytest.approx(depth*STOP_HEIGHT*STOP_THICKNESS)
    assert (side*pts[z > thick/2, :, 1]).min() == pytest.approx(length/2 - STOP_THICKNESS)
    np.testing.assert_allclose(np.ptp(mesh.points, axis=0), [depth, length, leg_height+thick+STOP_HEIGHT])
    assert np.ptp(mesh.points[:, 1]) == pytest.approx(0.130)


def test_same_shelves_and_positive_nominal_clearance():
    for seed, side, com in product(range(2), SIDES, COMS):
        train = scene(Case("B", com, side), seed)
        test = scene(Case("eval", com, side), seed)
        assert train.size == test.size == SHELF_SIZE
        assert train.rack_side == test.rack_side == side
        assert train.pick != test.pick and train.target != test.target
        assert all(a.endswith(b) and a != b for a, b in zip(train.prompt, test.prompt))
        assert train.case.marked and not train.case.with_touch
        assert test.case.with_touch and not test.case.marked
        for layout in (train, test):
            assert layout.surface_z == pytest.approx(SHELF_TOP)
            assert "platform_id" not in layout.audit()
            start, end = sorted(side*(y-layout.target[1]) for y in layout.support_interval)
            assert -start == pytest.approx(0.002)
            assert end - STOP_THICKNESS - LENGTH/2 == pytest.approx(END_CLEARANCE)
            assert END_CLEARANCE > FRICTION_GAP
            assert start < 0 < COM_OFFSET < end - STOP_THICKNESS


def test_reference_spacing():
    assert (np.diff(np.asarray(scene(Case("A"), 0).references)[:, 1]) > LENGTH).all()


def test_static_exports_are_current_and_have_equal_visible_surfaces(tmp_path):
    export_assets(tmp_path)
    assert len(list(tmp_path.glob("*.usda"))) == 6
    data = json.loads((tmp_path/"dimensions.json").read_text())
    assert data["asset_version"] == 2
    assert data["shelf"]["center_support_margin_mm"] == 2
    assembly = (tmp_path/"review.usda").read_text()
    assert "platform" not in assembly.lower()
    assert set(data["meshes"]) == {"cargo_left", "cargo_center", "cargo_right", "rack_left", "rack_right"}
    visible = []
    for com, label in zip(COMS, ("left", "center", "right")):
        parcel = data["meshes"]["cargo_"+label]
        assert parcel["com_xyz_mm"] == [0., 105.*com, 0.]
        assert parcel["mass_g"] == 85
        lines = (tmp_path/f"cargo_{label}.usda").read_text().splitlines()
        visible.append([line for line in lines if "faceVertex" in line or "point3f[] points" in line])
    assert visible[0] == visible[1] == visible[2]
    for end in ("left", "right"):
        assert assembly.count(f"@./rack_{end}.usda@") == 2
    with zipfile.ZipFile(tmp_path/"review.usdz") as package:
        assert package.namelist()[0] == "review.usda"
        assert len(package.infolist()) == 6
        for entry in package.infolist():
            offset = entry.header_offset + 30 + len(entry.filename) + len(entry.extra)
            assert offset % 64 == 0 and entry.compress_type == zipfile.ZIP_STORED
            assert package.read(entry) == (tmp_path/entry.filename).read_bytes()
    assert not list(tmp_path.rglob("*.hdf5"))


def test_distribution_and_prompts():
    assert TASKS == ("A", "B", "eval")
    assert [len(cases(t)) for t in TASKS] == [3, 10, 10]
    assert schedule("train") == schedule("A") + schedule("B")
    assert len(schedule("train")) == 13
    with pytest.raises(ValueError):
        schedule("C")
    assert {c.prompt[0] for c in cases("eval") if not c.drop} == {"将货物放到货架上，使其保持稳定。"}
    assert {c.prompt[0] for c in cases("eval") if c.drop} == {"将货物放到货架上，使其在释放后自行掉落。"}
    assert all("重心" in c.prompt[0] for c in cases("B"))
    assert all(c.with_touch and not c.marked for c in cases("A"))
    assert all(c.marked and not c.with_touch for c in cases("B"))
    assert all(not c.turn for c in cases("B") if not c.com)
    assert all(c.com != 0 or not c.drop for c in cases("B"))
    assert sum(c.drop for c in cases("B")) == 4
    for c, s in product((-1, 1), repeat=2):
        keep, drop = [scene(Case("B", c, s, d), 12) for d in (False, True)]
        assert keep.pick == drop.pick and keep.target == drop.target
        assert keep.support == drop.support and keep.size == drop.size
        assert keep.case.turn != drop.case.turn
        assert keep.case.turn == (c != s)
        assert drop.case.turn == (c == s)
        assert keep.case.prompt != drop.case.prompt
    for args in [("B", 0, 1, True), ("C",), ("A", -1, -1), ("eval", 0, 0),
                 ("eval", 0, 1, True)]:
        with pytest.raises(ValueError):
            Case(*args)


def test_task_a_reference_shuffle_and_no_scene_leak():
    blocks = [schedule("A", seed) for seed in range(30)]
    assert len({block[0].reference_order for block in blocks}) == 6
    for block in blocks:
        assert len({s.references for s in block}) == 1
        assert len({s.pick for s in block}) == 1
        for s in block:
            assert s.target[1] == s.references[s.reference_order.index(s.case.com)][1]
            assert s.support is None
    assert len({s.pick for s in schedule("eval")}) == 1
    assert len({s.target for s in schedule("eval")}) == 1


def test_paired_goals_change_only_the_rotation_decision():
    for c, side in product((-1, 1), SIDES):
        stable, drop = (scene(Case("B", c, side, d), 42) for d in (False, True))
        # Inverting the decision for one goal must reproduce the other
        # trajectory exactly, including the descent and opening of the hand.
        np.testing.assert_array_equal(plan(stable, turn=not stable.case.turn).commands,
                                      plan(drop).commands)
        np.testing.assert_array_equal(plan(drop, turn=not drop.case.turn).commands,
                                      plan(stable).commands)


def test_overview_uses_only_active_cases():
    from mybench.overview import CHAPTERS
    selected = {s.case for s in schedule()}
    for _, left, right in CHAPTERS:
        assert left[0] in selected and right[0] in selected
    _, stable, drop = CHAPTERS[1]
    assert stable[0] == Case("B", -1, -1)
    assert drop[0] == Case("B", -1, -1, True)


def test_no_orientation_shortcut_by_translation():
    for s in schedule("all", 0, 50):
        if not s.case.side:
            continue
        if not s.case.com:
            # Centred cargo has no orientation decision and only 2 mm
            # nominal margin on the new deck. Its stability is scored in physics.
            assert s.support_interval[0] < s.target[1] < s.support_interval[1]
            continue
        lo, hi = s.support_interval
        for eps in (-1, 1):
            y = s.target[1] + eps * PRECISION[s.case.task][1]
            offset = s.case.com * COM_OFFSET * (-1 if s.case.turn else 1)
            assert (lo < y + offset < hi) == (not s.case.drop)
            if s.case.com:
                assert (lo < y - offset < hi) == s.case.drop


def test_sharding_is_exact():
    all_scenes = schedule("train", seed=2, groups=3)
    parts = [schedule("train", 2, 3, (i, 4)) for i in range(4)]
    assert sorted(map(len, parts)) == [9, 10, 10, 10]
    assert {s for part in parts for s in part} == set(all_scenes)
    for kw in [{"shard": (2, 2)}, {"seed": -1}, {"groups": 0}, {"case_key": "none"}]:
        with pytest.raises(ValueError):
            schedule(**kw)


@pytest.mark.parametrize("seed", [0, 7, 121])
def test_bounded_and_identical_until_lift(seed):
    for task in TASKS:
        paths = [plan(s) for s in schedule(task, seed)]
        boundary = paths[0].phases.index("sense") + paths[0].phases.count("sense")
        for t in paths:
            assert t.commands.shape == (len(t.phases), STEP, 8)
            np.testing.assert_array_equal(t.commands[:boundary], paths[0].commands[:boundary])
            q = np.vstack([t.start, t.commands.reshape(-1, 8)])
            assert np.all((QMIN <= q) & (q <= QMAX))
            assert np.max(np.abs(np.diff(q, axis=0)) * HZ / VMAX) <= 1.00001
