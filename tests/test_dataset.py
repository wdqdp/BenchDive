import json
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from mybench.dataset import Paths, Recorder, frame
from mybench.motion import plan
from mybench.probe import tangential_component
from mybench.protocol import Case, scene


def empty_frame(rec):
    result = {}
    for path, shape in rec.spec.items():
        node = result
        *keys, leaf = path.split("/")
        for k in keys:
            node = node.setdefault(k, {})
        node[leaf] = np.zeros(shape, np.uint8 if "rgb" in leaf else np.float32)
    return result


@pytest.mark.parametrize("case", [Case("A"), Case("B", 1, 1, True),
                                  Case("B", 0, -1), Case("eval", 1, 1)])
def test_roundtrip_public_schema_and_privacy(tmp_path, case):
    layout = scene(case, 5)
    rec = Recorder(layout)
    obs = empty_frame(rec)
    obs["observation"]["head"]["rgb"][:] = [200, 10, 70]
    rec.append(obs)
    obs["embodiment"]["joint"][:] = 0.3
    rec.append(obs)
    p = plan(layout)
    trajectory = SimpleNamespace(commands=p.commands[:2], phases=p.phases[:2])
    paths = rec.commit(tmp_path, trajectory, {"test": [0.]}, {"success": True}, {},
                       video=False, cargo_mass_g=800)
    assert json.loads(paths.audit.read_text())["cargo_mass_g"] == 800
    assert paths == Paths.for_scene(tmp_path, layout)
    assert paths.complete()
    assert not paths.video.exists()
    assert paths.trace.parent != paths.h5.parent
    assert case.key not in paths.h5.name
    with h5py.File(paths.h5, "r") as f:
        assert set(f.attrs) == {"schema", "fps", "physics_hz", "prompt", "prompt_en"}
        assert f.attrs["prompt"] == layout.prompt[0]
        data = frame(f, 0)
        assert set(data) - {"tactile"} == {"prompt", "prompt_en", "observation", "embodiment"}
        assert ("tactile" in data) == (case.task != "B")
        np.testing.assert_allclose(data["observation"]["head"]["rgb"][0, 0],
                                   [200, 10, 70], atol=3)
        assert np.all(data["embodiment"]["joint"] == 0)
        assert np.all(frame(f, 1)["embodiment"]["joint"] == 0.3)
        np.testing.assert_array_equal(f["action"][()], f["action_chunk"][:, -1])
    with pytest.raises(FileExistsError):
        rec.commit(tmp_path, trajectory, {}, {"success": True}, {}, video=False)


def test_private_data_and_failed_trials_rejected(tmp_path):
    rec = Recorder(scene(Case("B", 0, -1), 1))
    obs = empty_frame(rec)
    for field in ["tactile", "actor", "com", "solution"]:
        with pytest.raises(ValueError, match="Unexpected observation"):
            rec.append({**obs, field: np.ones(1)})
    with pytest.raises(ValueError, match="failed"):
        rec.commit(tmp_path, None, {}, {"success": False}, {})
    assert not list(tmp_path.rglob("*.hdf5"))


def test_rollout_overlay_does_not_sample_depth_off_camera(monkeypatch, tmp_path):
    from mybench import markers
    from mybench.preview import dashboard

    uv = np.full((63, 2), [120., 85.])
    uv[0] = [-2., 85.]
    tracks = object.__new__(markers.MarkerTracks)
    tracks.uv0 = np.full_like(uv, [120., 85.])
    tracks.sim = SimpleNamespace(curr_marker_uv=uv, get_surface_vertices_camera=lambda: None)
    monkeypatch.setattr(markers, "coordinates", lambda *_: (uv, None))
    depth = np.zeros((240, 320))
    with pytest.raises(ValueError, match="outside"):
        tracks.read(depth)
    projected = tracks.read(depth, only_2d=True)
    assert set(projected) == {"marker_2d"}
    assert projected["marker_2d"][0, 2] == -122.
    rec = Recorder(scene(Case("eval", -1, 1), 1000), markers_2d_only=True)
    obs = empty_frame(rec)
    for finger in obs["tactile"].values():
        finger.update(projected)
    rec.append(obs)
    rec._write(tmp_path / "video.hdf5", np.zeros((1, 4, 8)))
    with h5py.File(tmp_path / "video.hdf5") as f:
        assert dashboard(f, 0, f["embodiment/joint"][()]).shape == (720, 1280, 3)


def test_tangential_component_rejects_translation_and_expansion():
    xy = np.random.default_rng(1).normal(size=(63, 2))
    change = xy @ np.array([[0., 0.004], [-0.004, 0.]])
    points = 1.2 * xy + [1.5, 0.2] + change
    assert tangential_component([xy, points]) == pytest.approx(0.004)


def test_reference_regions_are_outside_the_central_bay():
    from mybench.verify import reference_counts
    image = np.zeros((360, 640, 3), dtype=np.uint8)
    image[:, :, 0] = 200
    image[240:, 240:400] = [40, 100, 230]
    assert reference_counts(image) == (0, 0)
    image[300:340, 440:500] = [170, 209, 221]
    assert reference_counts(image) == (0, 2400)
