import json

import numpy as np
import pytest

from mybench.__main__ import parser
from mybench.motion import HZ, VMAX, plan
from mybench.protocol import Case, scene, schedule
from mybench.runner import controller_targets, evaluate_one, policy_rollout, select


def test_replaying_valid_commands_is_identity():
    trajectory = plan(scene(Case("eval", 1, -1), 2))
    pos = trajectory.start
    for command in trajectory.commands:
        bounded = controller_targets(pos, command)
        np.testing.assert_allclose(bounded, command, atol=1e-12)
        pos = bounded[-1]


def test_interpolation_and_velocity_saturation():
    q = plan(scene(Case("B", 0, -1), 0)).start
    dest = q + 2*VMAX/HZ
    np.testing.assert_allclose(controller_targets(q, dest), np.linspace(q, dest, 5)[1:])
    for target in [q + 1.0, np.tile(q - 1.0, (4, 1))]:
        result = controller_targets(q, target)
        speed = np.abs(np.diff(np.vstack([q, result]), axis=0)) * HZ
        assert np.all(speed <= VMAX + 1e-9)
    for target in [np.full(8, np.nan), np.zeros(7), np.zeros((5, 8))]:
        with pytest.raises(ValueError):
            controller_targets(q, target)


def test_policy_order_independent_of_scene_sampling():
    args = parser().parse_args(["evaluate", "--policy", "example:make", "--order-seed", "42"])
    trials = select(args)
    assert trials == select(args)
    assert set(trials) == set(schedule("eval"))
    assert trials != schedule("eval")
    args.policy = "replay"
    assert select(args) == schedule("eval")


def test_video_resume_keeps_failures_and_checks_timing(tmp_path, monkeypatch):
    from mybench import preview

    args = parser().parse_args(["evaluate", "--policy", "example:make",
                               "--video-dir", str(tmp_path), "--resume-videos"])
    layout = schedule("eval", 1000)[0]
    stem = f"seed{layout.seed}_{layout.case.key}"
    audit = tmp_path / "audit"
    audit.mkdir()
    (audit / f"{stem}.npz").touch()
    row = dict(video=stem + ".mp4", frames=360, prompt_en=layout.prompt[1],
               success=False, reason="release_outside_bay")
    (audit / f"{stem}.json").write_text(json.dumps(dict(row, case=layout.case.key, seed=layout.seed)))
    checked = []
    monkeypatch.setattr(preview, "check_video", lambda *a, full: checked.append((a, full)))
    assert evaluate_one(None, layout, args) == row
    assert checked == [((tmp_path / row["video"], 360), True)]
    args.max_steps += 1
    with pytest.raises(ValueError, match="Unexpected previous trial"):
        evaluate_one(None, layout, args)


def test_custom_controller_gets_one_public_observation_per_step():
    layout = scene(Case("eval", 1, -1), 0)
    motion = plan(layout)
    commands = []
    frames = []

    class JointTensor(np.ndarray):
        def detach(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return self.view(np.ndarray)

    class Env:
        def initialize(self, chosen):
            assert chosen == layout

        def observe(self):
            q = motion.start if not commands else commands[-1][-1]
            frames.append(len(commands))
            return {"embodiment": {"joint": np.append(q, q[-1]).view(JointTensor)}}

        def control(self, cmd):
            commands.append(cmd)

        def score(self):
            return len(commands)

    def create():
        steps = iter(motion.commands[:2])

        def action(obs):
            assert set(obs) == {"prompt", "prompt_en", "embodiment"}
            assert (obs["prompt"], obs["prompt_en"]) == layout.prompt
            return next(steps, None)

        return action

    assert policy_rollout(Env(), layout, create, 3) == 2
    assert frames == [0, 1, 2]
    np.testing.assert_allclose(commands, motion.commands[:2], atol=1e-12)
