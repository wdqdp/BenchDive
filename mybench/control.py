"""One manual action at a time. Only the simulation process touches Isaac."""
import base64
from dataclasses import dataclass, replace
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import numpy as np

from .motion import HOME, HZ, OPEN, STEP, cartesian_path, panda
from .study import Study

DIRECTIONS = {"forward": ("x", 1), "back": ("x", -1), "right": ("y", 1),
              "left": ("y", -1), "up": ("z", 1), "down": ("z", -1)}
STEPS = {key: (1, 2, 10, 50) for key in DIRECTIONS}
STEPS.update(cw=(15, 90), ccw=(15, 90), tilt_left=(1, 2, 4), tilt_right=(1, 2, 4),
             turn=(180,), close=(0,), open=(0,), wait=(0,), finish=(0,))


@dataclass(frozen=True)
class Pose:
    """Finger pad center in mm, heading relative to home and wrist tilt in degrees."""
    x: int = round(HOME[0] * 1000)
    y: int = round(HOME[1] * 1000)
    z: int = round(HOME[2] * 1000)
    heading: int = 0
    tilt: int = 0
    grip: float = OPEN

    def target(self):
        return np.array([self.x/1000, self.y/1000, self.z/1000,
                         HOME[3] + math.radians(self.heading), self.grip])

    def moved(self, action, amount):
        if type(amount) is not int or amount not in STEPS.get(action, ()):
            raise ValueError("Unknown button or step")
        if action in DIRECTIONS:
            axis, sign = DIRECTIONS[action]
            dest = replace(self, **{axis: getattr(self, axis) + amount * sign})
        elif action in ("cw", "ccw", "turn"):
            # Choose the half-turn that moves joint 7 away from its nearer limit.
            clockwise = action == "cw" or (action == "turn" and panda(*self.target())[6] < 0)
            dest = replace(self, heading=self.heading + (-amount if clockwise else amount))
        elif action in ("tilt_left", "tilt_right"):
            dest = replace(self, tilt=self.tilt + (amount if action == "tilt_left" else -amount))
        elif action in ("open", "close"):
            dest = replace(self, grip=OPEN if action == "open" else 0.0135)
        else:
            dest = self
        if not (250 <= dest.x <= 670 and abs(dest.y) <= 340 and 15 <= dest.z <= 300
                and abs(dest.tilt) <= 8):
            raise ValueError("Outside manual workspace")
        return dest


class Controller:
    def __init__(self, env):
        self.env = env
        self.pose = Pose()
        self.last = panda(*HOME)

    def execute(self, action, amount, on_progress=None):
        """Return frame count, or zero for a rejected motion. Never partially clip a move."""
        try:
            dest = self.pose.moved(action, amount)
            if action in ("wait", "finish"):
                path = np.repeat(self.last[None], HZ // 2, axis=0)
            else:
                frames = 12 if action in DIRECTIONS and amount == 50 else 5
                path = cartesian_path(self.pose.target(), dest.target(), self.last, frames,
                                      math.radians(self.pose.tilt), math.radians(dest.tilt),
                                      0., wrist_relative=True)
        except (ValueError, np.linalg.LinAlgError):
            return 0
        # Simulation exceptions must stop the round. Retrying could repeat a partial move.
        total = len(path) // STEP
        for index, cmd in enumerate(path.reshape(-1, STEP, 8), start=1):
            self.env.control(cmd)
            # The final observation travels with the receipt, never twice.
            if on_progress is not None and index < total:
                on_progress(index, total)
        self.pose, self.last = dest, path[-1]
        return total


def _array(value):
    return value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)


def _encode_rgb(rgb, *, lossless=False):
    import cv2
    bgr = cv2.cvtColor(_array(rgb), cv2.COLOR_RGB2BGR)
    # Subtle changes in the gel can be only a few RGB levels.
    if lossless:
        ok, encoded = cv2.imencode(".png", bgr)
    else:
        ok, encoded = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not ok:
        raise RuntimeError("Camera encoding failed")
    return base64.b64encode(encoded).decode("ascii")


def camera_images(env):
    """Take one snapshot and allow only task-visible fields across the pipe."""
    obs = env.observe(markers_2d_only=True)
    images = {name: _encode_rgb(obs["observation"][name]["rgb"]) for name in ("head", "wrist")}
    if env.layout.case.with_touch:
        fingers = {}
        for side in ("left", "right"):
            finger = obs["tactile"][side + "_tactile"]
            markers = _array(finger["marker_2d"])
            if markers.shape != (63, 4) or not np.isfinite(markers).all():
                raise ValueError(f"Invalid {side} finger marker grid")
            fingers[side] = dict(rgb=_encode_rgb(finger["rgb_marker"], lossless=True),
                                 marker_2d=markers.tolist())
        images["tactile"] = fingers
    return images


@dataclass(frozen=True)
class NewRound:
    """Private worker command, separate from scored robot actions."""
    study: Study | None


def run_scene(env, layout, pipe, study=None):
    env.initialize(layout)
    controller = Controller(env)

    def publish(index, total):
        pipe.send((index, total, camera_images(env) if total else None))

    pipe.send(camera_images(env))
    history = []
    started = None
    while True:
        try:
            command = pipe.recv()  # Idle, including during disconnects. No physics ticks.
        except EOFError:
            return
        if isinstance(command, NewRound):
            return command
        action, amount = command
        if started is None:
            started = time.monotonic()
        frames = controller.execute(action, amount, on_progress=publish)
        if study:
            history.append(dict(action=action, amount=amount, frames=frames))
        if action == "finish" and frames:
            score = env.score()
            print("[BenchDive] Score", score, flush=True)
            if study:
                study.save(dict(seed=layout.seed, case=layout.case.key, task=layout.case.task,
                                actions=history, clicks=len(history),
                                frames=sum(a["frames"] for a in history),
                                seconds_from_first_action=time.monotonic()-started, **score))
        publish(frames, frames)
        if action == "finish" and frames:
            return True


def run_rounds(env, pipe, layout, study):
    while True:
        result = run_scene(env, study.layout if study else layout, pipe, study)
        if result is True:
            # Keep Kit warm briefly after submission, then release the GPU.
            if not pipe.poll(300):
                return
            try:
                result = pipe.recv()
            except EOFError:
                return
        if not isinstance(result, NewRound):
            return
        study = result.study


def simulation_worker(pipe, gpu, layout, study=None):
    """Kit needs its own main thread and event loop, separate from aiohttp."""
    import sys
    from .bundled import activate
    from .runtime import launch

    sys.argv[:] = [sys.argv[0]]
    activate()
    app = launch(gpu)
    try:
        activate()
        import cv2
        from .simulation import Task, make_config

        cv2.setNumThreads(1)
        with TemporaryDirectory(prefix="benchdive-control-") as workspace:
            env = Task(make_config(Path(workspace)))
            try:
                env.monitor_reset = True
                run_rounds(env, pipe, layout, study)
            finally:
                env.close()
    finally:
        pipe.close()
        app.close()
