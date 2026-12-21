"""Cartesian expert for the UniVTAC Panda. The only commanded DOFs are robot joints."""
from dataclasses import dataclass
import math as m

import numpy as np

from . import DEFAULT_MASS_G
from .protocol import DATA_VERSION, Scene, assets

HZ = 120
STEP = 4  # 30 Hz control, 120 Hz physics
OPEN = 0.031
HOME = (0.35, 0., 0.115, m.pi / 2, OPEN)
HAND_TO_PAD = 0.131
QMIN = np.array([-2.897, -1.762, -2.897, -3.071, -2.897, -0.017, -2.897, 0])
QMAX = np.array([2.897, 1.762, 2.897, -0.070, 2.897, 3.752, 2.897, 0.039])
VMAX = np.array([2.17, 2.17, 2.17, 2.17, 2.60, 2.60, 2.60, 0.06])


def panda(x, y, z, yaw, grip):
    """Top-down IK from UniVTAC/assets/embodiments/franka/panda.urdf.

    With joints 3 and 5 fixed at zero, the arm reduces to two links in
    a vertical plane. Joint 7 rotates about the tool axis without translation.
    """
    az = m.atan2(y, x)
    r = m.hypot(x, y) - 0.088
    h = z + HAND_TO_PAD + 0.107 - 0.333
    l1, l2 = m.hypot(0.316, 0.0825), m.hypot(0.384, 0.0825)
    a, b = m.atan2(0.0825, 0.316), m.atan2(0.0825, 0.384)
    delta = m.acos((r*r + h*h - l1*l1 - l2*l2) / (2*l1*l2))
    q2 = m.atan2(r, h) - m.atan2(l2 * m.sin(delta), l1 + l2*m.cos(delta)) - a
    q4 = -(delta + a + b)
    q = np.array([az, q2, 0.0, q4, 0.0, q2-q4, az + m.pi/4 - yaw, grip])
    if not (np.all(q >= QMIN) and np.all(q <= QMAX)):
        raise ValueError(f"Target outside joint limits: {q}")
    return q


@dataclass(frozen=True)
class Trajectory:
    start: np.ndarray
    commands: np.ndarray  # (control steps, physics steps per control step, 8)
    phases: tuple[str, ...]


def _panda_frames(q, tool):
    """Batched forward kinematics and geometric Jacobian from the Panda URDF."""
    offsets = [(0, 0, .333), (0, 0, 0), (0, -.316, 0), (.0825, 0, 0),
               (-.0825, .384, 0), (0, 0, 0), (.088, 0, 0)]
    p = np.zeros((len(q), 3))
    r = np.broadcast_to(np.eye(3), (len(q), 3, 3))
    origins, axes = [], []
    for j, (offset, twist) in enumerate(zip(offsets, (0, -1, 1, 1, -1, 1, 1))):
        p = p + r @ offset
        c, s = np.cos(q[:, j]), np.sin(q[:, j])
        a = 1 - abs(twist)
        z, one = np.zeros_like(c), np.ones_like(c)
        # Fixed rotation X(twist*pi/2) followed by the actuated rotation Z(q).
        r = r @ np.array([[c, -s, z], [a*s, a*c, -twist*one],
                          [twist*s, twist*c, a*one]]).transpose(2, 0, 1)
        origins.append(p)
        axes.append(r[:, :, 2])
    p = p + tool*r[:, :, 2]
    axes = np.stack(axes, axis=1)
    linear = np.cross(axes, p[:, None] - np.stack(origins, axis=1))
    return p, r, np.concatenate((linear, axes), axis=2).transpose(0, 2, 1)


def _level_wrist(q, roll, grasp_z, heading=None):
    """Tilt about the cargo center, without moving the nominal placement."""
    tool = .107 + HAND_TO_PAD + grasp_z
    goal, rotation, _ = _panda_frames(q, tool)
    c, s = np.cos(roll), np.sin(roll)
    z, one = np.zeros_like(c), np.ones_like(c)
    rx = np.array([[one, z, z], [z, c, -s], [z, s, c]]).transpose(2, 0, 1)
    if heading is not None:
        # Manual tilt follows the wrist. Yaw still rotates about world Z.
        c, s = np.cos(heading), np.sin(heading)
        rz = np.array([[c, -s, z], [s, c, z], [z, z, one]]).transpose(2, 0, 1)
        rx = rz @ rx @ rz.transpose(0, 2, 1)
    desired = rx @ rotation
    for _ in range(5):
        p, r, jac = _panda_frames(q, tool)
        diff = desired @ r.transpose(0, 2, 1)
        skew = .5 * (diff - diff.transpose(0, 2, 1))
        error = np.column_stack((goal-p, skew[:, 2, 1], skew[:, 0, 2], skew[:, 1, 0]))
        if np.max(abs(error)) < 1e-9:
            return q
        jt = jac.transpose(0, 2, 1)
        q[:, :7] += (jt @ np.linalg.solve(jac @ jt, error[..., None]))[..., 0]
    raise ValueError("Wrist leveling IK did not converge")


def cartesian_path(pose, dest, last, frames, roll, end_roll, grasp_z, *, wrist_relative=False):
    """Plan and validate the entire path before executing any step."""
    for _ in range(6):
        t = np.arange(1, frames * STEP + 1) / (frames * STEP)
        # Minimum-jerk interpolation.
        w = t**3 * (10.0 + t * (-15.0 + 6.0 * t))
        p = pose + w[:, None] * (dest - pose)
        qs = np.array([panda(*target) for target in p])
        if roll or end_roll:
            heading = p[:, 3] - m.pi/2 if wrist_relative else None
            qs = _level_wrist(qs, roll + w*(end_roll-roll), grasp_z, heading)
            if not ((qs >= QMIN) & (qs <= QMAX)).all():
                raise ValueError("Leveled wrist outside joint limits")
        rate = np.max(np.abs(np.diff(qs, axis=0, prepend=last[None])) * HZ / VMAX)
        if rate <= 1.00001:
            return qs
        frames = m.ceil(frames * rate)
        if frames > 10 * HZ // STEP:
            break
    raise ValueError("Unable to satisfy joint velocity limits")


def plan(scene: Scene, *, turn=None, grip=0.0135, grasp_z=-0.0128, place_bias=0.0,
         cargo_mass_g=DEFAULT_MASS_G):
    """Keep the approach and diagnostic hold identical for matched trials."""
    turn = scene.case.turn if turn is None else turn
    # A heavy overhanging end sags in the gel. On the supported side the
    # deck levels the load. On the open side counter the sag with the wrist.
    heavy = scene.case.com * (-1 if turn else 1)
    level = (DATA_VERSION == 3 and cargo_mass_g == 600 and heavy and heavy == -scene.rack_side)
    angle = m.radians(4.0) * heavy if level else 0.
    x, y, z = scene.pick
    tx, ty, tz = scene.target
    yaw = m.pi / 2
    pose = np.array(HOME)
    start = panda(*pose)
    path, phases = [], []

    roll = 0.

    def move(name, frames, *, end_roll=None, **kw):
        nonlocal pose, roll
        if end_roll is None:
            end_roll = roll
        dest = pose.copy()
        for k, v in kw.items():
            dest[('x', 'y', 'z', 'yaw', 'grip').index(k)] = v
        last = path[-1][-1] if path else start
        qs = cartesian_path(pose, dest, last, frames, roll, end_roll, grasp_z)
        frames = len(qs) // STEP
        pose = dest
        roll = end_roll
        path.append(qs)
        phases.extend([name] * frames)

    move("align", 11, x=x, y=y)
    move("approach", 15, z=z + grasp_z + 0.0004)
    move("grasp", 13, grip=grip)
    move("hold", 3)
    move("lift", 22, z=0.193 + grasp_z)
    move("sense", 6)
    if turn:
        move("rotate", 70, yaw=-yaw)
    # Keep the raised end clear of the stop during descent. Approach the
    # same nominal seat from the open side for every CoM and instruction.
    approach_y = ty - 0.003 * scene.rack_side if assets.VERSION == 2 else ty
    move("transport", 26, x=tx, y=approach_y)
    move("lower", 20, z=tz + 0.009 + grasp_z, end_roll=angle)
    move("seat", 9, y=ty, z=tz + grasp_z + place_bias)
    move("release", 12, grip=OPEN)
    move("withdraw", 15, z=tz + 0.095, end_roll=0.)
    move("settle", 26)
    return Trajectory(start, np.concatenate(path).reshape(-1, STEP, 8), tuple(phases))
