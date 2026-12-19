"""Outcome scoring on a 120 Hz physics trace, independent of the expert."""
from itertools import product

import numpy as np

from .geometry import FRICTION_GAP, HEIGHT, TABLE, WIDTH
from .motion import HZ
from .protocol import LENGTH, Scene, assets

# Small tolerances for the nonzero d_hat of incremental potential contact.
CONTACT = FRICTION_GAP + 0.00006
SEAT_TOL = FRICTION_GAP + 0.00015
HOLD = HZ // 2
# B and evaluation share a release region. C exists only for v1 archive replay.
PRECISION = {"A": (0.035, 0.025), "B": (0.018, 0.008), "eval": (0.018, 0.008)}
if assets.VERSION == 1:
    PRECISION["C"] = (0.022, 0.014)
CORNERS = np.array(list(product((-1, 1), repeat=3))) * [WIDTH/2, LENGTH/2, HEIGHT/2]
BOTTOM = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1]]) * [
    WIDTH/2, LENGTH/2, HEIGHT/2]


def bottom_gap(pose, scene: Scene):
    """Height of the nearest point of the bottom face over the support.

    Clip the box's bottom polygon to the deck, since the lowest end of
    an overhanging parcel may not be supported.
    """
    poly = BOTTOM @ pose[:3, :3].T + pose[:3, 3]
    if scene.support is not None:
        for dim in (0, 1):
            for sign in (-1, 1):
                # An interior point has a nonnegative signed distance.
                dist = scene.size[dim]/2 - sign * (poly[:, dim] - scene.support[dim])
                if min(dist) >= 0:
                    continue
                clipped = []
                for i, d in enumerate(dist):
                    prev = dist[i-1]
                    if (prev >= 0) != (d >= 0):
                        w = prev / (prev - d)
                        clipped.append(poly[i-1] + w * (poly[i] - poly[i-1]))
                    if d >= 0:
                        clipped.append(poly[i])
                if not clipped:
                    return float("inf")
                poly = np.array(clipped)
    return float(poly[:, 2].min() - scene.surface_z)


def aligned(poses, scene: Scene):
    """Cargo sits in the bay, flat with its long axis parallel to the rack."""
    delta = np.abs(poses[:, :3, 3] - scene.target)
    return ((delta[:, :2] <= PRECISION[scene.case.task]).all(axis=1)
            & (delta[:, 2] <= 0.002)
            & (np.abs(poses[:, 1, 1]) >= np.cos(np.deg2rad(6)))
            & (poses[:, 2, 2] >= np.cos(np.deg2rad(3))))


def off_shelf(corners, scene: Scene):
    """A long parcel can land upright, with its geometric centre ABOVE release.

    Require clearance from the rack throughout the final hold. A parcel
    bridging the deck and the table has not fallen off. The payload's mass,
    original orientation and expert action are deliberately not consulted.
    """
    side = scene.rack_side
    open_edge = scene.support[1] - side * scene.size[1] / 2
    outside = (side * (open_edge - corners[:, :, 1])).min(axis=1) > SEAT_TOL
    below = corners[:, :, 2].max(axis=1) < scene.surface_z - scene.size[2] - SEAT_TOL
    return bool(np.all(outside | below))


def trace_arrays(trace):
    pose, gap, height = map(np.asarray, zip(*trace))
    return {"pose": pose, "gap": gap, "height": height}


def judge(scene: Scene, pose, gap, height):
    """Read outcomes, never the requested rotation or a CoM-based prediction.

    pose = world_from_cargo, gap = distance to the nearest node of each gel,
    height = minimum node world Z of each gel. One entry per physics tick.
    """
    def fail(reason):
        return {"success": False, "reason": reason}

    n = len(pose)
    if pose.shape != (n, 4, 4) or gap.shape != (n, 2) or height.shape != (n, 2):
        raise ValueError("Invalid physics trace dimensions.")
    if n < HOLD + 1 or not all(np.isfinite(x).all() for x in (pose, gap, height)):
        return fail("incomplete_trace")
    xyz = pose[:, :3, 3]
    contact = gap <= CONTACT
    both = contact.all(axis=1)
    lifts = np.flatnonzero(both & (xyz[:, 2] > scene.pick[2] + 0.045))
    if not lifts.size:
        return fail("no_bilateral_lift")
    start = int(lifts[0])
    losses = np.flatnonzero(~both[start:])
    if not losses.size:
        return fail("still_held")
    last = start + int(losses[0]) - 1
    # No mid-air drops, unassisted re-grasps or nudges after release.
    if last < 5 or not aligned(pose[last:last+1], scene)[0]:
        return fail("release_outside_bay")
    support_gaps = [bottom_gap(p, scene) for p in pose[last-2:last+1]]
    if not all(-0.0001 <= g <= SEAT_TOL for g in support_gaps):
        return fail("released_before_support")
    # Reject a fast flick even if it briefly skims the correct surface.
    motion = pose[last-5:last+1, :3, :] - pose[last, :3, :]
    if (np.linalg.norm(motion[:, :, 3], axis=1).max() > 0.001
            or np.linalg.norm(motion[:, :, :3], axis=(1, 2)).max() > 0.025):
        return fail("moving_at_release")
    # Allow up to four extra solver ticks for the second pad to detach.
    if (n - last <= HOLD or contact[last+5:].any()
            or height[-HOLD:].min() < scene.surface_z + HEIGHT + 0.008):
        return fail("no_clean_withdrawal")
    tail = pose[-HOLD:]
    # Bound angular and linear drift together by tracking all eight corners.
    corners = CORNERS @ tail[:, :3, :3].transpose(0, 2, 1) + tail[:, None, :3, 3]
    drift = float(np.linalg.norm(corners - corners[-1], axis=2).max())
    table_gap = float(corners[-1, :, 2].min() - TABLE)
    stable = (drift < 0.002 and aligned(tail, scene).all()
              and -0.0001 <= bottom_gap(pose[-1], scene) <= SEAT_TOL)
    if assets.VERSION == 1:
        dropped = (np.max(tail[:, 2, 3]) < scene.target[2] - 0.020
                   and -0.0001 <= table_gap <= 0.001)
    else:
        dropped = bool(scene.rack_side and -0.0001 <= table_gap <= 0.001
                       and off_shelf(corners, scene))
    success = dropped if scene.case.drop else stable
    return {
        "success": bool(success),
        "reason": "ok" if success else ("did_not_fall" if scene.case.drop else "unstable"),
        "release_tick": last + 1,
        "release_xyz_m": xyz[last].tolist(),
        "seat_gap_mm": 1000 * support_gaps[-1],
        "final_xyz_m": xyz[-1].tolist(),
        "table_gap_mm": 1000 * table_gap,
        "drift_mm": 1000 * drift,
        "stable": bool(stable),
        "dropped": bool(dropped),
    }
