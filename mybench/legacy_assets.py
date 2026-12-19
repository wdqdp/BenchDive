"""Geometry for the archived 148 mm recordings. No changes to the v1 dataset."""
from functools import lru_cache

import numpy as np

from .geometry import WIDTH, HEIGHT, TABLE, FRICTION_GAP, MASS, Mesh, grid_mesh

VERSION = 1
TASKS = ("A", "B", "C", "eval")
PLATFORM_COLOR = (0.64, 0.24, 0.08)
PLATFORM_PROMPTS = (
    ("调整物块重心相对于高台的位置，使物块在释放后保持稳定。",
     "Adjust the position of the object's center of mass relative to the platform so that it remains stable after release."),
    ("调整物块重心相对于高台的位置，使物块在释放后自行掉落。",
     "Adjust the position of the object's center of mass relative to the platform so that it falls off after release."),
)
LENGTH = 0.148
WALL = 0.0016
PLATFORM_SIZES = ((0.126, 0.102, 0.091), (0.137, 0.114, 0.100))
SHELF_SIZE = (0.133, 0.184, 0.012)
SHELF_INSET = 0.012
SHORT_SHELF = (SHELF_SIZE[0], SHELF_SIZE[1]/2 + SHELF_INSET, SHELF_SIZE[2])
SHELF_SIDES = (-1, 0, 1)
REF_PITCH = 0.187


@lru_cache
def cargo(com: int) -> Mesh:
    if com not in (-1, 0, 1):
        raise ValueError("com must be -1, 0, or +1")
    def shell(w):
        return [-w / 2, -w / 2 + WALL, w / 2 - WALL, w / 2]
    y = [-LENGTH/2, -0.072, -0.024, 0.024, 0.072, LENGTH/2]
    return grid_mesh((shell(WIDTH), y, shell(HEIGHT)),
                     lambda i, j, k: i != 1 or k != 1 or j in (0, 4, 2 + com))


def rack(size, top, side, inset=SHELF_INSET):
    """One connected rack with legs, crossbars and a full or partial deck.

    Origin is the centre of the full upper slab. Only the middle of the
    deck is cut away. Its two edge rails show the full bay width.
    """
    hx, hy, hz = (a/2 for a in size)
    rail = 0.010
    axes = ([-hx, -hx+rail, hx-rail, hx],
            [-hy, -hy+rail, -inset, inset, hy-rail, hy],
            [TABLE-top+hz+2*FRICTION_GAP, -hz, hz])

    def occupied(i, j, k):
        if k == 0:
            return i != 1 and j in (0, 4)
        return i != 1 or side * (j - 2) >= 0

    mesh = grid_mesh(axes, occupied)
    ids, tets = np.unique(mesh.tets.ravel(), return_inverse=True)
    return Mesh(mesh.points[ids], tets.reshape(-1, 4).astype(np.int32))


COM_OFFSET = float(cargo(1).integrals[1][1])
DENSITY = MASS / cargo(0).integrals[0]
