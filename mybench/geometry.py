"""Structured tetrahedra for TacEx. All lengths are in metres, gravity is -Z.

A single *connected* hollow box with one solid compartment. UIPC integrates
uniform density over the actual tets, so inertia and gravity both see the
off-centre mass. The three boxes share their entire outer boundary.
"""
from dataclasses import dataclass
from functools import lru_cache
from itertools import permutations, product
from pathlib import Path

import numpy as np

WIDTH, LENGTH, HEIGHT = 0.036, 0.250, 0.050  # X, Y, Z
VERSION = 2
END_TO_COM = 0.020
COM_OFFSET = LENGTH/2 - END_TO_COM
BALLAST_LENGTH = 0.020
SHELF_SIZE = (0.133, 0.130, 0.012)  # Full deck, including the stop footprint
SHELF_TOP = 0.088  # global Z of the top surface
SHELF_SIDES = (-1, 1)
LEG = 0.010
STOP_THICKNESS = 0.002
STOP_HEIGHT = 0.040
END_CLEARANCE = 0.001
SHELF_INSET = SHELF_SIZE[1] - STOP_THICKNESS - END_CLEARANCE - LENGTH/2
REF_PITCH = LENGTH + 0.020  # keep the three larger A references separate
MASS = 0.085
TABLE = 0.0025
FRICTION_GAP = 0.0005  # UIPC d_hat
# Local Y is screen right in the fixed head camera.
CARGO_COLOR = (0.035, 0.29, 0.44)
MARK_COLOR = (1.0, 0.60, 0.008)
MARK_LENGTH = 0.013
SHELF_COLOR = (0.10, 0.15, 0.20)


@dataclass(frozen=True)
class Mesh:
    points: np.ndarray
    tets: np.ndarray

    @property
    def integrals(self):
        p = self.points[self.tets]
        v = np.linalg.det(p[:, 1:] - p[:, :1]) / 6
        if np.any(v <= 0):
            raise ValueError("Inverted or empty tetrahedron")
        return float(v.sum()), np.average(p.mean(axis=1), axis=0, weights=v)

    def surface(self):
        # Cancel the two copies of each interior triangle.
        boundary = {}
        for a, b, c, d in self.tets.tolist():
            for f in ((a, c, b), (a, b, d), (a, d, c), (b, c, d)):
                key = tuple(sorted(f))
                if key in boundary:
                    del boundary[key]
                else:
                    boundary[key] = f
        return np.array(list(boundary.values()), dtype=np.int32)


def grid_mesh(axes, include):
    shape = tuple(len(axis) for axis in axes)
    vertices = np.asarray(list(product(*axes)), dtype=np.float64)
    ids = np.arange(len(vertices)).reshape(shape)
    tets = []
    for cell in np.ndindex(*(n - 1 for n in shape)):
        if not include(*cell):
            continue
        # Freudenthal triangulation, consistent diagonals on shared faces.
        for order in permutations(range(3)):
            index = list(cell)
            tet = [ids[cell]]
            for axis in order:
                index[axis] += 1
                tet.append(ids[tuple(index)])
            tets.append(tet)
    t = np.array(tets, dtype=np.int32)
    v = vertices[t]
    flip = np.linalg.det(v[:, 1:] - v[:, :1]) < 0
    t[flip] = t[flip][:, [0, 2, 1, 3]]
    return Mesh(vertices, t)


def _effective_wall():
    """Match an exact first moment with a single-density UIPC affine body.

    A light, symmetric box skin surrounds a full-section insert. Its inside
    end face sets the outer limit for the insert. At each candidate thickness
    w, the insert centroid is L/2 - w - p/2. The skin centroid stays at zero.
    The resulting thickness is a volume equivalent for simulation.
    """
    def offset(w):
        area = (WIDTH - 2*w)*(HEIGHT - 2*w)
        skin = WIDTH*HEIGHT*LENGTH - area*(LENGTH - 2*w)
        insert = area * BALLAST_LENGTH
        return (LENGTH/2 - w - BALLAST_LENGTH/2) * insert / (skin + insert)

    lo, hi = 0., min(WIDTH, HEIGHT)/2
    if not 0 < COM_OFFSET < offset(lo):
        raise ValueError("Requested CoM cannot be reached by the end insert")
    for _ in range(65):
        w = (lo+hi)/2
        if offset(w) > COM_OFFSET:
            lo = w
        else:
            hi = w
    return (lo+hi)/2


WALL = _effective_wall()


@lru_cache
def cargo(com: int) -> Mesh:
    """Three meshes with identical outside faces and equal material volume."""
    if com not in (-1, 0, 1):
        raise ValueError("com must be -1, 0, or +1")

    def shell(w):
        return [-w/2, -w/2 + WALL, w/2 - WALL, w/2]

    edge = LENGTH/2 - WALL
    p = BALLAST_LENGTH
    y = [-LENGTH/2, -edge, -edge+p, -p/2, p/2, edge-p, edge, LENGTH/2]
    # Cells 1, 3 and 5 are identical seats for the left, middle and right fill.
    return grid_mesh((shell(WIDTH), y, shell(HEIGHT)),
                     lambda i, j, k: i != 1 or k != 1 or j in (0, 6, 3 + 2*com))


DENSITY = MASS / cargo(0).integrals[0]


def box(size):
    return grid_mesh([[-d/2, d/2] for d in size], lambda *_: True)


@lru_cache
def rack(size, top, side):
    """One full rectangular deck, four legs and one solid end stop.

    The origin sits at the centre of the deck, not the whole mesh. The stop
    occupies the outermost 2 mm of the deck at -Y (left) or +Y (right).
    """
    if side not in SHELF_SIDES:
        raise ValueError("Choose exactly one rack end, -1 or +1")
    hx, hy, hz = (a/2 for a in size)
    stop_y = side * (hy-STOP_THICKNESS)
    y = sorted([-hy, -hy+LEG, hy-LEG, hy, stop_y])
    axes = ([-hx, -hx+LEG, hx-LEG, hx], y,
            [TABLE-top+hz+2*FRICTION_GAP, -hz, hz, hz+STOP_HEIGHT])

    def occupied(i, j, k):
        center_y = (y[j]+y[j+1])/2
        if k == 0:
            return i != 1 and abs(center_y) > hy-LEG
        if k == 1:
            return True
        return side*center_y > hy-STOP_THICKNESS

    mesh = grid_mesh(axes, occupied)
    ids, tets = np.unique(mesh.tets.ravel(), return_inverse=True)
    return Mesh(mesh.points[ids], tets.reshape(-1, 4).astype(np.int32))


def write_usda(path: Path, mesh: Mesh, color, cargo_density=None):
    """Produce a self-contained, metric USD mesh with UniVTAC tet attributes."""
    surf = mesh.surface()
    points = '[' + ', '.join(map(str, map(tuple, mesh.points.tolist()))) + ']'
    faces = surf.ravel().tolist()
    rendered, mass_properties = surf, ""
    if cargo_density is not None:
        volume, center = mesh.integrals
        mass_properties = (
            f"    float physics:mass = {volume*cargo_density:.12g}\n"
            f"    float physics:density = {cargo_density:.12g}\n"
            f"    point3f physics:centerOfMass = {tuple(np.round(center, 12).tolist())}\n")
        # Draw only the identical outer skin. UIPC still uses the full tets.
        tri = mesh.points[surf]
        outer = np.abs(mesh.points).max(axis=0)
        rendered = surf[((tri == outer).all(axis=1) | (tri == -outer).all(axis=1)).any(axis=1)]
    path.write_text(f'''#usda 1.0
(
    defaultPrim = "Shape"
    metersPerUnit = 1
    upAxis = "Z"
)
def Xform "Shape" (
    prepend apiSchemas = ["PhysicsMassAPI"]
)
{{
{mass_properties}    def Mesh "mesh" (
        prepend apiSchemas = ["MaterialBindingAPI"]
    )
    {{
        point3f[] points = {points}
        int[] faceVertexCounts = {[3] * len(rendered)}
        int[] faceVertexIndices = {rendered.ravel().tolist()}
        color3f[] primvars:displayColor = [{tuple(color)}]
        uniform token subdivisionScheme = "none"
        custom vector3f[] tet_points = {points}
        custom uint[] tet_indices = {mesh.tets.ravel().tolist()}
        custom vector3f[] tet_surf_points = {points}
        custom uint[] tet_surf_indices = {faces}
        rel material:binding = </Shape/Finish>
    }}
    def Material "Finish"
    {{
        token outputs:surface.connect = </Shape/Finish/Shader.outputs:surface>
        def Shader "Shader"
        {{
            uniform token info:id = "UsdPreviewSurface"
            color3f inputs:diffuseColor = {tuple(color)}
            float inputs:roughness = 0.58
            token outputs:surface
        }}
    }}
}}
''', encoding="utf-8")
    return str(path.resolve())
