"""GelSight Mini FEM marker tracks, in the unshuffled 7 by 9 grid order."""
import numpy as np


def sample_depth(depth, uv):
    """Bilinear sampling at image pixel coordinates (u=column, v=row)."""
    h, w = depth.shape
    u, v = np.asarray(uv, dtype=np.float64).T
    if not ((0 <= u) & (u <= w-1) & (0 <= v) & (v <= h-1)).all():
        raise ValueError("Marker outside indentation map")
    x, y = np.floor(u).astype(int), np.floor(v).astype(int)
    xx, yy = np.minimum(x+1, w-1), np.minimum(y+1, h-1)
    dx, dy = u-x, v-y
    return ((1-dy) * ((1-dx)*depth[y, x] + dx*depth[y, xx]) +
            dy * ((1-dx)*depth[yy, x] + dx*depth[yy, xx]))


def coordinates(sim, surface):
    # Same triangles and barycentric weights as TacEx gen_marker_flow, before
    # the stochastic sampling stage. The camera follows the rigid finger case.
    vertices = surface[sim.marker_surf_idx].detach().cpu().numpy()
    xyz_m = (vertices * sim.marker_weight[..., None]).sum(1)
    if xyz_m.shape != (63, 3) or not (xyz_m[:, 2] > 0).all():
        raise ValueError("Invalid GelSight Mini marker mesh")
    return sim.gen_marker_uv(xyz_m), xyz_m * 1000.


class MarkerTracks:
    def __init__(self, tactile):
        self.sim = tactile.sensor.marker_motion_simulator.marker_motion_sim
        self.uv0, self.xyz0 = coordinates(self.sim, self.sim.reference_surface_vertices_camera)
        depth = tactile.get_press_depth_map().detach().cpu().numpy()
        if depth.max() >= 0.12:
            raise ValueError("Expected an unloaded gel at marker calibration")
        self.d0 = sample_depth(depth, self.uv0)

    def read(self, depth, *, only_2d=False):
        uv, xyz = coordinates(self.sim, self.sim.get_surface_vertices_camera())
        if not np.allclose(uv, self.sim.curr_marker_uv, atol=1e-3, rtol=0):
            raise ValueError("Marker image and FEM sample are out of sync")
        duv = uv - self.uv0
        xy = np.column_stack((self.uv0, duv)).astype(np.float32)
        # A projected point can leave the depth camera's field of view under shear.
        # Video overlays need just the actual projection, never a guessed edge depth.
        if only_2d:
            return {"marker_2d": xy}
        d = sample_depth(depth, uv)
        return {
            "marker_2d": xy,
            "marker_2d_depth": np.column_stack((self.uv0, self.d0, duv, d-self.d0)).astype(np.float32),
            "marker_3d": np.column_stack((self.xyz0, xyz-self.xyz0)).astype(np.float32),
        }
