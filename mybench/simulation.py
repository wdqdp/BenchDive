"""Native UniVTAC 5.1 environment. Only import after starting Isaac Lab."""
import faulthandler
from pathlib import Path

import numpy as np
import torch
from isaaclab.sim import find_matching_prims
from isaaclab.utils import configclass
from isaacsim.core.api.objects import VisualCuboid
from envs._base_task import BaseTask, BaseTaskCfg
from envs.utils.transforms import Pose
from pxr import UsdGeom
from transforms3d.euler import euler2quat

from . import DEFAULT_MASS_G
from .geometry import (CARGO_COLOR, HEIGHT, MARK_COLOR, MARK_LENGTH,
                       SHELF_COLOR, TABLE, WIDTH, box, write_usda)
from .judge import judge, trace_arrays
from .markers import MarkerTracks
from .motion import HZ, OPEN, STEP, QMIN, QMAX, panda
from .protocol import (COMS, COM_OFFSET, LENGTH, SHELF_SIZE, SHELF_TOP,
                       Scene, assets)


@configclass
class TaskCfg(BaseTaskCfg):
    use_adaptive_grasp = False
    reset_time_limit = 150.0


def make_config(path: Path):
    cfg = TaskCfg()
    cfg.save_dir = path
    cfg.seed = 0  # static setup only, each episode is then seeded separately
    cfg.save_frequency = cfg.video_frequency = cfg.render_frequency = 0
    cfg.sim.dt = cfg.uipc_sim.dt = 1/HZ
    cfg.sim.render_interval = 1
    cfg.uipc_sim.ground_height = TABLE
    if assets.VERSION == 2:
        # Converge the moving gel pads in free space without paying for a
        # tighter velocity tolerance throughout every grasp. Keep v1 replay unchanged.
        cfg.uipc_sim.newton.min_iter = 4
        cfg.uipc_sim.newton.velocity_tol = 0.05
    cfg.uipc_sim.contact.default_friction_ratio = 1.6
    cfg.uipc_sim.contact.eps_velocity = 0.00025
    cfg.sim.physics_material.dynamic_friction = 1.6
    cfg.sim.physics_material.static_friction = 1.6
    cfg.obs_data_type = {"camera": ["rgb"], "embodiment": ["joint", "ee"],
                         "tactile": ["rgb", "rgb_marker", "press_depth"]}
    # OpenGL camera looking down towards the base, +Y to image right.
    cam = cfg.cameras[0]
    cam.offset.pos = (1.045, 0., 0.652)
    cam.offset.rot = tuple(euler2quat(np.arctan2(0.60, 0.55), 0, np.pi/2))
    cam.spawn.horizontal_aperture = 3.6
    # All three 250 mm A references, including the outermost yellow bands,
    # must fit at the extremes of the layout jitter. Share the lens across tasks.
    cam.spawn.focal_length = 3.22 if assets.VERSION == 1 else 2.80
    cam.width, cam.height = 640, 360
    return cfg


class Task(BaseTask):
    """One scene owns the shared assets. Reset selects a physical payload."""

    def __init__(self, cfg, *, cargo_mass_g=DEFAULT_MASS_G):
        # Keep all mesh vertices and the relative mass distribution fixed.
        if not np.isfinite(cargo_mass_g) or cargo_mass_g <= 0:
            raise ValueError("Expected a positive cargo mass in grams")
        self.cargo_mass_g = cargo_mass_g
        self.cargo_density = (cargo_mass_g / 1000) / assets.cargo(0).integrals[0]
        self.layout = None
        self.trace = []
        self.stripes = []
        self.park = {}
        self.payload = None
        super().__init__(cfg, mode="collect")

    def load_robot_and_sensors(self, cfg, mode="collect"):
        cfg = super().load_robot_and_sensors(cfg, mode)
        home = panda(0.35, 0, 0.115, np.pi/2, OPEN)
        for j, value in enumerate(home[:7], start=1):
            cfg.robot.robot.init_state.joint_pos[f"panda_joint{j}"] = float(value)
        cfg.robot.robot.init_state.joint_pos["panda_finger.*"] = OPEN
        return cfg

    def _setup_base_scene(self):
        super()._setup_base_scene()
        if assets.VERSION == 1:
            return
        # The wrist lens is part of the robot USD (spawn=None). Override it
        # once in this stage, before Isaac Lab reads the camera intrinsics.
        for cfg in self.cfg.cameras:
            if cfg.name == "wrist":
                for prim in find_matching_prims(cfg.prim_path):
                    lens = UsdGeom.Camera(prim)
                    # Show roughly the distal third of both fingers and leave
                    # the approach to the object visible above them.
                    lens.AddRotateXOp(opSuffix="gripperTilt").Set(-20.5)
                    lens.GetFocalLengthAttr().Set(1.10)

    def _shape(self, name, mesh, color, dynamic=False):
        folder = self.save_root / "assets"
        folder.mkdir(parents=True, exist_ok=True)
        cargo_density = self.cargo_density if dynamic and assets.VERSION == 2 else None
        asset = write_usda(folder / f"{name}.usda", mesh, color, cargo_density)
        # UIPC has static topology. Inactive props stay out of view and
        # physically separated even during the initial frame before reset.
        pos = Pose([2.0, -1.6 + 0.28 * len(self.park), 0.116])
        actor = self._actor_manager.add_from_usd_file(
            name=name, asset_path=asset, pose=pos, density=self.cargo_density if dynamic else 900.,
            motion_type="dynamic" if dynamic else "kinematic")
        self.park[name] = pos
        return actor

    def create_actors(self):
        self.payloads = {c: self._shape(f"parcel_{c+1}", assets.cargo(c), CARGO_COLOR, True)
                         for c in COMS}
        self.refs = [self._shape(f"ref_{i}", box((WIDTH, LENGTH, HEIGHT)), CARGO_COLOR)
                     for i in range(3)]
        if assets.VERSION == 1:
            self.plinths = {dim: self._shape(f"plinth_{i}", box(dim), assets.PLATFORM_COLOR)
                            for i, dim in enumerate(assets.PLATFORM_SIZES)}
        self.shelves = {c: self._shape(f"rack_{c+1}", assets.rack(SHELF_SIZE, SHELF_TOP, c),
                                       SHELF_COLOR) for c in assets.SHELF_SIDES}
        for i in range(3):
            self.stripes.append(VisualCuboid(
                prim_path=f"/World/Labels/Band{i}", size=1.,
                position=np.array([2., 0., 0.2]), scale=np.array([WIDTH+0.0006, MARK_LENGTH, HEIGHT+0.0006]),
                color=np.array(MARK_COLOR)))

    def _reset_actors(self):
        s = self.layout
        for name, actor in self._actor_manager.actors.items():
            actor.set_pose(self.park[name])
        self.payload = self.payloads[s.case.com]
        self.payload.set_pose(Pose(s.pick).add_bias([0.,0.,0.001]))
        if s.case.task == "A":
            for actor, pos in zip(self.refs, s.references):
                actor.set_pose(Pose(pos).add_bias([0.,0.,0.0008]))
        elif s.case.legacy_platform:
            self.plinths[s.size].set_pose(Pose(s.support))
        else:
            center = [*s.target[:2], s.support[2]] if assets.VERSION == 1 else s.support
            self.shelves[s.rack_side].set_pose(Pose(center))
        for i, mark in enumerate(self.stripes):
            pos = [2., 0., 0.2]
            if s.case.task == "A":
                pos = np.array(s.references[i]) + [0., COM_OFFSET * s.reference_order[i], 0.0008]
            mark.set_world_pose(position=np.array(pos), orientation=np.array([1.,0.,0.,0.]))

    def _update_render(self):
        if self.payload and self.layout.case.marked:
            p = self.payload.get_pose()
            offset = p.R[:, 1] * self.layout.case.com * COM_OFFSET
            self.stripes[0].set_world_pose(position=p.p + offset, orientation=p.q)
        super()._update_render()

    def initialize(self, layout: Scene):
        self.layout = layout
        self.tracks = None
        self.payload = None
        # A GPU driver call can block inside reset without returning to the
        # Python timeout checks in BaseTask. Only arm this in our CLI worker.
        if getattr(self, "monitor_reset", False):
            with (self.save_root / "reset-timeout.log").open("w") as report:
                faulthandler.dump_traceback_later(self.cfg.reset_time_limit, file=report, exit=True)
                try:
                    super().reset(seed=layout.seed)
                finally:
                    faulthandler.cancel_dump_traceback_later()
        else:
            super().reset(seed=layout.seed)
        # A camera cut discards reprojection from the previous scene. Restore
        # the same calibrated pose before the first recorded frame.
        cam = self._camera_manager.cameras["head"]
        cam.set_world_poses(orientations=[[0., 1., 0., 0.]], convention="opengl")
        for _ in range(3):
            self.sim.render()
        cam.set_world_poses(orientations=[list(self.cfg.cameras[0].offset.rot)], convention="opengl")
        for _ in range(12):
            self._update_render()
        self.tracks = {name: MarkerTracks(tactile)
                       for name, tactile in self._tactile_manager.tactiles.items()
                       if layout.case.with_touch}
        self.instruction = layout.prompt[1]
        self.trace = []

    def _get_observations(self):
        # Isaac calls this during reset, before unloaded marker calibration.
        return self.observe() if getattr(self, "tracks", None) is not None else {}

    def _step(self, is_save=True):
        # BaseTask.reset calls this with is_save=False during settling.
        self._advance()

    def observe(self, *, markers_2d_only=False):
        # Do not export hidden actor state, torques or any precomputed answer.
        obs = {"observation": self._camera_manager.get_observations(["rgb"]),
               "embodiment": self._robot_manager.get_observations(["joint", "ee"])}
        if self.layout.case.with_touch:
            obs["tactile"] = self._tactile_manager.get_observations(self.cfg.obs_data_type["tactile"])
            for name, finger in obs["tactile"].items():
                depth = finger["press_depth"]
                tracks = self.tracks[name].read(depth.detach().cpu().numpy(), only_2d=markers_2d_only)
                finger.update({k: torch.as_tensor(v, device=depth.device) for k, v in tracks.items()})
        return obs

    def score(self):
        if not self.trace:
            return {"success": False, "reason": "no_action"}
        return judge(self.layout, **trace_arrays(self.trace))

    def check_success(self):
        return self.score()["success"]

    def _advance(self):
        self.scene.write_data_to_sim()
        self.sim.step(render=False)
        self._physics_step_count += 1
        self.step_count += 1

    def _record_physics(self):
        # Read the just-completed UIPC step, not the cached render state.
        pose = self.payload.get_pose("matrix").copy()
        gaps, heights = [], []
        for sensor in self._tactile_manager.tactiles.values():
            geom = sensor.gelpad.geo_slot_list[0].geometry()
            xyz = np.asarray(geom.positions().view()).reshape(-1, 3)
            local = (xyz - pose[:3, 3]) @ pose[:3, :3]
            gap = np.max(np.abs(local) - [WIDTH/2, LENGTH/2, HEIGHT/2], axis=1)
            gaps.append(gap.min())
            heights.append(xyz[:, 2].min())
        self.trace.append((pose, gaps, heights))

    def control(self, commands, render=True):
        q = np.asarray(commands)
        if q.shape != (STEP, 8) or not np.all((q >= QMIN) & (q <= QMAX)):
            raise ValueError("Expected four bounded targets [7 arm joints, finger opening] per tick.")
        q = torch.as_tensor(q, dtype=torch.float32, device=self.device)
        for row in q:
            # Same position-drive semantics as UniVTAC collection. No writes
            # to the block state after _reset_actors, even when grasped.
            self._robot_manager.set_arm(row[:7], force=True)
            self._robot_manager.set_gripper(row[7], force=True)
            self._advance()
            self._record_physics()
        if render:
            self._update_render()
