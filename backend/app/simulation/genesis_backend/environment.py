"""Genesis World running the official OpenArm v2 Cell scene.

The engine loads the resolved MJCF string (official `openarm-mujoco` v2 Cell plus the demo
objects), addresses the same joint and link names, uses the same grasp geometry and the same
controller, and exposes its state through `SimulationBackend`, so `build_world_state()` and the
verification step never see engine specifics.

Two things Genesis does differently from the model description, each handled explicitly here so
that nothing is silently implied:

- **Gravity compensation.** `apply_gravity_compensation()` feeds the arm's gravity torque into the
  constant term of the actuator model, the analogue of the bias force the model description
  provides, so the arm holds a commanded pose instead of sagging by `gravity_torque / kp`.
- **Sites.** Genesis does not implement MJCF sites, so the gripper control point and the zone
  origins are resolved as a parent link plus a local offset, read from the same XML string with
  MuJoCo's compiler (`_OfficialModelMetadata`). The model description has one source.

Grasping is plain physics in this engine, the same as in the model description: the
position-controlled fingers close onto the object (the official finger mimic equality couples the
two fingers of a hand), the contact solver produces the finger-object contacts, and friction holds
the object. The skills verify a grasp from `object_contacts` and from the object following the
gripper. Nothing in this engine can move an object on its own: the only object pose writes are the
scene reset and setup in `reset`.
"""

from __future__ import annotations

import importlib.util
import os
import threading
import time

import numpy as np

from backend.app.simulation.base import Frame, SimulationBackend
from backend.app.simulation.openarm_v2.definition import (
    ARM_JOINTS,
    EE_LINKS,
    EE_SITES,
    GRIPPER_JOINTS,
    LAUNCH_STROKES_MEASURED,
    OBJECTS,
    SPAWN_ARM_QPOS,
    ZONES,
)
from backend.app.simulation.openarm_v2.scene import initial_object_positions, resolved_scene_xml
from backend.app.simulation.openarm_v2.kinematics import OfficialArmKinematics, OfficialGravityKinematics
from backend.app.simulation.transform import (
    compose_pose,
    quat_to_mat,
)

#: Camera of the dashboard preview and of the recorded demo, aimed at the middle of the table from
#: above so the cubes, both zones and the working arm are all in frame.
CAMERA_LOOKAT = (0.44, 0.0, 1.04)
CAMERA_DISTANCE = 1.05
CAMERA_AZIMUTH = 140.0
CAMERA_ELEVATION = 38.0
CAMERA_FOV = 45.0
CAMERA_RESOLUTION = (720, 480)
# Inside the cell's front wall and below its roof, looking down onto both hands.
NATIVE_CAMERA_POSITION = (0.78, 0.0, 1.70)
NATIVE_CAMERA_LOOKAT = (0.30, 0.0, 1.13)
#: Steps between two gravity-torque refreshes of the feed-forward (see `apply_gravity_compensation`).
GRAVITY_TORQUE_REFRESH_STEPS = 5


def _viewer_run_in_thread():
    """Whether Genesis should serve the interactive viewer from a background thread."""
    override = os.getenv("OPENARM_VIEWER_MAIN_THREAD", "0")
    return False if override not in ("0", "", "false") else None


def simulation_speed_from_environment() -> float:
    """Wall-clock pacing only; physics dt and motor/skill timing stay in SI seconds."""
    speed = float(os.getenv("OPENARM_SIM_SPEED", "1"))
    if not np.isfinite(speed) or speed <= 0:
        raise ValueError("OPENARM_SIM_SPEED must be a finite positive number")
    return speed

_INIT_LOCK = threading.Lock()
_INITIALISED = False


def genesis_available() -> bool:
    """Whether the optional Genesis World dependency is importable."""
    return importlib.util.find_spec("genesis") is not None


def _ensure_genesis_init(prefer_gpu: bool):
    """Initialise Genesis exactly once per process and return the module."""
    import genesis as gs

    global _INITIALISED
    with _INIT_LOCK:
        from backend.app.simulation.runtime_owner import acquire_genesis_owner
        acquire_genesis_owner()
        if _INITIALISED and not gs._initialized:
            _INITIALISED = False
        if _INITIALISED and (gs.backend == gs.cpu) != (not prefer_gpu):
            # The owner closes its previous scene before changing profiles/devices.
            # Genesis supports destroy/init in one process; never run two live scenes.
            gs.destroy()
            _INITIALISED = False
        if not _INITIALISED:
            if prefer_gpu:
                # A ROCm build of torch needs guarded device lookups and a ctypes EGL platform before Genesis can build.
                from backend.app.simulation import amd_compat
                compat = amd_compat.apply()
                if compat.get('applied'):
                    print(f'AMD compatibility applied: {compat}', flush=True)
                    egl = amd_compat.install_ctypes_egl_platform()
                    if egl.get('installed'):
                        print(f'AMD EGL platform installed: {egl}', flush=True)
            gs.init(backend=gs.gpu if prefer_gpu else gs.cpu, precision="32", logging_level="error")
            _INITIALISED = True
    return gs


def free_camera_position(
    lookat: tuple[float, float, float] = CAMERA_LOOKAT,
    distance: float = CAMERA_DISTANCE,
    azimuth_deg: float = CAMERA_AZIMUTH,
    elevation_deg: float = CAMERA_ELEVATION,
) -> tuple[float, float, float]:
    """Camera position from MuJoCo's distance/azimuth/elevation free-camera convention."""
    azimuth = np.deg2rad(azimuth_deg)
    elevation = np.deg2rad(elevation_deg)
    return (
        lookat[0] + distance * np.cos(elevation) * np.cos(azimuth),
        lookat[1] + distance * np.cos(elevation) * np.sin(azimuth),
        lookat[2] + distance * np.sin(elevation),
    )


class _OfficialModelMetadata:
    """Link names, site frames, keyframe and actuator mapping of the same XML, read by MuJoCo.

    MuJoCo's compiler is the reader of record for the model description, so the alternative
    engine cannot drift from the official asset naming or geometry.
    """

    def __init__(self, xml: str):
        import mujoco

        self._mujoco = mujoco
        self.model = mujoco.MjModel.from_xml_string(xml)
        self._site_frame_cache: dict[str, tuple[str, np.ndarray, np.ndarray]] = {}

    def _obj_id(self, kind, name: str) -> int:
        return int(self._mujoco.mj_name2id(self.model, kind, name))

    def site_frame(self, site_name: str) -> tuple[str, np.ndarray, np.ndarray]:
        """Parent link name and the site's pose inside that link."""
        cached = self._site_frame_cache.get(site_name)
        if cached is not None:
            return cached
        mujoco = self._mujoco
        site = self._obj_id(mujoco.mjtObj.mjOBJ_SITE, site_name)
        if site < 0:
            raise ValueError(f"OpenArm v2 model is missing site {site_name!r}")
        body = int(self.model.site_bodyid[site])
        body_name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, body)
        if body_name is None:
            raise ValueError(f"OpenArm v2 model site {site_name!r} has no named parent body")
        pos = self.model.site_pos[site].astype(float).copy()
        quat = self.model.site_quat[site].astype(float).copy()
        pos.setflags(write=False)
        quat.setflags(write=False)
        entry = (body_name, pos, quat)
        self._site_frame_cache[site_name] = entry
        return entry

    def joint_of_actuator(self, index: int) -> str:
        mujoco = self._mujoco
        joint = int(self.model.actuator_trnid[index, 0])
        name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, joint)
        if name is None:
            raise ValueError(f"OpenArm v2 model actuator {index} drives no named joint")
        return name

    @property
    def inactive_equality_names(self) -> set[str]:
        """Equalities the model declares as inactive, read from MuJoCo's compiled `eq_active0`."""
        names = set()
        for index in range(self.model.neq):
            if float(self.model.eq_active0[index]) != 0.0:
                continue
            name = self._mujoco.mj_id2name(
                self.model, self._mujoco.mjtObj.mjOBJ_EQUALITY, index
            )
            if name:
                names.add(name)
        return names

    def qpos_with_arm_pose(self, arm_qpos: np.ndarray) -> np.ndarray:
        """The model's keyframe with every arm's seven joints pinned to `arm_qpos`.

        Everything else the keyframe declares - the lifter, the gripper fingers, the cubes' free
        joints - keeps its model value, so a spawn pose is one decision about the arms rather than a
        second, hand-rolled copy of the model's initial state.
        """
        mujoco = self._mujoco
        qpos = self.keyframe_qpos.copy()
        for joints in ARM_JOINTS.values():
            for joint_name, value in zip(joints, arm_qpos):
                joint = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
                qpos[int(self.model.jnt_qposadr[joint])] = value
        return qpos

    @property
    def keyframe_qpos(self) -> np.ndarray:
        """Joint positions of the model's first keyframe (the canonical 'home' pose)."""
        return self.model.key_qpos[0].astype(float).copy()

    @property
    def keyframe_ctrl(self) -> dict[str, float]:
        """Keyframe actuator targets, keyed by the joint each actuator drives."""
        return {
            self.joint_of_actuator(index): float(self.model.key_ctrl[0, index])
            for index in range(self.model.nu)
        }


def genesis_scene_xml(xml: str, metadata: _OfficialModelMetadata) -> str:
    """Remove the model's inactive equalities from the XML handed to Genesis.

    Genesis builds every equality it parses and reads no `active` flag (see
    `genesis/utils/mjcf.py: parse_equalities`), and it offers no runtime enable/disable either. A
    constraint that must not act from reset on therefore cannot be expressed for this engine as
    an inactive equality, and the demo scene declares none: the grasp is the fingers' physical
    friction pinch. This guard still drops any inactive equality a future scene edit introduces,
    because handed to Genesis it would silently become a permanent constraint.
    """
    import xml.etree.ElementTree as ET

    inactive = metadata.inactive_equality_names
    if not inactive:
        return xml
    root = ET.fromstring(xml)
    for block in root.findall("equality"):
        for element in list(block):
            if element.attrib.get("name") in inactive:
                block.remove(element)
    return ET.tostring(root, encoding="unicode")


class GenesisOpenArmV2Environment(SimulationBackend):
    """OpenArm v2 Cell simulation run by Genesis World."""

    name = "genesis"
    #: A grasp is the official fingers' friction pinch; nothing else moves the object.
    grasp_mode = "physical-friction-pinch"
    grasp_is_physical_contact = True

    def __init__(
        self,
        prefer_gpu: bool = False,
        camera_resolution: tuple[int, int] = CAMERA_RESOLUTION,
        show_viewer: bool = False,
        scene_profile: str = "cubes",
        host_all_scenes: bool = False,
    ):
        self.simulation_speed = simulation_speed_from_environment()
        if not genesis_available():
            raise RuntimeError(
                "genesis-world is not installed; install the 'genesis' extra to use this engine"
            )
        self._gs = _ensure_genesis_init(prefer_gpu)
        self.compute_backend = self._gs.backend.name
        from backend.app.simulation import scenes as scene_registry
        scene_registry.check(scene_profile)
        self.scene_profile = scene_profile
        self._host_all_scenes = bool(host_all_scenes)
        self._wine = None
        self._xml = resolved_scene_xml()
        # A scene says what it needs; the builder follows that instead of a hard-coded pair of names, so
        # `mixed` (cubes and vessels together) needs no new branch here.
        needs = scene_registry.needs(scene_profile)
        self._active_cubes = 'cubes' in needs
        self._active_wine = 'wine' in needs
        build_cubes = self._active_cubes or self._host_all_scenes
        build_wine = self._active_wine or self._host_all_scenes
        self._cube_names = tuple(OBJECTS) if build_cubes else ()
        if not build_cubes:
            # Keep the official robot/cell attachment intact. A scene without cubes carries only its
            # workpieces, rather than unused free cube joints.
            import xml.etree.ElementTree as ET
            root = ET.fromstring(self._xml)
            world = root.find("worldbody")
            for body in list(world.findall("body")):
                if body.get("name") in OBJECTS:
                    world.remove(body)
            self._xml = ET.tostring(root, encoding="unicode")
        self._meta = _OfficialModelMetadata(self._xml)
        self._scene_xml = genesis_scene_xml(self._xml, self._meta)
        fluid_options = {}
        raw_fluid = scene_registry.fluid(scene_profile)
        if not isinstance(raw_fluid, dict) and build_wine:
            raw_fluid = scene_registry.fluid('wine')
        fluid_settings = raw_fluid if isinstance(raw_fluid, dict) else {}
        sdf_settings = (
            scene_registry.sdf('wine')
            if (self._host_all_scenes and not self._active_wine)
            else scene_registry.sdf(scene_profile)
        )
        if self._host_all_scenes and scene_profile == 'mixed':
            # Unified GUI host uses the leak-free 0.7 mm wine coupling SDF for both wine and mixed.
            sdf_settings = scene_registry.sdf('wine')
        particle_size = fluid_dt = fluid_substeps = None
        if build_wine:
            from backend.app.simulation.genesis_backend.wine import (
                PARTICLE_SIZE, LIQUID_MU, LIQUID_XSPH, WINE_DT, WINE_SUBSTEPS, WINE_RIGID_EVERY,
                PRESSURE_SOLVER, HASH_GRID_SIZE, validate_fluid_timestep,
            )
            # The scene declares what its fluid costs; measured 2026-11-10, the engine defaults advanced 7.9 ms
            # of simulated time per wall second, which made the scene unusable in practice.
            particle_size = (
                float(os.environ["OPENARM_WINE_PARTICLE_MM"]) / 1000.
                if "OPENARM_WINE_PARTICLE_MM" in os.environ
                else float(fluid_settings.get('particle_mm', PARTICLE_SIZE * 1000.)) / 1000.
            )
            fluid_dt = (
                float(os.environ["OPENARM_WINE_DT_MS"]) / 1000.
                if "OPENARM_WINE_DT_MS" in os.environ
                else float(fluid_settings.get('dt_ms', WINE_DT * 1000.)) / 1000.
            )
            fluid_substeps = (
                int(os.environ["OPENARM_WINE_SUBSTEPS"])
                if "OPENARM_WINE_SUBSTEPS" in os.environ
                else int(fluid_settings.get('substeps', WINE_SUBSTEPS))
            )
            fluid_mu = (
                float(os.environ["OPENARM_WINE_MU"])
                if "OPENARM_WINE_MU" in os.environ
                else float(fluid_settings.get('mu', LIQUID_MU))
            )
            fluid_xsph = (
                float(os.environ["OPENARM_WINE_XSPH"])
                if "OPENARM_WINE_XSPH" in os.environ
                else float(fluid_settings.get('xsph', LIQUID_XSPH))
            )
            fluid_rigid_every = (
                int(os.environ["OPENARM_WINE_RIGID_EVERY"])
                if "OPENARM_WINE_RIGID_EVERY" in os.environ
                else int(fluid_settings.get('rigid_every', WINE_RIGID_EVERY))
            )
            validate_fluid_timestep(particle_size, fluid_mu, fluid_dt / max(1, fluid_substeps))
            fluid_options["sph_options"] = self._gs.options.SPHOptions(
                particle_size=particle_size, pressure_solver=PRESSURE_SOLVER, hash_grid_res=HASH_GRID_SIZE,
                lower_bound=(.05, -.55, .80), upper_bound=(.9, .55, 1.75))
        self._scene = self._gs.Scene(
            sim_options=self._gs.options.SimOptions(dt=fluid_dt if build_wine else .001,
                                                  substeps=fluid_substeps if build_wine else 1),
            vis_options=self._gs.options.VisOptions(
                # Shadow maps double pure-Python pyrender draw time (holding render_lock + GIL).
                # Disable by default for smooth 60 FPS interaction; set OPENARM_VIEWER_SHADOWS=1 to enable.
                shadow=os.getenv("OPENARM_VIEWER_SHADOWS", "0").strip() == "1",
                particle_size_scale=0.88,
            ),
            # The default viewer looks at the opaque front of the official cell.
            # Place the camera inside the cell so both hands and cubes stay visible.
            viewer_options=self._gs.options.ViewerOptions(
                res=(1100, 760),
                realtime_factor=self.simulation_speed,
                # Genesis runs the viewer in a background thread on Linux by default. Measured 2026-11-10: under
                # Xwayland that thread blocks forever in pyglet's `XlibWindow._map`, so the window never appears
                # and the build never finishes. `OPENARM_VIEWER_MAIN_THREAD=1` builds it on the main thread instead.
                run_in_thread=_viewer_run_in_thread(),
                camera_pos=(.78, 0., 1.75) if self._active_wine else NATIVE_CAMERA_POSITION,
                camera_lookat=(.40, .07, 1.13) if self._active_wine else NATIVE_CAMERA_LOOKAT,
                camera_fov=72. if self._active_wine else 65.,
            ),
            rigid_options=self._gs.options.RigidOptions(
                constraint_solver=self._gs.constraint_solver.Newton,
                contact_resolution=self._gs.contact_resolution.convex if build_wine else None,
                impratio=10. if build_wine else None,
                friction_cone=self._gs.friction_cone.elliptic,
                enable_torsional_friction=True,
                enable_rolling_friction=True,
                # Enable self-collision and adjacent collision so the free cubes collide
                # with the arm links, the cell table and walls. Without these, objects
                # pass through geometry that shares the same entity.
                enable_self_collision=True,
                enable_adjacent_collision=True,
            ),
            show_viewer=show_viewer,
            **fluid_options,
        )
        material = self._gs.materials.Rigid(needs_coup=False) if build_wine else None
        self._entity = self._scene.add_entity(self._gs.morphs.MJCF(file=self._scene_xml), material=material)
        self._zone_visuals: dict[str, tuple[object, tuple[float, float, float]]] = {}
        if build_cubes:
            from backend.app.simulation.openarm_v2.scene import zone_site_spec
            # Genesis ignores MJCF <site> elements, so mirror each circular zone site as a visual-only,
            # non-colliding disc driven from the same XML coordinates/radius/RGBA.
            for zone_name in ZONES:
                spec = zone_site_spec(zone_name)
                if spec is None:
                    continue
                marker = self._scene.add_entity(
                    self._gs.morphs.Cylinder(
                        pos=spec["pos"],
                        radius=spec["radius"],
                        height=spec["height"],
                        fixed=True,
                        collision=False,
                        visualization=True,
                    ),
                    surface=self._gs.surfaces.Default(color=spec["rgba"], roughness=0.8),
                    material=material,
                )
                self._zone_visuals[zone_name] = (marker, spec["pos"])
        if build_wine:
            from backend.app.simulation.genesis_backend.wine import WineWorld
            # Same tabletop height, also a collision boundary for spilled particles.
            self._scene.add_entity(self._gs.morphs.MJCF(file='''<mujoco><worldbody>
                <geom type="plane" size="1 1 .01" pos="0 0 1.006" contype="1073741824" conaffinity="0"/>
                </worldbody></mujoco>''', visualization=False))
            if self._host_all_scenes or build_cubes:
                # Off-cell shelf at y=3.0m, z=-1.05m so parked cubes/vessels rest motionless out of sight.
                self._scene.add_entity(self._gs.morphs.MJCF(file='''<mujoco><worldbody>
                    <geom type="box" size="1.5 1.5 .05" pos="0.5 3.0 -1.05" contype="1" conaffinity="1"/>
                    </worldbody></mujoco>''', visualization=False),
                    material=self._gs.materials.Rigid(needs_coup=False))
            self._wine = WineWorld(
                self._scene, self._gs, async_surface=show_viewer,
                sdf=sdf_settings,
                fluid={
                    **fluid_settings,
                    'particle_mm': particle_size * 1000.,
                    'dt_ms': fluid_dt * 1000.,
                    'substeps': fluid_substeps,
                    'mu': fluid_mu,
                    'xsph': fluid_xsph,
                    'rigid_every': fluid_rigid_every,
                },
            )
        # The offscreen camera is only needed when running without the native viewer (e.g. headless renders/tests).
        # Skipping it in native viewer mode avoids extra EGL/FBO allocation and per-step camera updates.
        if show_viewer and os.getenv("OPENARM_OFFSCREEN_CAMERA", "0") != "1":
            self._camera = None
            self.render_error = None
        else:
            try:
                self._camera = self._scene.add_camera(
                    res=camera_resolution,
                    pos=free_camera_position(),
                    lookat=list(CAMERA_LOOKAT),
                    fov=CAMERA_FOV,
                    GUI=False,
                )
                self.render_error = None
            except Exception as error:
                self._camera = None
                self.render_error = f'{type(error).__name__}: {str(error)[:200]}'
                print(f'No camera for this scene (rendering disabled): {self.render_error}', flush=True)
        self._scene.build()
        self._index()
        if self._wine:
            self._wine.capture_setup()
        # A constructed engine is already in the documented initial scene. The server builds exactly
        # one backend at startup, so without this the first task would begin from the model's zero
        # configuration instead of its keyframe, and the arm would sweep across the table.
        self.reset()

    # -- model indexing ----------------------------------------------------------

    def model_summary(self) -> dict:
        """What Genesis World built from the official MJCF.

        Genesis does not implement MJCF sites and reads no `active` flag, so it is worth being able
        to assert what it actually constructed instead of trusting the file that was handed to it.
        """
        entity = self._entity
        return {
            "engine": self.name,
            "links": len(entity.links),
            "joints": len(entity.joints),
            "degrees_of_freedom": int(entity.n_dofs),
            "positions": int(entity.n_qs),
            "equalities": int(self._scene.rigid_solver.n_equalities),
            "objects": sorted(self._object_qs),
        }

    def _index(self) -> None:
        entity = self._entity
        # Map by official joint names, rather than assuming the two loaders use the
        # same qpos ordering. Include the lifter and both fingers in every snapshot.
        official_indices, genesis_indices = [], []
        mujoco, model = self._meta._mujoco, self._meta.model
        for index in range(model.njnt):
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, index)
            # The scene's cube free joints are unnamed and do not belong to the
            # robot's kinematic chain. Their scratch poses are never evaluated.
            if name is None:
                continue
            joint = entity.get_joint(name)
            official_indices.extend(int(model.jnt_qposadr[index]) + np.arange(joint.n_qs))
            genesis_indices.extend(joint.qs_idx_local)
        self._kinematic_qpos_indices = np.asarray(official_indices, dtype=int)
        self._genesis_qpos_indices = np.asarray(genesis_indices, dtype=int)
        self._links = {
            name: entity.get_link(name)
            for name in (*self._cube_names, *EE_LINKS.values(), *self._site_parents())
        }
        if self._wine:
            self._links.update({"wine_bottle": self._wine.bottle.get_link("wine_bottle"),
                                "wine_glass": self._wine.glass.get_link("wine_glass")})
        self._update_active_objects()
        self._dofs = {
            side: np.array([entity.get_joint(name).dofs_idx_local[0] for name in ARM_JOINTS[side]])
            for side in ARM_JOINTS
        }
        # Joint limits and the PD position/velocity coefficients are model
        # constants. Reading them back for every motor command launches kernels.
        self._arm_limits = {}
        for side, dofs in self._dofs.items():
            lower, upper = entity.get_dofs_limit(dofs)
            self._arm_limits[side] = np.stack([lower.cpu().numpy(), upper.cpu().numpy()], axis=1).astype(float)
        self._gripper_dofs = {
            side: int(entity.get_joint(name).dofs_idx_local[0])
            for side, name in GRIPPER_JOINTS.items()
        }
        self._object_qs = {name: int(entity.get_joint(name).qs_idx_local[0]) for name in self._cube_names}
        self._link_names_by_index = {link.idx: link.name for link in entity.links}
        if self._wine:
            for item in (self._wine.bottle, self._wine.glass):
                self._link_names_by_index.update({link.idx: link.name for link in item.links})
        self._arm_links = {side: self._arm_descendants(side) for side in ARM_JOINTS}
        self._arm_link_indices = {
            side: np.array([link.idx_local for link in links])
            for side, links in self._arm_links.items()
        }
        self._act_biases = {
            side: tuple(
                tensor.cpu().numpy().astype(float) for tensor in entity.get_dofs_act_bias(self._dofs[side])[1:]
            )
            for side in ARM_JOINTS
        }
        self._act_gains = {side: entity.get_dofs_act_gain(dofs).cpu().numpy().astype(float)
                           for side, dofs in self._dofs.items()}
        self._gravity_dofs = np.concatenate(list(self._dofs.values()))
        self._gravity_bias1 = np.concatenate([self._act_biases[side][0] for side in ARM_JOINTS])
        self._gravity_bias2 = np.concatenate([self._act_biases[side][1] for side in ARM_JOINTS])
        self._gravity = self._scene.rigid_solver.get_gravity().cpu().numpy().astype(float).reshape(3)
        self._gravity_kinematics = OfficialGravityKinematics(self._meta.model)
        self._sim_step = 0
        self._state_epoch = 0
        self._last_vis_update = 0.0
        self._cached_qpos_epoch = -1
        self._cached_qpos = None
        self._base_keyframe_qpos = self._meta.keyframe_qpos
        self._gravity_torque_at_step = -GRAVITY_TORQUE_REFRESH_STEPS
        self._gravity_torque_values = {side: np.zeros(7) for side in ARM_JOINTS}
        self._gravity_bias_at_step = -GRAVITY_TORQUE_REFRESH_STEPS
        self._motion_response_speed = 1.

    def _update_active_objects(self) -> None:
        objects = list(self._cube_names if self._active_cubes else ())
        if self._wine and self._active_wine:
            objects.extend(("wine_bottle", "wine_glass"))
        self._objects = tuple(objects)

    def supports_scene_switch(self, profile: str) -> bool:
        """Whether switching to `profile` only requires placing/parking pre-built objects."""
        from backend.app.simulation import scenes as scene_registry
        if not scene_registry.is_valid(profile):
            return False
        needs = scene_registry.needs(profile)
        if 'cubes' in needs and not self._cube_names:
            return False
        if 'wine' in needs and self._wine is None:
            return False
        return True

    def switch_scene(
        self,
        profile: str,
        *,
        randomize: bool = False,
        seed: int | None = None,
        shuffle_sides: bool = True,
    ) -> None:
        """Switch active scene objects in-place without rebuilding Genesis."""
        from backend.app.simulation import scenes as scene_registry
        scene_registry.check(profile)
        if not self.supports_scene_switch(profile):
            raise ValueError(f"Scene {profile!r} requires entities not built in this Genesis world")
        needs = scene_registry.needs(profile)
        self.scene_profile = profile
        self._active_cubes = 'cubes' in needs
        self._active_wine = 'wine' in needs
        self._update_active_objects()
        self.reset(randomize=randomize, seed=seed, shuffle_sides=shuffle_sides)
        scene = getattr(self, '_scene', None)
        viewer = getattr(scene, 'viewer', None) if scene is not None else None
        if viewer is not None and hasattr(viewer, 'set_camera_pose'):
            try:
                if viewer.is_alive():
                    pos = (.78, 0., 1.75) if self._active_wine else NATIVE_CAMERA_POSITION
                    lookat = (.40, .07, 1.13) if self._active_wine else NATIVE_CAMERA_LOOKAT
                    viewer.set_camera_pose(pos=pos, lookat=lookat)
            except Exception:
                pass

    def _arm_descendants(self, side: str) -> list:
        """Every link carried by one arm, including the gripper, in link order."""
        entity = self._entity
        root = entity.get_joint(ARM_JOINTS[side][0]).link.parent_idx
        parents = {link.idx: link.parent_idx for link in entity.links}
        descendants = []
        for link in entity.links:
            ancestors = []
            index = link.idx
            while index in parents and index not in ancestors:
                ancestors.append(index)
                index = parents[index]
            if root in ancestors:
                descendants.append(link)
        return descendants

    def _site_parents(self) -> tuple[str, ...]:
        names = []
        for site in (*EE_SITES.values(), *(f"{zone}_site" for zone in ZONES)):
            parent = self._meta.site_frame(site)[0]
            if parent not in names:
                names.append(parent)
        return tuple(names)

    def _link_pose(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        link = self._links[name]
        return link.get_pos().cpu().numpy().astype(float), quat_to_mat(link.get_quat().cpu().numpy().astype(float))

    def _site_pose(self, site_name: str) -> tuple[np.ndarray, np.ndarray]:
        parent, local_position, local_quat = self._meta.site_frame(site_name)
        position, rotation = self._link_pose(parent)
        return compose_pose(position, rotation, local_position, local_quat)

    # -- lifecycle ---------------------------------------------------------------

    @property
    def timestep(self) -> float:
        return float(self._scene.dt)

    @property
    def sim_time(self) -> float:
        return float(self._scene.sim.cur_t)

    @property
    def object_names(self) -> tuple[str, ...]:
        return tuple(self._objects)

    def _spawn_qpos(self) -> np.ndarray:
        """Full qpos of the documented spawn pose: the official keyframe with the arm joints fixed.

        The arm joints come from `SPAWN_ARM_QPOS` so the spawn pose is an explicit project decision
        rather than an accidental reuse of the model keyframe; everything else in the qpos (the
        lifter, the gripper fingers, the cubes' free joints) keeps the model's own keyframe value.
        """
        return self._meta.qpos_with_arm_pose(SPAWN_ARM_QPOS)

    def reset(
        self,
        randomize: bool = False,
        object_positions: dict[str, np.ndarray] | None = None,
        seed: int | None = None,
        shuffle_sides: bool = True,
        fill_ml: float | None = None,
    ) -> None:
        """Restore the initial scene.

        `object_positions` overrides the documented placement of some objects. This is scene
        *setup*: it runs before a task starts, exactly like `randomize`; the skills themselves
        never write an object pose.
        """
        self._sim_step = 0
        self._state_epoch += 1
        self._gravity_torque_at_step = -GRAVITY_TORQUE_REFRESH_STEPS
        self._gravity_bias_at_step = -GRAVITY_TORQUE_REFRESH_STEPS
        entity = self._entity
        entity.set_qpos(self._spawn_qpos()[: entity.n_qs].astype(np.float32), zero_velocity=True)
        for joint_name, value in self._meta.keyframe_ctrl.items():
            dof = int(entity.get_joint(joint_name).dofs_idx_local[0])
            entity.control_dofs_position(np.array([value], dtype=np.float32), np.array([dof]))
        # The scene is now at the default setup. An interrupted/failed search
        # must not publish the previous layout's seed as the current admission.
        self.spawn_validation={'objects':{}}
        random_report=None
        if randomize and self._active_cubes and self._cube_names:
            from backend.app.simulation.openarm_v2.spawn import random_spawn_layout
            placements,random_report=random_spawn_layout(self,seed=seed,shuffle_sides=shuffle_sides)
        else:
            placements = initial_object_positions() if (self._active_cubes and self._cube_names) else {}
        if object_positions:
            placements = {
                **placements,
                **{name: np.asarray(position, float) for name, position in object_positions.items()},
            }
        from backend.app.simulation.openarm_v2.spawn import validate_spawn_positions
        self.spawn_validation = validate_spawn_positions(self, placements)
        if random_report:self.spawn_validation['randomization']=random_report['randomization']
        if self._wine and self._active_wine:
            from backend.app.simulation.genesis_backend.wine import BOTTLE_START
            self.spawn_validation['objects'].update(validate_spawn_positions(self, {'wine_bottle': BOTTLE_START})['objects'])
        for name, position in placements.items():
            qpos = np.array([*position, 1.0, 0.0, 0.0, 0.0], dtype=np.float32)
            entity.set_qpos(qpos, self._object_qs[name] + np.arange(7), zero_velocity=True)
        if not self._active_cubes:
            for idx, name in enumerate(self._cube_names):
                parked = np.array([0.30 + idx * 0.12, 3.0, -0.975, 1.0, 0.0, 0.0, 0.0], dtype=np.float32)
                entity.set_qpos(parked, self._object_qs[name] + np.arange(7), zero_velocity=True)
        for idx, (zone_name, (marker, default_pos)) in enumerate(getattr(self, "_zone_visuals", {}).items()):
            target_pos = default_pos if self._active_cubes else (0.30 + idx * 0.15, 3.0, -1.0)
            marker.set_pos(np.asarray(target_pos, dtype=np.float32))
        if self._wine:
            if self._active_wine:
                self._scene.sim._rigid_only = False
                self._wine.reset(fill_ml=fill_ml)
            else:
                self._wine.park()
                self._scene.sim._rigid_only = True
        self.refresh()

    def step(self, steps: int = 1) -> None:
        for _ in range(steps):
            if self._sim_step % GRAVITY_TORQUE_REFRESH_STEPS == 0:
                # A receiving arm must not let the donor sag while only it is moving.
                for side in ARM_JOINTS:
                    self.apply_gravity_compensation(side)
            self._scene.step()
            self._sim_step += 1
            self._state_epoch += 1
            if self.step_observer is not None:
                self.step_observer()

    def refresh_viewer(self) -> None:
        """Keep the macOS main-thread viewer responsive while no task is stepping physics."""
        try:
            viewer = self._scene.viewer
            if viewer is not None and viewer.is_alive():
                viewer.update(auto_refresh=True, force=False)
        except Exception:
            # A closed viewer should not prevent the command broker from reporting results.
            pass

    # -- observation -------------------------------------------------------------

    def frame(self) -> Frame:
        entity = self._entity
        wine_active = bool(self._wine and self._active_wine)
        return Frame(
            sim_time=float(self._scene.sim.cur_t),
            qpos=entity.get_qpos().cpu().numpy().astype(float).tolist(),
            objects={name: self._link_pose(name)[0].tolist() for name in self._objects},
            zones={name: self.zone_position(name).tolist() for name in (*ZONES, *(("wine_glass",) if wine_active else ()))},
            ee={side: self.ee_pose(side)[0].tolist() for side in EE_LINKS},
            grippers={
                side: float(entity.get_dofs_position(np.array([dof])).cpu().numpy()[0])
                for side, dof in self._gripper_dofs.items()
            },
            contacts=self.contact_names(),
            fluid=self._wine.measure() if wine_active else None,
            scene_profile=self.scene_profile,
        )

    def render(self, width: int = 720, height: int = 480) -> np.ndarray | None:
        try:
            image = np.asarray(self._camera.render(rgb=True)[0])
        except Exception:
            return None
        if image.shape[:2] != (height, width):
            # Genesis fixes a camera's resolution at build time, so other sizes are resized.
            from PIL import Image

            image = np.asarray(Image.fromarray(image).resize((width, height), Image.BILINEAR))
        return image

    def object_pose(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        return self._link_pose(name)

    def object_bounds(self, name: str) -> np.ndarray:
        if name in ZONES or name not in self._links:
            # Zone site parents are indexed links too, but have no collision geometry. Prefer the
            # model's site extent even when that parent is present; its AABB raises for missing geometry.
            from backend.app.simulation.openarm_v2.scene import zone_site_radius
            radius = zone_site_radius(name)
            if radius is None:
                raise KeyError(name)
            centre = self.zone_position(name)
            half = np.array([radius, radius, .001])
            return np.stack([centre - half, centre + half])
        return self._links[name].get_AABB().cpu().numpy().astype(float).reshape(2, 3)

    def object_footprint(self, name: str) -> np.ndarray:
        """Actual collision vertices, including the observed object's orientation, projected onto the desk."""
        vertices = self._links[name].get_verts().cpu().numpy().astype(float).reshape(-1, 3)
        return vertices[:, :2]

    def placement_region(self, name: str) -> dict:
        if name in ZONES:
            from backend.app.simulation.openarm_v2.scene import zone_site_radius
            radius = zone_site_radius(name)
            if radius is None:
                raise ValueError(f'Unmeasured zone radius: {name}')
            return {'kind': 'circle', 'centre': self.zone_position(name).tolist(), 'radius_m': radius}
        return super().placement_region(name)

    def zone_position(self, name: str) -> np.ndarray:
        if name == "wine_glass" and self._wine and self._active_wine:
            return self._wine.pose(self._wine.glass)[0] + [0., 0., .143]
        from backend.app.planning.task_program import TABLE_TARGETS
        if name in TABLE_TARGETS:
            return np.asarray(TABLE_TARGETS[name], float)
        return self._site_pose(f"{name}_site")[0]

    def fluid_state(self) -> dict:
        if self._wine is None or not self._active_wine:
            raise ValueError("Wine scene is required")
        return self._wine.measure()

    def close(self) -> None:
        if self._wine:
            self._wine.surface_renderer.close()
        self._scene.destroy()

    def object_linear_speed(self, name: str) -> float:
        return float(np.linalg.norm(self.object_velocity(name)))

    def object_velocity(self, name: str) -> np.ndarray:
        return self._links[name].get_vel().cpu().numpy().astype(float)

    def object_contact_links(self, name: str) -> list[str]:
        others = []
        for a, b in self._contact_link_pairs():
            left, right = self._link_names_by_index.get(a, ""), self._link_names_by_index.get(b, "")
            if name == left:
                others.append(right)
            elif name == right:
                others.append(left)
        return sorted(set(others))

    def contact_names(self) -> list[str]:
        return [
            "|".join(self._link_names_by_index.get(index, "link") for index in pair)
            for pair in self._contact_link_pairs()
        ]

    def object_contacts(self, object_name: str, side: str | None = None) -> list[str]:
        prefix = f"{side}_"
        contacts = []
        for left, right in self._contact_link_pairs():
            left_name = self._link_names_by_index.get(left, "")
            right_name = self._link_names_by_index.get(right, "")
            if object_name not in (left_name, right_name):
                continue
            other = right_name if left_name == object_name else left_name
            if "finger" in other and (side is None or prefix in other):
                contacts.append(f"{other}|{object_name}")
        return contacts

    def _contact_link_pairs(self) -> list[tuple[int, int]]:
        try:
            contacts = self._entity.get_contacts()
        except KeyError:
            # Genesis 1.4.4 raises KeyError("force") when there are zero active
            # contacts and the collider returns no force tensor. No contacts means
            # no pairs to report.
            return []
        link_a, link_b = contacts.get("link_a"), contacts.get("link_b")
        if link_a is None or link_b is None or len(link_a) == 0:
            return []
        return list(zip(link_a.cpu().numpy().astype(int).tolist(), link_b.cpu().numpy().astype(int).tolist()))

    # -- actuation ---------------------------------------------------------------

    def configure_motion_response(self, speed: float) -> None:
        if speed == self._motion_response_speed:
            return
        # Shortening the trajectory alone leaves ~300ms of endpoint settling.
        # Increase arm tracking stiffness and critically damp it from Genesis's
        # articulated inertia. Finger gains and every actuator force limit stay.
        inertia = np.diag(self._entity.get_mass_mat().cpu().numpy())
        damping, position_bias, gains = [], [], []
        for side, dofs in self._dofs.items():
            bias1, bias2 = self._act_biases[side]
            values = -bias2.copy()
            # Modest stiffness with inertia-based damping tracks faster without
            # demanding speed**2 torque and saturating the model's motors.
            stiffness_scale = max(1., speed)
            if speed != 1.:
                critical = 2.2 * np.sqrt(np.maximum(0., -bias1 * stiffness_scale * inertia[dofs]))
                values = np.maximum(values, critical)
            gains.append(self._act_gains[side] * stiffness_scale)
            position_bias.append(bias1 * stiffness_scale)
            damping.append(-values)
        self._gravity_bias1 = np.concatenate(position_bias)
        self._gravity_bias2 = np.concatenate(damping)
        self._entity.set_dofs_act_gain(np.concatenate(gains), self._gravity_dofs)
        self._gravity_bias_at_step = -GRAVITY_TORQUE_REFRESH_STEPS
        self._motion_response_speed = speed
        self.apply_gravity_compensation("left")

    def set_arm(self, side: str, targets: list[float] | np.ndarray,
                velocities: np.ndarray | None = None) -> None:
        values = np.clip(np.asarray(targets, dtype=float), *self.arm_limits(side).T)
        if velocities is None:
            self._entity.control_dofs_position(values.astype(np.float32), self._dofs[side])
        else:
            # Genesis's position+velocity PD follows a moving reference instead
            # of damping it toward rest at every interpolation sample. Model
            # position limits and actuator force limits remain.
            self._entity.control_dofs_position_velocity(
                values.astype(np.float32), np.asarray(velocities, dtype=np.float32), self._dofs[side])

    def arm_qpos(self, side: str) -> np.ndarray:
        return self._entity.get_dofs_position(self._dofs[side]).cpu().numpy().astype(float)

    def arm_kinematics(self, side: str) -> OfficialArmKinematics:
        return OfficialArmKinematics(self._meta.model, self._observed_model_qpos(), side)

    def plan_arm_pose(self, side: str, position, rotation=None, *, q_init=None) -> dict:
        """Plan a pose with the cell's own solve.

        The policy and the measurements behind it - an under-actuated arm is not asked for an attitude,
        the home posture is retried, other basins are searched - live in ``pose_planning.plan_pose``,
        which ``OpenArmV2Controller.solve_ik`` also plans through, so the cell answers "can this arm
        reach this pose" in one place rather than two.
        """
        from backend.app.simulation.openarm_v2.pose_planning import plan_pose
        return plan_pose(self, side, position, rotation, q_init=q_init, planner_grade=True)

    def launch_calibration(self):
        """The launch strokes this cell was measured to throw with (see ``definition``)."""
        return LAUNCH_STROKES_MEASURED

    def _observed_model_qpos(self) -> np.ndarray:
        if self._cached_qpos_epoch == self._state_epoch and self._cached_qpos is not None:
            return self._cached_qpos.copy()
        qpos = self._base_keyframe_qpos.copy()
        observed = self._entity.get_qpos().cpu().numpy()
        qpos[self._kinematic_qpos_indices] = observed[self._genesis_qpos_indices]
        self._cached_qpos = qpos
        self._cached_qpos_epoch = self._state_epoch
        return qpos.copy()

    def set_arm_qpos(self, side: str, targets: np.ndarray) -> None:
        limits = self.arm_limits(side)
        values = np.clip(np.asarray(targets, dtype=float), limits[:, 0], limits[:, 1])
        self._entity.set_dofs_position(
            values.astype(np.float32), self._dofs[side], zero_velocity=False
        )
        self._state_epoch += 1

    def arm_limits(self, side: str) -> np.ndarray:
        return self._arm_limits[side].copy()

    def kinematics(self) -> None:
        """No-op: Genesis refreshes forward kinematics inside `set_arm_qpos`."""

    def refresh(self) -> None:
        self._scene.rigid_solver.update_forward_pos()
        self._state_epoch += 1

    def ee_pose(self, side: str) -> tuple[np.ndarray, np.ndarray]:
        return self._site_pose(EE_SITES[side])

    def ee_jacobian(self, side: str) -> tuple[np.ndarray, np.ndarray]:
        parent, local_position, _ = self._meta.site_frame(EE_SITES[side])
        jacobian = self._entity.get_jacobian(
            self._links[parent], local_point=local_position.astype(np.float32)
        )
        jacobian = jacobian.cpu().numpy().astype(float)
        dofs = self._dofs[side]
        return jacobian[:3][:, dofs], jacobian[3:][:, dofs]

    def set_gripper(self, side: str, value: float) -> None:
        dof = self._gripper_dofs[side]
        lower, upper = self._entity.get_dofs_limit(np.array([dof]))
        self._entity.control_dofs_position(
            np.array([np.clip(value, float(lower[0]), float(upper[0]))], dtype=np.float32),
            np.array([dof]),
        )

    def gripper_position(self, side: str) -> float:
        return float(self._entity.get_dofs_position(np.array([self._gripper_dofs[side]])).cpu().item())

    def apply_gravity_compensation(self, side: str) -> None:
        """Feed the arm's gravity torque forward, the way the model description does.

        The constant bias term of Genesis's actuator model (`act_bias[0]`, the analogue of the
        model's `biasprm[0]`) is added to the position controller's force, so the arm holds a commanded pose
        to a few millimetres instead of `gravity_torque / kp` short of it, while the damping stays
        implicit in the solver. Only the arm's dofs are compensated: the cubes keep their gravity.
        """
        if self._gravity_bias_at_step + GRAVITY_TORQUE_REFRESH_STEPS > self._sim_step:
            return
        self._gravity_torque(side)
        # Both arms are compensated together, once per refresh interval. A moving
        # receiver must keep the donor supported, without duplicate bias writes.
        torques = np.concatenate([self._gravity_torque_values[arm] for arm in ARM_JOINTS])
        self._entity.set_dofs_act_bias(torques, self._gravity_bias1, self._gravity_bias2, self._gravity_dofs)
        self._gravity_bias_at_step = self._gravity_torque_at_step

    def _gravity_torque(self, side: str) -> np.ndarray:
        """Torque holding one arm's links against gravity.

        Recomputed every `GRAVITY_TORQUE_REFRESH_STEPS` steps: the load changes slowly compared to
        the PD response that absorbs the residual. Use the actual measured configuration.
        """
        if self._gravity_torque_at_step + GRAVITY_TORQUE_REFRESH_STEPS <= self._sim_step:
            self._refresh_gravity_torque()
        return self._gravity_torque_values[side]

    def _refresh_gravity_torque(self) -> None:
        # The official mass/COM geometry is identical on CPU and GPU. One actual
        # qpos snapshot replaces ~20 individual Genesis Jacobian kernel launches.
        self._gravity_torque_values = self._gravity_kinematics.evaluate(self._observed_model_qpos(), self._gravity)
        self._gravity_torque_at_step = self._sim_step
