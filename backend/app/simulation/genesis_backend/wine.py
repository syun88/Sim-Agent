"""CC0 hollow vessels and real SPH liquid in the same Genesis scene as OpenArm.

Only reset/setup writes vessel or particle poses. During a task the bottle moves
through finger contacts and liquid moves through Genesis's rigid/SPH coupling.
"""
from pathlib import Path
from functools import lru_cache
import os

import numpy as np
from scipy.spatial.transform import Rotation

ASSETS = Path(__file__).resolve().parents[4] / "assets" / "wine"
BOTTLE_START = np.array([.44, .29, 1.091])
GLASS_START = np.array([.62, .06, 1.006])
BOTTLE_MOUTH = np.array([0., 0., .125])
#: Particle size and the fluid timestep decide what the wine scene costs. Measured 2026-11-10: 2.5 mm
#: particles at dt=2 ms with 32 substeps made ordinary manipulation ~50x slower than the cube scene, which is
#: why `wine` and `mixed` were reported as unusable in practice. Coarser and fewer substeps are faster and
#: less accurate; the environment variables exist so that trade is made on purpose.
PARTICLE_SIZE = float(os.environ.get("OPENARM_WINE_PARTICLE_MM", "2.5")) / 1000.
# Small-scale resolved liquid coefficients; these are not calibrated wine data.
# Genesis's explicit viscosity acts in its acceleration equation. At this
# resolution mu=.003 requires a substep below 83.3 microseconds; the former
# 0.5ms substep was unstable. The current 62.5us substep also damps the dynamic
# vessel's pressure ringing, which a fixed-vessel-only diagnostic did not expose.
# These coefficients are not a calibrated material model of a particular wine.
LIQUID_MU = .0008
LIQUID_XSPH = float(os.environ.get("OPENARM_WINE_XSPH", "0.01"))
LIQUID_GAMMA = .00008
LIQUID_STIFFNESS = 420.
WINE_DT = float(os.environ.get("OPENARM_WINE_DT_MS", "2")) / 1000.
WINE_SUBSTEPS = int(os.environ.get("OPENARM_WINE_SUBSTEPS", "32"))
WINE_RIGID_EVERY = int(os.environ.get("OPENARM_WINE_RIGID_EVERY", "1"))
MAX_SPILL_ML = .1
PRESSURE_SOLVER = "WCSPH"
# This is the periodic neighbor-hash size, not the simulation boundary. Genesis
# still rejects candidates outside the support radius using their real positions.
# A 150^3 default grid cleared millions of empty slots for only 3,600 particles.
HASH_GRID_SIZE = (.16, .16, .16)

# Inner cavity profile of `wine_glass` (raw mesh coordinates scaled by 0.65 at runtime).
GLASS_INNER_PROFILE = np.array(
    [
        [.094, 0.], [.096, .016], [.102, .0232], [.116, .0338], [.130, .0392],
        [.163, .0402], [.179, .03744], [.195, .0332], [.220, .0292],
    ],
    dtype=float,
)
GLASS_SCALE = 0.65
BOTTLE_POUR_RESERVE_ML = 5.0


def _glass_cavity_cumulative_ml() -> tuple[float, float]:
    z = GLASS_INNER_PROFILE[:, 0] * GLASS_SCALE
    r = GLASS_INNER_PROFILE[:, 1] * GLASS_SCALE
    dz = np.diff(z)
    r1, r2 = r[:-1], r[1:]
    cum_ml = np.concatenate([[0.0], np.cumsum(np.pi * dz / 3.0 * (r1 * r1 + r1 * r2 + r2 * r2)) * 1e6])
    # Widest belly of the wine bowl gives ~37 mm freeboard below rim: comfortable, spill-free fill ceiling.
    widest_idx = int(np.argmax(r))
    return float(cum_ml[-1]), float(cum_ml[widest_idx])


GLASS_RIM_CAPACITY_ML, GLASS_COMFORTABLE_CAPACITY_ML = _glass_cavity_cumulative_ml()


def glass_capacity_metrics(glass_ml: float = 0.0, bottle_ml: float | None = None) -> dict[str, float]:
    out = {
        "glass_capacity_ml": round(GLASS_RIM_CAPACITY_ML, 2),
        "glass_comfortable_ml": round(GLASS_COMFORTABLE_CAPACITY_ML, 2),
        "glass_remaining_comfortable_ml": round(max(0.0, GLASS_COMFORTABLE_CAPACITY_ML - float(glass_ml)), 2),
    }
    if bottle_ml is not None:
        out["bottle_pourable_ml"] = round(max(0.0, float(bottle_ml) - BOTTLE_POUR_RESERVE_ML), 2)
    return out


@lru_cache(maxsize=1)
def _glass_shell_samples():
    import trimesh
    mesh = trimesh.load(ASSETS / "glass_collision.obj", force="mesh", process=False)
    return np.vstack((mesh.vertices, mesh.triangles_center))


def vessel_clearance(bottle_position, bottle_rotation, glass_position, glass_rotation):
    """Distance of glass shell samples from the bottle's physical contact proxies.

    Fixed/fixed objects do not produce rigid contacts in Genesis. Check this
    geometry explicitly so a fixed-vessel fluid diagnostic cannot silently pass
    with the neck inserted through the receiving wall.
    """
    b_rot = np.asarray(bottle_rotation)
    g_rot = np.asarray(glass_rotation)
    local = _glass_shell_samples() @ (g_rot.T @ b_rot) + (np.asarray(glass_position) - bottle_position) @ b_rot
    r_xy = np.hypot(local[:, 0], local[:, 1])
    z = local[:, 2]
    clearances = []
    for center_z, radius, half_height in ((-.0122, .02625, .0728), (.10995, .00875, .01505)):
        dx = r_xy - radius
        dz = np.abs(z - center_z) - half_height
        signed = np.hypot(np.maximum(dx, 0.), np.maximum(dz, 0.)) + np.minimum(np.maximum(dx, dz), 0.)
        clearances.append(float(signed.min()))
    return min(clearances)


def validate_fluid_timestep(particle_size, viscosity, substep_dt):
    # Genesis 1.4.4 SPHSolver.build derives this bound from its explicit
    # non-pressure viscosity force. Check it before constructing the viewer,
    # rather than losing the engine warning at logging_level='error'.
    stable_dt = .01 * (2. * particle_size) ** 2 / viscosity if viscosity else float("inf")
    if substep_dt > stable_dt * (1. + 1e-6):
        raise ValueError(f"SPH substep {substep_dt:g}s exceeds viscosity stability bound {stable_dt:g}s")
    return stable_dt


def inside_cavity(points, inner_z, inner_radius, margin):
    """Particle footprints overlapping a rotational cavity, with metric margin.

    Padding radius alone understates the margin on a sloping floor. Use distance
    to the actual r/z profile so contained particles near that floor are not
    reported as table spills when their centres lie within the SPH footprint.
    """
    rz = np.column_stack((np.linalg.norm(points[:, :2], axis=1), points[:, 2]))
    inside = ((rz[:, 0] <= np.interp(rz[:, 1], inner_z, inner_radius))
              & (rz[:, 1] >= inner_z[0]) & (rz[:, 1] <= inner_z[-1]))
    boundary = np.column_stack((inner_radius, inner_z))
    boundary = np.vstack((boundary, [0., inner_z[-1]], boundary[0]))
    start, segment = boundary[:-1], np.diff(boundary, axis=0)
    delta = rz[:, None, :] - start
    fraction = np.clip((delta * segment).sum(axis=2) / np.maximum((segment * segment).sum(axis=1), 1e-20), 0., 1.)
    distance_squared = ((delta - fraction[:, :, None] * segment) ** 2).sum(axis=2).min(axis=1)
    return inside | (distance_squared <= margin ** 2)


def vessel_xml(name: str, fixed: bool) -> str:
    bottle = name == "wine_bottle"
    kind = "bottle" if bottle else "glass"
    rgba = ".20 .39 .24 .24" if bottle else ".72 .88 .94 .26"
    visuals = ["bottle_open"] if bottle else ["glass_base", "glass_stem", "glass_bowl"]
    visual_assets = "".join(f'<mesh name="{part}" file="{ASSETS / (part + ".obj")}"/>' for part in visuals)
    visual_geoms = "".join(f'<geom group="1" type="mesh" mesh="{part}" contype="0" conaffinity="0" mass="0" rgba="{rgba}"/>'
                           for part in visuals)
    # Genesis renders MJCF groups 0-2, including collision geoms with alpha=0.
    # Keep physical proxies/SDF shells in group 3 to avoid overlapping surfaces.
    contact = '''<geom name="body_contact" group="3" type="cylinder" pos="0 0 -.0122" size=".02625 .0728"
        mass=".112" friction="1.2 .02 .002" rgba="0 0 0 0"/>
        <geom name="neck_contact" group="3" type="cylinder" pos="0 0 .10995" size=".00875 .01505"
        mass=".008" friction="1.2 .02 .002" rgba="0 0 0 0"/>''' if bottle else ""
    return f'''<mujoco model="{name}"><compiler angle="radian"/>
      <asset>{visual_assets}
      <mesh name="shell" file="{ASSETS / (kind + '_collision.obj')}"/></asset>
      <worldbody><body name="{name}" pos="0 0 0">
      {'' if fixed else '<freejoint/>'}
      {visual_geoms}
      {contact}
      <geom group="3" type="mesh" mesh="shell" mass="{0. if bottle else .08}"
        contype="{1073741824 if bottle else 1}" conaffinity="{0 if bottle else 1}"
        friction="1.2 .02 .002" rgba="0 0 0 0"/>
      </body></worldbody></mujoco>'''


#: Fluid-coupling SDF resolution for the vessel shells. Defaults are the official cell's; the environment
#: variables exist so the build cost can be traded against pour accuracy on purpose rather than by surprise.
SDF_CELL_M = float(os.environ.get("OPENARM_WINE_SDF_CELL_MM", "0.4")) / 1000.
SDF_MIN_RES = int(os.environ.get("OPENARM_WINE_SDF_MIN_RES", "128"))
SDF_MAX_RES = int(os.environ.get("OPENARM_WINE_SDF_MAX_RES", "512"))


class WineWorld:
    #: Defaults are the official cell's constants, as class attributes so an instance built without __init__ (tests do
    #: this to exercise the volume arithmetic) still has them.
    bottle_start = BOTTLE_START
    glass_start = GLASS_START

    def __init__(self, scene, gs, *, fixed_bottle=False, async_surface=True,
                 bottle_position=None, glass_position=None, sdf=None, fluid=None,
                 initial_fill_ml=None):
        # The vessel positions are the official cell's constants by default. An imported arm has its own table height
        # and its own reach, so the caller may place them: measured 2026-10-27, the official bottle sits 0.69 m from a
        # 0.3 m arm and every approach posture is rejected for want of reach, not for want of a fluid model.
        self.bottle_start = np.asarray(BOTTLE_START if bottle_position is None else bottle_position, float)
        self.glass_start = np.asarray(GLASS_START if glass_position is None else glass_position, float)
        self.scene = scene
        # Per-scene fluid settings override the module defaults (which come from the environment).
        settings = dict(fluid or {})
        self.particle_size = float(settings.get('particle_mm', PARTICLE_SIZE * 1000.)) / 1000.
        self.substeps = int(settings.get('substeps', WINE_SUBSTEPS))
        self.timestep = float(settings.get('dt_ms', WINE_DT * 1000.)) / 1000.
        self.liquid_mu = float(settings.get('mu', LIQUID_MU))
        self.liquid_xsph = float(settings.get('xsph', LIQUID_XSPH))
        self.rigid_every = max(1, int(settings.get('rigid_every', WINE_RIGID_EVERY)))
        validate_fluid_timestep(self.particle_size, self.liquid_mu, self.timestep / max(1, self.substeps))
        self.solver = "SPH"
        # The fluid-solid coupling SDF is the single most expensive thing this project builds: measured
        # 2026-11-10, the defaults below produced a 696 MB cache file per shell and a build that had not
        # finished after fifteen minutes at ~350% CPU, which is why the `wine` and `mixed` scenes were not
        # selectable. The resolution is therefore a measurement knob, not a constant: coarser is faster and
        # less accurate for the liquid, and which of those matters is a question to be answered by pouring.
        settings = dict(sdf or {})
        cell_mm = float(os.environ["OPENARM_WINE_SDF_CELL_MM"]) if "OPENARM_WINE_SDF_CELL_MM" in os.environ else float(settings.get('cell_mm', SDF_CELL_M * 1000.))
        min_res = int(os.environ["OPENARM_WINE_SDF_MIN_RES"]) if "OPENARM_WINE_SDF_MIN_RES" in os.environ else int(settings.get('min_res', SDF_MIN_RES))
        max_res = int(os.environ["OPENARM_WINE_SDF_MAX_RES"]) if "OPENARM_WINE_SDF_MAX_RES" in os.environ else int(settings.get('max_res', SDF_MAX_RES))
        material = gs.materials.Rigid(
            needs_coup=True, coup_friction=.08, coup_softness=.0003,
            sdf_cell_size=cell_mm / 1000.,
            sdf_min_res=min_res,
            sdf_max_res=max_res)
        self.bottle = scene.add_entity(gs.morphs.MJCF(file=vessel_xml("wine_bottle", fixed_bottle), pos=tuple(self.bottle_start),
                                                    convexify=False, watertighten=None), material=material,
                                      surface=gs.surfaces.Default(vis_mode="visual", roughness=.08, double_sided=False))
        # One physical bottle, with convex grip/support contacts and a hollow SDF
        # for fluid. The contact proxies must not turn the liquid cavity solid.
        for geom in self.bottle.geoms:
            if geom.type != gs.GEOM_TYPE.MESH:
                geom._needs_coup = False
        self.glass = scene.add_entity(gs.morphs.MJCF(file=vessel_xml("wine_glass", True), pos=tuple(self.glass_start),
                                                   convexify=False, watertighten=None),
                                      material=material.model_copy(update={"coup_friction": .65}),
                                      surface=gs.surfaces.Default(vis_mode="visual", roughness=.06, double_sided=False))
        use_recon_surface = os.environ.get("OPENARM_WINE_SURFACE", "particle").strip().lower() == "recon"
        fill_env = os.environ.get("OPENARM_WINE_FILL_ML", "").strip()
        req_fill_ml = (
            float(initial_fill_ml)
            if initial_fill_ml is not None
            else (float(fill_env) if fill_env else None)
        )
        # Inner cylinder radius=21 mm, usable height up to 118 mm (~120 mL at 0.8x SPH rest density).
        # Default (None) preserves the canonical 40 mm cylinder (~42.26 mL).
        cyl_radius = 0.021
        if req_fill_ml is not None and np.isfinite(req_fill_ml):
            # Empirically calibrated against Genesis regular-grid SPH rest volume (40 mm -> 42.26 mL).
            cyl_height = float(np.clip(req_fill_ml * (0.040 / 42.26), 0.015, 0.116))
        else:
            cyl_height = 0.040
        self.initial_fill_height_m = cyl_height
        self.liquid = scene.add_entity(
            gs.morphs.Cylinder(
                pos=tuple(self.bottle_start + [0, 0, -.085 + .012 + 0.5 * cyl_height]),
                radius=cyl_radius,
                height=cyl_height,
            ),
            material=gs.materials.SPH.Liquid(rho=990., mu=self.liquid_mu, gamma=LIQUID_GAMMA,
                                              stiffness=LIQUID_STIFFNESS, sampler="regular"),
            surface=gs.surfaces.Default(
                color=(.55, .020, .055, .92) if not use_recon_surface else (.46, .012, .036, 1.0),
                roughness=.04,
                vis_mode="recon" if use_recon_surface else "particle",
            ), name="red_wine")
        if use_recon_surface:
            from .fluid_surface import LiquidSurfaceRenderer
            self.surface_renderer = LiquidSurfaceRenderer(scene, self.liquid, asynchronous=async_surface)
        else:
            class _NoopSurfaceRenderer:
                reconstruction_seconds = 0.0
                def reset(self): pass
                def close(self): pass
            self.surface_renderer = _NoopSurfaceRenderer()
        self.initial_particles = None
        self.ml_per_particle = 0.

    def optimize_coupling(self):
        """Install scene-local Quadrants fast-paths for SPH/rigid coupling, WCSPH+XSPH, and multi-rate rigid stepping.

        - Replaces periodic SpatialHasher + per-substep particle reordering with a 16^3 bitwise SpatialHasher
          and displacement-gated Verlet neighbor list (reordered once per step, copied back once per step).
        - Fuses EOS density/pressure evaluation and non-pressure + pressure + XSPH velocity smoothing into two
          neighbor-list kernels, eliminating per-substep pressure passes and redundant particle-info loads.
        - Accelerates coupler.sph_rigid via per-geom bounding-sphere culling, coarse 4^3 SDF lower-bound skipping,
          single-transform pos_sdf reuse for normal lookup, and static fixed/plane branching.
        - Runs RigidSolver at a coarser multi-rate cadence (rigid_every SPH substeps) with linear/angular pose
          extrapolation on intermediate SPH substeps and impulse-conserving force averaging.
        """
        if os.environ.get("OPENARM_WINE_FAST_COUPLING", "1").strip().lower() in {"0", "false", "no", "off"}:
            self._fast_stats = {"installed": False, "disabled_by_env": True}
            return
        scene = self.scene
        sph = getattr(scene, "sph_solver", None)
        sim = getattr(scene, "sim", None)
        coupler = getattr(sim, "_coupler", None) if sim is not None else None
        if sph is None or coupler is None or not getattr(sph, "is_active", False):
            return
        if getattr(sph, "_openarm_fast_installed", False):
            return

        import contextlib
        import types
        import genesis as gs
        import quadrants as qd
        import genesis.utils.array_class as array_class
        import genesis.utils.geom as gu
        import genesis.utils.sdf as sdf_mod
        import genesis.engine.simulator as sim_mod
        RATE_CHECK_ERRNO = int(getattr(sim_mod, "RATE_CHECK_ERRNO", 0) or 0)

        substeps = int(getattr(sim, "_substeps", self.substeps))
        eff_rigid_every = self.rigid_every if (self.rigid_every > 1 and substeps % self.rigid_every == 0) else 1
        self._eff_rigid_every = eff_rigid_every
        self._sph_substep_dt = float(getattr(sim, "_substep_dt", self.timestep / max(1, substeps)))
        self._rigid_substep_dt = float(eff_rigid_every * self._sph_substep_dt)

        rs = getattr(coupler, "rigid_solver", None)
        if rs is not None and eff_rigid_every > 1 and hasattr(rs, "rigid_info"):
            rs.rigid_info.substep_dt[None] = self._rigid_substep_dt

        can_fast_wcsph = (
            getattr(sph, "_pressure_solver", None) == "WCSPH"
            and getattr(sph, "_B", 0) == 1
            and len(getattr(sph, "_ffs", ())) == 0
            and int(getattr(sph, "_n_particles", 0)) > 0
        )

        if can_fast_wcsph:
            n_p = int(sph._n_particles)
            VSH_DIM = 16
            VSH_MASK = 15
            VSH_SLOTS = VSH_DIM * VSH_DIM * VSH_DIM
            MAX_NBR = 128

            h = float(sph._support_radius)
            h_sq = h * h
            inv_h = 1.0 / h
            k_norm = 8.0 / np.pi * (inv_h * inv_h * inv_h)
            k_grad = 6.0 * k_norm * inv_h * inv_h
            psize = float(sph._particle_size)
            q_psize = psize * inv_h
            if q_psize <= 0.5:
                w_psize = k_norm * (6.0 * q_psize * q_psize * q_psize - 6.0 * q_psize * q_psize + 1.0)
            else:
                omq_p = 1.0 - q_psize
                w_psize = 2.0 * k_norm * (omq_p * omq_p * omq_p)
            pv = float(sph._particle_volume)
            base_den = pv * k_norm
            visc_eps = 0.01 * h_sq
            xsph_coef = float(self.liquid_xsph)
            sph_dt = float(self._sph_substep_dt)

            h_skin = 1.28 * h
            h_skin_sq = h_skin * h_skin
            skin_margin = h_skin - h
            rebuild_disp_sq = (0.5 * skin_margin) ** 2
            inv_cell = 1.0 / h_skin

            sph._vsh_slot_size = qd.field(gs.qd_int, shape=(VSH_SLOTS,))
            sph._vsh_slot_start = qd.field(gs.qd_int, shape=(VSH_SLOTS,))
            sph._vsh_cell_p = qd.field(gs.qd_int, shape=(n_p,))
            sph._vsh_nbr_cnt = qd.field(gs.qd_int, shape=(n_p,))
            sph._vsh_nbr_idx = qd.field(gs.qd_int, shape=(n_p, MAX_NBR))
            sph._vsh_ref_pos = qd.Vector.field(3, dtype=gs.qd_float, shape=(n_p,))
            sph._vsh_needs_rebuild = qd.field(gs.qd_int, shape=(1,))
            sph._vsh_overflow = qd.field(gs.qd_int, shape=(1,))
            vsh_state = {"dirty": True, "rebuilds_since_reorder": 0}
            self._vsh_state = vsh_state

            for setter_name in ("set_particles_pos", "set_particles_vel", "set_particles_active"):
                orig_setter = getattr(self.liquid, setter_name, None)
                if callable(orig_setter):
                    def _make_dirty_setter(fn):
                        def _wrapped(*args, **kwargs):
                            vsh_state["dirty"] = True
                            return fn(*args, **kwargs)
                        return _wrapped
                    setattr(self.liquid, setter_name, _make_dirty_setter(orig_setter))

            info_np = sph.particles_info.to_numpy()
            uniform_keys = ("rho", "mass", "stiffness", "exponent", "mu", "gamma")
            is_uniform = all(np.all(info_np[key] == info_np[key][0]) for key in uniform_keys)
            u_rho0 = float(info_np["rho"][0]) if is_uniform else 0.0
            u_mass = float(info_np["mass"][0]) if is_uniform else 0.0
            u_stiff = float(info_np["stiffness"][0]) if is_uniform else 0.0
            u_expnt = float(info_np["exponent"][0]) if is_uniform else 0.0
            u_mu = float(info_np["mu"][0]) if is_uniform else 0.0
            u_gamma = float(info_np["gamma"][0]) if is_uniform else 0.0
            u_visc_k = 10.0 * u_mu * u_mass
            u_pres_k = -u_rho0 * pv
            u_gamma_over_m = (u_gamma / max(1e-20, u_mass)) if is_uniform else 0.0

            @qd.func
            def _vsh_slot(gx: qd.i32, gy: qd.i32, gz: qd.i32) -> qd.i32:
                return ((gx & VSH_MASK) << 8) | ((gy & VSH_MASK) << 4) | (gz & VSH_MASK)

            @qd.kernel
            def _vsh_reorder_and_build_nbr(self_s: qd.template()):
                self_s._vsh_slot_size.fill(0)
                self_s._vsh_overflow[0] = 0
                self_s._vsh_needs_rebuild[0] = 0
                self_s.particles_ng_reordered.active.fill(False)

                for i_p in range(n_p):
                    if self_s.particles_ng[i_p, 0].active:
                        pos_i = self_s.particles[i_p, 0].pos
                        gx = qd.floor(pos_i[0] * inv_cell, gs.qd_int)
                        gy = qd.floor(pos_i[1] * inv_cell, gs.qd_int)
                        gz = qd.floor(pos_i[2] * inv_cell, gs.qd_int)
                        qd.atomic_add(self_s._vsh_slot_size[_vsh_slot(gx, gy, gz)], 1)

                for _ in range(1):
                    cur = gs.qd_int(0)
                    for i_s in range(VSH_SLOTS):
                        cnt_s = self_s._vsh_slot_size[i_s]
                        self_s._vsh_slot_start[i_s] = cur
                        cur += cnt_s

                for i_p in range(n_p):
                    if self_s.particles_ng[i_p, 0].active:
                        pos_i = self_s.particles[i_p, 0].pos
                        gx = qd.floor(pos_i[0] * inv_cell, gs.qd_int)
                        gy = qd.floor(pos_i[1] * inv_cell, gs.qd_int)
                        gz = qd.floor(pos_i[2] * inv_cell, gs.qd_int)
                        r_idx = qd.atomic_add(self_s._vsh_slot_start[_vsh_slot(gx, gy, gz)], 1)
                        self_s.particles_ng[i_p, 0].reordered_idx = r_idx
                        self_s.particles_reordered[r_idx, 0].pos = pos_i
                        self_s.particles_reordered[r_idx, 0].vel = self_s.particles[i_p, 0].vel
                        if qd.static(not is_uniform):
                            self_s.particles_info_reordered[r_idx, 0] = self_s.particles_info[i_p]
                        self_s.particles_ng_reordered[r_idx, 0].active = True
                        self_s._vsh_cell_p[r_idx] = r_idx

                for i_s in range(VSH_SLOTS):
                    self_s._vsh_slot_start[i_s] -= self_s._vsh_slot_size[i_s]

                for i_p in range(n_p):
                    if self_s.particles_ng_reordered[i_p, 0].active:
                        pos_i = self_s.particles_reordered[i_p, 0].pos
                        self_s._vsh_ref_pos[i_p] = pos_i
                        bx = qd.floor(pos_i[0] * inv_cell, gs.qd_int)
                        by = qd.floor(pos_i[1] * inv_cell, gs.qd_int)
                        bz = qd.floor(pos_i[2] * inv_cell, gs.qd_int)
                        cnt = gs.qd_int(0)
                        for ox, oy, oz in qd.ndrange((-1, 2), (-1, 2), (-1, 2)):
                            slot_idx = _vsh_slot(bx + ox, by + oy, bz + oz)
                            sz = self_s._vsh_slot_size[slot_idx]
                            if sz > 0:
                                start = self_s._vsh_slot_start[slot_idx]
                                end = start + sz
                                for j_p in range(start, end):
                                    if i_p != j_p:
                                        d_sq = (pos_i - self_s.particles_reordered[j_p, 0].pos).norm_sqr()
                                        if d_sq < h_skin_sq:
                                            if cnt < MAX_NBR:
                                                self_s._vsh_nbr_idx[i_p, cnt] = j_p
                                                cnt += 1
                                            else:
                                                self_s._vsh_overflow[0] = 1
                        self_s._vsh_nbr_cnt[i_p] = cnt

            @qd.kernel
            def _vsh_build_nbr_inplace(self_s: qd.template()):
                self_s._vsh_slot_size.fill(0)
                self_s._vsh_overflow[0] = 0
                self_s._vsh_needs_rebuild[0] = 0

                for i_p in range(n_p):
                    if self_s.particles_ng_reordered[i_p, 0].active:
                        pos_i = self_s.particles_reordered[i_p, 0].pos
                        gx = qd.floor(pos_i[0] * inv_cell, gs.qd_int)
                        gy = qd.floor(pos_i[1] * inv_cell, gs.qd_int)
                        gz = qd.floor(pos_i[2] * inv_cell, gs.qd_int)
                        qd.atomic_add(self_s._vsh_slot_size[_vsh_slot(gx, gy, gz)], 1)

                for _ in range(1):
                    cur = gs.qd_int(0)
                    for i_s in range(VSH_SLOTS):
                        cnt_s = self_s._vsh_slot_size[i_s]
                        self_s._vsh_slot_start[i_s] = cur
                        cur += cnt_s

                for i_p in range(n_p):
                    if self_s.particles_ng_reordered[i_p, 0].active:
                        pos_i = self_s.particles_reordered[i_p, 0].pos
                        gx = qd.floor(pos_i[0] * inv_cell, gs.qd_int)
                        gy = qd.floor(pos_i[1] * inv_cell, gs.qd_int)
                        gz = qd.floor(pos_i[2] * inv_cell, gs.qd_int)
                        h_pos = qd.atomic_add(self_s._vsh_slot_start[_vsh_slot(gx, gy, gz)], 1)
                        self_s._vsh_cell_p[h_pos] = i_p

                for i_s in range(VSH_SLOTS):
                    self_s._vsh_slot_start[i_s] -= self_s._vsh_slot_size[i_s]

                for i_p in range(n_p):
                    if self_s.particles_ng_reordered[i_p, 0].active:
                        pos_i = self_s.particles_reordered[i_p, 0].pos
                        self_s._vsh_ref_pos[i_p] = pos_i
                        bx = qd.floor(pos_i[0] * inv_cell, gs.qd_int)
                        by = qd.floor(pos_i[1] * inv_cell, gs.qd_int)
                        bz = qd.floor(pos_i[2] * inv_cell, gs.qd_int)
                        cnt = gs.qd_int(0)
                        for ox, oy, oz in qd.ndrange((-1, 2), (-1, 2), (-1, 2)):
                            slot_idx = _vsh_slot(bx + ox, by + oy, bz + oz)
                            sz = self_s._vsh_slot_size[slot_idx]
                            if sz > 0:
                                start = self_s._vsh_slot_start[slot_idx]
                                end = start + sz
                                for idx in range(start, end):
                                    j_p = self_s._vsh_cell_p[idx]
                                    if i_p != j_p:
                                        d_sq = (pos_i - self_s.particles_reordered[j_p, 0].pos).norm_sqr()
                                        if d_sq < h_skin_sq:
                                            if cnt < MAX_NBR:
                                                self_s._vsh_nbr_idx[i_p, cnt] = j_p
                                                cnt += 1
                                            else:
                                                self_s._vsh_overflow[0] = 1
                        self_s._vsh_nbr_cnt[i_p] = cnt

            @qd.kernel
            def _fast_copy_to_particles(self_s: qd.template()):
                for i_p in range(n_p):
                    if self_s.particles_ng[i_p, 0].active:
                        r_idx = self_s.particles_ng[i_p, 0].reordered_idx
                        self_s.particles[i_p, 0].pos = self_s.particles_reordered[r_idx, 0].pos
                        self_s.particles[i_p, 0].vel = self_s.particles_reordered[r_idx, 0].vel

            @qd.func
            def _cubic_w(dist: gs.qd_float) -> gs.qd_float:
                q = dist * inv_h
                w = gs.qd_float(0.0)
                if q <= 0.5:
                    q2 = q * q
                    w = k_norm * (6.0 * q2 * q - 6.0 * q2 + 1.0)
                else:
                    omq = 1.0 - q
                    w = 2.0 * k_norm * (omq * omq * omq)
                return w

            @qd.kernel
            def _fast_compute_rho_p(self_s: qd.template()):
                overflow = self_s._vsh_overflow[0]
                for i_p in range(n_p):
                    if self_s.particles_ng_reordered[i_p, 0].active:
                        pos_i = self_s.particles_reordered[i_p, 0].pos
                        den = gs.qd_float(0.0)
                        if overflow == 0:
                            cnt = self_s._vsh_nbr_cnt[i_p]
                            for k_n in range(cnt):
                                j_p = self_s._vsh_nbr_idx[i_p, k_n]
                                d_sq = (pos_i - self_s.particles_reordered[j_p, 0].pos).norm_sqr()
                                if d_sq < h_sq:
                                    den += _cubic_w(qd.sqrt(d_sq))
                        else:
                            ref_i = self_s._vsh_ref_pos[i_p]
                            bx = qd.floor(ref_i[0] * inv_cell, gs.qd_int)
                            by = qd.floor(ref_i[1] * inv_cell, gs.qd_int)
                            bz = qd.floor(ref_i[2] * inv_cell, gs.qd_int)
                            for ox, oy, oz in qd.ndrange((-1, 2), (-1, 2), (-1, 2)):
                                slot_idx = _vsh_slot(bx + ox, by + oy, bz + oz)
                                sz = self_s._vsh_slot_size[slot_idx]
                                if sz > 0:
                                    start = self_s._vsh_slot_start[slot_idx]
                                    end = start + sz
                                    for idx in range(start, end):
                                        j_p = self_s._vsh_cell_p[idx]
                                        if i_p != j_p:
                                            d_sq = (pos_i - self_s.particles_reordered[j_p, 0].pos).norm_sqr()
                                            if d_sq < h_sq:
                                                den += _cubic_w(qd.sqrt(d_sq))
                        rho0 = u_rho0 if qd.static(is_uniform) else self_s.particles_info_reordered[i_p, 0].rho
                        stiff = u_stiff if qd.static(is_uniform) else self_s.particles_info_reordered[i_p, 0].stiffness
                        expnt = u_expnt if qd.static(is_uniform) else self_s.particles_info_reordered[i_p, 0].exponent
                        rho = qd.max((base_den + pv * den) * rho0, rho0)
                        inv_rho = 1.0 / rho
                        p_val = stiff * (qd.pow(rho / rho0, expnt) - 1.0)
                        self_s.particles_reordered[i_p, 0].rho = rho
                        self_s.particles_reordered[i_p, 0].p = p_val
                        # Reuse WCSPH-unused fields to cache dp = p / rho^2 and 1 / rho for neighbor loops
                        self_s.particles_reordered[i_p, 0].drho = p_val * (inv_rho * inv_rho)
                        self_s.particles_reordered[i_p, 0].dfsph_factor = inv_rho

            @qd.func
            def _pair_force(
                pos_i: gs.qd_vec3,
                vel_i: gs.qd_vec3,
                rho_i: gs.qd_float,
                dp_i: gs.qd_float,
                mu_i: gs.qd_float,
                gamma_over_m: gs.qd_float,
                j_p: qd.i32,
                self_s: qd.template(),
            ):
                acc_delta = qd.Vector.zero(gs.qd_float, 3)
                xsph_delta = qd.Vector.zero(gs.qd_float, 3)
                d_ij = pos_i - self_s.particles_reordered[j_p, 0].pos
                d_sq = d_ij.norm_sqr()
                if d_sq < h_sq:
                    dist = qd.sqrt(d_sq)
                    q = dist * inv_h
                    vel_j = self_s.particles_reordered[j_p, 0].vel
                    inv_rho_j = self_s.particles_reordered[j_p, 0].dfsph_factor
                    if qd.static(xsph_coef > 0.0):
                        rho_j = self_s.particles_reordered[j_p, 0].rho
                        mass_j_x = u_mass if qd.static(is_uniform) else self_s.particles_info_reordered[j_p, 0].mass
                        xsph_delta = (mass_j_x / (0.5 * (rho_i + rho_j))) * _cubic_w(dist) * (vel_j - vel_i)

                    if qd.static(is_uniform):
                        if dist > 1e-5:
                            coeff = gs.qd_float(0.0)
                            w_eff = w_psize
                            if q <= 0.5:
                                coeff = k_grad * (3.0 * q - 2.0)
                                if q > q_psize:
                                    q2 = q * q
                                    w_eff = k_norm * (6.0 * q2 * q - 6.0 * q2 + 1.0)
                            else:
                                omq = 1.0 - q
                                omq2 = omq * omq
                                coeff = -k_grad * omq2 / q
                                if q > q_psize:
                                    w_eff = 2.0 * k_norm * omq2 * omq
                            v_ij = (vel_i - vel_j).dot(d_ij)
                            dp_j = self_s.particles_reordered[j_p, 0].drho
                            scalar = (
                                u_visc_k * inv_rho_j * v_ij / (d_sq + visc_eps)
                                + u_pres_k * (dp_i + dp_j)
                            ) * coeff - u_gamma * w_eff
                            acc_delta = scalar * d_ij
                        else:
                            acc_delta = (-u_gamma * w_psize) * d_ij
                    else:
                        mass_j = self_s.particles_info_reordered[j_p, 0].mass
                        rho0_j = self_s.particles_info_reordered[j_p, 0].rho
                        eff_dist = dist if dist > psize else psize
                        if eff_dist <= h:
                            acc_delta -= gamma_over_m * mass_j * d_ij * _cubic_w(eff_dist)
                        if dist > 1e-5:
                            coeff = gs.qd_float(0.0)
                            if q <= 0.5:
                                coeff = k_grad * (3.0 * q - 2.0)
                            else:
                                omq = 1.0 - q
                                coeff = -k_grad * (omq * omq) / q
                            v_ij = (vel_i - vel_j).dot(d_ij)
                            visc_term = 10.0 * mu_i * (mass_j * inv_rho_j) * v_ij / (d_sq + visc_eps) * coeff
                            dp_j = self_s.particles_reordered[j_p, 0].drho
                            pres_term = -rho0_j * pv * (dp_i + dp_j) * coeff
                            acc_delta += (visc_term + pres_term) * d_ij

                return acc_delta, xsph_delta

            @qd.kernel
            def _fast_compute_forces_fused(self_s: qd.template()):
                overflow = self_s._vsh_overflow[0]
                for i_p in range(n_p):
                    if self_s.particles_ng_reordered[i_p, 0].active:
                        acc = self_s._gravity[0]
                        dv_xsph = qd.Vector.zero(gs.qd_float, 3)
                        pos_i = self_s.particles_reordered[i_p, 0].pos
                        vel_i = self_s.particles_reordered[i_p, 0].vel
                        rho_i = self_s.particles_reordered[i_p, 0].rho
                        dp_i = self_s.particles_reordered[i_p, 0].drho
                        mu_i = u_mu if qd.static(is_uniform) else self_s.particles_info_reordered[i_p, 0].mu
                        gamma_over_m = (
                            u_gamma_over_m
                            if qd.static(is_uniform)
                            else (self_s.particles_info_reordered[i_p, 0].gamma / self_s.particles_info_reordered[i_p, 0].mass)
                        )
                        if overflow == 0:
                            cnt = self_s._vsh_nbr_cnt[i_p]
                            for k_n in range(cnt):
                                j_p = self_s._vsh_nbr_idx[i_p, k_n]
                                da, dx = _pair_force(
                                    pos_i, vel_i, rho_i, dp_i, mu_i, gamma_over_m, j_p, self_s
                                )
                                acc += da
                                if qd.static(xsph_coef > 0.0):
                                    dv_xsph += dx
                        else:
                            ref_i = self_s._vsh_ref_pos[i_p]
                            bx = qd.floor(ref_i[0] * inv_cell, gs.qd_int)
                            by = qd.floor(ref_i[1] * inv_cell, gs.qd_int)
                            bz = qd.floor(ref_i[2] * inv_cell, gs.qd_int)
                            for ox, oy, oz in qd.ndrange((-1, 2), (-1, 2), (-1, 2)):
                                slot_idx = _vsh_slot(bx + ox, by + oy, bz + oz)
                                sz = self_s._vsh_slot_size[slot_idx]
                                if sz > 0:
                                    start = self_s._vsh_slot_start[slot_idx]
                                    end = start + sz
                                    for idx in range(start, end):
                                        j_p = self_s._vsh_cell_p[idx]
                                        if i_p != j_p:
                                            da, dx = _pair_force(
                                                pos_i, vel_i, rho_i, dp_i, mu_i, gamma_over_m, j_p, self_s
                                            )
                                            acc += da
                                            if qd.static(xsph_coef > 0.0):
                                                dv_xsph += dx
                        if qd.static(xsph_coef > 0.0):
                            self_s.particles_reordered[i_p, 0].acc = sph_dt * acc + xsph_coef * dv_xsph
                        else:
                            self_s.particles_reordered[i_p, 0].acc = sph_dt * acc

            @qd.kernel
            def _fast_advect_velocity(self_s: qd.template()):
                for i_p in range(n_p):
                    if self_s.particles_ng_reordered[i_p, 0].active:
                        self_s.particles_reordered[i_p, 0].vel += self_s.particles_reordered[i_p, 0].acc

            @qd.kernel
            def _fast_advect_position(self_s: qd.template(), track_disp: qd.i32):
                for i_p in range(n_p):
                    if self_s.particles_ng_reordered[i_p, 0].active:
                        pos = self_s.particles_reordered[i_p, 0].pos
                        new_vel = self_s.particles_reordered[i_p, 0].vel
                        new_pos = pos + sph_dt * new_vel
                        corrected_pos, corrected_vel = self_s.boundary.impose_pos_vel(new_pos, new_vel)
                        self_s.particles_reordered[i_p, 0].vel = corrected_vel
                        self_s.particles_reordered[i_p, 0].pos = corrected_pos
                        if track_disp != 0:
                            disp_sq = (corrected_pos - self_s._vsh_ref_pos[i_p]).norm_sqr()
                            if disp_sq >= rebuild_disp_sq:
                                self_s._vsh_needs_rebuild[0] = 1

            sph._openarm_reorder_and_build_nbr = types.MethodType(_vsh_reorder_and_build_nbr, sph)
            sph._openarm_build_nbr_inplace = types.MethodType(_vsh_build_nbr_inplace, sph)
            sph._openarm_copy_to_particles = types.MethodType(_fast_copy_to_particles, sph)
            sph._openarm_compute_rho_p = types.MethodType(_fast_compute_rho_p, sph)
            sph._openarm_compute_forces_fused = types.MethodType(_fast_compute_forces_fused, sph)
            sph._openarm_advect_velocity = types.MethodType(_fast_advect_velocity, sph)
            sph._openarm_advect_position = types.MethodType(_fast_advect_position, sph)

        active_coup = ()
        if getattr(coupler, "_rigid_sph", False) and rs is not None and hasattr(rs, "geoms"):
            active_coup = tuple(i for i, g in enumerate(rs.geoms) if getattr(g, "needs_coup", False))
            if active_coup:
                sph_dt_coup = float(self._sph_substep_dt)
                inv_rigid_every = 1.0 / float(eff_rigid_every)
                support_r = float(sph._support_radius)
                pv_coup = float(sph._particle_volume)
                use_uniform_mass = bool(can_fast_wcsph and is_uniform)
                uniform_mass_val = u_mass if use_uniform_mass else 0.0

                geom_meta = []
                for i_g in active_coup:
                    g = rs.geoms[i_g]
                    is_plane = bool(g.type == gs.GEOM_TYPE.PLANE)
                    is_fixed = bool(g.link.is_fixed)
                    link_idx = int(g.link.idx)
                    coup_softness = max(1e-10, float(g.coup_softness))
                    # Finite-radius particle boundary standoff keeps particles inside the thin 1.75 mm
                    # bottle shell (and prevents crossing the SDF midline or poking through the glass visual).
                    wall_standoff = 0.0 if is_plane else (0.00050 if is_fixed else 0.00085)
                    coup_cutoff = 2.31 * coup_softness + wall_standoff
                    band = support_r if (not is_fixed and support_r > coup_cutoff) else coup_cutoff
                    if is_plane:
                        r_sq = 0.0
                    else:
                        r_bound = float(np.linalg.norm(g.init_verts, axis=1).max())
                        r_sq = (r_bound + band) ** 2
                    geom_meta.append(
                        (i_g, is_plane, is_fixed, link_idx, coup_softness, wall_standoff, coup_cutoff, band, r_sq)
                    )
                geom_meta = tuple(geom_meta)

                @qd.func
                def _collide_particle(
                    self_c: qd.template(),
                    pos_world: gs.qd_vec3,
                    vel: gs.qd_vec3,
                    mass: gs.qd_float,
                    normal_rigid: gs.qd_vec3,
                    influence: gs.qd_float,
                    i_g: qd.i32,
                    i_b: qd.i32,
                    link_idx: qd.i32,
                    geoms_info: array_class.GeomsInfo,
                    links_state: array_class.LinksState,
                    rigid_info: array_class.RigidInfo,
                    is_fixed: qd.template(),
                ) -> gs.qd_vec3:
                    vel_rigid = qd.Vector.zero(gs.qd_float, 3)
                    if qd.static(not is_fixed):
                        vel_rigid = self_c.rigid_solver._func_vel_at_point(
                            pos_world=pos_world, link_idx=link_idx, i_b=i_b, links_state=links_state
                        )
                    rvel = vel - vel_rigid
                    rvel_normal_magnitude = rvel.dot(normal_rigid)
                    if rvel_normal_magnitude < 0.0:
                        rvel_tan = rvel - rvel_normal_magnitude * normal_rigid
                        rvel_tan_norm = rvel_tan.norm(gs.EPS)
                        rvel_tan = (
                            rvel_tan
                            / rvel_tan_norm
                            * qd.max(0.0, rvel_tan_norm + rvel_normal_magnitude * geoms_info.coup_friction[i_g])
                        )
                        rvel_normal = -normal_rigid * rvel_normal_magnitude * geoms_info.coup_restitution[i_g]
                        rvel_new = rvel_tan + rvel_normal
                        vel_old = vel
                        vel = vel_rigid + rvel_new * influence + rvel * (1.0 - influence)
                        if qd.static(not is_fixed):
                            delta_mv = mass * (vel - vel_old)
                            force = -delta_mv / rigid_info.substep_dt[None]
                            self_c.rigid_solver._func_apply_coupling_force(
                                link_idx, i_b, pos_world, force, links_state
                            )
                    return vel

                @qd.func
                def _couple_particle_with_geoms(
                    self_c: qd.template(),
                    pos_world: gs.qd_vec3,
                    vel: gs.qd_vec3,
                    mass: gs.qd_float,
                    pressure: gs.qd_float,
                    i_b: qd.i32,
                    geoms_state: array_class.GeomsState,
                    geoms_info: array_class.GeomsInfo,
                    links_state: array_class.LinksState,
                    rigid_info: array_class.RigidInfo,
                    sdf_info: array_class.SDFInfo,
                    collider_static_config: qd.template(),
                ) -> gs.qd_vec3:
                    for (
                        i_g,
                        is_plane,
                        is_fixed,
                        link_idx,
                        coup_softness,
                        wall_standoff,
                        coup_cutoff,
                        band,
                        r_sq,
                    ) in qd.static(geom_meta):
                        g_pos = geoms_state.pos[i_g, i_b]
                        g_quat = geoms_state.quat[i_g, i_b]
                        if qd.static(is_plane):
                            pos_mesh = gu.qd_inv_transform_by_trans_quat(pos_world, g_pos, g_quat)
                            geom_data = geoms_info.data[i_g]
                            plane_normal = gs.qd_vec3([geom_data[0], geom_data[1], geom_data[2]])
                            signed_dist = pos_mesh.dot(plane_normal)
                            if signed_dist < coup_cutoff:
                                influence = qd.min(qd.exp(-signed_dist / coup_softness), 1.0)
                                if influence > 0.1:
                                    normal_rigid = gu.qd_transform_by_quat(plane_normal, g_quat)
                                    vel = _collide_particle(
                                        self_c,
                                        pos_world,
                                        vel,
                                        mass,
                                        normal_rigid,
                                        influence,
                                        i_g,
                                        i_b,
                                        link_idx,
                                        geoms_info,
                                        links_state,
                                        rigid_info,
                                        is_fixed,
                                    )
                        else:
                            if (pos_world - g_pos).norm_sqr() < r_sq:
                                pos_mesh = gu.qd_inv_transform_by_trans_quat(pos_world, g_pos, g_quat)
                                pos_sdf = gu.qd_transform_by_T(
                                    pos_mesh, sdf_info.geoms_info.T_mesh_to_sdf[i_g]
                                )
                                in_band = False
                                signed_dist = gs.qd_float(0.0)
                                if sdf_mod.sdf_func_is_outside_sdf_grid(i_g, pos_sdf, sdf_info):
                                    signed_dist = sdf_mod.sdf_func_proxy_sdf(i_g, pos_sdf, sdf_info)
                                    in_band = signed_dist < band
                                else:
                                    res = sdf_info.geoms_info.sdf_res[i_g]
                                    base = qd.min(qd.floor(pos_sdf, gs.qd_int), res - 2)
                                    coarse_cell = base // 4
                                    coarse_res = sdf_info.geoms_info.sdf_coarse_res[i_g]
                                    coarse_lb = sdf_info.geoms_sdf_coarse_val[
                                        sdf_info.geoms_info.sdf_coarse_cell_start[i_g]
                                        + (coarse_cell[0] * coarse_res[1] + coarse_cell[1]) * coarse_res[2]
                                        + coarse_cell[2]
                                    ]
                                    if not (coarse_lb - 1e-6 * (1.0 + qd.abs(coarse_lb)) >= band):
                                        signed_dist = sdf_mod.sdf_func_true_sdf(i_g, pos_sdf, sdf_info)
                                        in_band = signed_dist < band
                                if in_band:
                                    eff_dist = signed_dist - wall_standoff
                                    influence = gs.qd_float(0.0)
                                    if signed_dist < coup_cutoff:
                                        influence = qd.min(qd.exp(-eff_dist / coup_softness), 1.0)
                                    need_pressure = False
                                    if qd.static(not is_fixed):
                                        need_pressure = signed_dist < support_r and pressure > 0.0
                                    if influence > 0.1 or need_pressure:
                                        grad_sdf = sdf_mod.sdf_func_grad(
                                            i_g, pos_sdf, geoms_info, rigid_info, sdf_info, collider_static_config
                                        )
                                        normal_rigid = gu.qd_normalize(
                                            gu.qd_transform_by_quat(grad_sdf, g_quat), rigid_info.EPS[None]
                                        )
                                        if influence > 0.1:
                                            vel = _collide_particle(
                                                self_c,
                                                pos_world,
                                                vel,
                                                mass,
                                                normal_rigid,
                                                influence,
                                                i_g,
                                                i_b,
                                                link_idx,
                                                geoms_info,
                                                links_state,
                                                rigid_info,
                                                is_fixed,
                                            )
                                            # Gentle Baumgarte depenetration keeps particles from creeping
                                            # across the thin 1.75 mm shell midline where grad_sdf flips outward.
                                            if eff_dist < 0.0 and signed_dist > -0.00055:
                                                vel_r = qd.Vector.zero(gs.qd_float, 3)
                                                if qd.static(not is_fixed):
                                                    vel_r = self_c.rigid_solver._func_vel_at_point(
                                                        pos_world=pos_world,
                                                        link_idx=link_idx,
                                                        i_b=i_b,
                                                        links_state=links_state,
                                                    )
                                                vn = (vel - vel_r).dot(normal_rigid)
                                                push_v = qd.min((-eff_dist) * (0.28 / sph_dt_coup), 0.35)
                                                if vn < push_v:
                                                    dv_push = (push_v - vn) * normal_rigid
                                                    vel = vel + dv_push
                                                    if qd.static(not is_fixed):
                                                        self_c.rigid_solver._func_apply_coupling_force(
                                                            link_idx,
                                                            i_b,
                                                            pos_world,
                                                            (-mass * dv_push / sph_dt_coup) * inv_rigid_every,
                                                            links_state,
                                                        )
                                        if qd.static(not is_fixed) and need_pressure:
                                            pressure_force = (
                                                -2.0
                                                * pressure
                                                * pv_coup
                                                * self_c.sph_solver.cubic_kernel_plane_integral(signed_dist)
                                                * normal_rigid
                                            )
                                            self_c.rigid_solver._func_apply_coupling_force(
                                                link_idx,
                                                i_b,
                                                pos_world,
                                                pressure_force * inv_rigid_every,
                                                links_state,
                                            )
                                            vel = vel - pressure_force * (sph_dt_coup / mass)
                    return vel

                @qd.kernel
                def _fast_sph_rigid(
                    self_c: qd.template(),
                    f: qd.i32,
                    geoms_state: array_class.GeomsState,
                    geoms_info: array_class.GeomsInfo,
                    links_state: array_class.LinksState,
                    links_info: array_class.LinksInfo,
                    rigid_info: array_class.RigidInfo,
                    sdf_info: array_class.SDFInfo,
                    collider_static_config: qd.template(),
                ):
                    for i_p, i_b in qd.ndrange(self_c.sph_solver._n_particles, self_c.sph_solver._B):
                        if self_c.sph_solver.particles_ng_reordered[i_p, i_b].active:
                            pos_world = self_c.sph_solver.particles_reordered[i_p, i_b].pos
                            vel = self_c.sph_solver.particles_reordered[i_p, i_b].vel
                            mass = (
                                uniform_mass_val
                                if qd.static(use_uniform_mass)
                                else self_c.sph_solver.particles_info_reordered[i_p, i_b].mass
                            )
                            pressure = self_c.sph_solver.particles_reordered[i_p, i_b].p
                            vel = _couple_particle_with_geoms(
                                self_c,
                                pos_world,
                                vel,
                                mass,
                                pressure,
                                i_b,
                                geoms_state,
                                geoms_info,
                                links_state,
                                rigid_info,
                                sdf_info,
                                collider_static_config,
                            )
                            self_c.sph_solver.particles_reordered[i_p, i_b].vel = vel

                coupler.sph_rigid = types.MethodType(_fast_sph_rigid, coupler)

                if can_fast_wcsph:
                    @qd.kernel
                    def _fast_sph_rigid_and_advect(
                        self_c: qd.template(),
                        geoms_state: array_class.GeomsState,
                        geoms_info: array_class.GeomsInfo,
                        links_state: array_class.LinksState,
                        rigid_info: array_class.RigidInfo,
                        sdf_info: array_class.SDFInfo,
                        collider_static_config: qd.template(),
                    ):
                        sph_s = self_c.sph_solver
                        for i_p in range(n_p):
                            if sph_s.particles_ng_reordered[i_p, 0].active:
                                pos_world = sph_s.particles_reordered[i_p, 0].pos
                                vel = sph_s.particles_reordered[i_p, 0].vel + sph_s.particles_reordered[i_p, 0].acc
                                mass = (
                                    uniform_mass_val
                                    if qd.static(use_uniform_mass)
                                    else sph_s.particles_info_reordered[i_p, 0].mass
                                )
                                pressure = sph_s.particles_reordered[i_p, 0].p
                                vel = _couple_particle_with_geoms(
                                    self_c,
                                    pos_world,
                                    vel,
                                    mass,
                                    pressure,
                                    0,
                                    geoms_state,
                                    geoms_info,
                                    links_state,
                                    rigid_info,
                                    sdf_info,
                                    collider_static_config,
                                )
                                new_pos = pos_world + sph_dt_coup * vel
                                corrected_pos, corrected_vel = sph_s.boundary.impose_pos_vel(new_pos, vel)
                                sph_s.particles_reordered[i_p, 0].vel = corrected_vel
                                sph_s.particles_reordered[i_p, 0].pos = corrected_pos
                                disp_sq = (corrected_pos - sph_s._vsh_ref_pos[i_p]).norm_sqr()
                                if disp_sq >= rebuild_disp_sq:
                                    sph_s._vsh_needs_rebuild[0] = 1

                    coupler._openarm_sph_rigid_and_advect = types.MethodType(_fast_sph_rigid_and_advect, coupler)

        if can_fast_wcsph and not getattr(sim, "_requires_grad", False):
            dyn_coup_pairs = tuple(
                (i_g, int(rs.geoms[i_g].link.idx))
                for i_g in active_coup
                if not rs.geoms[i_g].link.is_fixed
            ) if rs is not None else ()
            dyn_coup_links = tuple(sorted({link_idx for _, link_idx in dyn_coup_pairs}))
            dyn_coup_triples = tuple((idx_g, i_g, i_l) for idx_g, (i_g, i_l) in enumerate(dyn_coup_pairs))
            dyn_coup_link_pairs = tuple(enumerate(dyn_coup_links))
            n_dyn_g = len(dyn_coup_pairs)
            n_dyn_l = len(dyn_coup_links)

            if n_dyn_g > 0 and eff_rigid_every > 1:
                saved_g_pos = qd.Vector.field(3, dtype=gs.qd_float, shape=(n_dyn_g,))
                saved_g_quat = qd.Vector.field(4, dtype=gs.qd_float, shape=(n_dyn_g,))
                saved_l_com = qd.Vector.field(3, dtype=gs.qd_float, shape=(n_dyn_l,))
                sph_dt_extrap = float(self._sph_substep_dt)

                @qd.kernel
                def _save_dyn_coupling_poses(geoms_state: array_class.GeomsState, links_state: array_class.LinksState):
                    for idx_g, i_g, _ in qd.static(dyn_coup_triples):
                        saved_g_pos[idx_g] = geoms_state.pos[i_g, 0]
                        saved_g_quat[idx_g] = geoms_state.quat[i_g, 0]
                    for idx_l, i_l in qd.static(dyn_coup_link_pairs):
                        saved_l_com[idx_l] = links_state.root_COM[i_l, 0]

                @qd.kernel
                def _extrapolate_dyn_coupling_poses(
                    geoms_state: array_class.GeomsState,
                    links_state: array_class.LinksState,
                    rigid_info: array_class.RigidInfo,
                ):
                    eps = rigid_info.EPS[None]
                    for idx_g, i_g, i_l in qd.static(dyn_coup_triples):
                        v = links_state.cd_vel[i_l, 0]
                        w = links_state.cd_ang[i_l, 0]
                        c = links_state.root_COM[i_l, 0]
                        rv = w * sph_dt_extrap
                        theta = rv.norm(eps)
                        half = 0.5 * theta
                        s = qd.sin(half) / theta if theta > 1e-6 else gs.qd_float(0.5)
                        dq = gs.qd_vec4([qd.cos(half), rv[0] * s, rv[1] * s, rv[2] * s])
                        geoms_state.pos[i_g, 0] = c + v * sph_dt_extrap + gu.qd_transform_by_quat(
                            geoms_state.pos[i_g, 0] - c, dq
                        )
                        geoms_state.quat[i_g, 0] = gu.qd_quat_mul(dq, geoms_state.quat[i_g, 0])
                    for idx_l, i_l in qd.static(dyn_coup_link_pairs):
                        links_state.root_COM[i_l, 0] += links_state.cd_vel[i_l, 0] * sph_dt_extrap

                @qd.kernel
                def _restore_dyn_coupling_poses(
                    geoms_state: array_class.GeomsState, links_state: array_class.LinksState
                ):
                    for idx_g, i_g, _ in qd.static(dyn_coup_triples):
                        geoms_state.pos[i_g, 0] = saved_g_pos[idx_g]
                        geoms_state.quat[i_g, 0] = saved_g_quat[idx_g]
                    for idx_l, i_l in qd.static(dyn_coup_link_pairs):
                        links_state.root_COM[i_l, 0] = saved_l_com[idx_l]

            use_fused_coup = (
                bool(active_coup)
                and hasattr(coupler, "_openarm_sph_rigid_and_advect")
                and not getattr(getattr(coupler, "mpm_solver", None), "is_active", False)
                and not getattr(coupler, "_rigid_pbd", False)
                and not getattr(getattr(coupler, "fem_solver", None), "is_active", False)
            )
            fast_stats = {
                "installed": True,
                "eff_rigid_every": eff_rigid_every,
                "active_coup_geoms": len(active_coup),
                "dyn_coup_geoms": n_dyn_g,
                "fused_coup_advect": use_fused_coup,
                "steps": 0,
                "substeps": 0,
                "rigid_substeps": 0,
                "verlet_rebuilds": 0,
                "overflow_builds": 0,
            }
            self._fast_stats = fast_stats

            def _fast_sim_step(self_sim, in_backward=False):
                if (
                    RATE_CHECK_ERRNO > 0
                    and self_sim.rigid_solver.is_active
                    and self_sim._cur_substep_global % RATE_CHECK_ERRNO == 0
                    and hasattr(self_sim.rigid_solver, "check_errno")
                ):
                    self_sim.rigid_solver.check_errno()

                if not in_backward:
                    self_sim._steps += 1
                fast_stats["steps"] += 1

                fps = getattr(self_sim, "_fps_tracker", None)
                phys_ctx = fps.phase("physics") if fps is not None else contextlib.nullcontext()
                with phys_ctx:
                    if self_sim._rigid_only and not self_sim._requires_grad:
                        n_rigid = self_sim._substeps // eff_rigid_every
                        for _ in range(n_rigid):
                            self_sim.rigid_solver.substep(0)
                            fast_stats["rigid_substeps"] += 1
                            self_sim._cur_substep_global += eff_rigid_every
                    else:
                        if hasattr(self_sim, "process_input"):
                            self_sim.process_input(in_backward=in_backward)
                        sph_s = self_sim.sph_solver
                        rigid_s = self_sim.rigid_solver
                        cpl = self_sim._coupler
                        total_sub = self_sim._substeps
                        last_sub = total_sub - 1
                        fast_stats["substeps"] += total_sub
                        geoms_state = rigid_s.dyn_state.geoms
                        geoms_info = rigid_s.dyn_info.geoms
                        links_state = rigid_s.dyn_state.links
                        rigid_info = rigid_s.rigid_info
                        sdf_info = rigid_s.collider._sdf._sdf_info if use_fused_coup else None
                        collider_cfg = rigid_s.collider.collider_config if use_fused_coup else None

                        for sub_idx in range(total_sub):
                            k = sub_idx % eff_rigid_every
                            if eff_rigid_every > 1 and n_dyn_g > 0 and k == 0:
                                _save_dyn_coupling_poses(geoms_state, links_state)

                            if sph_s.is_active:
                                if vsh_state["dirty"]:
                                    sph_s._openarm_reorder_and_build_nbr()
                                    vsh_state["dirty"] = False
                                    vsh_state["rebuilds_since_reorder"] = 0
                                    if int(sph_s._vsh_overflow[0]) != 0:
                                        fast_stats["overflow_builds"] += 1
                                elif int(sph_s._vsh_needs_rebuild[0]) != 0:
                                    if vsh_state["rebuilds_since_reorder"] >= 16:
                                        sph_s._openarm_copy_to_particles()
                                        sph_s._openarm_reorder_and_build_nbr()
                                        vsh_state["rebuilds_since_reorder"] = 0
                                    else:
                                        sph_s._openarm_build_nbr_inplace()
                                        vsh_state["rebuilds_since_reorder"] += 1
                                    fast_stats["verlet_rebuilds"] += 1
                                    if int(sph_s._vsh_overflow[0]) != 0:
                                        fast_stats["overflow_builds"] += 1
                                sph_s._openarm_compute_rho_p()
                                sph_s._openarm_compute_forces_fused()
                                if use_fused_coup:
                                    cpl._openarm_sph_rigid_and_advect(
                                        geoms_state,
                                        geoms_info,
                                        links_state,
                                        rigid_info,
                                        sdf_info,
                                        collider_cfg,
                                    )
                                else:
                                    sph_s._openarm_advect_velocity()
                                    cpl.couple(0)
                                    sph_s._openarm_advect_position(1)
                                if sub_idx == last_sub:
                                    sph_s._openarm_copy_to_particles()
                            else:
                                cpl.couple(0)

                            if eff_rigid_every == 1:
                                rigid_s.substep(0)
                                fast_stats["rigid_substeps"] += 1
                            elif k == eff_rigid_every - 1:
                                if n_dyn_g > 0:
                                    _restore_dyn_coupling_poses(geoms_state, links_state)
                                rigid_s.substep(0)
                                fast_stats["rigid_substeps"] += 1
                            elif n_dyn_g > 0:
                                _extrapolate_dyn_coupling_poses(geoms_state, links_state, rigid_info)

                            self_sim._cur_substep_global += 1

                    if self_sim.rigid_solver.is_active:
                        self_sim.rigid_solver.clear_external_force()

                sens_ctx = fps.phase("sensors") if fps is not None else contextlib.nullcontext()
                with sens_ctx:
                    self_sim._sensor_manager.step()

            sim.step = types.MethodType(_fast_sim_step, sim)
        else:
            self._fast_stats = {
                "installed": True,
                "fast_wcsph": False,
                "eff_rigid_every": eff_rigid_every,
                "active_coup_geoms": len(active_coup),
            }

        sph._openarm_fast_installed = True

    def capture_setup(self):
        self.initial_particles = self.liquid.get_particles_pos().cpu().numpy().copy() - self.bottle_start
        # Genesis assigns each SPH particle 0.8 * spacing^3 reference volume,
        # not a full spacing cube. Use the engine's actual mass/volume model.
        self.ml_per_particle = float(self.scene.sph_solver.particle_volume) * 1e6
        self.optimize_coupling()

    def reset(self, *, tilt_degrees=0., bottle_position=None, fill_ml=None):
        self.surface_renderer.reset()
        vsh_state = getattr(self, "_vsh_state", None)
        if vsh_state is not None:
            vsh_state["dirty"] = True
        rigid_dt = getattr(self, "_rigid_substep_dt", None)
        if rigid_dt is not None:
            sim = getattr(self.scene, "sim", None)
            rs = getattr(sim, "rigid_solver", None) if sim is not None else None
            if rs is not None and hasattr(rs, "rigid_info"):
                rs.rigid_info.substep_dt[None] = rigid_dt
        position = self.bottle_start if bottle_position is None else np.asarray(bottle_position, float)
        rotation = Rotation.from_euler("y", tilt_degrees, degrees=True)
        q = rotation.as_quat()
        # Explicit scene setup only. No skill calls these setters.
        self.glass.set_pos(self.glass_start.astype(np.float32), zero_velocity=True)
        self.glass.set_quat(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), zero_velocity=True)
        self.bottle.set_pos(position.astype(np.float32), zero_velocity=True)
        self.bottle.set_quat(q[[3, 0, 1, 2]].astype(np.float32), zero_velocity=True)
        points = self.initial_particles @ rotation.as_matrix().T + position
        active = np.ones(len(points), dtype=np.int32)
        if fill_ml is not None and self.ml_per_particle > 0.0:
            keep = int(np.clip(round(float(fill_ml) / self.ml_per_particle), 1, len(points)))
            if keep < len(points):
                order = np.argsort(self.initial_particles[:, 2])
                inactive_idx = order[keep:]
                active[inactive_idx] = 0
                points[inactive_idx] = np.array([0.55, 3.0, -0.95], dtype=float)
        self.liquid.set_particles_pos(points.astype(np.float32))
        self.liquid.set_particles_vel(np.zeros_like(points, dtype=np.float32))
        self.liquid.set_particles_active(active)

    def park(self, *, bottle_position=(0.55, 3.0, -0.915), glass_position=(0.68, 3.0, -1.000)):
        """Park vessels off-cell and deactivate SPH particles when another scene profile is active."""
        self.surface_renderer.reset()
        vsh_state = getattr(self, "_vsh_state", None)
        if vsh_state is not None:
            vsh_state["dirty"] = True
        rigid_dt = getattr(self, "_rigid_substep_dt", None)
        if rigid_dt is not None:
            sim = getattr(self.scene, "sim", None)
            rs = getattr(sim, "rigid_solver", None) if sim is not None else None
            if rs is not None and hasattr(rs, "rigid_info"):
                rs.rigid_info.substep_dt[None] = rigid_dt
        bp = np.asarray(bottle_position, float)
        gp = np.asarray(glass_position, float)
        self.glass.set_pos(gp.astype(np.float32), zero_velocity=True)
        self.glass.set_quat(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), zero_velocity=True)
        self.bottle.set_pos(bp.astype(np.float32), zero_velocity=True)
        self.bottle.set_quat(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), zero_velocity=True)
        points = self.initial_particles + bp
        self.liquid.set_particles_pos(points.astype(np.float32))
        self.liquid.set_particles_vel(np.zeros_like(points, dtype=np.float32))
        self.liquid.set_particles_active(np.zeros(len(points), dtype=np.int32))

    def pose(self, entity):
        p = entity.get_pos().cpu().numpy().astype(float)
        q = entity.get_quat().cpu().numpy().astype(float)
        return p, Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix()

    def measure(self):
        points = self.liquid.get_particles_pos().cpu().numpy().astype(float)
        active = self.liquid.get_particles_active().cpu().numpy().astype(bool)
        bp, br = self.pose(self.bottle)
        gp, gr = self.pose(self.glass)
        local = (points - bp) @ br
        # The shoulder/neck are narrower than the body. Use the hollow mesh's
        # actual inner profile so particles beside the neck aren't counted inside.
        inner_z = np.array([.007, .012, .208, .233, .257, .300]) * .70 - .085
        inner_r = np.array([0., .035, .035, .0285, .010, .010]) * .70
        in_bottle = inside_cavity(local, inner_z, inner_r, self.particle_size / 2)
        glass_local = (points - gp) @ gr
        # Radius of the source glass's inner bowl, interpolated from its mesh profile.
        in_glass = ~in_bottle & inside_cavity(glass_local, GLASS_INNER_PROFILE[:, 0] * GLASS_SCALE,
                                              GLASS_INNER_PROFILE[:, 1] * GLASS_SCALE,
                                              self.particle_size / 2)
        spilled = active & ~in_glass & ~in_bottle & (points[:, 2] < gp[2] + .03)
        bottle_ml = int((active & in_bottle).sum()) * self.ml_per_particle
        glass_ml = int((active & in_glass).sum()) * self.ml_per_particle
        return {"solver": self.solver, "pressure_solver": self.scene.sph_solver._pressure_solver,
                "particle_count": int(active.sum()), "initial_ml": len(points) * self.ml_per_particle,
                "ml_per_particle": self.ml_per_particle, "volume_basis": "genesis_sph_rest_volume",
                "bottle_ml": bottle_ml,
                "glass_ml": glass_ml,
                "spilled_ml": int(spilled.sum()) * self.ml_per_particle,
                "in_flight_ml": int((active & ~in_bottle & ~in_glass & ~spilled).sum()) * self.ml_per_particle,
                "bottle_mouth": (bp + br @ BOTTLE_MOUTH).tolist(),
                "finite": bool(np.isfinite(points).all()),
                **glass_capacity_metrics(glass_ml, bottle_ml)}
