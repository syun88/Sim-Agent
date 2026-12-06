"""Minimum-effort, q_now-anchored kinematic & trajectory solver for the Body layer."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from backend.app.control.motion import joint_spline
from backend.app.simulation.openarm_v2.definition import (
    ARM_JOINTS,
    FINGERTIP_MIDPOINT,
    GRASP_ROTATION,
    GRIPPER_JOINTS,
)
from backend.app.simulation.transform import _mat_to_quat_tuple, orientation_error, orientation_error_from_quat

# Slight extra cost on distal wrist joints (joints 5..7) prevents gratuitous wrist flips
# when proximal shoulder/elbow joints already align smoothly.
DEFAULT_EFFORT_WEIGHTS = np.array([1.0, 1.0, 1.0, 1.0, 1.25, 1.25, 1.4], dtype=float)


def effort_weights(n_dof: int) -> np.ndarray:
    if n_dof == len(DEFAULT_EFFORT_WEIGHTS):
        return DEFAULT_EFFORT_WEIGHTS
    return np.ones(n_dof, dtype=float)


def weighted_l1(q_a: np.ndarray, q_b: np.ndarray, weights: np.ndarray | None = None) -> float:
    diff = np.abs(np.asarray(q_a, float) - np.asarray(q_b, float))
    if weights is None:
        return float(np.sum(diff))
    return float(np.sum(diff * weights[: len(diff)]))


def _pose_of(kin, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    eval_pose = getattr(kin, "evaluate_pose", None)
    if eval_pose is not None:
        return eval_pose(q)
    pos, rot, _, _ = kin.evaluate(q)
    return pos, rot


def _limits_margin(q: np.ndarray, limits: np.ndarray) -> float:
    return float(np.min(np.minimum(q - limits[:, 0], limits[:, 1] - q)))


def _solve_dls_min_effort(
    kin,
    limits: np.ndarray,
    target_pos: np.ndarray,
    target_rot: np.ndarray | None,
    q_seed: np.ndarray,
    q_ref: np.ndarray,
    *,
    max_iterations: int = 240,
    pos_tol: float = 0.002,
    rot_tol: float = 0.015,
    nullspace_gain: float = 0.04,
) -> tuple[np.ndarray, float, float]:
    """Damped least-squares IK with post-convergence nullspace pull toward q_ref."""
    low, high = limits[:, 0], limits[:, 1]
    q = np.clip(np.asarray(q_seed, float), low, high)
    q_ref = np.asarray(q_ref, float)
    n_dof = len(q)
    w = effort_weights(n_dof)
    target_pos = np.asarray(target_pos, float)
    quat_des = None if target_rot is None else _mat_to_quat_tuple(target_rot)
    J = np.empty((6, n_dof), dtype=float)
    task = np.empty(6, dtype=float)
    eye6 = 0.002 * np.eye(6)
    eye3 = 0.002 * np.eye(3)
    braking = np.minimum(0.2, high - low)
    evaluate_into = getattr(kin, "evaluate_into", None)

    best_q = q.copy()
    best_score = math.inf
    best_perr = math.inf
    best_oerr = 0.0

    for _ in range(max_iterations):
        if evaluate_into is not None:
            pos, rot = evaluate_into(q, J)
        else:
            pos, rot, j_lin, j_ang = kin.evaluate(q)
            J[:3] = j_lin
            J[3:] = j_ang

        perr = target_pos - pos
        perr_norm = float(np.linalg.norm(perr))
        if quat_des is None:
            oerr_norm = 0.0
            J_use = J[:3]
            jjt = J_use @ J_use.T + eye3
            rhs = perr
            J_pinv = J_use.T @ np.linalg.inv(jjt)
            dq_task = J_pinv @ rhs
        else:
            oerr = orientation_error_from_quat(rot, quat_des)
            oerr_norm = float(np.linalg.norm(oerr))
            task[:3] = perr
            task[3:] = oerr * 0.18
            J_use = J
            jjt = J_use @ J_use.T + eye6
            J_pinv = J_use.T @ np.linalg.inv(jjt)
            dq_task = J_pinv @ task

        converged = perr_norm <= pos_tol and oerr_norm <= rot_tol
        if converged:
            effort = weighted_l1(q, q_ref, w)
            score = effort * 1e-3 + (perr_norm + 0.2 * oerr_norm)
            if score < best_score:
                best_score = score
                best_q = q.copy()
                best_perr = perr_norm
                best_oerr = oerr_norm
            if nullspace_gain <= 0.0:
                break
        elif best_score == math.inf and (perr_norm + 0.2 * oerr_norm) < (best_perr + 0.2 * best_oerr):
            best_q = q.copy()
            best_perr = perr_norm
            best_oerr = oerr_norm

        # Apply nullspace pull ONLY after task pose has converged and inside safe joint margin
        if converged and nullspace_gain > 0.0 and n_dof > (3 if quat_des is None else 6):
            proj_null = np.eye(n_dof) - J_pinv @ J_use
            dq_null = -nullspace_gain * (proj_null @ (w * (q - q_ref)))
            null_norm = float(np.linalg.norm(dq_null))
            if null_norm > 0.025:
                dq_null *= 0.025 / null_norm
            dq = dq_task + dq_null
        else:
            dq = dq_task

        step = float(np.linalg.norm(dq))
        if step > 0.12:
            dq *= 0.12 / step

        lower_dist = q - low
        upper_dist = high - q
        mask_lo = (lower_dist < braking) & (dq < 0.0)
        if mask_lo.any():
            scale = np.maximum(0.0, lower_dist[mask_lo] / braking[mask_lo])
            dq[mask_lo] *= scale * scale
        mask_hi = (upper_dist < braking) & (dq > 0.0)
        if mask_hi.any():
            scale = np.maximum(0.0, upper_dist[mask_hi] / braking[mask_hi])
            dq[mask_hi] *= scale * scale

        q_next = np.clip(q + dq, low, high)
        if converged and float(np.linalg.norm(q_next - q)) < 1e-4:
            break
        q = q_next

    return best_q, best_perr, best_oerr


@dataclass
class IKSolution:
    q: np.ndarray
    rotation: np.ndarray
    pos_error: float
    rot_error: float
    effort_l1: float
    margin_rad: float
    yaw_deg: float = 0.0


def solve_minimal_ik(
    env,
    controller,
    arm: str,
    target_pos: np.ndarray,
    base_rot: np.ndarray | None,
    *,
    q_now: np.ndarray | None = None,
    free_z_rot: bool = False,
    yaw_candidates_deg: Sequence[float] | None = None,
    pos_offset_in_rot: np.ndarray | None = None,
    obj_center: np.ndarray | None = None,
    limit_margin: float = 0.02,
    pos_tol: float = 0.004,
    rot_tol: float = 0.04,
) -> IKSolution | None:
    """Solve IK anchored to q_now, exploiting free Z rotation to minimize Σ w|q - q_now|_1."""
    q_cur = np.asarray(env.arm_qpos(arm) if q_now is None else q_now, float)
    limits = np.asarray(env.arm_limits(arm), float)
    home_q = np.asarray(env.home_arm_qpos(arm), float)
    w = effort_weights(len(q_cur))

    try:
        kin = env.arm_kinematics(arm)
    except Exception:
        kin = None

    if base_rot is None:
        base_rot = np.asarray(env.ee_pose(arm)[1], float)
    else:
        base_rot = np.asarray(base_rot, float)

    if free_z_rot:
        yaws = list(
            yaw_candidates_deg
            if yaw_candidates_deg is not None
            else (0.0, 15.0, -15.0, 30.0, -30.0, 45.0, -45.0, 60.0, -60.0, 90.0, -90.0, 120.0, -120.0, 150.0, -150.0, 180.0)
        )
    else:
        yaws = [0.0]

    best: IKSolution | None = None
    seeds = (q_cur, home_q) if not np.allclose(q_cur, home_q, atol=1e-3) else (q_cur,)

    for yaw_deg in yaws:
        rot = (
            base_rot
            if abs(yaw_deg) < 1e-6
            else Rotation.from_euler("z", yaw_deg, degrees=True).as_matrix() @ base_rot
        )
        if obj_center is not None and pos_offset_in_rot is not None:
            pos = np.asarray(obj_center, float) - rot @ np.asarray(pos_offset_in_rot, float)
        else:
            pos = np.asarray(target_pos, float)

        for seed in seeds:
            if kin is not None and hasattr(kin, "evaluate"):
                q_sol, perr, oerr = _solve_dls_min_effort(
                    kin, limits, pos, rot, seed, q_cur, pos_tol=min(0.002, pos_tol), rot_tol=min(0.015, rot_tol)
                )
            elif callable(getattr(controller, "solve_ik", None)):
                q_sol, err, _ = controller.solve_ik(arm, pos, rot, q_init=seed)
                if q_sol is None:
                    continue
                q_sol = np.asarray(q_sol, float)
                perr, oerr = float(err or 0.0), 0.0
            else:
                continue

            if perr > pos_tol or oerr > rot_tol:
                continue
            margin = _limits_margin(q_sol, limits)
            if margin < limit_margin:
                continue
            effort = weighted_l1(q_sol, q_cur, w)
            cand = IKSolution(
                q=q_sol,
                rotation=rot,
                pos_error=float(perr),
                rot_error=float(oerr),
                effort_l1=effort,
                margin_rad=margin,
                yaw_deg=float(yaw_deg),
            )
            if best is None or cand.effort_l1 < best.effort_l1 - 1e-4:
                best = cand
            # If current seed solved zero-yaw cleanly with small excursion, don't burn extra work unless free_z_rot needs comparison
            if seed is q_cur and not free_z_rot:
                break
        # Early exit when free_z_rot has near-minimal motion (< 0.5 rad)
        if best is not None and best.effort_l1 < 0.45:
            break
    return best


def _env_object_names(env) -> tuple[str, ...]:
    names = getattr(env, "object_names", None)
    return tuple(names) if names is not None else tuple(env.frame().objects)


def _object_bounds_map(env, exclude: set[str] | None = None) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    exclude = exclude or set()
    bounds: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    try:
        names = _env_object_names(env)
    except Exception:
        return bounds
    for name in names:
        if name in exclude:
            continue
        try:
            b = np.asarray(env.object_bounds(name), float)
            if b.shape == (2, 3):
                bounds[name] = (b[0], b[1])
        except Exception:
            continue
    return bounds


@dataclass(frozen=True)
class HeldObjectSpec:
    """Rigid swept-volume model of a held object attached in the grasping arm's EE frame."""

    name: str
    local_pos: np.ndarray
    local_rot: np.ndarray
    local_min: np.ndarray
    local_max: np.ndarray
    sample_points: np.ndarray
    sample_radii: np.ndarray

    @classmethod
    def from_env(cls, env, arm: str, obj: str) -> "HeldObjectSpec":
        ee_p, ee_r = env.ee_pose(arm)
        ee_p = np.asarray(ee_p, float)
        ee_r = np.asarray(ee_r, float)
        obj_p, obj_r = env.object_pose(obj)
        obj_p = np.asarray(obj_p, float)
        obj_r = np.asarray(obj_r, float)
        local_pos = ee_r.T @ (obj_p - ee_p)
        local_rot = ee_r.T @ obj_r

        try:
            b = np.asarray(env.object_bounds(obj), float)
            bmin, bmax = b[0], b[1]
            center_off = 0.5 * (bmin + bmax) - obj_p
            half_w = np.maximum(0.5 * (bmax - bmin), 0.005)
            local_center = obj_r.T @ center_off
            if np.all(np.max(np.abs(obj_r), axis=0) > 0.96):
                local_half = np.abs(obj_r).T @ half_w
            else:
                # Tight conservative bound when grasped at a tilt so we don't over-inflate by sqrt(2)
                local_half = np.minimum(np.abs(obj_r).T @ half_w, float(np.max(half_w)))
            lmin = local_center - local_half
            lmax = local_center + local_half
        except Exception:
            lmin = np.array([-0.022, -0.022, -0.022], dtype=float)
            lmax = np.array([0.022, 0.022, 0.022], dtype=float)

        pts, rads = cls._build_sphere_cover(lmin, lmax)
        return cls(
            name=obj,
            local_pos=local_pos,
            local_rot=local_rot,
            local_min=lmin,
            local_max=lmax,
            sample_points=pts,
            sample_radii=rads,
        )

    @staticmethod
    def _build_sphere_cover(lmin: np.ndarray, lmax: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ext = np.maximum(lmax - lmin, 0.006)
        r_min = 0.5 * float(np.min(ext))
        r_max = 0.5 * float(np.max(ext))
        pts: list[np.ndarray] = []
        rads: list[float] = []
        if r_max > 1.5 * r_min:
            # Elongated body (e.g. wine_bottle): stack spheres of radius r_min along extended axes
            axes_vals: list[np.ndarray] = []
            for k in range(3):
                span = float(ext[k] - 2.0 * r_min)
                if span <= 1e-4:
                    axes_vals.append(np.array([0.5 * (lmin[k] + lmax[k])], dtype=float))
                else:
                    n = max(2, int(np.ceil(span / max(0.015, 1.15 * r_min))) + 1)
                    axes_vals.append(np.linspace(lmin[k] + r_min, lmax[k] - r_min, n))
            for x in axes_vals[0]:
                for y in axes_vals[1]:
                    for z in axes_vals[2]:
                        pts.append(np.array([x, y, z], dtype=float))
                        rads.append(r_min)
        else:
            # Compact box (e.g. cube): inscribed center sphere + 8 corner spheres touching all 6 faces
            pts.append(0.5 * (lmin + lmax))
            rads.append(r_min)
            r_c = max(0.004, 0.35 * r_min)
            lo = lmin + r_c
            hi = lmax - r_c
            for ix in (lo[0], hi[0]):
                for iy in (lo[1], hi[1]):
                    for iz in (lo[2], hi[2]):
                        pts.append(np.array([ix, iy, iz], dtype=float))
                        rads.append(r_c)
        return np.asarray(pts, dtype=float), np.asarray(rads, dtype=float)

    def world_spheres(self, obj_pos: np.ndarray, obj_rot: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return np.asarray(obj_pos, float) + self.sample_points @ np.asarray(obj_rot, float).T, self.sample_radii

    def world_spheres_from_ee(self, ee_pos: np.ndarray, ee_rot: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        obj_pos = np.asarray(ee_pos, float) + np.asarray(ee_rot, float) @ self.local_pos
        obj_rot = np.asarray(ee_rot, float) @ self.local_rot
        return self.world_spheres(obj_pos, obj_rot)

    def min_clearance_to_bounds(
        self,
        obj_pos: np.ndarray,
        obj_rot: np.ndarray,
        obstacle_bounds: dict[str, tuple[np.ndarray, np.ndarray]],
    ) -> tuple[float, str | None]:
        if not obstacle_bounds:
            return float("inf"), None
        pts_w, rads = self.world_spheres(obj_pos, obj_rot)
        best_gap = float("inf")
        worst_name: str | None = None
        for name, (bmin, bmax) in obstacle_bounds.items():
            clamped = np.clip(pts_w, bmin, bmax)
            d = float(np.min(np.linalg.norm(pts_w - clamped, axis=1) - rads))
            if d < best_gap:
                best_gap = d
                worst_name = name
        return best_gap, worst_name

    def table_clearance(self, obj_pos: np.ndarray, obj_rot: np.ndarray, table_z: float) -> float:
        pts_w, rads = self.world_spheres(obj_pos, obj_rot)
        return float(np.min(pts_w[:, 2] - rads) - float(table_z))

    @property
    def max_extent_radius(self) -> float:
        return float(np.max(np.linalg.norm(self.sample_points, axis=1) + self.sample_radii))


def _other_arm_spheres(env, arm: str) -> tuple[np.ndarray, np.ndarray] | None:
    """Return current collision link centers & radii of the opposite arm (if present)."""
    other = "right" if arm == "left" else "left"
    try:
        kin = env.arm_kinematics(other)
        q_other = np.asarray(env.arm_qpos(other), float)
    except Exception:
        return None
    mj = getattr(kin, "_mj", None)
    mj_model = getattr(kin, "_model", None)
    mj_data = getattr(kin, "_data", None)
    positions = getattr(kin, "_positions", None)
    dofs = getattr(kin, "_dofs", None)
    if mj is None or mj_model is None or mj_data is None or positions is None or dofs is None:
        return None
    try:
        from backend.app.simulation.openarm_v2.kinematics import _arm_clearance_info, _model_static_info

        static = _model_static_info(mj, mj_model)
        body_names = static["body_names"]
        root = int(mj_model.jnt_bodyid[mj_model.dof_jntid[dofs[0]]])
        _, moving_geoms = _arm_clearance_info(mj, mj_model, root)
        col_geoms = np.array([g for g in moving_geoms if mj_model.geom_contype[g] != 0], dtype=int)
        if not len(col_geoms):
            return None
        is_finger = np.array(["finger" in body_names[int(g)] for g in col_geoms], dtype=bool)
        rbound = mj_model.geom_rbound[col_geoms]
        eff_rad = np.where(is_finger, np.minimum(rbound, 0.018), np.minimum(rbound, 0.042))
        saved = mj_data.qpos.copy()
        try:
            mj_data.qpos[positions] = q_other
            mj.mj_kinematics(mj_model, mj_data)
            gpos = mj_data.geom_xpos[col_geoms].copy()
        finally:
            mj_data.qpos[:] = saved
        return gpos, eff_rad
    except Exception:
        return None


def _point_to_aabb_distance(point: np.ndarray, bmin: np.ndarray, bmax: np.ndarray) -> float:
    clamped = np.clip(point, bmin, bmax)
    return float(np.linalg.norm(point - clamped))


def path_is_clear_generic(
    env,
    arm: str,
    waypoints: Sequence[np.ndarray],
    *,
    objects: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
    allowed_objects: set[str] | None = None,
    min_clearance_m: float = 0.020,
    target_clearance_m: float = 0.003,
    allow_clearance_exit: bool = False,
    held_object: HeldObjectSpec | None = None,
    check_table_for_held: bool = True,
) -> tuple[bool, float]:
    """Check path clearance using MuJoCo geom distances AND generic object AABB bounds.

    Checking generic `object_bounds` ensures dynamically added entities (e.g., `wine_bottle`,
    `wine_glass`) that do not exist in the static MuJoCo XML are still protected.
    """
    pts = [np.asarray(w, float) for w in waypoints]
    if len(pts) < 2:
        return True, min_clearance_m

    allowed_objects = set(allowed_objects or ())
    try:
        kin = env.arm_kinematics(arm)
    except Exception:
        kin = None

    if objects is None:
        try:
            objects = {name: env.object_pose(name) for name in _env_object_names(env)}
        except Exception:
            objects = {}

    vel_limits = None
    try:
        vel_limits = env.arm_velocity_limits(arm)
    except Exception:
        pass
    curve = joint_spline(pts, vel_limits) if len(pts) > 2 else None

    # 1) Exact MuJoCo geometric screen + clearance for XML-known objects
    mj_clear = True
    mj_gap = float("inf")
    if kin is not None and objects:
        allowed_contacts = {obj: {f"openarm_{arm}_ee_inner_finger", f"openarm_{arm}_ee_outer_finger"} for obj in allowed_objects}
        obj_clearances = {obj: target_clearance_m for obj in allowed_objects}
        check = getattr(kin, "empty_arm_path_is_clear", None)
        if callable(check):
            mj_clear = bool(
                check(
                    pts,
                    objects,
                    allowed_contacts=allowed_contacts,
                    curve=curve,
                    minimum_object_clearance=min_clearance_m,
                    allow_clearance_exit=allow_clearance_exit,
                    object_clearances=obj_clearances,
                )
            )
        measure = getattr(kin, "path_minimum_clearance", None)
        if mj_clear and callable(measure):
            gap = measure(
                pts,
                objects,
                allowed_contacts=allowed_contacts,
                curve=curve,
                ceiling=max(0.05, min_clearance_m + 0.01),
            )
            if gap is not None:
                mj_gap = float(gap)
                if not allow_clearance_exit and gap < min_clearance_m and not allowed_objects:
                    mj_clear = False
        if not mj_clear:
            return False, (mj_gap if np.isfinite(mj_gap) else -0.01)

    # 2) Generic AABB guard for objects outside MuJoCo XML (e.g., wine_bottle / wine_glass)
    bounds_map = _object_bounds_map(env)
    if kin is not None and bounds_map:
        free_qpos = {}
        try:
            from backend.app.simulation.openarm_v2.kinematics import _model_static_info

            free_qpos = _model_static_info(kin._mj, kin._model).get("free_qpos", {})
        except Exception:
            free_qpos = {}
        external_bounds = {k: v for k, v in bounds_map.items() if k not in free_qpos and k in objects}
        if external_bounds:
            alphas = np.linspace(0.0, 1.0, max(24, 10 * (len(pts) - 1)))
            samples = [curve(a) if curve is not None else (1.0 - a) * pts[0] + a * pts[-1] for a in alphas]
            min_ext_gap = float("inf")
            mj = getattr(kin, "_mj", None)
            mj_model = getattr(kin, "_model", None)
            mj_data = getattr(kin, "_data", None)
            positions = getattr(kin, "_positions", None)
            dofs = getattr(kin, "_dofs", None)
            if mj is not None and mj_model is not None and mj_data is not None and positions is not None and dofs is not None:
                from backend.app.simulation.openarm_v2.kinematics import _arm_clearance_info

                static = _model_static_info(mj, mj_model)
                body_names = static["body_names"]
                root = int(mj_model.jnt_bodyid[mj_model.dof_jntid[dofs[0]]])
                _, moving_geoms = _arm_clearance_info(mj, mj_model, root)
                col_geoms = np.array([g for g in moving_geoms if mj_model.geom_contype[g] != 0], dtype=int)
                is_finger = np.array(["finger" in body_names[int(g)] for g in col_geoms], dtype=bool)
                rbound = mj_model.geom_rbound[col_geoms]
                eff_rad = np.where(is_finger, np.minimum(rbound, 0.018), np.minimum(rbound, 0.045))
                non_finger_mask = ~is_finger
                # Ensure open-finger span from key_qpos[0] is active when checking empty-hand approach
                saved_qpos = mj_data.qpos.copy()
                initial_ext_gap: dict[str, float] = {}
                last_idx = len(samples) - 1
                try:
                    if not allowed_objects and mj_model.nkey > 0:
                        mj_data.qpos[:] = mj_model.key_qpos[0]
                    for idx, q in enumerate(samples):
                        mj_data.qpos[positions] = q
                        mj.mj_kinematics(mj_model, mj_data)
                        gpos = mj_data.geom_xpos[col_geoms]
                        for name, (bmin, bmax) in external_bounds.items():
                            is_allowed = name in allowed_objects
                            mask = non_finger_mask if is_allowed else slice(None)
                            pts_g = gpos[mask]
                            if not len(pts_g):
                                continue
                            rad_g = eff_rad[mask]
                            clamped = np.clip(pts_g, bmin, bmax)
                            d = float(np.min(np.linalg.norm(pts_g - clamped, axis=1) - rad_g))
                            min_ext_gap = min(min_ext_gap, d)
                            if idx == 0:
                                initial_ext_gap[name] = d
                            if is_allowed:
                                req = target_clearance_m
                            elif allow_clearance_exit and idx < last_idx:
                                d0 = initial_ext_gap.get(name, min_clearance_m)
                                req = min_clearance_m if d0 >= min_clearance_m else max(0.0, d0 - 0.0005)
                            else:
                                req = min_clearance_m
                            if allow_clearance_exit and idx == 0 and not is_allowed:
                                continue
                            if d < req:
                                return False, d
                finally:
                    mj_data.qpos[:] = saved_qpos
            else:
                tip_local = FINGERTIP_MIDPOINT.get(arm, np.array([-0.0066, 0.0, -0.1634]))
                palm_local = np.array([0.0, 0.0, -0.06], dtype=float)
                for idx, q in enumerate(samples):
                    ee_p, ee_r = _pose_of(kin, q)
                    tip_p = ee_p + ee_r @ tip_local
                    palm_p = ee_p + ee_r @ palm_local
                    for name, (bmin, bmax) in external_bounds.items():
                        req = target_clearance_m if name in allowed_objects else min_clearance_m
                        if name in allowed_objects:
                            d_palm = _point_to_aabb_distance(palm_p, bmin, bmax) - 0.024
                            d_ee = _point_to_aabb_distance(ee_p, bmin, bmax) - 0.024
                            d = min(d_palm, d_ee)
                            min_ext_gap = min(min_ext_gap, d)
                            if d < req:
                                return False, float(d)
                        else:
                            d_tip = _point_to_aabb_distance(tip_p, bmin, bmax) - 0.018
                            d_palm = _point_to_aabb_distance(palm_p, bmin, bmax) - 0.028
                            d_ee = _point_to_aabb_distance(ee_p, bmin, bmax) - 0.028
                            d = min(d_tip, d_palm, d_ee)
                            min_ext_gap = min(min_ext_gap, d)
                            if allow_clearance_exit and idx == 0:
                                continue
                            if d < req:
                                return False, float(d)
            mj_gap = min(mj_gap, min_ext_gap)

    # 3) Swept-volume collision check for the held object itself (against ALL non-held objects,
    #    the table surface, and the opposite robot arm).
    if held_object is not None and kin is not None:
        alphas = np.linspace(0.0, 1.0, max(24, 10 * (len(pts) - 1)))
        samples = [curve(a) if curve is not None else (1.0 - a) * pts[0] + a * pts[-1] for a in alphas]
        last_idx = len(samples) - 1
        held_obs_bounds = {
            name: b
            for name, b in bounds_map.items()
            if name != held_object.name and (objects is None or name in objects)
        }
        table_z = float(getattr(env, "table_height", 1.0)) if check_table_for_held else None
        other_arm_data = _other_arm_spheres(env, arm)
        initial_held_gap: dict[str, float] = {}
        initial_other_arm_gap: float | None = None
        end_table_gap: float | None = None
        start_table_gap: float | None = None
        if table_z is not None:
            ee_end_p, ee_end_r = _pose_of(kin, samples[-1])
            pts_end, rads_end = held_object.world_spheres_from_ee(ee_end_p, ee_end_r)
            end_table_gap = float(np.min(pts_end[:, 2] - rads_end) - table_z)
            # Never allow a trajectory whose destination penetrates the table (> 3 mm)
            if end_table_gap < -0.003:
                return False, end_table_gap

        min_held_gap = float("inf")
        for idx, q in enumerate(samples):
            ee_p, ee_r = _pose_of(kin, q)
            pts_w, rads = held_object.world_spheres_from_ee(ee_p, ee_r)

            # 3a) Held object vs table surface
            if table_z is not None:
                t_gap = float(np.min(pts_w[:, 2] - rads) - table_z)
                if idx == 0:
                    start_table_gap = t_gap
                if idx == 0 or idx == last_idx:
                    if t_gap < -0.003:
                        return False, t_gap
                else:
                    # Allow smooth lift-off / set-down near table, never dipping below endpoints or table
                    t_floor = min(0.002, max(-0.002, min(start_table_gap if start_table_gap is not None else 0.002,
                                                         end_table_gap if end_table_gap is not None else 0.002) - 0.001))
                    if t_gap < t_floor:
                        return False, t_gap

            # 3b) Held object vs every non-held scene obstacle (both XML cubes and external vessels)
            for name, (bmin, bmax) in held_obs_bounds.items():
                is_allowed = name in allowed_objects
                clamped = np.clip(pts_w, bmin, bmax)
                d = float(np.min(np.linalg.norm(pts_w - clamped, axis=1) - rads))
                min_held_gap = min(min_held_gap, d)
                if idx == 0:
                    initial_held_gap[name] = d
                if is_allowed:
                    req = target_clearance_m
                elif allow_clearance_exit and idx < last_idx:
                    d0 = initial_held_gap.get(name, min_clearance_m)
                    req = min_clearance_m if d0 >= min_clearance_m else max(0.0, d0 - 0.0005)
                else:
                    req = min_clearance_m
                if allow_clearance_exit and idx == 0 and not is_allowed:
                    continue
                if d < req:
                    return False, d

            # 3c) Held object vs opposite robot arm links
            if other_arm_data is not None:
                other_gpos, other_rad = other_arm_data
                diff = pts_w[:, None, :] - other_gpos[None, :, :]
                d_arm = float(np.min(np.linalg.norm(diff, axis=2) - rads[:, None] - other_rad[None, :]))
                min_held_gap = min(min_held_gap, d_arm)
                if idx == 0:
                    initial_other_arm_gap = d_arm
                if allow_clearance_exit and idx < last_idx:
                    d0_arm = initial_other_arm_gap if initial_other_arm_gap is not None else min_clearance_m
                    req_arm = min_clearance_m if d0_arm >= min_clearance_m else max(0.0, d0_arm - 0.0005)
                else:
                    req_arm = min_clearance_m
                if not (allow_clearance_exit and idx == 0) and d_arm < req_arm:
                    return False, d_arm

        mj_gap = min(mj_gap, min_held_gap)

    return True, (float(mj_gap) if np.isfinite(mj_gap) else min_clearance_m)


COLLISION_FREE_MARGIN_M = 0.005


def plan_minimal_transit(
    env,
    controller,
    arm: str,
    q_goal: np.ndarray,
    *,
    q_start: np.ndarray | None = None,
    objects: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
    allowed_objects: set[str] | None = None,
    min_clearance_m: float = 0.020,
    hard_clearance_m: float | None = None,
    target_clearance_m: float = 0.003,
    allow_clearance_exit: bool = False,
    allow_two_stage: bool = True,
    fast_only: bool = False,
    held_object: HeldObjectSpec | None = None,
) -> tuple[list[np.ndarray] | None, float]:
    """Plan the shortest-excursion collision-free joint route from q_start to q_goal.

    Treats ``hard_clearance_m`` (default 5 mm) as the strict collision-avoidance floor and
    ``min_clearance_m`` as the preferred comfort margin: returns immediately on the first route
    meeting the comfort margin, otherwise returns the highest-clearance collision-free route found.
    """
    q0 = np.asarray(env.arm_qpos(arm) if q_start is None else q_start, float)
    qg = np.asarray(q_goal, float)
    if np.max(np.abs(qg - q0)) < 1e-4:
        return [q0, qg], float("inf")

    pref_clr = float(min_clearance_m)
    hard_clr = float(min(pref_clr, COLLISION_FREE_MARGIN_M) if hard_clearance_m is None else hard_clearance_m)

    # Fast impossibility check on endpoints against the hard collision floor.
    goal_ok, goal_gap = path_is_clear_generic(
        env,
        arm,
        [qg, qg],
        objects=objects,
        allowed_objects=allowed_objects,
        min_clearance_m=hard_clr,
        target_clearance_m=target_clearance_m,
        allow_clearance_exit=False,
        held_object=held_object,
    )
    if not goal_ok:
        return None, goal_gap

    start_ok, start_gap = path_is_clear_generic(
        env,
        arm,
        [q0, q0],
        objects=objects,
        allowed_objects=allowed_objects,
        min_clearance_m=hard_clr,
        target_clearance_m=target_clearance_m,
        allow_clearance_exit=False,
        held_object=held_object,
    )
    if not allow_clearance_exit and not start_ok:
        return None, start_gap

    # Cap early-exit comfort target to what the endpoints can physically achieve.
    effective_pref = min(pref_clr, goal_gap - 1e-4)
    if not allow_clearance_exit:
        effective_pref = min(effective_pref, start_gap - 1e-4)
    effective_pref = max(hard_clr, effective_pref)

    best_safe: tuple[list[np.ndarray], float] | None = None

    def _eval_route(route: list[np.ndarray]) -> tuple[list[np.ndarray], float] | None:
        nonlocal best_safe
        ok, g = path_is_clear_generic(
            env,
            arm,
            route,
            objects=objects,
            allowed_objects=allowed_objects,
            min_clearance_m=hard_clr,
            target_clearance_m=target_clearance_m,
            allow_clearance_exit=allow_clearance_exit,
            held_object=held_object,
        )
        if not ok:
            return None
        if g >= effective_pref:
            return route, g
        if best_safe is None or g > best_safe[1]:
            best_safe = (route, g)
        return None

    direct_hit = _eval_route([q0, qg])
    if direct_hit is not None:
        return direct_hit

    try:
        kin = env.arm_kinematics(arm)
    except Exception:
        return best_safe if best_safe is not None else ([q0, qg], pref_clr)

    p0, r0 = _pose_of(kin, q0)
    pg, rg = _pose_of(kin, qg)
    mid_xy = 0.5 * (p0 + pg)
    side_sign = 1.0 if arm == "left" else -1.0

    # 1) Zero-IK home-blended mid-postures (< 2 ms) before IK via-point searches
    home_q = np.asarray(env.home_arm_qpos(arm), float)
    for blend in (0.45, 0.75, 1.0):
        q_mid = (1.0 - blend) * q0 + blend * home_q
        hit = _eval_route([q0, q_mid, qg])
        if hit is not None:
            return hit

    # 2) Escalating minimal clearance arcs (L-corner, vertical lifts, lateral pull-backs)
    via_candidates = [
        ("l_corner_x_first", np.array([pg[0] + 0.01, p0[1], max(p0[2], pg[2]) + 0.02]), rg),
        ("l_corner_y_first", np.array([p0[0], pg[1], max(p0[2], pg[2]) + 0.04]), rg),
        ("lift_5", np.array([mid_xy[0], mid_xy[1], max(p0[2], pg[2]) + 0.05]), r0),
        ("lift_9", np.array([mid_xy[0], mid_xy[1], max(p0[2], pg[2]) + 0.09]), r0),
        ("lift_14", np.array([mid_xy[0], mid_xy[1], max(p0[2], pg[2]) + 0.14]), r0),
        *(
            [("lift_held_20", np.array([mid_xy[0], mid_xy[1], max(p0[2], pg[2]) + min(0.22, held_object.max_extent_radius + 0.08)]), r0)]
            if held_object is not None
            else []
        ),
        ("arc_side_7", np.array([mid_xy[0] - 0.07, mid_xy[1] + side_sign * 0.05, max(p0[2], pg[2]) + 0.07]), r0),
        ("arc_side_11", np.array([mid_xy[0] - 0.10, mid_xy[1] + side_sign * 0.07, max(p0[2], pg[2]) + 0.11]), r0),
        ("lift_goal_rot_9", np.array([mid_xy[0], mid_xy[1], max(p0[2], pg[2]) + 0.09]), rg),
        ("lift_goal_rot_14", np.array([mid_xy[0], mid_xy[1], max(p0[2], pg[2]) + 0.14]), rg),
        ("goal_above_10", np.array([pg[0], pg[1], pg[2] + 0.10]), rg),
    ]
    active_via = via_candidates[:4] if fast_only else via_candidates
    for _, mid_pos, mid_rot in active_via:
        q_mid_sol = solve_minimal_ik(
            env, controller, arm, mid_pos, mid_rot, q_now=0.5 * (q0 + qg), free_z_rot=False
        )
        if q_mid_sol is None and not fast_only:
            q_mid_sol = solve_minimal_ik(
                env,
                controller,
                arm,
                mid_pos,
                mid_rot,
                q_now=0.5 * (q0 + qg),
                free_z_rot=True,
                yaw_candidates_deg=(0.0, 30.0, -30.0, 60.0, -60.0),
            )
        if q_mid_sol is None:
            continue
        hit = _eval_route([q0, q_mid_sol.q, qg])
        if hit is not None:
            return hit

    if fast_only or not allow_two_stage:
        return best_safe if best_safe is not None else (None, goal_gap)

    # 3) 2-stage transit ([q0, q_escape, q_above_goal, qg]) when a tall obstacle sits near start or goal
    bmap = _object_bounds_map(env, exclude=allowed_objects)
    if objects is not None:
        bmap = {k: v for k, v in bmap.items() if k in objects}
    max_obs_z = max((float(bmax[2]) for _, bmax in bmap.values()), default=max(p0[2], pg[2]))
    z_cap = max(p0[2], pg[2]) + 0.24
    safe_z = min(z_cap, max(p0[2] + 0.10, pg[2] + 0.16, max_obs_z + 0.12))
    escape_positions = [
        np.array([p0[0] + 0.06, p0[1] + side_sign * 0.03, safe_z]),
        np.array([p0[0] + 0.03, p0[1] + side_sign * 0.06, safe_z]),
        np.array([mid_xy[0], p0[1] + side_sign * 0.04, safe_z]),
        np.array([p0[0] - 0.04, p0[1] + side_sign * 0.06, safe_z]),
        np.array([p0[0], p0[1], safe_z]),
    ]
    above_positions = [
        np.array([pg[0], pg[1], min(z_cap, max(pg[2] + 0.18, max_obs_z + 0.08))]),
        np.array([pg[0], pg[1], pg[2] + 0.14]),
    ]
    above_sols = []
    for ap in above_positions:
        sa = solve_minimal_ik(env, controller, arm, ap, rg, q_now=qg, free_z_rot=False)
        if sa is None:
            sa = solve_minimal_ik(
                env,
                controller,
                arm,
                ap,
                rg,
                q_now=qg,
                free_z_rot=True,
                yaw_candidates_deg=(0.0, 30.0, -30.0, 60.0, -60.0),
            )
        if sa is not None:
            desc_ok, _ = path_is_clear_generic(
                env,
                arm,
                [sa.q, qg],
                objects=objects,
                allowed_objects=allowed_objects,
                min_clearance_m=hard_clr,
                target_clearance_m=target_clearance_m,
                allow_clearance_exit=False,
                held_object=held_object,
            )
            if desc_ok:
                above_sols.append(sa.q)

    if above_sols:
        for ep in escape_positions:
            se = solve_minimal_ik(env, controller, arm, ep, rg, q_now=q0, free_z_rot=False)
            if se is None:
                se = solve_minimal_ik(
                    env,
                    controller,
                    arm,
                    ep,
                    rg,
                    q_now=q0,
                    free_z_rot=True,
                    yaw_candidates_deg=(0.0, 30.0, -30.0, 60.0, -60.0),
                )
            if se is None:
                continue
            for q_above in above_sols:
                hit = _eval_route([q0, se.q, q_above, qg])
                if hit is not None:
                    return hit

    return best_safe if best_safe is not None else (None, goal_gap)


@dataclass
class MinimalHandoverPlan:
    giver: str
    receiver: str
    obj: str
    meeting_point: np.ndarray
    donor_q: np.ndarray
    donor_site: np.ndarray
    donor_rot: np.ndarray
    receiver_q_standoff: np.ndarray
    receiver_standoff_pos: np.ndarray
    receiver_q_pinch: np.ndarray
    receiver_pinch_pos: np.ndarray
    receiver_rot: np.ndarray
    receiver_bias: float
    coupled_residual: float
    total_joint_l1: float
    meeting_name: str


def plan_minimal_handover(
    env,
    controller,
    giver: str,
    obj: str,
    *,
    destination_hint: np.ndarray | None = None,
    exclude_meetings: Sequence[str] = (),
    upright_only: bool = False,
) -> MinimalHandoverPlan | None:
    """Solve bimanual coupled handover anchored to (q_giver_now, q_receiver_now).

    Unlike legacy handover.py (which regularized toward `home` and ranked by kinematic error
    around 5 fixed points), this searches bridge meeting poses and free Z yaw, ranking valid
    collision-free solutions by minimum total joint excursion Σ|Δq_giver| + Σ|Δq_receiver|.
    """
    import mujoco
    from backend.app.simulation.openarm_v2.handover import _compiled_handover_model
    from backend.app.simulation.openarm_v2.scene import resolved_scene_xml

    receiver = "right" if giver == "left" else "left"
    ee_g, rot_g = env.ee_pose(giver)
    cube_pos, cube_rot = env.object_pose(obj)
    grasp_offset = rot_g.T @ (cube_pos - ee_g)
    grasp_rotation = rot_g.T @ cube_rot
    up_ax = int(np.argmax(np.abs(cube_rot[2, :])))
    up_local = np.zeros(3, dtype=float)
    up_local[up_ax] = 1.0 if cube_rot[2, up_ax] >= 0.0 else -1.0
    world_up = np.array([0.0, 0.0, 1.0], dtype=float)

    q_now = {s: np.asarray(env.arm_qpos(s), float) for s in ("left", "right")}
    w = effort_weights(len(q_now[giver]))

    try:
        model = _compiled_handover_model(resolved_scene_xml())
    except Exception:
        return None
    data = mujoco.MjData(model)
    data.qpos[:] = model.key_qpos[0]
    joints = [
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        for side in ("left", "right")
        for name in ARM_JOINTS[side]
    ]
    indices = np.array([model.jnt_qposadr[j] for j in joints])
    limits_raw = model.jnt_range[joints].copy()
    limits = limits_raw.copy()
    limits[:, 0] += 0.035
    limits[:, 1] -= 0.035
    q_cur_pair = np.concatenate([q_now["left"], q_now["right"]])
    q_cur_clipped = np.clip(q_cur_pair, limits[:, 0] + 1e-6, limits[:, 1] - 1e-6)
    home_pair = np.clip(model.key_qpos[0, indices], limits[:, 0] + 1e-6, limits[:, 1] - 1e-6)
    rng = np.random.default_rng(17)
    alt_pair = np.clip(q_cur_clipped + rng.normal(0.0, 0.45, len(indices)), limits[:, 0] + 1e-6, limits[:, 1] - 1e-6)
    seeds = [q_cur_clipped]
    if not np.allclose(home_pair, q_cur_clipped, atol=1e-3):
        seeds.append(home_pair)
    seeds.append(alt_pair)
    sites = {s: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{s}_ee_control_point") for s in (giver, receiver)}

    frame = env.frame()
    for side in (giver, receiver):
        value = frame.grippers[giver] if side == giver else (0.7854 if side == "left" else -0.7854)
        for name in (GRIPPER_JOINTS[side], f"openarm_{side}_finger_joint2"):
            joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            data.qpos[model.jnt_qposadr[joint]] = value

    opposite = np.diag([-1.0, -1.0, 1.0])
    base_rel = opposite @ GRASP_ROTATION
    if obj.endswith("_cube"):
        base_rel = min(
            (base_rel, opposite @ base_rel),
            key=lambda cand: float((grasp_rotation @ cand)[2, 2]),
        )

    # Derive bias from observed pinch depth
    pad_bias = float((cube_rot.T @ (ee_g + rot_g @ FINGERTIP_MIDPOINT[giver] - cube_pos))[0])
    nominal_bias = float(np.clip(0.03 + pad_bias, 0.014, 0.024))

    # Build smart bridge meeting candidates between cube_pos and midline/destination_hint
    mid_x = float(np.clip(cube_pos[0], 0.41, 0.50))
    if destination_hint is not None:
        mid_x = float(np.clip(0.5 * (cube_pos[0] + destination_hint[0]), 0.40, 0.52))
    mid_z = float(np.clip(cube_pos[2], 1.10, 1.15))
    y_dir = 1.0 if receiver == "left" else -1.0
    meeting_candidates: list[tuple[str, np.ndarray]] = [
        ("bridge_near_rec", np.array([mid_x, y_dir * 0.04, mid_z])),
        ("bridge_center", np.array([mid_x, 0.0, mid_z])),
        ("bridge_near_giver", np.array([mid_x, -y_dir * 0.04, mid_z])),
        ("bridge_low_center", np.array([0.46, 0.0, 1.11])),
        ("legacy_clip", np.array([float(np.clip(cube_pos[0], 0.40, 0.52)), 0.0, float(np.clip(cube_pos[2], 1.10, 1.18))])),
    ]
    excluded = {str(e) for e in exclude_meetings}
    meeting_candidates = [(n, pt) for n, pt in meeting_candidates if n not in excluded] or meeting_candidates

    s_giver = sites[giver]
    s_rec = sites[receiver]
    slices = {"left": slice(0, 7), "right": slice(7, 14)}
    n_q = len(indices)
    rec_offset = np.array([0.0, 0.0, nominal_bias]) - FINGERTIP_MIDPOINT[receiver]

    # Sample cube yaw freedom at handover so giver doesn't need a 95° wrist twist
    rel_rotations = []
    for yaw in (0.0, 90.0, -90.0, 180.0):
        rel_rotations.append((yaw, grasp_rotation @ (Rotation.from_euler("z", yaw, degrees=True).as_matrix() @ base_rel)))

    best_plan: MinimalHandoverPlan | None = None
    kin_rec = env.arm_kinematics(receiver) if callable(getattr(env, "arm_kinematics", None)) else None
    kin_giv = env.arm_kinematics(giver) if callable(getattr(env, "arm_kinematics", None)) else None
    objects_now = {name: env.object_pose(name) for name in frame.objects}

    for cand_name, target_pt in meeting_candidates:
        for yaw_deg, grasp_rel in rel_rotations:
            def eval_poses(q_vec):
                data.qpos[indices] = q_vec
                mujoco.mj_kinematics(model, data)
                dr = data.site_xmat[s_giver].reshape(3, 3)
                op = data.site_xpos[s_giver] + dr @ grasp_offset
                rr = dr @ grasp_rel
                rp = op + rr @ rec_offset
                return dr, op, rr, rp

            def residual(q_vec):
                dr, op, rr, rp = eval_poses(q_vec)
                out = np.empty((12 + n_q) if upright_only else (9 + n_q), dtype=float)
                out[:3] = data.site_xpos[s_rec] - rp
                out[3:6] = 0.25 * orientation_error(data.site_xmat[s_rec].reshape(3, 3), rr)
                out[6:9] = 0.40 * (op - target_pt)
                if upright_only:
                    obj_up = (dr @ grasp_rotation) @ up_local
                    out[9:12] = 0.45 * (obj_up - world_up)
                    out[12:] = 0.002 * (q_vec - q_cur_clipped)
                else:
                    # Anchor gently to CURRENT joint posture q_cur_clipped (not home!)
                    out[9:] = 0.002 * (q_vec - q_cur_clipped)
                return out

            for seed in seeds:
                solved = least_squares(
                    residual, seed, bounds=(limits[:, 0], limits[:, 1]), max_nfev=220, ftol=1e-7, xtol=1e-7, gtol=1e-7
                )
                pose_err = float(np.linalg.norm(residual(solved.x)[:6]))
                if pose_err > 0.005:
                    continue

                dr, op, rr, rp = eval_poses(solved.x)
                dr, op, rr, rp = dr.copy(), op.copy(), rr.copy(), rp.copy()
                mujoco.mj_forward(model, data)

                # Arm-arm & arm-table collision check
                blocked = False
                for contact in data.contact:
                    if contact.dist >= -0.001:
                        continue
                    cnames = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(g)) or "" for g in contact.geom]
                    arm_pair = ("left" in cnames[0] and "right" in cnames[1]) or (
                        "right" in cnames[0] and "left" in cnames[1]
                    )
                    table_pair = "cell_table" in " ".join(cnames) and any("finger" in n or "link" in n for n in cnames)
                    if arm_pair or table_pair:
                        blocked = True
                        break
                if blocked:
                    continue

                q_don = solved.x[slices[giver]].copy()
                q_rec = solved.x[slices[receiver]].copy()

                # Check receiver standoff (7cm / 9cm along receiver's approach axis) & donor withdraw (7cm)
                standoff_sol = None
                standoff_pos = None
                for dist in (0.07, 0.09, 0.05):
                    st_pos = rp + rr[:, 2] * dist
                    if kin_rec is not None:
                        q_st, p_err, o_err = _solve_dls_min_effort(
                            kin_rec, limits_raw[slices[receiver]], st_pos, rr, q_rec, q_now[receiver], pos_tol=0.004, rot_tol=0.04
                        )
                        if p_err <= 0.004 and o_err <= 0.04 and _limits_margin(q_st, limits_raw[slices[receiver]]) >= 0.02:
                            standoff_sol = q_st
                            standoff_pos = st_pos
                            break
                    else:
                        standoff_sol = q_rec
                        standoff_pos = st_pos
                        break
                if standoff_sol is None:
                    continue

                if kin_giv is not None:
                    wd_pos = (op - dr @ grasp_offset) + dr[:, 2] * 0.07
                    q_wd, p_err, o_err = _solve_dls_min_effort(
                        kin_giv, limits_raw[slices[giver]], wd_pos, dr, q_don, q_don, pos_tol=0.006, rot_tol=0.06
                    )
                    if p_err > 0.006 or o_err > 0.06:
                        continue

                # Check receiver transit from q_now[receiver] -> standoff_sol clears resting objects
                if kin_rec is not None:
                    clear_rec, _ = path_is_clear_generic(
                        env, receiver, [q_now[receiver], standoff_sol], objects=objects_now, min_clearance_m=0.015
                    )
                    if not clear_rec:
                        continue

                total_l1 = weighted_l1(q_don, q_now[giver], w) + weighted_l1(standoff_sol, q_now[receiver], w) + weighted_l1(q_rec, standoff_sol, w)
                # Prefer closer to destination_hint slightly if ties occur
                hint_penalty = 0.0 if destination_hint is None else 0.3 * float(np.linalg.norm(op[:2] - destination_hint[:2]))
                tilt_penalty = 0.0
                if upright_only:
                    obj_up_final = (dr @ grasp_rotation) @ up_local
                    tilt_rad = float(np.arccos(np.clip(float(obj_up_final[2]), -1.0, 1.0)))
                    tilt_penalty = 4.0 * tilt_rad
                score = total_l1 + hint_penalty + tilt_penalty
                if best_plan is None or score < best_plan.total_joint_l1:
                    donor_site = op - dr @ grasp_offset
                    best_plan = MinimalHandoverPlan(
                        giver=giver,
                        receiver=receiver,
                        obj=obj,
                        meeting_point=op,
                        donor_q=q_don,
                        donor_site=donor_site,
                        donor_rot=dr,
                        receiver_q_standoff=standoff_sol,
                        receiver_standoff_pos=standoff_pos,
                        receiver_q_pinch=q_rec,
                        receiver_pinch_pos=rp,
                        receiver_rot=rr,
                        receiver_bias=nominal_bias,
                        coupled_residual=pose_err,
                        total_joint_l1=score,
                        meeting_name=f"{cand_name}_yaw{int(yaw_deg)}",
                    )
                break  # current seed solved cleanly for this meeting+yaw
    return best_plan


def plan_minimal_safe_retreat(
    env,
    controller,
    arm: str,
    *,
    min_clearance_m: float = 0.040,
    target_clearance_m: float = 0.015,
    prefer_home: bool = False,
) -> tuple[list[np.ndarray], float, str]:
    """Find a collision-clear home or safe upright park posture for an empty arm.

    Prioritizes returning to `model_home` cleanly (via minimal transit) whenever
    `model_home` has realistic clearance (`target_clearance_m`, default 15 mm), without
    arbitrary `free_z_rot=True` wrist twisting. Falls back to an upright `park_above_home`
    or upright local retreat only when `model_home` itself is obstructed.
    """
    q_now = np.asarray(env.arm_qpos(arm), float)
    home_q = np.asarray(env.home_arm_qpos(arm), float)
    limits = np.asarray(env.arm_limits(arm), float)
    w = effort_weights(len(q_now))

    try:
        objects = {name: env.object_pose(name) for name in _env_object_names(env)}
    except Exception:
        objects = {}

    if not objects:
        return [q_now, home_q], weighted_l1(home_q, q_now, w), "direct_home"

    # 1) When not explicitly asked to home, skip motion if current posture already clears min_clearance_m
    is_clear_now, gap_now = path_is_clear_generic(
        env, arm, [q_now, q_now], objects=objects, min_clearance_m=min_clearance_m
    )
    if not prefer_home and is_clear_now and gap_now >= min_clearance_m:
        return [q_now, q_now], 0.0, "already_clear"

    # 2) Prefer model_home whenever model_home itself is collision-clear (>= target_clearance_m)
    clear_home_end, _ = path_is_clear_generic(
        env, arm, [home_q, home_q], objects=objects, min_clearance_m=target_clearance_m
    )
    if clear_home_end:
        if np.max(np.abs(q_now - home_q)) <= 0.015:
            return [q_now, home_q], weighted_l1(home_q, q_now, w), "model_home"
        direct_clear, _ = path_is_clear_generic(
            env,
            arm,
            [q_now, home_q],
            objects=objects,
            min_clearance_m=target_clearance_m,
            allow_clearance_exit=True,
        )
        if direct_clear:
            return [q_now, home_q], weighted_l1(home_q, q_now, w), "model_home"
        transit, _ = plan_minimal_transit(
            env,
            controller,
            arm,
            home_q,
            q_start=q_now,
            min_clearance_m=target_clearance_m,
            allow_clearance_exit=True,
        )
        if transit is not None:
            effort = sum(weighted_l1(b, a, w) for a, b in zip(transit, transit[1:]))
            return transit, effort, "transit_home"

    # 3) When model_home is obstructed (e.g., stacked cube under home), park upright above home
    try:
        kin = env.arm_kinematics(arm)
        home_pos, home_rot = _pose_of(kin, home_q)
        for dz in (0.06, 0.10, 0.14):
            target = home_pos + np.array([0.0, 0.0, dz])
            sol = solve_minimal_ik(
                env, controller, arm, target, home_rot, q_now=home_q, free_z_rot=False, limit_margin=0.03
            )
            if sol is None:
                continue
            clear_end, _ = path_is_clear_generic(
                env, arm, [sol.q, sol.q], objects=objects, min_clearance_m=target_clearance_m
            )
            if not clear_end:
                continue
            transit_up, _ = plan_minimal_transit(
                env,
                controller,
                arm,
                sol.q,
                q_start=q_now,
                min_clearance_m=target_clearance_m,
                allow_clearance_exit=True,
            )
            if transit_up is not None:
                effort = sum(weighted_l1(b, a, w) for a, b in zip(transit_up, transit_up[1:]))
                return transit_up, effort, f"park_above_home_{int(dz * 100)}"
    except Exception:
        pass

    # 4) Fallback: partial_home or upright local_retreat (NO free_z_rot wrist twisting!)
    candidates: list[tuple[str, list[np.ndarray], float]] = []
    for alpha in (0.75, 0.50, 0.25):
        q_blend = (1.0 - alpha) * q_now + alpha * home_q
        candidates.append((f"partial_home_{int(alpha * 100)}", [q_now, q_blend], weighted_l1(q_blend, q_now, w)))

    try:
        ee_now, rot_now = env.ee_pose(arm)
        nearest_pos = min(
            (np.asarray(p, float) for p, _ in objects.values()),
            key=lambda p: float(np.linalg.norm(p - ee_now)),
        )
        away = ee_now - nearest_pos
        away[2] = 0.0
        if np.linalg.norm(away) > 1e-6:
            away = away / np.linalg.norm(away)
        else:
            away = np.array([0.0, 1.0 if arm == "left" else -1.0, 0.0])

        for dist_xy, dz in ((0.0, 0.09), (0.05, 0.04), (0.08, 0.06)):
            target = ee_now + away * dist_xy + np.array([0.0, 0.0, dz])
            sol = solve_minimal_ik(env, controller, arm, target, rot_now, q_now=q_now, free_z_rot=False)
            if sol is not None and _limits_margin(sol.q, limits) >= 0.04:
                candidates.append((f"local_retreat_{int(dist_xy * 100)}_{int(dz * 100)}", [q_now, sol.q], sol.effort_l1))
    except Exception:
        pass

    req_end = min(min_clearance_m, target_clearance_m) if prefer_home else target_clearance_m
    for label, route, effort in candidates:
        clear_end, _ = path_is_clear_generic(
            env, arm, [route[-1], route[-1]], objects=objects, min_clearance_m=req_end
        )
        if not clear_end:
            continue
        clear_path, _ = path_is_clear_generic(
            env, arm, route, objects=objects, min_clearance_m=min(0.015, req_end), allow_clearance_exit=True
        )
        if clear_path:
            return route, effort, label

    # Last resort: stay put if current posture is collision-free; never force a colliding home move
    clear_now_safe, _ = path_is_clear_generic(
        env, arm, [q_now, q_now], objects=objects, min_clearance_m=min(0.003, target_clearance_m)
    )
    if is_clear_now or clear_now_safe:
        return [q_now, q_now], 0.0, "already_clear"
    return [q_now, home_q], weighted_l1(home_q, q_now, w), "fallback_home"
