"""The 4 universal contact-mode primitives of the Body/Cerebellum layer.

Every manipulation task executes through:
1. transit               (empty-limb collision-clear minimum-effort motion)
2. engage_contact        (freedom-aware pinch + integrated verification lift)
3. transport_constrained (PlaceConstraint / TransferConstraint / PourConstraint)
4. release_contact       (physical unpinch + minimal clear retreat)
"""
from __future__ import annotations

import logging
import time
from typing import Callable, Sequence

import numpy as np
from scipy.spatial.transform import Rotation

from backend.app.body.contracts import (
    BodyGoal,
    PlaceConstraint,
    PoseFreedom,
    PourConstraint,
    SafetyConstraints,
    TransferConstraint,
)
from backend.app.body.solver import (
    COLLISION_FREE_MARGIN_M,
    HeldObjectSpec,
    _pose_of,
    _solve_dls_min_effort,
    effort_weights,
    path_is_clear_generic,
    plan_minimal_handover,
    plan_minimal_safe_retreat,
    plan_minimal_transit,
    solve_minimal_ik,
    weighted_l1,
)
from backend.app.control.motion import joint_spline
from backend.app.simulation.openarm_v2.definition import FINGERTIP_MIDPOINT

logger = logging.getLogger(__name__)


def _route_duration(route: list[np.ndarray], *, speed_rad_s: float = 1.35, min_duration: float = 0.25) -> float:
    if len(route) < 2:
        return min_duration
    total_max = sum(float(np.max(np.abs(b - a))) for a, b in zip(route, route[1:]))
    return max(min_duration, total_max / speed_rad_s)


def _end_pose_for_route(env, arm: str, q_end: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    try:
        kin = env.arm_kinematics(arm)
        pos, rot = _pose_of(kin, q_end)
        return np.asarray(pos, float), np.asarray(rot, float)
    except Exception:
        return env.ee_pose(arm)


def _grasp_rotation_for_yaw(yaw_deg: float, tilt_deg: float = 10.0) -> np.ndarray:
    base = np.array([[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]], dtype=float)
    tilt = np.deg2rad(tilt_deg)
    rot_tilt = np.array(
        [[np.cos(tilt), 0.0, np.sin(tilt)], [0.0, 1.0, 0.0], [-np.sin(tilt), 0.0, np.cos(tilt)]],
        dtype=float,
    )
    return Rotation.from_euler("z", yaw_deg, degrees=True).as_matrix() @ (base @ rot_tilt)


class BodyExecutor:
    """Executes Brain goals through the 4 universal Body primitives."""

    def __init__(self, env, controller):
        self.env = env
        self.controller = controller
        self._speed_scale: float = 1.0

    def _require_hold(self, arm: str, obj: str) -> None:
        from backend.app.skills.robot_skills import SkillError

        if not self.env.pinch_established(obj, arm):
            raise SkillError("GRASP_LOST", f"{arm} no longer holds {obj}")

    def _object_names(self) -> tuple[str, ...]:
        names = getattr(self.env, "object_names", None)
        return tuple(names) if names is not None else tuple(self.env.frame().objects)

    def held_object(self, arm: str) -> str | None:
        return next((obj for obj in self._object_names() if self.env.pinch_established(obj, arm)), None)

    def _idle_fluid_guard(self):
        """Skip SPH substeps only while empty arms move and the vessel+fluid are completely stationary."""
        import contextlib

        @contextlib.contextmanager
        def _ctx():
            sim = getattr(getattr(self.env, "_scene", None), "sim", None)
            wine_active = bool(getattr(self.env, "_active_wine", False) and getattr(self.env, "_wine", None))
            if sim is None or not wine_active or getattr(sim, "_rigid_only", False):
                yield
                return
            try:
                st = self.env.fluid_state()
                can_skip = st.get("in_flight_ml", 0.0) == 0.0 and all(
                    self.env.object_linear_speed(name) < 0.005 for name in self._object_names()
                )
            except Exception:
                can_skip = False
            if not can_skip:
                yield
                return
            sim._rigid_only = True
            try:
                yield
            finally:
                sim._rigid_only = False

        return _ctx()

    def _move_joint_route(
        self,
        arm: str,
        route: list[np.ndarray],
        *,
        duration: float | None = None,
        trajectory_speed: float = 1.0,
        phase: str = "body_motion",
        on_sample: Callable[[], None] | None = None,
    ):
        from backend.app.skills.robot_skills import SkillError

        if len(route) < 2 or np.max(np.abs(route[-1] - route[0])) < 1e-4:
            return None
        pos_end, rot_end = _end_pose_for_route(self.env, arm, route[-1])
        dur = _route_duration(route) if duration is None else duration
        eff_speed = float(np.clip(trajectory_speed * self._speed_scale, 0.35, 1.35))
        res = self.controller.move_to_site(
            arm,
            pos_end,
            rot_end,
            planned_joints=route,
            duration=dur,
            scale_speed=True,
            trajectory_speed=eff_speed,
            phase=phase,
            on_sample=on_sample,
        )
        if not res.success:
            err = SkillError(res.error or "MOTION_BLOCKED", f"Motion blocked in {phase}")
            err.evidence = {
                "phase": phase,
                "position_error": res.position_error,
                "rotation_error": res.rotation_error,
            }
            raise err
        return res

    # -- Primitive 1: transit -------------------------------------------------

    def transit(
        self,
        arm: str,
        q_goal: np.ndarray,
        *,
        allowed_objects: set[str] | None = None,
        safety: SafetyConstraints | None = None,
        phase: str = "transit",
        on_sample: Callable[[], None] | None = None,
    ) -> dict:
        from backend.app.skills.robot_skills import SkillError

        safety = safety or SafetyConstraints()
        route, gap = plan_minimal_transit(
            self.env,
            self.controller,
            arm,
            q_goal,
            allowed_objects=allowed_objects,
            min_clearance_m=safety.min_obstacle_clearance_m,
            target_clearance_m=safety.target_body_clearance_m,
        )
        if route is None:
            raise SkillError("COLLISION_PATH", f"No clear transit route for {arm}")
        self._move_joint_route(arm, route, phase=phase, on_sample=on_sample)
        return {"arm": arm, "waypoints": len(route), "clearance_m": gap}

    def _object_horizontal_radius(self, obj: str) -> float:
        try:
            b = np.asarray(self.env.object_bounds(obj), float)
            return max(0.015, 0.5 * float(max(b[1, 0] - b[0, 0], b[1, 1] - b[0, 1])))
        except Exception:
            return 0.025

    def _table_release_z(self, obj: str, zone_pos: np.ndarray) -> float:
        obj_pos, _ = self.env.object_pose(obj)
        try:
            b = np.asarray(self.env.object_bounds(obj), float)
            down_extent = max(0.015, float(obj_pos[2] - b[0, 2]))
        except Exception:
            down_extent = 0.022
        surface_z = max(float(getattr(self.env, "table_height", 1.0)), float(zone_pos[2]))
        # Tall objects (e.g. bottles) seat gently ~6 mm above surface to avoid tipping;
        # compact objects release ~14 mm above surface.
        drop_margin = 0.006 if down_extent > 0.045 else 0.014
        return surface_z + down_extent + drop_margin

    # -- Primitive 2: engage_contact ------------------------------------------

    def engage_contact(
        self,
        arm: str,
        obj: str,
        freedom: PoseFreedom | None = None,
        safety: SafetyConstraints | None = None,
        *,
        preferred_yaw_deg: float | None = None,
    ) -> dict:
        from backend.app.skills.robot_skills import SkillError

        freedom = freedom or PoseFreedom()
        safety = safety or SafetyConstraints()
        if self.held_object(arm):
            raise SkillError("HAND_OCCUPIED", f"{arm} is already holding an object")

        self.controller.wait_gripper(arm, False, 0.35)
        obj_pos, obj_rot = self.env.object_pose(obj)
        q_now = np.asarray(self.env.arm_qpos(arm), float)
        w = effort_weights(len(q_now))

        # Generate geometrically natural approach orientations from object PoseFreedom (no object-name heuristics)
        if freedom.symmetric_faces == 4:
            obj_yaw = float(np.rad2deg(np.arctan2(obj_rot[1, 0], obj_rot[0, 0])))
            primary_yaws = [
                (obj_yaw + d, 10.0)
                for d in (0.0, 90.0, -90.0, 180.0, 15.0, -15.0, 30.0, -30.0, 45.0, -45.0, 60.0, -60.0)
            ]
            backup_yaws = [
                (obj_yaw + d, tilt)
                for tilt in (35.0, 55.0, 75.0)
                for d in (0.0, 90.0, -90.0, 180.0, 45.0, -45.0)
            ]
        else:
            pref = float(preferred_yaw_deg) if preferred_yaw_deg is not None else 0.0
            ordered_yaws: list[float] = []
            for y in (pref, 0.0, -15.0, 15.0, pref - 15.0, pref + 15.0, -30.0, 30.0, -45.0, 45.0, -60.0, 60.0, 90.0, -90.0):
                if all(abs(y - existing) > 4.0 for existing in ordered_yaws):
                    ordered_yaws.append(y)
            primary_yaws = [(y, 10.0) for y in ordered_yaws[:8]] + [(y, 0.0) for y in ordered_yaws[:4]]
            backup_yaws = [(y, 10.0) for y in ordered_yaws[8:]] + [(y, 20.0) for y in ordered_yaws[:6]]

        objects_now = {name: self.env.object_pose(name) for name in self._object_names()}
        stationary = {name: pos.copy() for name, (pos, _) in objects_now.items()}

        def guard_approach():
            for name, ref_pos in stationary.items():
                disp = float(np.linalg.norm(self.env.object_pose(name)[0] - ref_pos))
                if disp > safety.max_disturbance_m:
                    err = SkillError("APPROACH_COLLISION", f"Approach disturbed {name} by {disp*1000:.1f} mm")
                    err.evidence = {"object": name, "displacement_m": disp, "phase": "engage_contact"}
                    raise err

        half_xy = self._object_horizontal_radius(obj)
        standoffs = (half_xy + 0.045, half_xy + 0.025)
        pref_clr = safety.min_obstacle_clearance_m
        hard_clr = min(pref_clr, COLLISION_FREE_MARGIN_M)
        ik_margin = min(safety.joint_limit_margin_rad, 0.02)

        best_plan = None

        def _search_candidates(candidates: list[tuple[float, float]], *, fast_only: bool, allow_two_stage: bool) -> None:
            nonlocal best_plan
            for yaw_deg, tilt_deg in candidates:
                rot = _grasp_rotation_for_yaw(yaw_deg, tilt_deg=tilt_deg)
                finger_dir = rot @ np.array([0.0, 0.0, -1.0])
                pinch_pos = obj_pos - rot @ FINGERTIP_MIDPOINT[arm]

                sol_pinch = solve_minimal_ik(
                    self.env, self.controller, arm, pinch_pos, rot, q_now=q_now, free_z_rot=False,
                    limit_margin=ik_margin,
                )
                if sol_pinch is None:
                    continue

                for standoff_m in standoffs:
                    standoff_pos = pinch_pos - standoff_m * finger_dir
                    sol_standoff = solve_minimal_ik(
                        self.env, self.controller, arm, standoff_pos, rot, q_now=q_now, free_z_rot=False,
                        limit_margin=ik_margin,
                    )
                    if sol_standoff is None:
                        continue
                    sol_pinch_near = solve_minimal_ik(
                        self.env, self.controller, arm, pinch_pos, rot, q_now=sol_standoff.q, free_z_rot=False,
                        limit_margin=ik_margin,
                    )
                    if sol_pinch_near is None:
                        continue

                    # 1) Final slide-in must be collision-free against all non-target obstacles
                    slide_ok, slide_gap = path_is_clear_generic(
                        self.env,
                        arm,
                        [sol_standoff.q, sol_pinch_near.q],
                        objects=objects_now,
                        allowed_objects={obj},
                        min_clearance_m=hard_clr,
                        target_clearance_m=safety.target_body_clearance_m,
                    )
                    if not slide_ok:
                        continue

                    # 2) Transit to standoff: prefers pref_clr, accepts best collision-free route (>= hard_clr)
                    transit_route, transit_gap = plan_minimal_transit(
                        self.env,
                        self.controller,
                        arm,
                        sol_standoff.q,
                        q_start=q_now,
                        allowed_objects=set(),
                        min_clearance_m=pref_clr,
                        hard_clearance_m=hard_clr,
                        allow_two_stage=allow_two_stage,
                        fast_only=fast_only,
                    )
                    if transit_route is None:
                        continue

                    eff_gap = min(transit_gap, slide_gap)
                    total_effort = (
                        sum(weighted_l1(b, a, w) for a, b in zip(transit_route, transit_route[1:]))
                        + weighted_l1(sol_pinch_near.q, sol_standoff.q, w)
                    )
                    # Prefer collision-free routes with larger clearance margin and smaller joint excursion
                    score = total_effort - 60.0 * min(eff_gap, pref_clr)
                    if best_plan is None or score < best_plan[0]:
                        best_plan = (score, total_effort, eff_gap, transit_route, sol_standoff.q, sol_pinch_near.q, rot, yaw_deg, tilt_deg)
                    break

                if best_plan is not None and best_plan[2] >= min(pref_clr, 0.018) and best_plan[1] < 3.5:
                    return

        _search_candidates(primary_yaws, fast_only=True, allow_two_stage=False)
        if best_plan is None:
            _search_candidates(primary_yaws[:6], fast_only=False, allow_two_stage=True)
        if best_plan is None:
            _search_candidates(backup_yaws, fast_only=True, allow_two_stage=False)

        if best_plan is None:
            raise SkillError("APPROACH_PATH_UNAVAILABLE", f"No collision-clear pinch route found for {arm} -> {obj}")

        _, _, _, transit_route, q_standoff, q_pinch, grasp_rot, yaw_deg, tilt_deg = best_plan

        # Step 1 & 2: empty-arm approach to standoff and gentle slide-in (skip SPH while bottle is untouched)
        with self._idle_fluid_guard():
            self._move_joint_route(arm, transit_route, phase="approach", on_sample=guard_approach)
            guard_approach()

            # Step 2: gentle slide to pinch (re-aim slightly if object shifted <= 4mm)
            q_cur = np.asarray(self.env.arm_qpos(arm), float)
            obs_pos, _ = self.env.object_pose(obj)
            if np.linalg.norm(obs_pos - obj_pos) > 0.0005:
                pinch_now = obs_pos - grasp_rot @ FINGERTIP_MIDPOINT[arm]
                sol_reaim = solve_minimal_ik(self.env, self.controller, arm, pinch_now, grasp_rot, q_now=q_cur)
                if sol_reaim is not None:
                    q_pinch = sol_reaim.q
            self._move_joint_route(
                arm,
                [q_cur, q_pinch],
                duration=max(0.30, _route_duration([q_cur, q_pinch], speed_rad_s=0.75)),
                trajectory_speed=0.45,
                phase="approach",
                on_sample=guard_approach,
            )
            guard_approach()

        # Step 3: physical pinch + single integrated verification/clearance lift
        before_pos = self.env.object_pose(obj)[0].copy()
        self.controller.wait_gripper(arm, True, 0.55)
        if not self.env.pinch_established(obj, arm):
            raise SkillError("GRASP_FAILED", f"No two-finger contact on {obj} by {arm}")

        # Geometry-derived lift pacing: taller vessels/containers use a gentler initial lift
        try:
            obj_bounds = np.asarray(self.env.object_bounds(obj), float)
            is_tall_vessel = float(obj_bounds[1][2] - obj_bounds[0][2]) > 0.12
        except Exception:
            is_tall_vessel = False
        lift_m = 0.032 if is_tall_vessel else 0.048
        ee_now, rot_now = self.env.ee_pose(arm)
        q_hold = np.asarray(self.env.arm_qpos(arm), float)
        sol_lift = solve_minimal_ik(
            self.env,
            self.controller,
            arm,
            ee_now + np.array([0.0, 0.0, lift_m]),
            rot_now,
            q_now=q_hold,
            free_z_rot=False,
        )
        if sol_lift is not None:
            self._move_joint_route(
                arm,
                [q_hold, sol_lift.q],
                duration=0.65 if is_tall_vessel else 0.45,
                phase="grasp_lift",
                on_sample=lambda: self._require_hold(arm, obj),
            )
        else:
            res = self.controller.move_to_site(
                arm, ee_now + np.array([0.0, 0.0, lift_m]), rot_now, duration=0.55,
                on_sample=lambda: self._require_hold(arm, obj),
            )
            if not res.success:
                raise SkillError(res.error or "IK_FAILURE", "Hold verification lift failed")

        after_pos = self.env.object_pose(obj)[0]
        rose = float(after_pos[2] - before_pos[2])
        if rose < 0.50 * lift_m or not self.env.pinch_established(obj, arm):
            raise SkillError("GRASP_LOST", f"{obj} rose only {rose*1000:.1f} mm during verification lift")

        return {
            "arm": arm,
            "object": obj,
            "yaw_deg": yaw_deg,
            "tilt_deg": tilt_deg,
            "object_rose_m": rose,
            "pinch_contacts": sorted(self.env.object_contacts(obj, arm)),
        }

    # -- Primitive 3: transport_constrained -----------------------------------

    def transport_constrained(
        self,
        arm: str,
        obj: str,
        constraint: PlaceConstraint | TransferConstraint | PourConstraint,
        safety: SafetyConstraints | None = None,
    ) -> dict:
        safety = safety or SafetyConstraints()
        if isinstance(constraint, PlaceConstraint):
            return self._transport_place(arm, obj, constraint, safety)
        if isinstance(constraint, TransferConstraint):
            return self._transport_handover(arm, obj, constraint, safety)
        if isinstance(constraint, PourConstraint):
            return self._transport_pour(arm, obj, constraint, safety)
        raise ValueError(f"Unsupported transport constraint: {type(constraint).__name__}")

    def _transport_place(self, arm: str, obj: str, constraint: PlaceConstraint, safety: SafetyConstraints) -> dict:
        from backend.app.skills.robot_skills import SkillError
        from backend.app.skills.placement_geometry import measure
        from backend.app.skills.spatial_placement import relative_destination

        def _upright_ee_rotation(obj_rot: np.ndarray, ee_rot: np.ndarray) -> tuple[np.ndarray, float]:
            up_ax = int(np.argmax(np.abs(obj_rot[2, :])))
            obj_up = np.asarray(obj_rot[:, up_ax], float) * (1.0 if obj_rot[2, up_ax] >= 0.0 else -1.0)
            obj_up = obj_up / max(1e-9, float(np.linalg.norm(obj_up)))
            world_up = np.array([0.0, 0.0, 1.0], dtype=float)
            tilt_rad = float(np.arccos(np.clip(float(np.dot(obj_up, world_up)), -1.0, 1.0)))
            if tilt_rad < 1e-4:
                return ee_rot.copy(), tilt_rad
            axis = np.cross(obj_up, world_up)
            axis_norm = float(np.linalg.norm(axis))
            if axis_norm < 1e-6:
                r_align = Rotation.from_euler("x", np.pi).as_matrix()
            else:
                r_align = Rotation.from_rotvec((axis / axis_norm) * tilt_rad).as_matrix()
            return r_align @ ee_rot, tilt_rad

        self._require_hold(arm, obj)
        target = constraint.target
        stationary = {
            name: np.asarray(self.env.object_pose(name)[0], float).copy()
            for name in self._object_names()
            if name != obj
        }
        carry_objects = {name: self.env.object_pose(name) for name in stationary}

        def guard_carry():
            self._require_hold(arm, obj)
            for name, ref_pos in stationary.items():
                disp = float(np.linalg.norm(self.env.object_pose(name)[0] - ref_pos))
                if disp > safety.max_disturbance_m:
                    err = SkillError("CARRY_COLLISION", f"Carrying {obj} disturbed {name} by {disp*1000:.1f} mm")
                    err.evidence = {"object": name, "carrying": obj, "displacement_m": disp, "phase": "carry"}
                    raise err

        obj_pos, obj_rot = self.env.object_pose(obj)
        ee_now, rot_now = self.env.ee_pose(arm)
        grasp_offset = rot_now.T @ (obj_pos - ee_now)
        held_spec = HeldObjectSpec.from_env(self.env, arm, obj)
        q_now = np.asarray(self.env.arm_qpos(arm), float)

        ee_rot_upright, tilt_rad = _upright_ee_rotation(obj_rot, rot_now)
        if constraint.freedom.upright_only and tilt_rad > np.deg2rad(4.0):
            table_h = float(getattr(self.env, "table_height", 1.0))
            level_pos = np.array([obj_pos[0], obj_pos[1], max(float(obj_pos[2]), table_h + 0.085)], dtype=float)
            sol_level = solve_minimal_ik(
                self.env,
                self.controller,
                arm,
                level_pos,
                ee_rot_upright,
                q_now=q_now,
                free_z_rot=constraint.freedom.free_z_rot,
                pos_offset_in_rot=grasp_offset,
                obj_center=level_pos,
                limit_margin=safety.joint_limit_margin_rad,
            )
            if sol_level is not None:
                route_level, _ = plan_minimal_transit(
                    self.env,
                    self.controller,
                    arm,
                    sol_level.q,
                    q_start=q_now,
                    objects=carry_objects,
                    min_clearance_m=safety.min_obstacle_clearance_m,
                    allow_clearance_exit=True,
                    held_object=held_spec,
                )
                if route_level is not None:
                    self._move_joint_route(
                        arm,
                        route_level,
                        duration=max(0.35, _route_duration(route_level, speed_rad_s=1.00)),
                        phase="carry_level",
                        on_sample=guard_carry,
                    )
                    guard_carry()
                    obj_pos, obj_rot = self.env.object_pose(obj)
                    ee_now, rot_now = self.env.ee_pose(arm)
                    grasp_offset = rot_now.T @ (obj_pos - ee_now)
                    held_spec = HeldObjectSpec.from_env(self.env, arm, obj)
                    q_now = np.asarray(self.env.arm_qpos(arm), float)
                    ee_rot_upright, tilt_rad = _upright_ee_rotation(obj_rot, rot_now)

        target_base_rot = ee_rot_upright if constraint.freedom.upright_only else rot_now

        is_object_target = target in self._object_names()
        if constraint.relation != "in" or is_object_target:
            requested = np.asarray(
                relative_destination(self.env, obj, target, constraint.relation, arm, constraint.distance_cm),
                dtype=float,
            )
            if constraint.freedom.upright_only and constraint.relation == "on" and tilt_rad > np.deg2rad(6.0):
                bounds = np.asarray(self.env.object_bounds(obj), float)
                support = np.asarray(self.env.object_bounds(target), float)
                flat_half_z = 0.5 * float(np.min(bounds[1] - bounds[0]))
                cur_bottom = float(obj_pos[2] - bounds[0, 2])
                if flat_half_z < cur_bottom:
                    requested[2] = float(support[1, 2]) + flat_half_z + 0.003
            candidates = [requested]
        else:
            zone = np.asarray(self.env.zone_position(target), float)
            for other, pos in self.env.frame().objects.items():
                if other != obj and np.linalg.norm(np.asarray(pos)[:2] - zone[:2]) < 0.075 and abs(pos[2] - zone[2]) < 0.06:
                    raise SkillError("TARGET_OCCUPIED", f"{other} occupies {target}")

            release_z = self._table_release_z(obj, zone)
            requested = np.array([zone[0], zone[1], release_z], dtype=float)

            # Sample inside target region; NO _align_for_placement wrist flip!
            candidates = [requested]
            region = self.env.placement_region(target)
            radius = float(region.get("radius_m") or 0.04)
            step = min(0.02, max(0.008, radius * 0.4))
            for dx, dy in ((step, 0.0), (-step, 0.0), (0.0, step), (0.0, -step)):
                pt = requested.copy()
                pt[0] += dx
                pt[1] += dy
                geom = measure(self.env, obj, target, point=pt)
                if geom.get("contained") is True:
                    candidates.append(pt)

        chosen = None
        for pt in candidates:
            sol = solve_minimal_ik(
                self.env,
                self.controller,
                arm,
                pt,
                target_base_rot,
                q_now=q_now,
                free_z_rot=constraint.freedom.free_z_rot,
                pos_offset_in_rot=grasp_offset,
                obj_center=pt,
                limit_margin=safety.joint_limit_margin_rad,
            )
            if sol is not None:
                chosen = (pt, sol)
                break

        if chosen is None:
            raise SkillError("DESTINATION_UNREACHABLE", f"{arm} cannot reach {target} inside pose freedom")

        desired_obj, sol_dest = chosen

        used_vertical_descent = False
        if constraint.relation == "on" or (constraint.relation == "in" and is_object_target):
            for hover_dz in (0.045, 0.032):
                hover_pos = desired_obj + np.array([0.0, 0.0, hover_dz])
                sol_hover = solve_minimal_ik(
                    self.env,
                    self.controller,
                    arm,
                    hover_pos,
                    sol_dest.rotation,
                    q_now=q_now,
                    free_z_rot=False,
                    pos_offset_in_rot=grasp_offset,
                    obj_center=hover_pos,
                    limit_margin=safety.joint_limit_margin_rad,
                )
                if sol_hover is None:
                    continue
                hover_route, _ = plan_minimal_transit(
                    self.env,
                    self.controller,
                    arm,
                    sol_hover.q,
                    q_start=q_now,
                    objects=carry_objects,
                    min_clearance_m=safety.min_obstacle_clearance_m,
                    allow_clearance_exit=True,
                    held_object=held_spec,
                )
                if hover_route is None:
                    continue
                self._move_joint_route(
                    arm,
                    hover_route,
                    duration=max(0.45, _route_duration(hover_route, speed_rad_s=1.20)),
                    phase="carry",
                    on_sample=guard_carry,
                )
                guard_carry()

                q_hover_cur = np.asarray(self.env.arm_qpos(arm), float)
                sol_descend = solve_minimal_ik(
                    self.env,
                    self.controller,
                    arm,
                    desired_obj,
                    sol_dest.rotation,
                    q_now=q_hover_cur,
                    free_z_rot=False,
                    pos_offset_in_rot=grasp_offset,
                    obj_center=desired_obj,
                    limit_margin=safety.joint_limit_margin_rad,
                )
                q_end = sol_descend.q if sol_descend is not None else sol_dest.q
                mid_desc_pos = 0.5 * (hover_pos + desired_obj)
                sol_mid_desc = solve_minimal_ik(
                    self.env,
                    self.controller,
                    arm,
                    mid_desc_pos,
                    sol_dest.rotation,
                    q_now=0.5 * (q_hover_cur + q_end),
                    free_z_rot=False,
                    pos_offset_in_rot=grasp_offset,
                    obj_center=mid_desc_pos,
                    limit_margin=safety.joint_limit_margin_rad,
                )
                descend_route = [q_hover_cur, sol_mid_desc.q, q_end] if sol_mid_desc is not None else [q_hover_cur, q_end]
                self._move_joint_route(
                    arm,
                    descend_route,
                    duration=max(0.35, _route_duration(descend_route, speed_rad_s=0.65)),
                    trajectory_speed=0.65,
                    phase="carry_descend",
                    on_sample=guard_carry,
                )
                guard_carry()
                used_vertical_descent = True
                break

        if not used_vertical_descent:
            # Plan a collision-free carry route for BOTH the arm AND the held object itself
            carry_allowed = {target} if (is_object_target and constraint.relation in {"on", "in"}) else set()
            route, _ = plan_minimal_transit(
                self.env,
                self.controller,
                arm,
                sol_dest.q,
                q_start=q_now,
                objects=carry_objects,
                allowed_objects=carry_allowed,
                min_clearance_m=safety.min_obstacle_clearance_m,
                allow_clearance_exit=True,
                held_object=held_spec,
            )
            if route is None:
                # Fallback: gentle vertical arc over midpoint when direct/standard detours couldn't clear
                mid_pos = 0.5 * (obj_pos + desired_obj)
                mid_pos[2] = max(obj_pos[2], desired_obj[2]) + 0.065
                sol_mid = solve_minimal_ik(
                    self.env, self.controller, arm, mid_pos, target_base_rot, q_now=0.5 * (q_now + sol_dest.q),
                    free_z_rot=constraint.freedom.free_z_rot, pos_offset_in_rot=grasp_offset, obj_center=mid_pos
                )
                route = [q_now, sol_mid.q, sol_dest.q] if sol_mid is not None else [q_now, sol_dest.q]

            self._move_joint_route(
                arm,
                route,
                duration=max(0.45, _route_duration(route, speed_rad_s=1.20)),
                phase="carry",
                on_sample=guard_carry,
            )
            guard_carry()

        actual = np.asarray(self.env.object_pose(obj)[0], float)
        return {
            "object": obj,
            "target": target,
            "desired": desired_obj.tolist(),
            "actual": actual.tolist(),
            "yaw_shift_deg": sol_dest.yaw_deg,
            "position_error_m": float(np.linalg.norm(actual - desired_obj)),
        }

    def _can_move_bimanual_parallel(
        self,
        giver: str,
        receiver: str,
        route_g: list[np.ndarray],
        route_r: list[np.ndarray],
        *,
        min_arm_gap_m: float = 0.025,
    ) -> bool:
        """Check across synchronized alpha in [0, 1] that both moving arms keep safe separation."""
        try:
            import mujoco
            from backend.app.simulation.openarm_v2.definition import ARM_JOINTS
            from backend.app.simulation.openarm_v2.handover import _compiled_handover_model
            from backend.app.simulation.openarm_v2.kinematics import _arm_clearance_info
            from backend.app.simulation.openarm_v2.scene import resolved_scene_xml

            model = _compiled_handover_model(resolved_scene_xml())
        except Exception:
            return False

        data = mujoco.MjData(model)
        data.qpos[:] = model.key_qpos[0]
        j_g = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in ARM_JOINTS[giver]]
        j_r = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in ARM_JOINTS[receiver]]
        idx_g = np.array([model.jnt_qposadr[j] for j in j_g])
        idx_r = np.array([model.jnt_qposadr[j] for j in j_r])
        root_g = int(model.jnt_bodyid[j_g[0]])
        root_r = int(model.jnt_bodyid[j_r[0]])
        _, geoms_g = _arm_clearance_info(mujoco, model, root_g)
        _, geoms_r = _arm_clearance_info(mujoco, model, root_r)

        c_g = joint_spline(route_g) if len(route_g) > 2 else None
        c_r = joint_spline(route_r) if len(route_r) > 2 else None
        rbound = model.geom_rbound
        limit_mat = rbound[geoms_g, None] + rbound[None, geoms_r] + min_arm_gap_m

        for alpha in np.linspace(0.0, 1.0, 18):
            qg = c_g(alpha) if c_g is not None else (1.0 - alpha) * route_g[0] + alpha * route_g[-1]
            qr = c_r(alpha) if c_r is not None else (1.0 - alpha) * route_r[0] + alpha * route_r[-1]
            data.qpos[idx_g] = qg
            data.qpos[idx_r] = qr
            mujoco.mj_kinematics(model, data)
            pos_g = data.geom_xpos[geoms_g]
            pos_r = data.geom_xpos[geoms_r]
            dists = np.linalg.norm(pos_g[:, None, :] - pos_r[None, :, :], axis=2)
            # Check center-to-center distance minus conservative bounding radii
            if np.any(dists - (rbound[geoms_g, None] + rbound[None, geoms_r]) < min_arm_gap_m):
                gi, ri = np.nonzero(dists <= limit_mat)
                for a_i, b_i in zip(gi.tolist(), ri.tolist()):
                    gap = mujoco.mj_geomDistance(model, data, int(geoms_g[a_i]), int(geoms_r[b_i]), min_arm_gap_m, None)
                    if gap < min_arm_gap_m:
                        return False
        return True

    def _execute_bimanual_parallel(
        self,
        giver: str,
        receiver: str,
        q_g_goal: np.ndarray,
        q_r_goal: np.ndarray,
        obj: str,
    ) -> None:
        from backend.app.skills.robot_skills import SkillError

        qg0 = np.asarray(self.env.arm_qpos(giver), float)
        qr0 = np.asarray(self.env.arm_qpos(receiver), float)
        dg = float(np.max(np.abs(q_g_goal - qg0)))
        dr = float(np.max(np.abs(q_r_goal - qr0)))
        duration = max(0.35, max(dg, dr) / 1.25)
        dt = float(self.env.timestep)
        steps = max(2, int(np.ceil(duration / dt)))
        duration = steps * dt
        command_steps = max(1, int(round(0.004 / dt)))

        self.controller.set_gripper(receiver, False)
        self.env.configure_motion_response(self.controller.motion_speed)

        completed = False
        try:
            for idx in range(0, steps, command_steps):
                if self.controller.stop_requested():
                    raise SkillError("STOPPED", "Bimanual handover stopped")
                frac = idx / steps
                alpha = frac**3 * (10.0 - 15.0 * frac + 6.0 * frac**2)
                alpha_dot = 30.0 * frac**2 * (1.0 - frac) ** 2 / duration
                ref_g = qg0 + (q_g_goal - qg0) * alpha
                ref_r = qr0 + (q_r_goal - qr0) * alpha
                vel_g = (q_g_goal - qg0) * alpha_dot
                vel_r = (q_r_goal - qr0) * alpha_dot
                self.env.set_arm(giver, ref_g, velocities=vel_g)
                self.env.set_arm(receiver, ref_r, velocities=vel_r)
                self.env.step(min(command_steps, steps - idx))
                if idx % max(command_steps, round(0.02 / dt)) == 0:
                    self._require_hold(giver, obj)
            completed = True
        finally:
            self.env.set_arm(giver, q_g_goal if completed else self.env.arm_qpos(giver))
            self.env.set_arm(receiver, q_r_goal if completed else self.env.arm_qpos(receiver))

        self.env.step(max(1, round(0.15 / dt)))
        self._require_hold(giver, obj)

    def _transport_handover(self, giver: str, obj: str, constraint: TransferConstraint, safety: SafetyConstraints) -> dict:
        from backend.app.skills.robot_skills import SkillError

        receiver = constraint.receiver
        self._require_hold(giver, obj)
        if self.held_object(receiver):
            raise SkillError("HAND_OCCUPIED", f"{receiver} is already occupied")

        plan = plan_minimal_handover(
            self.env,
            self.controller,
            giver,
            obj,
            destination_hint=constraint.destination_hint,
            upright_only=constraint.freedom.upright_only,
        )
        if plan is None:
            raise SkillError("HANDOVER_UNREACHABLE", f"No q_now-anchored handover found for {giver} -> {receiver}")

        qg0 = np.asarray(self.env.arm_qpos(giver), float)
        qr0 = np.asarray(self.env.arm_qpos(receiver), float)
        held_spec = HeldObjectSpec.from_env(self.env, giver, obj)
        other_objs = {name: self.env.object_pose(name) for name in self._object_names() if name != obj}
        donor_direct_clear, _ = path_is_clear_generic(
            self.env,
            giver,
            [qg0, plan.donor_q],
            objects=other_objs,
            min_clearance_m=COLLISION_FREE_MARGIN_M,
            allow_clearance_exit=True,
            held_object=held_spec,
        )
        parallel_ok = donor_direct_clear and self._can_move_bimanual_parallel(
            giver, receiver, [qg0, plan.donor_q], [qr0, plan.receiver_q_standoff]
        )

        if parallel_ok:
            self._execute_bimanual_parallel(giver, receiver, plan.donor_q, plan.receiver_q_standoff, obj)
        else:
            donor_route, _ = plan_minimal_transit(
                self.env,
                self.controller,
                giver,
                plan.donor_q,
                q_start=qg0,
                objects=other_objs,
                min_clearance_m=safety.min_obstacle_clearance_m,
                allow_clearance_exit=True,
                held_object=held_spec,
            )
            self._move_joint_route(
                giver,
                donor_route if donor_route is not None else [qg0, plan.donor_q],
                phase="handover_donor",
                on_sample=lambda: self._require_hold(giver, obj),
            )
            self.controller.wait_gripper(receiver, False, 0.35)
            rec_route, _ = plan_minimal_transit(
                self.env,
                self.controller,
                receiver,
                plan.receiver_q_standoff,
                q_start=qr0,
                objects=other_objs,
                min_clearance_m=safety.min_obstacle_clearance_m,
                allow_clearance_exit=True,
            )
            self._move_joint_route(
                receiver,
                rec_route if rec_route is not None else [qr0, plan.receiver_q_standoff],
                phase="handover_receiver",
            )

        self.env.step(max(1, round(0.12 / self.env.timestep)))
        self._require_hold(giver, obj)

        # Re-observe actual held object position after donor arrival for exact pinch insertion
        cube_now, cube_rot_now = self.env.object_pose(obj)
        ee_g_now, rot_g_now = self.env.ee_pose(giver)
        # Keep receiver orientation consistent with donor's actual arrival frame
        rot_delta = rot_g_now @ plan.donor_rot.T
        rec_rot = rot_delta @ plan.receiver_rot
        rec_site_now = (
            cube_now + rec_rot @ np.array([0.0, 0.0, plan.receiver_bias]) - rec_rot @ FINGERTIP_MIDPOINT[receiver]
        )
        qr_standoff = np.asarray(self.env.arm_qpos(receiver), float)
        sol_pinch = solve_minimal_ik(
            self.env, self.controller, receiver, rec_site_now, rec_rot, q_now=qr_standoff
        )
        q_rec_pinch = sol_pinch.q if sol_pinch is not None else plan.receiver_q_pinch
        # Add 1 Cartesian midpoint so open fingers approach linearly onto the cube faces
        mid_site = 0.5 * (self.env.ee_pose(receiver)[0] + rec_site_now)
        sol_mid = solve_minimal_ik(
            self.env, self.controller, receiver, mid_site, rec_rot, q_now=0.5 * (qr_standoff + q_rec_pinch)
        )
        insert_route = [qr_standoff, sol_mid.q, q_rec_pinch] if sol_mid is not None else [qr_standoff, q_rec_pinch]

        cube_before_insert = cube_now.copy()
        self._move_joint_route(
            receiver,
            insert_route,
            duration=max(0.45, _route_duration(insert_route, speed_rad_s=0.80)),
            trajectory_speed=0.65,
            phase="handover_insert",
            on_sample=lambda: self._require_hold(giver, obj),
        )
        disp = float(np.linalg.norm(self.env.object_pose(obj)[0] - cube_before_insert))
        if disp > 0.008:
            raise SkillError("HANDOVER_APPROACH_COLLISION", f"Receiver displaced held {obj} by {disp*1000:.1f} mm")

        self.controller.wait_gripper(receiver, True, 0.55)
        if not self.env.pinch_established(obj, receiver):
            for retry in range(3):
                self.controller.wait_gripper(receiver, False, 0.30)
                cube_r, _ = self.env.object_pose(obj)
                site_r = cube_r + rec_rot @ np.array([0.0, 0.0, plan.receiver_bias]) - rec_rot @ FINGERTIP_MIDPOINT[receiver]
                adj = rec_rot @ np.array([0.0, 0.0, 0.003 * (retry + 1)])
                sol_adj = solve_minimal_ik(
                    self.env, self.controller, receiver, site_r + adj, rec_rot, q_now=self.env.arm_qpos(receiver)
                )
                if sol_adj is not None:
                    self._move_joint_route(receiver, [self.env.arm_qpos(receiver), sol_adj.q], duration=0.25, phase="handover_adjust")
                self.controller.wait_gripper(receiver, True, 0.55)
                if self.env.pinch_established(obj, receiver):
                    break

        if not self.env.pinch_established(obj, receiver):
            raise SkillError("HANDOVER_NO_RECEIVER_PINCH", f"{receiver} failed to pinch {obj}")

        # Release donor & withdraw cleanly
        self.controller.wait_gripper(giver, False, 0.35)
        donor_ee, donor_rot = self.env.ee_pose(giver)
        qg_cur = np.asarray(self.env.arm_qpos(giver), float)
        sol_wd = solve_minimal_ik(
            self.env, self.controller, giver, donor_ee + donor_rot[:, 2] * 0.075, donor_rot, q_now=qg_cur
        )
        if sol_wd is not None:
            self._move_joint_route(giver, [qg_cur, sol_wd.q], duration=0.35, phase="handover_withdraw")
        if self.env.object_contacts(obj, giver):
            raise SkillError("HANDOVER_DONOR_CONTACT", f"{giver} still touches {obj}")

        self._require_hold(receiver, obj)
        before_lift = self.env.object_pose(obj)[0].copy()
        ee_rec, rot_rec = self.env.ee_pose(receiver)
        qr_hold = np.asarray(self.env.arm_qpos(receiver), float)
        sol_verify = solve_minimal_ik(
            self.env, self.controller, receiver, ee_rec + np.array([0.0, 0.0, 0.025]), rot_rec, q_now=qr_hold
        )
        if sol_verify is not None:
            self._move_joint_route(
                receiver, [qr_hold, sol_verify.q], duration=0.30, phase="handover_verify",
                on_sample=lambda: self._require_hold(receiver, obj),
            )
        rose = float(self.env.object_pose(obj)[0][2] - before_lift[2])
        if rose < 0.012:
            raise SkillError("HANDOVER_LOST", f"{obj} did not follow {receiver} lift ({rose*1000:.1f} mm)")

        return {
            "object": obj,
            "giver": giver,
            "receiver": receiver,
            "meeting": plan.meeting_name,
            "parallel_staging": parallel_ok,
            "coupled_residual": plan.coupled_residual,
            "object_rose_m": rose,
        }

    def _transport_pour(self, arm: str, obj: str, constraint: PourConstraint, safety: SafetyConstraints) -> dict:
        """Closed-loop fluid pouring from first-principles hydrostatics, ballistic jet aiming, and fluid_state() servo.

        Computes spillover onset angle from vessel cavity geometry + remaining liquid volume,
        aims the parabolic exit stream inside the target cavity, bounds angular rate to the first
        slosh natural mode, regulates flow rate dynamically, and closes smoothly before overshoot.
        """
        from backend.app.body.fluid import FluidPourModel, VesselProfile
        from backend.app.skills.robot_skills import SkillError
        from backend.app.simulation.genesis_backend.wine import BOTTLE_START, vessel_clearance

        self._require_hold(arm, obj)
        target = constraint.target_vessel
        initial = self.env.fluid_state()
        if initial["spilled_ml"] > constraint.max_spill_ml:
            raise SkillError("SCENE_HAS_SPILL", "Scene already exceeds spill limit")
        min_reserve_ml = 0.5 if constraint.pour_all else 1.0
        if initial["bottle_ml"] < constraint.target_volume_ml + min_reserve_ml:
            if constraint.pour_all and initial["bottle_ml"] > 1.0:
                effective_target_ml = max(1.0, float(initial["bottle_ml"]) - 0.5)
            else:
                raise SkillError("INSUFFICIENT_LIQUID", "Bottle has insufficient liquid")
        else:
            effective_target_ml = float(constraint.target_volume_ml)

        baseline_glass = float(initial["glass_ml"])
        initial_bottle = float(initial["bottle_ml"])
        initial_spill = float(initial["spilled_ml"])
        bp0, br0 = self.env.object_pose(obj)
        ee0, er0 = self.env.ee_pose(arm)
        rel_pos = br0.T @ (ee0 - bp0)
        rel_rot = br0.T @ er0

        rim = np.asarray(self.env.zone_position(target), float)
        gp, gr = self.env.object_pose(target)

        try:
            b_init = np.asarray(self.env.object_bounds(obj), float)
            down_extent = max(0.04, float(bp0[2] - b_init[0][2]))
            rad_extent = max(0.02, 0.5 * float(max(b_init[1][0] - b_init[0][0], b_init[1][1] - b_init[0][1])))
        except Exception:
            down_extent, rad_extent = 0.085, 0.027
        table_z = float(getattr(self.env, "table_height", 1.006))

        wine_world = getattr(self.env, "_wine", None)
        p_size = float(getattr(wine_world, "particle_size", 0.0035))
        if obj == "wine_bottle":
            vessel_profile = VesselProfile.wine_bottle(particle_size=p_size)
        else:
            vessel_profile = VesselProfile.from_bounds(b_init[0], b_init[1], bp0, particle_size=p_size)
        mouth_local = vessel_profile.mouth_local.copy()

        if target == "wine_glass":
            target_inner_r = 0.01898  # 0.65 * 0.0292 from glass_collision rim profile
        else:
            try:
                tb = np.asarray(self.env.object_bounds(target), float)
                target_inner_r = max(0.010, 0.45 * float(min(tb[1][0] - tb[0][0], tb[1][1] - tb[0][1])))
            except Exception:
                target_inner_r = 0.018

        style_scales = {
            "slow": (0.62, 0.72),
            "normal": (1.0, 1.0),
            "fast": (1.35, 1.25),
        }
        flow_scale, rate_scale = style_scales.get(constraint.pour_style, (1.0, 1.0))
        fluid_model = FluidPourModel(vessel_profile, target_inner_radius_m=target_inner_r)
        onset0 = fluid_model.spillover_onset_angle_deg(initial_bottle)
        max_omega_deg_s, max_alpha_deg_s2 = fluid_model.slosh_angular_limits()
        target_flow_ml_s = min(9.5, max(2.8, 0.35 * effective_target_ml)) * flow_scale

        def _env_sim_time() -> float:
            return float(self.env.sim_time) if hasattr(self.env, "sim_time") else float(self.env.frame().sim_time)

        # Ergonomic 360-deg horizontal pour direction: prefer tipping directly along bottle -> glass,
        # falling back smoothly to the lowest-effort, highest-joint-margin azimuth for deep tilts.
        d_xy = rim[:2] - bp0[:2]
        d_norm = float(np.linalg.norm(d_xy))
        side_sign = 1.0 if bp0[1] >= rim[1] else -1.0
        pour_dir_side = np.array([0.0, -side_sign, 0.0], dtype=float)
        pour_dir_nat = (
            np.array([d_xy[0] / d_norm, d_xy[1] / d_norm, 0.0], dtype=float)
            if d_norm > 0.02
            else pour_dir_side.copy()
        )
        # Candidate pour directions from direct bottle->glass line to pure side pour
        cand_dirs = [pour_dir_nat]
        for w_blend in (0.5, 0.0):
            v = w_blend * pour_dir_nat + (1.0 - w_blend) * pour_dir_side
            vn = float(np.linalg.norm(v[:2]))
            if vn > 1e-6:
                cand_dirs.append(v / vn)

        q_ref_erg = np.asarray(self.env.arm_qpos(arm), float)
        limits_erg = np.asarray(self.env.arm_limits(arm), float)
        w_erg = effort_weights(len(q_ref_erg))
        test_tilt_deg = float(np.clip(max(115.0, onset0 + 22.0), 95.0, 138.0))
        pour_dir = pour_dir_side
        best_erg_score = float("inf")
        for idx_c, c_dir in enumerate(cand_dirs):
            t_ax = np.cross(np.array([0.0, 0.0, 1.0]), c_dir)
            r_test = Rotation.from_rotvec(np.deg2rad(test_tilt_deg) * t_ax).as_matrix() @ br0
            m_test = np.array([rim[0] - 0.010 * c_dir[0], rim[1] - 0.010 * c_dir[1], rim[2] + 0.022], dtype=float)
            o_test = m_test - r_test @ mouth_local
            sol_test = solve_minimal_ik(
                self.env, self.controller, arm, o_test + r_test @ rel_pos, r_test @ rel_rot, q_now=q_ref_erg
            )
            if sol_test is None:
                continue
            margin = float(np.min(np.minimum(sol_test.q - limits_erg[:, 0], limits_erg[:, 1] - sol_test.q)))
            # Reward natural bottle->glass alignment + generous joint margin + low shoulder/elbow effort
            score = weighted_l1(sol_test.q, q_ref_erg, w_erg) - 2.5 * min(0.35, margin) + 0.15 * idx_c
            if score < best_erg_score:
                best_erg_score = score
                pour_dir = c_dir
        tilt_axis = np.cross(np.array([0.0, 0.0, 1.0]), pour_dir)

        trace = [
            {
                "phase": "held",
                "sim_time": _env_sim_time(),
                "predicted_onset_deg": round(onset0, 2),
                "slosh_max_omega_deg_s": round(max_omega_deg_s, 2),
                "pour_dir_xy": [round(float(pour_dir[0]), 3), round(float(pour_dir[1]), 3)],
                "pour_style": constraint.pour_style,
                **initial,
            }
        ]

        held_spec_pour = HeldObjectSpec.from_env(self.env, arm, obj)
        other_pour_bounds: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for other_name in self._object_names():
            if other_name in {obj, target}:
                continue
            try:
                ob = np.asarray(self.env.object_bounds(other_name), float)
                other_pour_bounds[other_name] = (ob[0], ob[1])
            except Exception:
                pass

        def check_clearance(origin: np.ndarray, rot: np.ndarray) -> float:
            if obj == "wine_bottle" and target == "wine_glass":
                clr_target = float(vessel_clearance(origin, rot, gp, gr))
            else:
                gb = np.asarray(self.env.object_bounds(target), float)
                mouth_w = origin + rot @ mouth_local
                clr_target = float(np.linalg.norm(mouth_w - np.clip(mouth_w, gb[0], gb[1])))
            if not other_pour_bounds:
                return clr_target
            clr_others, _ = held_spec_pour.min_clearance_to_bounds(origin, rot, other_pour_bounds)
            return min(clr_target, clr_others)

        def compute_pour_pose(
            angle_deg: float,
            bottle_ml_now: float,
            *,
            closing: bool = False,
            lateral_extra: float = 0.0,
            flow_blend: float = 0.0,
        ) -> tuple[np.ndarray, np.ndarray, float]:
            rad = np.deg2rad(angle_deg)
            rot = Rotation.from_rotvec(rad * tilt_axis).as_matrix() @ br0
            # Natural dynamic pour height: low on entry/cutoff (16 mm), lifting gently to 24 mm while flowing.
            lip_z = 0.016 + 0.008 * float(np.clip(flow_blend, 0.0, 1.0))
            catch_depth = 0.008  # target catching plane slightly below glass rim
            drop_h = lip_z + catch_depth
            lat = fluid_model.recommended_mouth_offset_xy(
                angle_deg, bottle_ml_now, drop_h, closing=closing
            ) + lateral_extra
            mouth = np.array(
                [rim[0] - lat * pour_dir[0], rim[1] - lat * pour_dir[1], rim[2] + lip_z],
                dtype=float,
            )
            origin = mouth - rot @ mouth_local
            cos_t = abs(float(rot[2, 2]))
            sin_t = float(np.sqrt(max(0.0, 1.0 - cos_t * cos_t)))
            min_origin_z = table_z + 0.015 + down_extent * cos_t + rad_extent * sin_t
            if origin[2] < min_origin_z:
                origin[2] = min_origin_z
            req_clr = max(constraint.min_vessel_clearance_m, 0.008)
            clr = check_clearance(origin, rot)
            # Continuous clearance lift (replaces the quantized 4 mm staircase that caused vertical bobbing).
            for _ in range(10):
                if clr >= req_clr:
                    break
                origin[2] += max(0.0002, (req_clr - clr) * 1.08)
                clr = check_clearance(origin, rot)
            return origin, rot, clr

        def _attach_trace_and_raise(err: SkillError) -> None:
            final = self.env.fluid_state()
            ev = dict(getattr(err, "evidence", {}) or {})
            ev["fluid_trace"] = trace
            ev["final_liquid"] = final
            if wine_world is not None:
                try:
                    pts_now = wine_world.liquid.get_particles_pos().cpu().numpy().astype(float)
                    active_now = wine_world.liquid.get_particles_active().cpu().numpy().astype(bool)
                    gp_w, _ = wine_world.pose(wine_world.glass)
                    low_pts = pts_now[active_now & (pts_now[:, 2] < gp_w[2] + 0.04)]
                    ev["spilled_particles_sample"] = np.round(low_pts[:16], 4).tolist()
                except Exception:
                    pass
            err.evidence = ev
            raise err

        def _record_fluid(phase: str, angle_deg: float, clr_m: float | None = None) -> dict:
            fluid = self.env.fluid_state()
            fst = fluid_model.predict_jet_carry(angle_deg, fluid["bottle_ml"], 0.024)
            row = {
                "phase": phase,
                "sim_time": _env_sim_time(),
                "tilt_deg": round(float(angle_deg), 2),
                "onset_deg": round(fst.onset_deg, 2),
                "pred_head_mm": round(fst.head_m * 1000.0, 2),
                "pred_flow_ml_s": round(fst.est_flow_ml_s, 2),
                "pred_carry_mm": round(fst.jet_carry_m * 1000.0, 2),
                **fluid,
            }
            if clr_m is not None:
                row["vessel_clearance_mm"] = clr_m * 1000.0
            trace.append(row)
            logger.info(
                "pour %s (%.1f deg, onset=%.1f): sim=%.2fs bottle=%.2f glass=%.2f flight=%.2f spill=%.3f",
                phase,
                angle_deg,
                fst.onset_deg,
                row["sim_time"],
                fluid["bottle_ml"],
                fluid["glass_ml"],
                fluid["in_flight_ml"],
                fluid["spilled_ml"],
            )
            return fluid

        def drive_vessel(origin: np.ndarray, rot: np.ndarray, phase: str, duration: float, angle_deg: float):
            self._require_hold(arm, obj)
            q_cur = np.asarray(self.env.arm_qpos(arm), float)
            ee_target = origin + rot @ rel_pos
            er_target = rot @ rel_rot
            sol = solve_minimal_ik(self.env, self.controller, arm, ee_target, er_target, q_now=q_cur)
            if sol is None:
                _attach_trace_and_raise(SkillError("IK_FAILURE", f"Pour pose unreachable during {phase}"))
            self._move_joint_route(
                arm,
                [q_cur, sol.q],
                duration=duration,
                trajectory_speed=0.85,
                phase=phase,
                on_sample=lambda: self._require_hold(arm, obj),
            )
            bp_m, br_m = self.env.object_pose(obj)
            clr_m = check_clearance(bp_m, br_m)
            if clr_m < 0.0:
                _attach_trace_and_raise(
                    SkillError("VESSEL_COLLISION", f"Bottle/glass clearance {clr_m*1000:.2f} mm during {phase}")
                )
            return _record_fluid(phase, angle_deg, clr_m)

        def drive_vessel_spline(
            poses: list[tuple[np.ndarray, np.ndarray]],
            phase: str,
            duration: float,
            angle_deg: float,
            *,
            trajectory_speed: float = 0.95,
            grasp_rel_pos: np.ndarray | None = None,
            grasp_rel_rot: np.ndarray | None = None,
        ) -> dict:
            self._require_hold(arm, obj)
            r_pos = rel_pos if grasp_rel_pos is None else grasp_rel_pos
            r_rot = rel_rot if grasp_rel_rot is None else grasp_rel_rot
            q_cur = np.asarray(self.env.arm_qpos(arm), float)
            route = [q_cur]
            for origin, rot in poses:
                sol = solve_minimal_ik(
                    self.env, self.controller, arm, origin + rot @ r_pos, rot @ r_rot, q_now=route[-1]
                )
                if sol is None:
                    _attach_trace_and_raise(SkillError("IK_FAILURE", f"Pour spline unreachable during {phase}"))
                route.append(sol.q)
            self._move_joint_route(
                arm,
                route,
                duration=duration,
                trajectory_speed=trajectory_speed,
                phase=phase,
                on_sample=lambda: self._require_hold(arm, obj),
            )
            bp_m, br_m = self.env.object_pose(obj)
            clr_m = check_clearance(bp_m, br_m)
            if clr_m < 0.0:
                _attach_trace_and_raise(
                    SkillError("VESSEL_COLLISION", f"Bottle/glass clearance {clr_m*1000:.2f} mm during {phase}")
                )
            return _record_fluid(phase, angle_deg, clr_m)

        # 1) Direct C2-smooth 3D human-like carry + pre-tilt arc (fill-aware slosh guard!)
        # Fuller bottles have shallow onset angles (e.g. ~65 deg at 85 mL), so keep a larger safety
        # margin and delay pre-tilt until nearing the glass to prevent inertial slosh before arrival.
        carry_margin = float(np.clip(3.0 + 0.35 * max(0.0, 88.0 - onset0), 3.0, 18.0))
        pre_onset = float(np.clip(onset0 - carry_margin, 20.0, 110.0))
        tilt_start_u = 0.50 if onset0 < 80.0 else 0.35
        o_upright, _, _ = compute_pour_pose(0.0, initial_bottle)
        carry_poses: list[tuple[np.ndarray, np.ndarray]] = []
        n_carry = 8
        for i in range(1, n_carry + 1):
            u = i / n_carry
            s_carry = u * u * u * (10.0 - 15.0 * u + 6.0 * u * u)
            tilt_u = float(np.clip((u - tilt_start_u) / max(0.1, 1.0 - tilt_start_u), 0.0, 1.0))
            s_tilt = tilt_u * tilt_u * tilt_u * (10.0 - 15.0 * tilt_u + 6.0 * tilt_u * tilt_u)
            a_i = pre_onset * s_tilt
            o_tilt, r_i, _ = compute_pour_pose(a_i, initial_bottle)
            o_base = (1.0 - s_carry) * bp0 + s_carry * o_upright
            blend_o = (1.0 - s_tilt) * o_base + s_tilt * o_tilt
            blend_o[2] += 0.018 * float(np.sin(np.pi * u)) * (1.0 - s_tilt)
            cos_t = abs(float(r_i[2, 2]))
            sin_t = float(np.sqrt(max(0.0, 1.0 - cos_t * cos_t)))
            min_z = table_z + 0.020 + down_extent * cos_t + rad_extent * sin_t
            if blend_o[2] < min_z:
                blend_o[2] = min_z
            req_clr = max(constraint.min_vessel_clearance_m, 0.008)
            clr_i = check_clearance(blend_o, r_i)
            for _ in range(10):
                if clr_i >= req_clr:
                    break
                blend_o[2] += max(0.0002, (req_clr - clr_i) * 1.08)
                clr_i = check_clearance(blend_o, r_i)
            carry_poses.append((blend_o, r_i))
        mass_factor = 1.15 if initial_bottle > 65.0 else 1.0
        carry_dur = max(2.1, (0.90 + pre_onset / max(max_omega_deg_s * 1.6, 34.0)) * mass_factor)
        carry_speed = 0.78 if initial_bottle > 65.0 else 0.85
        fluid = drive_vessel_spline(
            carry_poses, f"carry_and_pretilt_{pre_onset:.1f}", carry_dur, pre_onset, trajectory_speed=carry_speed
        )
        angle = pre_onset

        # 2) Continuous Cerebellum closed-loop fluid servo (smooth monotonic pour, zero bobbing/hunting)
        flow_hist: list[tuple[float, float]] = [(_env_sim_time(), initial_bottle)]
        flow_rate = 0.0
        target_reached = False
        deadline = time.monotonic() + max(480.0, 280.0 + 10.0 * effective_target_ml)

        def check_fluid(fluid: dict, cur_angle: float) -> tuple[bool, float]:
            nonlocal flow_rate
            if fluid["spilled_ml"] - initial_spill > constraint.max_spill_ml:
                _attach_trace_and_raise(
                    SkillError("POUR_SPILL", f"Spilled {fluid['spilled_ml']:.3f} mL > {constraint.max_spill_ml} mL")
                )
            now = _env_sim_time()
            flow_hist.append((now, fluid["bottle_ml"]))
            while len(flow_hist) > 2 and (now - flow_hist[0][0]) > 0.36:
                flow_hist.pop(0)
            dt_win = now - flow_hist[0][0]
            if dt_win >= 0.08:
                flow_rate = max(0.0, (flow_hist[0][1] - fluid["bottle_ml"]) / dt_win)
            arriving = (fluid["glass_ml"] - baseline_glass) + fluid["in_flight_ml"]
            reserve = fluid_model.adaptive_closing_reserve_ml(
                cur_angle,
                fluid["bottle_ml"],
                flow_rate,
                fluid["in_flight_ml"],
                effective_target_ml,
                close_rate_deg_s=max(36.0, max_omega_deg_s * 1.8),
            )
            if constraint.pour_all and fluid["bottle_ml"] <= 0.8 and fluid["in_flight_ml"] <= 0.1:
                return True, arriving
            return arriving >= effective_target_ml - reserve, arriving

        target_reached, arriving = check_fluid(fluid, angle)

        kin = self.env.arm_kinematics(arm)
        limits = np.asarray(self.env.arm_limits(arm), float)
        raw_vel_lim = self.env.arm_velocity_limits(arm)
        vel_lim = (
            np.asarray(raw_vel_lim, float)
            if raw_vel_lim is not None
            else np.full(limits.shape[0], 1.6, dtype=float)
        )
        self.env.configure_motion_response(self.controller.motion_speed)

        def solve_servo_ik(q_seed: np.ndarray, origin: np.ndarray, rot: np.ndarray) -> np.ndarray:
            ee_t = origin + rot @ rel_pos
            er_t = rot @ rel_rot
            q_loc, perr, oerr = _solve_dls_min_effort(
                kin,
                limits,
                ee_t,
                er_t,
                q_seed,
                q_seed,
                max_iterations=24,
                pos_tol=0.002,
                rot_tol=0.015,
                nullspace_gain=0.0,
            )
            if perr <= 0.003 and oerr <= 0.025:
                return q_loc
            sol = solve_minimal_ik(self.env, self.controller, arm, ee_t, er_t, q_now=q_seed)
            if sol is None:
                _attach_trace_and_raise(SkillError("IK_FAILURE", f"Pour servo pose unreachable at {angle:.1f} deg"))
            return sol.q

        max_tilt = min(150.0, max(136.0, onset0 + 48.0))
        # 30 ms control ticks (33 Hz) cut GPU-CPU sync stalls nearly in half while keeping smooth per-step interpolation.
        sub_steps = max(1, int(round(0.030 / self.env.timestep)))
        dt_tick = sub_steps * self.env.timestep
        omega_approach_fast = min(16.0, max(10.0, max_omega_deg_s * 0.70)) * rate_scale
        omega_approach_neck = 8.5 * rate_scale
        omega_pour_max = 10.5 * rate_scale
        omega_close_max = max(42.0, max_omega_deg_s * 2.0)
        alpha_max = max(55.0, max_alpha_deg_s2 * 1.1)
        omega = 0.0
        closing = bool(target_reached)
        close_stop_angle = max(0.0, onset0 - 20.0)
        q_cmd = np.asarray(self.env.arm_qpos(arm), float)
        o_smooth, _, _ = compute_pour_pose(angle, fluid["bottle_ml"], closing=closing, flow_blend=0.0)
        flow_blend = 0.0
        dry_ticks = 0
        last_trace_t = _env_sim_time()
        max_servo_ticks = max(400, int(round(14.0 / dt_tick)))

        for _ in range(max_servo_ticks):
            if self.controller.stop_requested():
                _attach_trace_and_raise(SkillError("STOPPED", "Pour stopped"))
            if time.monotonic() > deadline:
                _attach_trace_and_raise(SkillError("POUR_TIMEOUT", "Pour wall-clock timeout"))

            outflow = initial_bottle - fluid["bottle_ml"]
            flowing = outflow > 0.25 or fluid["in_flight_ml"] > 0.20 or arriving > 0.25
            onset_live = fluid_model.spillover_onset_angle_deg(fluid["bottle_ml"])
            if not closing and angle >= max_tilt - 0.5 and flow_rate < 0.35:
                dry_ticks += 1
            else:
                dry_ticks = 0
            if not closing and (target_reached or (angle >= max_tilt - 0.2 and dry_ticks >= 12)):
                closing = True
                close_stop_angle = max(0.0, onset_live - 18.0)
                _record_fluid("stop_flow", angle)

            if closing:
                # Blend immediately into retract once stream has stopped and bottle is safely below onset.
                if (angle <= close_stop_angle + 0.5) or (
                    fluid["in_flight_ml"] == 0.0 and angle <= max(0.0, onset_live - 10.0)
                ):
                    break
                rem_close = max(1.0, angle - close_stop_angle)
                omega_des = -min(omega_close_max, max(18.0, 4.0 * rem_close))
            elif not flowing:
                # Calm two-stage entry: steady past onset, then gentler while liquid fills the neck so it never surges.
                omega_des = omega_approach_fast if angle < onset0 + 6.0 else omega_approach_neck
            else:
                remaining_ml = max(0.0, effective_target_ml - arriving)
                taper = min(1.0, max(0.50, remaining_ml / 4.5))
                desired_flow = target_flow_ml_s * taper
                # Monotonic human-like regulation: hold calmly in the sweet spot, advance gently as bottle drains,
                # and only ease back mildly if flow genuinely surges (> 1.55x target) — never yank back and forth.
                if flow_rate > desired_flow * 1.55:
                    omega_des = max(-5.0, -0.6 * (flow_rate - desired_flow * 1.55))
                elif flow_rate >= desired_flow * 0.78:
                    omega_des = 0.8 * rate_scale  # barely perceptible steady follow-through as level drops
                else:
                    omega_des = float(np.clip(1.6 * (desired_flow - flow_rate), 1.5 * rate_scale, omega_pour_max))

            omega += float(np.clip(omega_des - omega, -alpha_max * dt_tick, alpha_max * dt_tick))
            angle = float(np.clip(angle + omega * dt_tick, close_stop_angle if closing else 0.0, max_tilt))

            target_fb = 1.0 if (flowing and not closing and flow_rate >= 1.5) else 0.0
            flow_blend += 0.15 * (target_fb - flow_blend)
            o_raw, r_t, _ = compute_pour_pose(angle, fluid["bottle_ml"], closing=closing, flow_blend=flow_blend)
            # Low-pass filter vessel origin for silk-smooth 3D motion, then strictly enforce clearance.
            o_smooth = o_smooth + 0.45 * (o_raw - o_smooth)
            req_clr = max(constraint.min_vessel_clearance_m, 0.008)
            clr_s = check_clearance(o_smooth, r_t)
            for _ in range(8):
                if clr_s >= req_clr:
                    break
                o_smooth[2] += max(0.0002, (req_clr - clr_s) * 1.08)
                clr_s = check_clearance(o_smooth, r_t)

            q_next = solve_servo_ik(q_cmd, o_smooth, r_t)
            max_dq = vel_lim * dt_tick * 0.85
            dq = np.clip(q_next - q_cmd, -max_dq, max_dq)
            q_next = np.clip(q_cmd + dq, limits[:, 0], limits[:, 1])
            dq = q_next - q_cmd
            q_vel = dq / dt_tick

            for sub_i in range(1, sub_steps + 1):
                q_sub = q_cmd + dq * (sub_i / sub_steps)
                self.env.set_arm(arm, q_sub, velocities=q_vel)
                self.env.step(1)
            q_cmd = q_next

            self._require_hold(arm, obj)
            bp_m, br_m = self.env.object_pose(obj)
            clr_m = check_clearance(bp_m, br_m)
            if clr_m < 0.0:
                _attach_trace_and_raise(
                    SkillError("VESSEL_COLLISION", f"Bottle/glass clearance {clr_m*1000:.2f} mm during pour_servo")
                )
            fluid = self.env.fluid_state()
            target_reached, arriving = check_fluid(fluid, angle)
            now_t = _env_sim_time()
            if now_t - last_trace_t >= 0.15:
                _record_fluid("close_servo" if closing else "pour_servo", angle, clr_m)
                last_trace_t = now_t

        # 3) Unified smooth retract + upright carry above table, then gentle vertical seat with live upright calibration
        ret_ref = (
            np.asarray(constraint.return_position, dtype=float)
            if constraint.return_position is not None
            else (BOTTLE_START if obj == "wine_bottle" else bp0)
        )
        bottle_now = self.env.fluid_state()["bottle_ml"]
        retract_poses: list[tuple[np.ndarray, np.ndarray]] = []
        if angle > 20.0:
            oc_mid, rc_mid, _ = compute_pour_pose(min(angle * 0.45, 32.0), bottle_now, closing=True, lateral_extra=0.05)
            retract_poses.append((oc_mid, rc_mid))
        oc_up, rc_up, _ = compute_pour_pose(0.0, bottle_now, closing=True, lateral_extra=0.06)
        retract_poses.append((oc_up, rc_up))
        if constraint.upright_return:
            side_clear = np.array([rim[0], ret_ref[1], max(float(oc_up[2]), float(ret_ref[2] + 0.028))], dtype=float)
            above_ret = ret_ref + np.array([0.0, 0.0, 0.025])
            # Lift upright return waypoints cleanly over any intermediate obstacles (e.g. cubes in mixed scene)
            req_ret_clr = max(constraint.min_vessel_clearance_m, 0.010)
            for wp in (side_clear, above_ret):
                for _ in range(12):
                    c_wp = check_clearance(wp, br0)
                    if c_wp >= req_ret_clr:
                        break
                    wp[2] += max(0.002, (req_ret_clr - c_wp) * 1.1)
            retract_poses.extend([
                (side_clear, br0),
                (above_ret, br0),
            ])
        retract_dur = 1.25 if constraint.upright_return else 0.45
        drive_vessel_spline(
            retract_poses,
            "retract_and_carry",
            retract_dur,
            0.0,
            trajectory_speed=0.85,
        )
        if constraint.upright_return:
            # Now upright above ret_ref: re-measure live upright grasp frame (free of tilt sag)
            # and set the bottle straight down gently with zero lateral velocity.
            bp_up, br_up = self.env.object_pose(obj)
            ee_up, er_up = self.env.ee_pose(arm)
            rel_pos_set = br_up.T @ (ee_up - bp_up)
            rel_rot_set = br_up.T @ er_up
            drive_vessel_spline(
                [(ret_ref, br0)],
                "return_seat",
                0.38,
                0.0,
                trajectory_speed=0.80,
                grasp_rel_pos=rel_pos_set,
                grasp_rel_rot=rel_rot_set,
            )

            self.controller.wait_gripper(arm, False, 0.35)
            # Minimal retreat away from bottle neck
            q_rel = np.asarray(self.env.arm_qpos(arm), float)
            ee_rel, rot_rel = self.env.ee_pose(arm)
            sol_ret = solve_minimal_ik(
                self.env, self.controller, arm, ee_rel + rot_rel[:, 2] * 0.075 + np.array([0.0, 0.0, 0.03]), rot_rel, q_now=q_rel
            )
            if sol_ret is not None:
                with self._idle_fluid_guard():
                    self._move_joint_route(arm, [q_rel, sol_ret.q], duration=0.40, phase="pour_retreat")

        # Settle until in-flight droplets finish landing (up to 0.8s sim time)
        settle_chunk = max(1, int(round(0.08 / self.env.timestep)))
        for _ in range(10):
            self.env.step(settle_chunk)
            st = self.env.fluid_state()
            if st["in_flight_ml"] == 0.0 and (not constraint.upright_return or self.env.object_linear_speed(obj) < 0.015):
                break

        final = self.env.fluid_state()
        poured = float(final["glass_ml"] - baseline_glass)
        spilled = float(final["spilled_ml"])
        tol = max(3.0, effective_target_ml * 0.25)
        if (
            not final["finite"]
            or abs(poured - effective_target_ml) > tol
            or spilled > constraint.max_spill_ml
            or final["in_flight_ml"] != 0.0
        ):
            _attach_trace_and_raise(
                SkillError(
                    "POUR_NOT_REACHED",
                    f"Measured {poured:.3f} mL in glass, {spilled:.3f} mL spilled, {final['in_flight_ml']:.3f} mL in flight",
                )
            )
        if constraint.upright_return:
            if self.env.object_contacts(obj):
                _attach_trace_and_raise(SkillError("BOTTLE_NOT_RELEASED", f"{obj} still touches gripper after pour"))
        else:
            self._require_hold(arm, obj)
        _record_fluid("settled", 0.0)
        bp_fin, br_fin = self.env.object_pose(obj)
        upright_err = float(np.arccos(np.clip(br_fin[2, 2], -1.0, 1.0)))
        return_err = float(np.linalg.norm(bp_fin - ret_ref))
        min_clr = min(
            (row["vessel_clearance_mm"] for row in trace if "vessel_clearance_mm" in row),
            default=0.0,
        )
        return {
            "object": obj,
            "target": target,
            "requested_ml": effective_target_ml,
            "poured_ml": poured,
            "spilled_ml": spilled,
            "additional_spilled_ml": spilled - initial_spill,
            "tolerance_ml": tol,
            "initial_liquid": initial,
            "final_liquid": final,
            "fluid_trace": trace,
            "minimum_vessel_clearance_mm": min_clr,
            "bottle_released": bool(constraint.upright_return),
            "bottle_returned": bool(constraint.upright_return and upright_err <= 0.12 and return_err <= 0.025),
            "bottle_held": bool(not constraint.upright_return),
            "bottle_upright_error_rad": upright_err,
            "bottle_return_error_m": return_err,
        }

    # -- Primitive 4: release_contact -----------------------------------------

    def release_contact(
        self,
        arm: str,
        obj: str | None = None,
        *,
        retreat_dist_m: float = 0.06,
        safety: SafetyConstraints | None = None,
    ) -> dict:
        from backend.app.skills.robot_skills import SkillError

        safety = safety or SafetyConstraints()
        pos_before = self.env.object_pose(obj)[0].copy() if obj else None
        self.controller.wait_gripper(arm, False, 0.35)
        if obj and self.env.object_contacts(obj, arm):
            self.env.step(max(1, round(0.05 / self.env.timestep)))
        q_now = np.asarray(self.env.arm_qpos(arm), float)
        ee_now, rot_now = self.env.ee_pose(arm)
        retreat_candidates = [
            ee_now + rot_now[:, 2] * retreat_dist_m + np.array([0.0, 0.0, 0.035]),
            ee_now + np.array([0.0, 0.0, max(0.06, retreat_dist_m)]),
            ee_now + rot_now[:, 2] * (0.65 * retreat_dist_m) + np.array([0.0, 0.0, 0.055]),
        ]
        other_objects = {name: self.env.object_pose(name) for name in self._object_names() if name != obj}
        chosen_ret = None
        fallback_ret = None
        for rt in retreat_candidates:
            sol_ret = solve_minimal_ik(
                self.env, self.controller, arm, rt, rot_now, q_now=q_now, free_z_rot=False
            )
            if sol_ret is None:
                sol_ret = solve_minimal_ik(
                    self.env, self.controller, arm, rt, rot_now, q_now=q_now, free_z_rot=True
                )
            if sol_ret is None:
                continue
            if fallback_ret is None:
                fallback_ret = sol_ret.q
            ok_ret, _ = path_is_clear_generic(
                self.env,
                arm,
                [q_now, sol_ret.q],
                objects=other_objects,
                min_clearance_m=COLLISION_FREE_MARGIN_M,
                allow_clearance_exit=True,
            )
            if ok_ret:
                chosen_ret = sol_ret.q
                break
        q_ret = chosen_ret if chosen_ret is not None else fallback_ret
        if q_ret is not None:
            self._move_joint_route(
                arm,
                [q_now, q_ret],
                duration=max(0.28, _route_duration([q_now, q_ret])),
                phase="release_retreat",
            )
        if obj and self.env.object_contacts(obj, arm):
            raise SkillError("RELEASE_CONTACT_REMAINING", f"{arm} still touches {obj} after retreat")
        return {
            "arm": arm,
            "object": obj,
            "position_before": None if pos_before is None else pos_before.tolist(),
        }

    # -- Safe idle retreat (returns cleanly to model_home or safe upright park) --

    def safe_retreat_empty_arms(
        self,
        *,
        arms: Sequence[str] | None = None,
        min_clearance_m: float = 0.040,
        target_clearance_m: float = 0.015,
        prefer_home: bool = True,
    ) -> dict:
        from backend.app.skills.robot_skills import SkillError

        target_arms = tuple(arms) if arms is not None else ("left", "right")
        held_objs = {self.held_object(s) for s in ("left", "right")}
        stationary = {}
        try:
            for name in self._object_names():
                if name not in held_objs:
                    stationary[name] = np.asarray(self.env.object_pose(name)[0], float).copy()
        except Exception:
            stationary = {}

        def guard_retreat():
            for name, ref_pos in stationary.items():
                disp = float(np.linalg.norm(np.asarray(self.env.object_pose(name)[0], float) - ref_pos))
                if disp > 0.005:
                    err = SkillError("PARK_COLLISION", f"Empty-arm retreat disturbed {name} by {disp*1000:.1f} mm")
                    err.evidence = {"object": name, "displacement_m": disp, "phase": "safe_retreat"}
                    raise err

        results = []
        for arm in target_arms:
            if self.held_object(arm):
                results.append({"arm": arm, "success": True, "skipped": "holding_object"})
                continue
            route, effort, mode = plan_minimal_safe_retreat(
                self.env,
                self.controller,
                arm,
                min_clearance_m=min_clearance_m,
                target_clearance_m=target_clearance_m,
                prefer_home=prefer_home,
            )
            if len(route) >= 2 and np.max(np.abs(route[-1] - route[0])) > 1e-3:
                with self._idle_fluid_guard():
                    self._move_joint_route(
                        arm,
                        route,
                        duration=max(0.35, _route_duration(route)),
                        phase=f"safe_retreat_{mode}",
                        on_sample=guard_retreat if stationary else None,
                    )
                if stationary:
                    guard_retreat()
            results.append({"arm": arm, "success": True, "mode": mode, "effort_l1_rad": round(effort, 3)})
        return {"success": True, "arms": results}

    # -- High-level BodyGoal execution ----------------------------------------

    def run_goals(self, goals: list[BodyGoal], *, emit=None, should_stop=None) -> list[dict]:
        """Execute a sequence of Brain BodyGoals using the 4 Body primitives."""
        records: list[dict] = []
        speed_scales = {"slow": 0.65, "normal": 1.0, "fast": 1.28}
        for idx, goal in enumerate(goals):
            if should_stop and should_stop():
                break
            started = time.perf_counter()
            prev_scale = self._speed_scale
            scale = speed_scales.get(goal.speed, 1.0)
            if goal.careful or goal.safety.careful:
                scale = min(scale, 0.78)
            self._speed_scale = scale
            try:
                if goal.kind == "place":
                    res = self._execute_place_goal(goal)
                    skill_name = "move_to_target"
                elif goal.kind == "pour":
                    res = self._execute_pour_goal(goal)
                    skill_name = "pour_liquid"
                elif goal.kind == "move_relative":
                    res = self._execute_move_relative_goal(goal)
                    skill_name = "move_relative"
                elif goal.kind == "approach":
                    res = self._execute_approach_goal(goal)
                    skill_name = "approach_object"
                elif goal.kind == "handover":
                    holder = self._owner_of(goal.obj)
                    rec = goal.receiver
                    if holder is not None:
                        arm = holder
                        rec = rec or ("right" if arm == "left" else "left")
                    else:
                        arm = goal.arm or self._choose_arm_for_object(goal.obj)
                        if rec is None:
                            rec = "right" if arm == "left" else "left"
                        elif rec == arm:
                            arm = "right" if rec == "left" else "left"
                    if holder == rec:
                        res = {"arm": rec, "receiver": rec, "object": goal.obj, "already_held": True}
                    else:
                        if holder is None:
                            self.engage_contact(arm, goal.obj, goal.freedom, goal.safety)
                        res = self.transport_constrained(
                            arm, goal.obj, TransferConstraint(receiver=rec, freedom=goal.freedom), goal.safety
                        )
                    skill_name = "handover_object"
                elif goal.kind == "hold":
                    holder = self._owner_of(goal.obj)
                    arm = goal.arm or holder or self._choose_arm_for_object(goal.obj)
                    if holder == arm:
                        res = {"arm": arm, "object": goal.obj, "already_held": True}
                    elif holder is not None and holder != arm:
                        res = self.transport_constrained(
                            holder, goal.obj, TransferConstraint(receiver=arm, freedom=goal.freedom), goal.safety
                        )
                    else:
                        res = self.engage_contact(arm, goal.obj, goal.freedom, goal.safety)
                    skill_name = "grasp_object"
                elif goal.kind == "release":
                    obj = goal.obj
                    arm = goal.arm or (self._owner_of(obj) if obj else None)
                    if arm is None:
                        for side in ("left", "right"):
                            held = self.held_object(side)
                            if held is not None:
                                arm = side
                                obj = obj or held
                                break
                    arm = arm or "left"
                    obj = obj or self.held_object(arm)
                    res = self.release_contact(arm, obj, safety=goal.safety)
                    res = {"arm": arm, "object": obj, **res}
                    skill_name = "release_object"
                elif goal.kind == "safe_retreat":
                    target_arms = (goal.arm,) if goal.arm in {"left", "right"} else None
                    res = self.safe_retreat_empty_arms(
                        arms=target_arms,
                        min_clearance_m=max(0.040, goal.safety.min_obstacle_clearance_m),
                        target_clearance_m=0.015,
                        prefer_home=True,
                    )
                    skill_name = "park_empty_arm"
                else:
                    raise ValueError(f"Unsupported BodyGoal kind: {goal.kind}")
            finally:
                self._speed_scale = prev_scale

            records.append(
                {
                    "skill": skill_name,
                    "goal_kind": goal.kind,
                    "arm": res.get("receiver") or res.get("arm") or goal.arm or "left",
                    "object": goal.obj,
                    "target": goal.target,
                    "action_index": goal.action_index if goal.action_index is not None else idx,
                    "success": True,
                    "duration": time.perf_counter() - started,
                    **res,
                }
            )
        return records

    def _owner_of(self, obj: str | None) -> str | None:
        if obj is None:
            return None
        return next((s for s in ("left", "right") if self.env.pinch_established(obj, s)), None)

    def _choose_arm_for_object(self, obj: str) -> str:
        owner = self._owner_of(obj)
        if owner:
            return owner
        pos, _ = self.env.object_pose(obj)
        return "left" if pos[1] >= 0.0 else "right"

    def _choose_arm_for_target(self, target: str) -> str:
        try:
            pos = np.asarray(self.env.zone_position(target), float)
        except Exception:
            pos = np.asarray(self.env.object_pose(target)[0], float)
        return "left" if pos[1] >= 0.0 else "right"

    def _execute_place_goal(self, goal: BodyGoal) -> dict:
        obj = goal.obj
        target = goal.target
        assert obj and target
        holder = self._owner_of(obj)
        pick_arm = goal.arm or holder or self._choose_arm_for_object(obj)
        place_arm = goal.receiver or self._choose_arm_for_target(target)

        # Check if pick_arm can actually reach target directly with generous joint margin & clear corridor
        is_object_target = target in self._object_names()
        if goal.relation != "in" or is_object_target:
            from backend.app.skills.spatial_placement import relative_destination

            dest_pos = np.asarray(
                relative_destination(self.env, obj, target, goal.relation, pick_arm, goal.distance_cm),
                dtype=float,
            )
            direct_target = dest_pos
            direct_kwargs = {
                "obj_center": dest_pos,
                "pos_offset_in_rot": FINGERTIP_MIDPOINT[pick_arm],
            }
        else:
            try:
                dest_pos = np.asarray(self.env.zone_position(target), float)
            except Exception:
                dest_pos = np.asarray(self.env.object_pose(target)[0], float)
            direct_target = np.array([dest_pos[0], dest_pos[1], self._table_release_z(obj, dest_pos)])
            direct_kwargs = {}

        direct_ok = False
        if goal.receiver is None:
            if pick_arm == place_arm:
                direct_ok = True
            else:
                # Test if pick_arm can reach destination with free_z_rot & comfortable margin
                q_pick = np.asarray(self.env.arm_qpos(pick_arm), float)
                sol_direct = solve_minimal_ik(
                    self.env,
                    self.controller,
                    pick_arm,
                    direct_target,
                    _grasp_rotation_for_yaw(0.0),
                    q_now=q_pick,
                    free_z_rot=goal.freedom.free_z_rot,
                    limit_margin=0.12,
                    **direct_kwargs,
                )
                if sol_direct is not None and sol_direct.effort_l1 < 4.5:
                    clear_route, _ = plan_minimal_transit(
                        self.env,
                        self.controller,
                        pick_arm,
                        sol_direct.q,
                        q_start=q_pick,
                        objects={name: self.env.object_pose(name) for name in self._object_names() if name != obj},
                        min_clearance_m=goal.safety.min_obstacle_clearance_m,
                        allow_clearance_exit=True,
                    )
                    direct_ok = clear_route is not None

        if not holder:
            self.engage_contact(pick_arm, obj, goal.freedom, goal.safety)
            holder = pick_arm

        handover_info = None
        if not direct_ok and holder != place_arm:
            handover_info = self.transport_constrained(
                holder,
                obj,
                TransferConstraint(receiver=place_arm, destination_hint=dest_pos, freedom=goal.freedom),
                goal.safety,
            )
            holder = place_arm

        placed = self.transport_constrained(
            holder,
            obj,
            PlaceConstraint(target=target, relation=goal.relation, distance_cm=goal.distance_cm, freedom=goal.freedom),
            goal.safety,
        )
        if goal.keep_holding:
            return {
                **placed,
                "arm": holder,
                "handover": handover_info,
                "released": False,
                "kept_holding": True,
            }
        released = self.release_contact(holder, obj, safety=goal.safety)
        return {
            **placed,
            "arm": holder,
            "handover": handover_info,
            "released": released,
        }

    def _execute_move_relative_goal(self, goal: BodyGoal) -> dict:
        from backend.app.skills.robot_skills import SkillError

        vectors = {
            "up": np.array([0.0, 0.0, 1.0]),
            "down": np.array([0.0, 0.0, -1.0]),
            "left": np.array([0.0, 1.0, 0.0]),
            "right": np.array([0.0, -1.0, 0.0]),
            "forward": np.array([1.0, 0.0, 0.0]),
            "back": np.array([-1.0, 0.0, 0.0]),
        }
        direction = (goal.direction or "").strip().lower()
        if direction not in vectors:
            raise SkillError("INVALID_PLAN", f"Unknown move direction: {goal.direction!r}")
        dist_m = float(goal.distance_cm or 10.0) / 100.0
        arm = goal.arm or (self._owner_of(goal.obj) if goal.obj else None)
        if arm is None:
            arm = next((s for s in ("left", "right") if self.held_object(s)), "left")
        held = self.held_object(arm)
        q_now = np.asarray(self.env.arm_qpos(arm), float)
        ee_now, rot_now = self.env.ee_pose(arm)
        target_ee = ee_now + vectors[direction] * dist_m
        sol = solve_minimal_ik(
            self.env,
            self.controller,
            arm,
            target_ee,
            rot_now,
            q_now=q_now,
            free_z_rot=False,
            limit_margin=goal.safety.joint_limit_margin_rad,
        )
        if sol is None:
            sol = solve_minimal_ik(
                self.env,
                self.controller,
                arm,
                target_ee,
                rot_now,
                q_now=q_now,
                free_z_rot=True,
                limit_margin=0.0,
            )
        if sol is None:
            raise SkillError("IK_FAILURE", f"Relative move {direction} {dist_m*100:.1f} cm unreachable for {arm}")
        on_sample = (lambda: self._require_hold(arm, held)) if held else None
        if held:
            carry_objects = {name: self.env.object_pose(name) for name in self._object_names() if name != held}
            held_spec = HeldObjectSpec.from_env(self.env, arm, held)
            route, _ = plan_minimal_transit(
                self.env,
                self.controller,
                arm,
                sol.q,
                q_start=q_now,
                objects=carry_objects,
                min_clearance_m=goal.safety.min_obstacle_clearance_m,
                allow_clearance_exit=True,
                held_object=held_spec,
            )
            if route is None:
                raise SkillError("COLLISION_PATH", f"No collision-free relative move {direction} for {arm}")
            self._move_joint_route(arm, route, phase=f"move_{direction}", on_sample=on_sample)
        else:
            with self._idle_fluid_guard():
                self.transit(arm, sol.q, allowed_objects=set(), safety=goal.safety, phase=f"move_{direction}")
        ee_after, _ = self.env.ee_pose(arm)
        return {
            "arm": arm,
            "direction": direction,
            "distance_cm": dist_m * 100.0,
            "achieved_displacement_m": float(np.dot(ee_after - ee_now, vectors[direction])),
            "held_object": held,
        }

    def _execute_approach_goal(self, goal: BodyGoal) -> dict:
        from backend.app.skills.robot_skills import SkillError

        obj = goal.obj
        if not obj:
            raise SkillError("INVALID_PLAN", "Approach goal requires an object")
        arm = goal.arm or self._choose_arm_for_object(obj)
        if self.held_object(arm):
            raise SkillError("HAND_OCCUPIED", f"{arm} hand must be empty before approach")
        obj_pos, _ = self.env.object_pose(obj)
        q_now = np.asarray(self.env.arm_qpos(arm), float)
        standoff_m = self._object_horizontal_radius(obj) + 0.045
        best = None
        for yaw_deg in (0.0, -15.0, 15.0, -30.0, 30.0, -45.0, 45.0):
            rot = _grasp_rotation_for_yaw(yaw_deg, tilt_deg=10.0)
            finger_dir = rot @ np.array([0.0, 0.0, -1.0])
            standoff_pos = (obj_pos - rot @ FINGERTIP_MIDPOINT[arm]) - standoff_m * finger_dir
            sol = solve_minimal_ik(
                self.env, self.controller, arm, standoff_pos, rot, q_now=q_now, free_z_rot=False,
                limit_margin=min(goal.safety.joint_limit_margin_rad, 0.02),
            )
            if sol is None:
                continue
            route, gap = plan_minimal_transit(
                self.env,
                self.controller,
                arm,
                sol.q,
                q_start=q_now,
                allowed_objects=set(),
                min_clearance_m=goal.safety.min_obstacle_clearance_m,
                allow_clearance_exit=True,
                fast_only=True,
            )
            if route is not None:
                if best is None or gap > best[1]:
                    best = (route, gap)
                if gap >= min(goal.safety.min_obstacle_clearance_m, 0.018):
                    break
        if best is None:
            raise SkillError("APPROACH_PATH_UNAVAILABLE", f"No collision-clear approach route for {arm} -> {obj}")
        with self._idle_fluid_guard():
            self._move_joint_route(arm, best[0], phase="approach")
        return {"arm": arm, "object": obj, "clearance_m": best[1]}

    def _execute_pour_goal(self, goal: BodyGoal) -> dict:
        obj = goal.obj or "wine_bottle"
        target = goal.target or "wine_glass"
        holder = self._owner_of(obj)
        arm = goal.arm or holder or self._choose_arm_for_object(obj)
        return_position = None
        if not holder:
            bp_init = np.asarray(self.env.object_pose(obj)[0], float)
            return_position = tuple(float(v) for v in bp_init)
            # Align initial bottle grasp yaw with the pour tilt axis so pouring uses natural wrist roll.
            preferred_yaw = None
            try:
                rim_pos = np.asarray(self.env.zone_position(target), float)
                d_xy = rim_pos[:2] - bp_init[:2]
                if float(np.linalg.norm(d_xy)) > 0.02:
                    p_dir = d_xy / float(np.linalg.norm(d_xy))
                    # tilt_axis = z x pour_dir = (-p_dir[1], p_dir[0]); align forearm with tilt_axis (clamped comfortably)
                    t_ax = np.array([-p_dir[1], p_dir[0]], dtype=float)
                    if t_ax[0] < 0.0:
                        t_ax = -t_ax
                    raw_yaw = float(np.rad2deg(np.arctan2(t_ax[1], t_ax[0])))
                    preferred_yaw = float(np.clip(raw_yaw, -35.0, 35.0))
            except Exception:
                preferred_yaw = None
            self.engage_contact(
                arm,
                obj,
                PoseFreedom(free_z_rot=True, symmetric_faces=0),
                goal.safety,
                preferred_yaw_deg=preferred_yaw,
            )
        poured = self.transport_constrained(
            arm,
            obj,
            PourConstraint(
                target_vessel=target,
                target_volume_ml=goal.volume_ml,
                max_spill_ml=goal.max_spill_ml,
                upright_return=goal.upright_return,
                return_position=return_position,
                pour_style=goal.speed if goal.speed != "normal" else goal.pour_style,
                pour_all=goal.pour_all,
            ),
            goal.safety,
        )
        return {"arm": arm, **poured}
