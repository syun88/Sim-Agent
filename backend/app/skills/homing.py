"""Home routes from the measured posture and current objects, without physics writes.

Getting the arm home is a *search*, not a fixed lift. Measured 2026-11-09: after placing a cube, the only
candidate that solved was a vertical lift to 1.24 m, and it brushed the cube it had just released by 1.1 mm
(`PARK_COLLISION`, `displacement_m: 0.0011`) - the arm never moved away from the object first. The candidates
below therefore include a retreat *away* from the nearest object before any lift, and every candidate is
screened and then ranked by the measured clearance of its whole path, so the return is the roomiest route the
body can actually reach rather than the first one that happens to solve.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

from backend.app.simulation.transform import orientation_error


def plan_empty_arm_home(env, controller, arm):
    kin = env.arm_kinematics(arm)
    start_q = env.arm_qpos(arm)
    start, rotation = env.ee_pose(arm)
    home = env.home_arm_qpos(arm)
    target, target_rotation = (kin.evaluate_pose(home) if hasattr(kin, 'evaluate_pose')
                               else kin.evaluate(home)[:2])
    names = getattr(env, 'object_names', None)
    objects = {name: env.object_pose(name) for name in (names if names is not None else env.frame().objects)}
    sizes = [float(np.max(env.object_bounds(name)[1]-env.object_bounds(name)[0]))
             for name in objects]
    clearance = max(.08, 2*max(sizes, default=.04))
    heights = list(dict.fromkeys([target[2]+clearance,
                                 max(start[2], target[2])+clearance, target[2]+clearance/2]))
    check = getattr(kin, 'empty_arm_path_is_clear', None)
    measure = getattr(kin, 'path_minimum_clearance', None)
    detail_fn = getattr(kin, 'path_clearance_detail', None)
    eval_pose = getattr(kin, 'evaluate_pose', None)
    eval_into = getattr(kin, 'evaluate_into', None)
    has_model = getattr(kin, '_model', None) is not None

    def _pose_of(q):
        if eval_pose is not None:
            return eval_pose(q)
        pos, rot, _, _ = kin.evaluate(q)
        return pos, rot

    limits = np.asarray(env.arm_limits(arm), float)
    low, high = limits[:, 0], limits[:, 1]
    n_dof = limits.shape[0]
    jac_reg = 0.0002 * np.eye(n_dof)
    jac_buf = np.empty((6, n_dof), dtype=float)
    waypoint_cache: dict[tuple, np.ndarray | None] = {}

    # How much room the home posture needs is a property of this body: the clearance a target must have is
    # derived from how far the arm actually lands from where it was told to go (measured), not from a
    # constant. Measured 2026-11-09: a 30 mm margin lost to a ~35 mm positioning difference.
    from backend.app.skills import motion_accuracy
    from backend.app.planning.measurement_flags import enabled as _measured
    home_clearance_required = (motion_accuracy.required_clearance(arm) if _measured('home_margin') else .03)
    nominal_clear = (check is None
                     or check([home, home], objects, minimum_object_clearance=home_clearance_required))

    def parked_postures():
        """Where this arm could actually be left: model_home first; park_above_home handles blocked cases.

        The twisted limit-derived postures in `canonical_postures()` (`140°` / `-130°` from home) are
        reachability probes, not clean physical resting postures, so they are excluded here.
        """
        return [('model_home', np.asarray(home, float))]

    home_arr = np.asarray(home, float)
    jac_reg = np.vstack([0.003 * np.eye(n_dof), 0.002 * np.eye(n_dof)])

    def _lift_solve(prev_q, point):
        x0 = np.clip(prev_q, low, high)
        if eval_into is not None:
            last_key = [None]
            last_res = [None]
            last_jac = [None]

            def _eval_both(q):
                q_key = q.tobytes()
                if last_key[0] == q_key:
                    return last_res[0], last_jac[0]
                pos, _ = eval_into(q, jac_buf)
                res = np.empty(3 + 2 * n_dof, dtype=float)
                res[:3] = pos - point
                res[3:3 + n_dof] = (q - prev_q) * .003
                res[3 + n_dof:] = (q - home_arr) * .002
                jac = np.empty((3 + 2 * n_dof, n_dof), dtype=float)
                jac[:3] = jac_buf[:3]
                jac[3:] = jac_reg
                last_key[0] = q_key
                last_res[0] = res
                last_jac[0] = jac
                return res, jac

            lifted = least_squares(
                lambda q: _eval_both(q)[0],
                x0,
                jac=lambda q: _eval_both(q)[1],
                bounds=(low, high),
                max_nfev=100,
            )
        else:
            def residual(q):
                return np.r_[_pose_of(q)[0] - point, (q - prev_q) * .003, (q - home_arr) * .002]
            lifted = least_squares(residual, x0, bounds=(low, high), max_nfev=100)
        if np.linalg.norm(_pose_of(lifted.x)[0] - point) <= .003:
            return lifted.x
        return None

    def build(poses, target_q=None):
        """Solve a joint route through these (position, attitude) poses, ending at `target_q`; None if IK cannot."""
        route = [start_q]
        for point, attitude in poses:
            prev_q = route[-1]
            point_arr = np.asarray(point, float)
            att_arr = None if attitude is None else np.asarray(attitude, float)
            cache_key = (prev_q.tobytes(), point_arr.tobytes(), None if att_arr is None else att_arr.tobytes())
            if cache_key in waypoint_cache:
                solved = waypoint_cache[cache_key]
            else:
                solved = None
                if att_arr is None:
                    # An empty arm may rotate while clearing vertically. Fixing its original wrist attitude can
                    # make a perfectly reachable lift impossible near the base of a redundant arm.
                    solved = _lift_solve(prev_q, point_arr)
                else:
                    seeds = (prev_q,) if np.array_equal(prev_q, home) else (prev_q, home)
                    for seed in seeds:
                        q, _, _ = controller.solve_ik(arm, point_arr, att_arr, q_init=seed)
                        if q is None:
                            continue
                        actual, actual_rotation = _pose_of(q)
                        if (np.linalg.norm(actual - point_arr) <= .004
                                and np.linalg.norm(orientation_error(actual_rotation, att_arr)) <= .04):
                            solved = q
                            break
                waypoint_cache[cache_key] = solved
            if solved is None:
                return None
            route.append(solved)
        # The last waypoint is the posture the arm is *left in*: the model home when it works, otherwise a
        # clear posture the arm can actually hold.
        if target_q is not None:
            route.append(np.asarray(target_q, float))
        return route

    # How to get away from the object before climbing: the direction that leaves the object behind. The
    # straight-up lift is kept as a candidate, but it is no longer the assumption.
    def retreat_directions():
        directions = []
        if objects:
            nearest = min(objects.items(), key=lambda item: float(np.linalg.norm(item[1][0]-start)))
            away = start - np.asarray(nearest[1][0], float)
            away[2] = 0.
            if np.linalg.norm(away) > 1e-6:
                directions.append(('away_from_nearest', away / np.linalg.norm(away)))
            centroid = np.mean([np.asarray(pose[0], float) for pose in objects.values()], axis=0)
            outward = start - centroid
            outward[2] = 0.
            if np.linalg.norm(outward) > 1e-6:
                directions.append(('away_from_objects', outward / np.linalg.norm(outward)))
        directions.extend([('lateral_left', np.array([0., 1., 0.])),
                           ('lateral_right', np.array([0., -1., 0.]))])
        return directions

    candidates = []
    targets = []
    for target_name, target_q in parked_postures():
        target_pose, target_attitude = _pose_of(target_q)
        clear = check is None or check([target_q, target_q], objects,
                                       minimum_object_clearance=home_clearance_required)
        targets.append({'target': target_name, 'clearance_ok': bool(clear), 'posture': target_q.tolist()})
        if not clear:
            continue
        for height in heights:
            high_target = np.asarray(target_pose, float).copy()
            high_target[2] = height
            # Ending at the posture, and stopping at the high point above it: the second is what the project
            # did before ("park above that frame rather than pushing the result"), and it is still the right
            # answer when no posture is clear. Both are candidates; clearance decides.
            # The transit only needs *an* attitude the arm can hold up there; the final posture is commanded as
            # joints. Measured 2026-11-10: demanding the target posture's attitude at the high point rejected
            # every candidate for a canonical park target (57 IK_FAILUREs), which is the same over-specification
            # the earlier "free attitude lift" existed to avoid.
            enders = [(f'lift_then_{target_name}', target_q, None),
                      (f'lift_then_park_above_{target_name}', None, None),
                      (f'lift_fixed_{target_name}', target_q, target_attitude),
                      (f'high_{target_name}', target_q, None)]
            for label, end_q, transit_attitude in enders:
                candidates.append((label,
                                   [(start.copy(), rotation), (high_target, transit_attitude)], height, end_q))
            for name, direction in retreat_directions():
                for distance in (.03, .06):
                    retreat = start + direction * distance
                    candidates.append((f'retreat_{name}_{int(distance*1000)}mm_then_{target_name}',
                                       [(retreat, rotation), (high_target, None)], height, target_q))
                    candidates.append((f'retreat_{name}_{int(distance*1000)}mm_then_park_above_{target_name}',
                                       [(retreat, rotation), (high_target, None)], height, None))
    # Parking above a frame needs no clear posture - it ends in the air above it - so it is always available,
    # including when no posture could be left in. Measured 2026-11-10: generating targets only from *clear*
    # postures removed the previous fallback and made "no candidate at all" the answer.
    for height in heights:
        high_home = np.asarray(target, float).copy()
        high_home[2] = height
        candidates.append((f'park_above_home_{int(height*1000)}mm', [(start.copy(), rotation), (high_home, None)],
                           height, None))
        for name, direction in retreat_directions():
            retreat = start + direction * .05
            candidates.append((f'retreat_{name}_50mm_park_above_home',
                               [(retreat, rotation), (high_home, None)], height, None))
    if nominal_clear:
        candidates.append(('direct_home', [], float(target[2]), np.asarray(home, float)))
        candidates.append(('direct_park_above_home', [], float(target[2]), None))

    def clip_first(value):
        # An unmeasured clearance must not outrank a measured one, and must not be read as zero either.
        return float('-inf') if value is None else float(value)

    has_away = any('retreat_away_from_nearest' in cand_name for cand_name, _, _, _ in candidates)
    has_park_above = any('park_above' in cand_name for cand_name, _, _, _ in candidates)
    saw_away = False
    saw_park_above = False

    rejected, considered = [], []
    best = None
    for name, poses, height, target_q in candidates:
        if controller.stop_requested():
            return None, {'error':'STOPPED', 'rejected_routes':rejected, 'considered':considered}
        route = build(poses, target_q)
        if route is None:
            rejected.append({'route':name, 'height_m':height, 'error':'IK_FAILURE'})
            continue
        # The travelled route keeps the ordinary clearance; it is the *home target* that needs the bigger
        # margin, because that is the pose the arm has to land on.
        if check is not None and not check(route, objects, minimum_object_clearance=.03,
                                            allow_clearance_exit=True):
            rejected.append({'route':name, 'height_m':height, 'error':'COLLISION_PATH'})
            continue
        # The whole-path minimum is dominated by the final home posture, which every candidate shares, so it
        # cannot tell a retreat from a straight lift. The segment that actually brushes the object just
        # released is the first one, so that is measured separately - and it is what gets ranked first.
        detail = detail_fn(route, objects, ceiling=.05) if detail_fn is not None else None
        if has_model and isinstance(detail, dict) and 'gap_m' in detail:
            clearance_all = detail['gap_m']
        else:
            clearance_all = (measure(route, objects, ceiling=.05) if measure is not None else None)
        clearance_first = (measure(route[:2], objects, ceiling=.05)
                           if measure is not None and len(route) >= 2 else None)
        considered.append({'route':name, 'height_m':height, 'clearance_m':clearance_all,
                           'clearance_first_segment_m':clearance_first,
                           'tightest': detail})
        score = (clip_first(clearance_first), clip_first(clearance_all))
        if best is None or score > best[3]:
            best = (name, height, route, score, clearance_all, clearance_first)
        if 'retreat_away_from_nearest' in name:
            saw_away = True
        if 'park_above' in name:
            saw_park_above = True
        if (has_model and best is not None and best[3] >= (.05, .05)
                and (not has_away or saw_away)
                and (not has_park_above or saw_park_above)):
            break
    if best is None:
        return None, {'error':'HOME_PATH_UNAVAILABLE','rejected_routes':rejected,'considered':considered}
    name, height, route, _, clearance_all, clearance_first = best
    planner = getattr(env, 'plan_joint_waypoints', None)
    if planner is not None:
        planned = planner(arm, route, controller.stop_requested)
        if planned is None:
            rejected.append({'route':name, 'height_m':height, 'error':'COLLISION_PATH'})
            return None, {'error':'HOME_PATH_UNAVAILABLE','rejected_routes':rejected,'considered':considered}
        route = planned
    chosen_target = next((item for item in targets if name.endswith(item['target'])), None)
    return route, {'route':name,'clearance_height_m':height,'measured_clearance_m':clearance_first,
                   'park_target':None if chosen_target is None else chosen_target['target'],
                   'park_targets_considered':targets,
                   'measured_clearance_whole_path_m':clearance_all,
                   'tightest': next((item['tightest'] for item in considered
                                     if item['route'] == name and item['height_m'] == height), None),
                   'rejected_routes':rejected,'considered':considered,
                   'target_joint_positions':np.asarray(route[-1]).tolist(),
                   'home_mode':'model_home' if nominal_clear else 'scene_clearance_home',
                   'home_clearance_required_m':home_clearance_required,
                   'observed_positioning_error_m':motion_accuracy.observed_error(arm),
                   'home_adjustment_reason':None if nominal_clear
                   else f'Home needs {home_clearance_required*1000:.0f} mm of clearance for this body'}
