"""Robot skills executing a physical pick and place.

The grasp is a sequence the official OpenArm v2 hand makes possible and the skills only orchestrate:

1. open the gripper;
2. IK the gripper so the hand's *fingertip midpoint* (the midpoint between the two fingertip pad
   centroids of the official model, `FINGERTIP_MIDPOINT`) lands on the object centre, approaching
   through a high waypoint so the open fingers never sweep through the object;
3. close the fingers - the position-controlled fingertip pads press onto the object's side faces,
   and the official finger mimic equality keeps the two fingers symmetric;
4. verify the contact: both finger links must touch the object, or the grasp fails;
5. verify the hold physically: a short lift must carry the object with the gripper, or the grasp
   fails - no engine state is written to make that happen;
6. lift, transport, release and retreat.

Nothing here writes an object's pose: the only object position writes are scene reset and setup,
and `SkillError` is raised whenever the physical evidence (contacts, the object following the
gripper) contradicts the intended action.
"""

from __future__ import annotations

import time
from typing import Callable

import os

import numpy as np

from backend.app.control.motion import OpenArmV2Controller, orientation_error
from backend.app.control.navigation import BasePose, WaypointController, clearance_to_aabbs
from backend.app.simulation.base import SimulationBackend
from backend.app.planning.capability_queries import attitude as attitude_for_yaw
from backend.app.simulation.openarm_v2.definition import (
    FINGERTIP_MIDPOINT,
    GRASP_ROTATION,
    RELEASE_HEIGHT,
)


class SkillError(Exception):
    def __init__(self, category: str, message: str):
        super().__init__(message)
        self.category = category
        self.evidence: dict = {}


#: Height of the in-grasp verification lift (m). The object must rise at least
#: `VERIFICATION_LIFT * VERIFICATION_FOLLOW_RATIO` with the gripper for the hold to count.
VERIFICATION_LIFT = 0.03
VERIFICATION_FOLLOW_RATIO = 0.6
#: How far the gripper pulls back along the approach axis before the straight slide-in (m).
APPROACH_STANDOFF = 0.06
#: Half the width of one finger pad. A grasp offset may move the fingertip midpoint by the object's half face
#: less this much, otherwise a pad is inside the object it is about to close on.
GRASP_PAD_HALF_WIDTH_M = 0.005
#: Where the receiving hand waits before the insertion, tried from comfortable to close. The first distance the
#: receiver can actually solve is used, and the choice is recorded.
RECEIVER_STANDOFF_CANDIDATES_M = (0.12, 0.09, 0.07, 0.05)
#: Height of the swing waypoint above the approach-axis start (m), keeping the open fingers
#: clear of the object during the swing from the staging altitude.
APPROACH_OVERFLY = 0.10
#: Altitude the arm rises to above its current position before any lateral swing (m, world z).
#: The spawn pose holds the hand extended almost horizontally, and a joint-interpolated swing to a
#: lateral target yaws and folds the whole arm through the workspace; rising first puts that sweep
#: above the tallest object. 1.24 m is the highest the official arm reaches with the documented
#: horizontal approach orientation (measured: 1.0 mm IK residual at 1.24, 12.7 mm at 1.26), which
#: already holds the fingertips 15 cm above a resting cube.
STAGING_ALTITUDE = 1.24
#: A rise shorter than this is not worth a waypoint.
MIN_STAGING_RISE = 0.02
#: How far an in-hand support's pinch is slid down before another cube is stacked on it (m).
#: A centred pinch leaves pad material 7.15 mm above the support's top face (measured 2026-11-07),
#: so the stacked cube cannot reach it; 15 mm clears the pads while keeping the object between them.
SUPPORT_REGRASP_DROP_M = 0.015
#: Relief steps (fraction of the travel to full open) tried during a regrasp, smallest first. The
#: largest step that still pinches is kept, because how much relief an object takes is not a constant.
SUPPORT_REGRASP_RELIEF_STEPS = (0.05, 0.10, 0.15, 0.20, 0.25)
#: A held support whose own fingers stand more than this above its top face cannot receive a cube.
#: Measured live 2026-11-07: 40.5 mm, and no regrasp depth changed it.
SUPPORT_FACE_BLOCKED_M = 0.004
#: Whether to try lowering the pinch before refusing. The live measurement says the pad bodies stay
#: ~40 mm above the face whatever the grip depth, so this is off by default and the refusal is immediate.
SUPPORT_REGRASP_ENABLED = False


def clearances_blocks(clearance_m: float) -> bool:
    """Whether a measured clearance means the support's top face is occupied by its own grip."""
    return clearance_m < -SUPPORT_FACE_BLOCKED_M


#: A regrasp must not walk the object sideways; this is the tolerated lateral shift (m).
SUPPORT_REGRASP_SHIFT_TOLERANCE = 0.010
#: How fast the approach transit is driven, as a fraction of the nominal trajectory speed. The trajectory's
#: speed and the servo's response are separate levers and only this one helps: at the default speed 6 a pad
#: entered the cube by 0.74-1.54 mm during the transit on the two measured layouts, while the same route at
#: 0.5 with the servo response unchanged cleared both with 10.18 and 15.01 mm of room (measured 2026-10-28).
#: Softening the servo instead deepens the penetration, because a softer servo lags further behind.
APPROACH_TRAJECTORY_SPEED = 0.5
#: The final leg, which arrives on the object. Measured 2026-11-10: the impact that pushed a cube 8 mm happened
#: in one sample at the end of that leg, so it is driven slower than the rest of the approach. A knob, because
#: how slow is a measurement: OPENARM_PINCH_SPEED.
APPROACH_PINCH_TRAJECTORY_SPEED = float(os.environ.get('OPENARM_PINCH_SPEED', '0.25'))
#: A parked arm must land on the planned waypoint: the same tolerance the route was admitted with.
#: How close a placement point has to be for the arm to be considered able to hold it: the same acceptance
#: the capability queries use, so "reachable" means one thing in this codebase.
PLACEMENT_REACH_TOLERANCE_M = 0.012
#: A destination whose configuration sits this close to a joint limit is not commanded. Measured 2026-11-09:
#: carries that stopped 27 mm short were at the edge of the workspace, where IK solves but the servo cannot
#: hold the pose. 0.05 rad is about 3 degrees.
JOINT_LIMIT_MARGIN_RAD = 0.05
PARK_ARRIVAL_TOLERANCE_M = 0.005
PARK_ARRIVAL_TOLERANCE_RAD = 0.04
#: The approach may not displace the object by more than this (m); the object is only pinched
#: after this check, so a shove here would fake nothing anyway, but the plan still fails loudly.
APPROACH_DISTURBANCE_TOLERANCE = 0.005
#: How far the object may slide *along the approach axis* while an offset grasp engages its face. Measured
#: 2026-11-10: the pad slides 8.06 mm axially when the grasp point is 15 mm off centre, and the grasp still
#: forms from the observed pose afterwards, so refusing it at 5 mm was refusing a grasp that works.
APPROACH_SLIDE_TOLERANCE = 0.020
#: World-frame deltas for human "right/left/forward/back" commands. Positive world y is the left
#: side of the official Cell spawn pose; positive world x is toward the table/front.
DIRECTION_VECTORS = {
    "up": np.array([0.0, 0.0, 1.0]),
    "down": np.array([0.0, 0.0, -1.0]),
    "right": np.array([0.0, -1.0, 0.0]),
    "left": np.array([0.0, 1.0, 0.0]),
    "forward": np.array([1.0, 0.0, 0.0]),
    "back": np.array([-1.0, 0.0, 0.0]),
}


class SkillRunner:
    def __init__(self, env: SimulationBackend, controller: OpenArmV2Controller):
        self.env = env
        self.controller = controller

    # -- grasp geometry ----------------------------------------------------------

    def _bounded_grasp_shift(self, obj: str, shift: np.ndarray) -> tuple[np.ndarray, dict]:
        """Keep a requested grasp offset inside the object's face, minus the pad it has to sit between."""
        try:
            bounds = self.env.object_bounds(obj)
            half = np.array([0.5 * float(bounds[1][0] - bounds[0][0]),
                             0.5 * float(bounds[1][1] - bounds[0][1])], float)
        except Exception as error:
            return shift, {'unknown': f'{type(error).__name__}: {error}'}
        # The pads are a few millimetres wide and must stay outside the face, so the midpoint may move by the
        # face's half extent less one pad and a millimetre of margin.
        allowed = np.maximum(0., half - GRASP_PAD_HALF_WIDTH_M - 0.001)
        used = np.array([float(np.clip(shift[0], -allowed[0], allowed[0])),
                         float(np.clip(shift[1], -allowed[1], allowed[1])),
                         0.], float)
        return used, {'requested': np.asarray(shift, float).tolist(), 'used': used.tolist(),
                      'half_extent': half.tolist(), 'allowed': allowed.tolist()}

    def _pinch_site_target(
        self, arm: str, object_center: np.ndarray, world_x_offset: float | None = None
    ) -> np.ndarray:
        """Control-point position that puts the fingertip midpoint on the object centre.

        `FINGERTIP_MIDPOINT` is the hand's fingertip midpoint in the control-point frame, so the
        object centre sits at `GRASP_ROTATION @ FINGERTIP_MIDPOINT` relative to the control point.
        `world_x_offset` replaces that offset's world-x component; it exists only so a controlled
        fault can be injected for the retry path.
        """
        grasp_offset = GRASP_ROTATION @ FINGERTIP_MIDPOINT[arm]
        if world_x_offset is not None:
            grasp_offset = grasp_offset.copy()
            grasp_offset[0] = world_x_offset
        return np.asarray(object_center, float) - grasp_offset

    def _contact_fingers(self, obj: str, arm: str) -> set[str]:
        """Finger links currently touching the object, e.g. {'openarm_left_ee_inner_finger'}."""
        fingers = set()
        for contact in self.env.object_contacts(obj, arm):
            fingers.add(contact.split("|")[0])
        return fingers

    def _pinch_established(self, obj: str, arm: str) -> bool:
        """A pinch needs both the inner and the outer finger on the object."""
        return self.env.pinch_established(obj, arm)

    def held_object(self, arm: str) -> str | None:
        names = getattr(self.env, "object_names", None)
        if names is None:
            names = self.env.frame().objects
        return next((obj for obj in names if self._pinch_established(obj, arm)), None)

    def _require_hold(self, arm: str, obj: str) -> None:
        if not self._pinch_established(obj, arm):
            raise SkillError("GRASP_LOST", f"{arm} no longer has both finger contacts with {obj}")

    def _skill(self, name: str, run: Callable[[], dict], started: float) -> dict:
        log = getattr(self.controller, 'reflex_log', None)
        if log is not None:
            log.clear()
        try:
            result = run()
            return {"skill": name, "success": True, "duration": time.perf_counter() - started, **result,
                    **({'evidence': {'reflex_log': list(log)}} if log else {})}
        except SkillError as exc:
            evidence = dict(exc.evidence or {})
            if log:
                evidence.setdefault('reflex_log', list(log))
            return {"skill": name, "success": False, "duration": time.perf_counter() - started, "error": exc.category,
                    "detail": str(exc), **({'evidence': evidence} if evidence else {})}

    def _raise_support_face_blocked(self, arm: str, support: str, clearance: dict, regrasp) -> None:
        """Refuse a placement the hand's own geometry cannot allow, naming the measured reason."""
        measured = clearance.get('clearance_m')
        reason = ("the hand's own geometry was not measurable" if measured is None
                  else f"{arm} hand's fingers rise {-measured * 1000:.1f} mm above {support}'s top face")
        error = SkillError('SUPPORT_FACE_BLOCKED',
                           f"a cube cannot land on {support} while it is held: {reason}")
        error.evidence = {'clearance': clearance, 'support_regrasp': regrasp,
                          'reference_object': support, 'phase': 'support_face'}
        raise error

    def _support_face_clearance(self, arm: str, support: str) -> dict:
        """Measured room above a held support's top face, from the model's own finger geometry."""
        from backend.app.skills.pad_clearance import support_face_clearance
        try:
            bounds = self.env.object_bounds(support)
            centre = self.env.object_pose(support)[0]
            half = float(max(bounds[1][0] - bounds[0][0], bounds[1][1] - bounds[0][1])) / 2.
            return support_face_clearance(self.env, arm, centre, half, float(bounds[1][2]))
        except Exception as error:
            return {'clearance_m': None, 'unknown': f'{type(error).__name__}: {error}'}

    def _motion_evidence(self, result, **extra):
        """The residuals a blocked motion was judged with, so its mechanism can be named from numbers.

        `control/motion.py` decides success from these residuals against the environment's tolerances;
        copying them (and the tolerances that applied) into `SkillError.evidence` is what lets
        `verification/failure_attribution` separate servo lag from an unreachable or occupied attitude
        instead of repeating the error code.
        """
        evidence = {'position_error': getattr(result, 'position_error', None),
                    'rotation_error': getattr(result, 'rotation_error', None),
                    'position_tolerance_m': getattr(self.env, 'motion_position_tolerance', .012),
                    'rotation_tolerance_m': getattr(self.env, 'motion_rotation_tolerance', .15)}
        # The deviation reflex's own summary: without it a record cannot show whether the leg was watched at
        # all, and "the reflex did not fire" is then indistinguishable from "the reflex never ran" (measured
        # 2026-11-10: the first version left no trace, so the new path had to be proven before its silence
        # could mean anything).
        watched = getattr(result, 'reflex', None)
        if watched:
            evidence['reflex'] = watched
        return {**{k: v for k, v in evidence.items() if v is not None}, **extra}

    # -- skills ------------------------------------------------------------------

    def approach_object(self, arm: str, obj: str, progress=None, fault_offset: float | None = None,
                        grasp_offset_x: float = 0., grasp_offset=None) -> dict:
        started = time.perf_counter()
        return self._skill(
            "approach_object",
            lambda: self._approach(arm, obj, progress, fault_offset, grasp_offset_x, grasp_offset),
            started,
        )

    def _approach(self, arm: str, obj: str, progress=None, fault_offset: float | None = None,
                  grasp_offset_x: float = 0., grasp_offset=None) -> dict:
        if self.held_object(arm):
            raise SkillError("HAND_OCCUPIED", f"Place the object held by {arm} before approaching another cube")
        other = "right" if arm == "left" else "left"
        if self._pinch_established(obj, other):
            raise SkillError("HANDOVER_REQUIRED", f"{obj} is held by {other}; use a handover")
        obj_pos, _ = self.env.object_pose(obj)
        # The offset may be given along any world direction (``grasp_offset``), because the correction a
        # missed pinch needs is along the jaws' closing axis, which is not world x. The scalar x form stays
        # for the plan language, which has always expressed the offset that way.
        shift = np.asarray(grasp_offset, float) if grasp_offset is not None else np.array([grasp_offset_x, 0., 0.])
        # A grasp offset is a request about where to hold the object, and the object's own size bounds it: past
        # half the face the fingertip midpoint leaves the object and one pad sits inside it. Measured
        # 2026-11-10: the planner's fixed -15 mm offset for a handover-to-come pushed a cube 8.06 mm during the
        # approach, identically on every retry, while the same approach with no offset (the zone tasks) did not.
        forced_offset = os.environ.get('OPENARM_GRASP_OFFSET_MM', '').strip()
        if forced_offset:
            # The offset exists to leave room for a second hand. Whether it costs contact is a measurement, so
            # it can be forced: measured 2026-11-10, the planner's -15 mm offset for a handover-to-come pushed a
            # 52 mm cube 8.06 mm during the approach while the same approach at 0 mm did not.
            try:
                shift = np.array([float(forced_offset) / 1000., shift[1], 0.], float)
            except ValueError:
                pass
        shift, shift_bounds = self._bounded_grasp_shift(obj, shift)
        pinch = self._pinch_site_target(arm, obj_pos + shift, fault_offset)
        finger_direction = GRASP_ROTATION @ np.array([0.0, 0.0, -1.0])
        # Back the grasp target off along the approach axis. Measured 2026-11-10: the *pinch* leg was the one
        # that pushed a cube (8.1 mm, and again 5.3 mm on retry, against a 5 mm tolerance), so the hand arrives
        # deeper than planned. The depth is a measurement question, not a preference, so it is a knob.
        backoff_mm = os.environ.get('OPENARM_PINCH_BACKOFF_MM', '').strip()
        if backoff_mm:
            try:
                pinch = pinch - (float(backoff_mm) / 1000.) * finger_direction
            except ValueError:
                pass
        standoff = pinch - APPROACH_STANDOFF * finger_direction
        high = standoff + np.array([0.0, 0.0, APPROACH_OVERFLY])
        before = obj_pos.copy()
        # Reject an unreachable pinch before starting the approach. Faster
        # staging must not turn an invalid target into a later contact failure.
        if not obj.endswith('_cube'):
            pinch_q, _, _ = self.controller.solve_ik(arm, pinch, GRASP_ROTATION)
            if pinch_q is None:
                raise SkillError("IK_FAILURE", "The requested fingertip pinch pose is unreachable")
        # 1) open the gripper
        self.controller.wait_gripper(arm, False, 0.35)
        # 2) rise to the staging altitude above the current pose, so the lateral swing that
        #    follows happens above every object on the table;
        ee_position, _ = self.env.ee_pose(arm)
        rise = STAGING_ALTITUDE - ee_position[2]
        waypoints: list[tuple[str, np.ndarray]] = []
        if obj == "wine_bottle":
            # The tall neck intersects a cube-style overflight. Pull the open
            # fingers behind the body before the lateral swing instead. These
            # clearances were checked against the official finger collision mesh.
            back = np.array([min(standoff[0] - .01, .23), ee_position[1], 1.16])
            waypoints += (("bottle_backoff", back), ("pregrasp", standoff), ("pinch", pinch))
        elif rise > MIN_STAGING_RISE:
            waypoints.append(("staging", ee_position + np.array([0.0, 0.0, rise])))
        # 3) swing high above the object, drop onto the approach axis, slide straight in
        if obj != "wine_bottle":
            waypoints += (("pregrasp_high", high), ("pregrasp", standoff), ("pinch", pinch))
        approach_evidence = {}
        stationary = {name:self.env.object_pose(name)[0].copy() for name in self.env.frame().objects}
        initial_joints = ({side:self.env.arm_qpos(side).tolist() for side in ('left','right')}
                          if hasattr(self.env,'arm_qpos') else None)
        # The approach axis, so a slide along the face can be told from a shove across it.
        approach = {'axis': None}
        try:
            direction = GRASP_ROTATION @ np.array([0.0, 0.0, -1.0])
            approach['axis'] = direction / max(np.linalg.norm(direction), 1e-9)
        except Exception:
            approach['axis'] = None
        leg_progress = {'leg': 'start', 'displacements': {}, 'trace': [], 'calls': 0}
        def guard_undisturbed(after_leg: bool = False):
            leg_progress['calls'] += 1
            label = leg_progress['leg'] + ('+settle' if after_leg else '')
            for name,position in stationary.items():
                displacement=float(np.linalg.norm(self.env.object_pose(name)[0]-position))
                # Which leg did it, not just that it happened: the same 8.06 mm shove came back on retry with
                # the plan's clearance widened, which meant the contact was not the transit path at all
                # (measured 2026-11-10). A displacement with no leg attached cannot say that.
                if displacement > leg_progress['displacements'].get(name, 0.):
                    leg_progress['displacements'][name] = displacement
                    leg_progress['worst_leg'] = label
                # And *when*: the leg name alone could not separate a push during the transit from one during
                # the arrival, because the same 8.06 mm came back with the grasp target moved 10 mm. The trace
                # records every half millimetre of growth with the label and the call index it happened on.
                if displacement - leg_progress['trace'][-1][2] > .0005 if leg_progress['trace'] else True:
                    leg_progress['trace'].append((label, leg_progress['calls'], round(displacement, 4)))
                # Not every displacement is a shove. An offset grasp makes one pad slide along the face it is
                # about to close on, and the screen deliberately does not police the grasping hand's contacts
                # with its own object (allowed_contacts), so that slide is expected physics rather than an
                # accident. Measured 2026-11-10: the slide is axial (8.06 mm, mostly along the approach axis).
                axis = approach['axis']
                vector = self.env.object_pose(name)[0] - position
                axial = float(abs(np.dot(vector, axis))) if axis is not None else 0.
                lateral = (float(np.linalg.norm(vector - np.dot(vector, axis) * axis)) if axis is not None
                           else displacement)
                if lateral > APPROACH_DISTURBANCE_TOLERANCE or axial > APPROACH_SLIDE_TOLERANCE:
                    error=SkillError('APPROACH_COLLISION',
                        f'Approach displaced {name} by {displacement * 1000:.1f} mm; stopping the arm')
                    error.evidence={**approach_evidence,'object':name,'displacement_m':displacement,
                                    'axial_m':axial,'lateral_m':lateral,
                                    'axial_tolerance_m':APPROACH_SLIDE_TOLERANCE,
                                    'lateral_tolerance_m':APPROACH_DISTURBANCE_TOLERANCE,
                                    'worst_leg':leg_progress.get('worst_leg'),
                                    'displacement_trace':leg_progress['trace'][:40],
                                    'displacements_by_object':dict(leg_progress['displacements']),
                                    'initial_object_positions':{key:value.tolist() for key,value in stationary.items()},
                                    'observed_object_positions':{key:self.env.object_pose(key)[0].tolist()
                                                                 for key in stationary},
                                    'initial_arm_joints':initial_joints,'phase':'approach_trajectory'}
                    raise error
        if obj.endswith('_cube'):
            from backend.app.skills.approach import (cube_approach_frames, plan_cube_approach,
                                                     two_axis_frames)
            centre = obj_pos + shift
            frames = cube_approach_frames(arm, centre, APPROACH_STANDOFF, world_x_offset=fault_offset)
            route,approach_evidence=plan_cube_approach(self.env,self.controller,arm,obj,pinch,standoff,
                                                       APPROACH_OVERFLY,STAGING_ALTITUDE,frames=frames)
            if approach_evidence.get('grasp_rotation'):
                planned_rotation = np.asarray(approach_evidence['grasp_rotation'], float)
                axis = planned_rotation @ np.array([0.0, 0.0, -1.0])
                approach['axis'] = axis / max(np.linalg.norm(axis), 1e-9)
            if route is None:
                # The calibrated attitude with quarter turns is the cheap search. Only when it finds no
                # corridor does the leaning search run, which costs 20 candidates instead of 14 and would
                # otherwise change the attitude the existing layouts are measured with.
                leaning = two_axis_frames(arm, centre, APPROACH_STANDOFF, world_x_offset=fault_offset)
                route, approach_evidence = plan_cube_approach(
                    self.env, self.controller, arm, obj, pinch, standoff, APPROACH_OVERFLY,
                    STAGING_ALTITUDE, frames=leaning)
                approach_evidence = {**approach_evidence, 'search': 'two_axis'}
            if route is None:
                # Before giving up: is there a posture from which this object *is* approachable? Measured
                # 2026-11-09: 4 of 8 approach failures came from searching only from where the arm happened to
                # be. The fixed posture set makes the question independent of the current stance, and when one
                # answers yes the arm can simply go there first.
                staged = self._stage_for_approach(arm, obj, centre, frames, approach_evidence)
                if staged is not None:
                    route, approach_evidence = staged
            if route is None:
                # A shorter standoff is a different question about the same grasp: the pads stop further from
                # whatever is beside the object. Only tried after the nominal distance has failed.
                from backend.app.skills.approach import STANDOFF_VARIANTS_M, frame_at
                for variant in STANDOFF_VARIANTS_M:
                    near = frame_at(arm, centre, variant, frames[0]['yaw_deg'], world_x_offset=fault_offset)
                    trial_route, trial_evidence = plan_cube_approach(
                        self.env, self.controller, arm, obj, near['pinch'], near['standoff'],
                        APPROACH_OVERFLY, STAGING_ALTITUDE, frames=[near])
                    if trial_route is not None:
                        route, approach_evidence = trial_route, {**trial_evidence, 'standoff_variant_m': variant}
                        break
            if route is None:
                rejected=approach_evidence.get('rejected_routes',[])
                category='COLLISION_PATH' if rejected and all(r['error']=='COLLISION_PATH' for r in rejected) else 'IK_FAILURE'
                error=SkillError(category,'No reachable collision-screened cube approach in the bounded grasp-frame search')
                error.evidence=approach_evidence
                raise error
            destinations=[('pinch',np.asarray(approach_evidence['pinch_target']))]
        else:
            destinations = waypoints if self.controller.motion_speed == 1. else [waypoints[-1]]
        for name, target in destinations:
            via = [point for _, point in waypoints[:-1]] if self.controller.motion_speed != 1. and not approach_evidence else None
            leg_progress['leg'] = name
            # The last leg is the one that arrives on the object, and it is where the measurement put the
            # impact: displacement sat at 0 for 133 samples, then jumped 2.8 -> 8.0 mm in a single sample
            # (2026-11-10). The servo response is what overshoots, and the lever known to work on this cell is
            # the trajectory speed of that leg, so the final approach gets its own, slower one.
            if name == 'pinch':
                # Re-aim at where the object *is*: the slide above happens during this approach's own transit,
                # so a pinch computed from the initial pose is already stale by the time it is executed.
                observed = np.asarray(self.env.object_pose(obj)[0], float)
                moved_to = float(np.linalg.norm(observed - (obj_pos + shift)))
                pinch = self._pinch_site_target(arm, observed + shift, fault_offset)
                if moved_to > .001:
                    leg_progress.setdefault('reaimed', []).append({'object': obj, 'slide_m': moved_to})
            final_speed = APPROACH_PINCH_TRAJECTORY_SPEED if name == 'pinch' else APPROACH_TRAJECTORY_SPEED
            result = self.controller.move_to_site(arm, target,
                                                  np.asarray(approach_evidence['grasp_rotation']) if approach_evidence else None,
                                                  progress=progress, via=via,
                                                  planned_joints=route if approach_evidence else None,
                                                  scale_speed=not approach_evidence or approach_evidence['grasp_yaw_deg']==0,
                                                  # The transit is where a trailing pad reaches the cube; drive it
                                                  # slowly while the servo keeps the response it was configured with.
                                                  trajectory_speed=final_speed if approach_evidence else None,
                                                  phase='approach',
                                                  on_sample=guard_undisturbed)
            guard_undisturbed(after_leg=True)
            if not result.success:
                error=SkillError(result.error or "IK_FAILURE", f"Unable to reach the {name} pose "
                                 f"(position error={result.position_error}, rotation error={result.rotation_error})")
                error.evidence={**(approach_evidence or {}), **self._motion_evidence(result, phase='approach')}
                raise error
        after = self.env.object_pose(obj)[0]
        disturbance = float(np.linalg.norm(after - before))
        if disturbance > APPROACH_DISTURBANCE_TOLERANCE:
            error = SkillError(
                "APPROACH_COLLISION",
                f"The approach displaced {obj} by {disturbance * 1000:.1f} mm",
            )
            # The mechanism is named from these numbers, not from the code (see verification/failure_attribution).
            error.evidence = {'object': obj, 'displacement_m': disturbance,
                              'tolerance_m': APPROACH_DISTURBANCE_TOLERANCE, 'phase': 'approach'}
            raise error
        ee, measured_rotation = self.env.ee_pose(arm)
        midpoint_error = float(np.linalg.norm(after - (ee + measured_rotation @ FINGERTIP_MIDPOINT[arm])))
        return {
            "target": destinations[-1][1].tolist(),
            "final": result.final_position,
            "fingertip_midpoint_error": midpoint_error,
            "object_displacement": disturbance,
            "grasp_offset_x": grasp_offset_x, "grasp_offset": shift.tolist(),
            "grasp_offset_bounds": shift_bounds,
            "planning":approach_evidence,
        }

    def grasp_object(self, arm: str, obj: str) -> dict:
        started = time.perf_counter()
        return self._skill(
            "grasp_object",
            lambda: self._grasp(arm, obj),
            started,
        )

    def _grasp(self, arm: str, obj: str) -> dict:
        before = self.env.object_pose(obj)[0].copy()
        # 3) close the fingers onto the object
        self.controller.wait_gripper(arm, True, 0.65)
        contacts = self._contact_fingers(obj, arm)
        # 4) verify the contact: a pinch needs both fingers on the object
        if not self._pinch_established(obj, arm):
            raise SkillError(
                "GRASP_FAILED",
                f"No pinch contact with {obj}; finger links touching: {sorted(contacts)}",
            )
        # 5) verify the hold physically: a short lift must carry the object with the gripper
        ee_position = self.env.ee_pose(arm)[0]
        lift = self.controller.move_to_site(arm, ee_position + np.array([0.0, 0.0, VERIFICATION_LIFT]),
                                            self.env.ee_pose(arm)[1],
                                            duration=.8 if obj == "wine_bottle" else None)
        if not lift.success:
            raise SkillError(lift.error or "IK_FAILURE", "The hold-verification lift failed")
        after = self.env.object_pose(obj)[0]
        rose = float(after[2] - before[2])
        fingers_after = self._contact_fingers(obj, arm)
        if rose < VERIFICATION_FOLLOW_RATIO * VERIFICATION_LIFT or not fingers_after:
            raise SkillError(
                "GRASP_LOST",
                f"{obj} did not follow the verification lift (rose {rose * 1000:.1f} mm)",
            )
        return {
            "grasp_mode": self.env.grasp_mode,
            "grasp_is_physical_contact": self.env.grasp_is_physical_contact,
            "pinch_contacts": sorted(contacts),
            "contacts_after_lift": sorted(fingers_after),
            "position_before": before.tolist(),
            "position_after": after.tolist(),
            "verification_lift": VERIFICATION_LIFT,
            "object_rose": rose,
        }

    def lift_object(self, arm: str, obj: str, height: float = 0.06) -> dict:
        """Lift the pinched object off the table for transport.

        The height is bounded by the arm's workspace, not by taste: with the fingertip grasp the
        control point sits 16 cm closer to the shoulder than the old kinematic hold, and 1.18 m is
        the ceiling the official arm reaches there with the horizontal approach orientation. A
        6 cm lift puts a resting cube's bottom face ~9 cm above the table, which the verified
        transport paths never come close to.
        """
        started = time.perf_counter()
        def run():
            self._require_hold(arm, obj)
            result = self._move_relative(arm, [0, 0, height])
            self._require_hold(arm, obj)
            return result
        return self._skill("lift_object", run, started)

    def open_gripper(self, arm: str) -> dict:
        started = time.perf_counter()
        def run():
            self.controller.wait_gripper(arm, False, 0.45)
            measured = self.env.gripper_position(arm) if hasattr(self.env, "gripper_position") else self.env.frame().grippers[arm]
            from backend.app.simulation.openarm_v2.definition import GRIPPER_OPEN
            if abs(measured - self.env.gripper_target(arm, False)) > .08:
                raise SkillError("GRIPPER_BLOCKED", "The gripper did not physically open")
            return {"closed": False, "measured_joint": measured}
        return self._skill("open_gripper", run, started)

    def close_gripper(self, arm: str) -> dict:
        started = time.perf_counter()
        def run():
            self.controller.wait_gripper(arm, True, 0.65)
            from backend.app.simulation.openarm_v2.definition import GRIPPER_CLOSED
            measured = self.env.gripper_position(arm) if hasattr(self.env, "gripper_position") else self.env.frame().grippers[arm]
            if abs(measured - self.env.gripper_target(arm, True)) > .08 and self.held_object(arm) is None:
                raise SkillError("GRIPPER_BLOCKED", "The empty gripper could not close")
            return {"closed": True, "measured_joint": measured}
        return self._skill("close_gripper", run, started)

    def move_relative(self, arm: str, direction: str, distance_cm: float) -> dict:
        started = time.perf_counter()
        def run():
            if direction not in DIRECTION_VECTORS:
                raise SkillError("INVALID_PLAN", f"Unknown move direction: {direction}")
            if not 1.0 <= distance_cm <= 30.0:
                raise SkillError("INVALID_PLAN", "Relative move must be between 1 and 30 cm")
            return self._move_relative(arm, DIRECTION_VECTORS[direction] * distance_cm / 100.0)
        return self._skill("move_relative", run, started)

    def navigate_to(self, target, target_yaw: float | None = None, timeout: float = 60.,
                    exclude_object: str | None = None,
                    arrive_tolerance: float | None = None, yaw_tolerance: float | None = None) -> dict:
        """Drive the scene's mobile base to a world (x, y) target.

        The base moves only through its wheel actuators; arrival is decided
        from the measured base pose, and an obstacle the guard cannot pass
        fails the skill instead of being driven through. Holonomic bases are
        driven forward-only in this slice (no strafing yet).

        Callers whose target pose was *evaluated* at an exact placement
        (the grasp-placement retry) can tighten the arrival tolerances;
        the defaults are the waypoint controller's.
        """
        started = time.perf_counter()
        return self._skill("navigate_to", lambda: self._navigate_to(
            target, target_yaw, timeout, exclude_object, arrive_tolerance, yaw_tolerance), started)

    def _navigate_to(self, target, target_yaw, timeout, exclude_object=None,
                     arrive_tolerance=None, yaw_tolerance=None) -> dict:
        try:
            self.env.base_pose()
        except NotImplementedError:
            raise SkillError("NAVIGATION_UNSUPPORTED", "This scene's robot has no mobile base")
        # A base hold (engaged by a surrounding manipulation skill) servos
        # the wheels on the measured pose and would fight this drive; the
        # drive suspends it and resumes on exit, which re-anchors the hold
        # to the pose the base was deliberately driven to.
        suspend = getattr(self.env, "suspend_base_hold", None)
        if callable(suspend):
            suspend()

        def resume_hold():
            resume = getattr(self.env, "resume_base_hold", None)
            if callable(resume):
                resume()
        limits = getattr(self.env, "base_speed_limits", None)
        max_v, max_omega = limits() if callable(limits) else (0.5, 1.2)
        controller = WaypointController(
            max_v=float(max_v), max_omega=float(max_omega),
            **({"arrive_tolerance": float(arrive_tolerance)} if arrive_tolerance is not None else {}),
            **({"yaw_tolerance": float(yaw_tolerance)} if yaw_tolerance is not None else {}))
        target = np.asarray(target, dtype=float)
        # Command at ~50 Hz of simulation time, like the motor cadence.
        chunk = max(1, round(0.02 / self.env.timestep))
        elapsed = 0.
        final = None
        while elapsed <= timeout:
            measured = self.env.base_pose()
            pose = BasePose(float(measured[0]), float(measured[1]), float(measured[2]))
            aabbs = []
            for name in self.env.frame().objects:
                if name == exclude_object:
                    # The destination itself is not an obstacle to avoid.
                    continue
                try:
                    bounds = np.asarray(self.env.object_bounds(name), dtype=float)
                except NotImplementedError:
                    continue
                aabbs.append(bounds[:, :2])
            clearance = clearance_to_aabbs(pose, 0.25, np.array(aabbs)) if aabbs else float("inf")
            command = controller.update(pose, target, target_yaw=target_yaw, obstacle_clearance=clearance)
            final = pose
            if command.status == "arrived":
                self.env.command_base_velocity(0., 0., 0.)
                resume_hold()
                return {"target": target.tolist(),
                        "final_pose": [pose.x, pose.y, pose.yaw],
                        "final_distance_m": float(np.linalg.norm(target - pose.position()))}
            if command.status == "blocked":
                self.env.command_base_velocity(0., 0., 0.)
                resume_hold()
                raise SkillError("NAVIGATION_BLOCKED",
                                 f"Obstacle stopped the base {float(np.linalg.norm(target - pose.position())):.2f} m short of the target")
            self.env.command_base_velocity(command.v, 0., command.omega)
            self.env.step(chunk)
            elapsed += chunk * self.env.timestep
        self.env.command_base_velocity(0., 0., 0.)
        resume_hold()
        raise SkillError("NAVIGATION_TIMEOUT",
                         f"Base did not reach the target within {timeout:.0f} s of simulation time"
                         + (f"; last pose {final}" if final else ""))

    def move_to_target(self, arm: str, target: str) -> dict:
        started = time.perf_counter()
        return self._skill("move_to_target", lambda: self._move_to_zone(arm, target), started)

    def _move_to_zone(self, arm: str, target: str) -> dict:
        obj = self.held_object(arm)
        if obj is None:
            raise SkillError("GRASP_LOST", f"{arm} has no physical pinch to transport")
        zone = self.env.zone_position(target)
        for other, position in self.env.frame().objects.items():
            if other != obj and np.linalg.norm(np.asarray(position)[:2] - zone[:2]) < .075 and abs(position[2] - zone[2]) < .06:
                raise SkillError("TARGET_OCCUPIED", f"{other} occupies {target}; refusing to stack cubes accidentally")
        requested = zone.copy()
        requested[2] = RELEASE_HEIGHT
        # The grasp is reoriented *before* the destination is probed. Measured 2026-11-09: probing first meant
        # the search judged the aim in one grasp attitude while the carry commanded another (the alignment
        # changes the grasp offset), so the search called a point reachable that the carry then missed by
        # 27 mm without moving at all. One question, one attitude.
        self._align_for_placement(arm, obj)
        # The zone centre is a request, not a target the arm is assumed to reach: the same region search the
        # relational placements use decides where inside the zone this body can actually put the object.
        # Measured 2026-11-09: zone placements were the dominant failure (10 of 12) because this path carried
        # to the centre with no reachability search at all.
        desired_object, search = self._search_destination(arm, obj, target, requested, 'in')
        if search.get('chosen') == 'unreachable' and search.get('stage_posture'):
            # The zone is out of reach from where the arm is; it is not out of reach from everywhere.
            self._stage_to_posture(arm, search['stage_posture'])
            desired_object, search = self._search_destination(arm, obj, target, requested, 'in')
            search['recovered_by_staging'] = True
        if search.get('chosen') == 'unreachable':
            category = ('REGION_GEOMETRY_UNKNOWN' if search.get('reason') == 'REGION_GEOMETRY_UNKNOWN'
                        else 'DESTINATION_UNREACHABLE')
            error = SkillError(category,
                               f'No usable pose found in the bounded placement search inside {target} for {arm}')
            error.evidence = {'destination_search': search, 'reference_object': target, 'relation': 'in'}
            raise error
        from backend.app.skills import placement_accuracy
        requirement = placement_accuracy.required_accuracy(self.env, obj, target, 'in', point=desired_object)
        allow = requirement.get('required_m')
        if allow is None:
            error = SkillError('REGION_GEOMETRY_UNKNOWN', f'Cannot measure placement containment in {target}')
            error.evidence = {'placement_requirement': requirement, 'destination_search': search}
            raise error
        travel = desired_object.copy()
        travel[2] = 1.14
        self._carry_to(arm, obj, travel)
        placed = self._carry_to(arm, obj, desired_object, allow_error_m=allow,
                                q_init=search.get('chosen_joints'))
        from backend.app.skills.placement_geometry import measure
        arrived = measure(self.env, obj, target)
        if arrived['contained'] is not True:
            category = 'REGION_GEOMETRY_UNKNOWN' if arrived['contained'] is None else 'OUTSIDE_REQUESTED_REGION'
            error = SkillError(category, f'The observed collision footprint is not confirmed inside {target}')
            error.evidence = {'placement_geometry': arrived, 'destination_search': search}
            raise error
        return {**placed, 'destination_search': search, 'placement_requirement': requirement,
                'placement_geometry': arrived}

    def _align_for_placement(self, arm: str, obj: str, rotation=None) -> None:
        """Rotate the held object's grasp to the placement attitude while it is still clear.

        The calibrated table attitude is the default. An in-hand support held by the other arm needs the
        opposite attitude instead: both hands approach a cube along their fingers' closing axis, so two
        grippers meeting the same cube from the same side collide. Mirroring the attitude (180 deg about
        world z) sends the placing hand in from the side the holder's palm is not on, which is the same
        opposed-approach rule the handover already uses.
        """
        target_rotation = GRASP_ROTATION if rotation is None else np.asarray(rotation, float)
        _, rotation = self.env.ee_pose(arm)
        if np.linalg.norm(rotation - target_rotation) <= .1:
            return
        # Return to the calibrated attitude while the cube is still high and clear.
        ee, rotation = self.env.ee_pose(arm)
        center = self.env.object_pose(obj)[0]
        offset = rotation.T @ (center - ee)
        from backend.app.skills.reorientation import arc_samples
        # Two arcs end at the same attitude. Only the short one was tried, so a wrist limit anywhere along it
        # refused the reorientation even when the *other* way round was clear (measured 2026-11-10: the live
        # failure "Cannot reorient the physical grasp for placement" was the short arc's via points failing IK,
        # with both endpoints reachable). The direct move is the third option: nothing is in the way while the
        # cube is held high, and a via chain is only there to keep the arc smooth.
        attempts = [('short_arc', 'short'), ('long_arc', 'long'), ('direct', 'direct')]
        failures = []
        for label, sweep in attempts:
            _, rotation = self.env.ee_pose(arm)
            center = self.env.object_pose(obj)[0]
            offset = rotation.T @ (center - self.env.ee_pose(arm)[0])
            orientations = arc_samples(rotation, target_rotation, sweep)
            positions = [center - attitude @ offset for attitude in orientations]
            indeces = (range(len(positions)) if self.controller.motion_speed == 1.
                       else [len(positions) - 1])
            for index in indeces:
                chained = sweep in ('short', 'long') and self.controller.motion_speed != 1.
                # Turn the object at the nominal trajectory speed. It is a free-space manoeuvre with nothing to
                # be fast for, and the same rule that fixed the park leg applies: at speed 6 the arc leg drifted
                # far enough for the reflex to stop it (measured 2026-11-10).
                result = self.controller.move_to_site(arm, positions[index], orientations[index],
                    via=positions[:-1] if chained else None,
                    via_rotations=orientations[:-1] if chained else None,
                    trajectory_speed=1., phase='carry',
                    on_sample=lambda: self._require_hold(arm, obj))
                if not result.success:
                    failures.append({'attempt': label, 'error': result.error,
                                     'position_error': result.position_error})
                    break
                self._require_hold(arm, obj)
            else:
                if failures:
                    self.last_reorientation = {'attempt': label, 'failures': failures}
                return
        raise SkillError(failures[-1]['error'] or "IK_FAILURE",
                         "Cannot reorient the physical grasp for placement")

    def _stacking_attitude(self, arm: str, obj: str, holder_arm: str, support_center):
        """A grasp attitude that reaches the top of a held support from a different side than its holder.

        Two grippers cannot share one approach axis: the placing hand's fingers and the holding hand's
        fingers would occupy the same corridor. Measured 2026-11-07, the placing arm reached the top pose
        kinematically (3.2 mm, 0.8 deg) yet the live motion stopped with an 11.7 deg attitude residual
        because the holding hand was in that corridor. Sweeping the grasp yaw and keeping the reachable
        candidate whose end effector sits farthest from the holder picks the opposed side from the arms'
        own geometry, rather than hard-coding an angle for this cell.
        """
        from scipy.spatial.transform import Rotation

        try:
            holder_ee, _ = self.env.ee_pose(holder_arm)
        except Exception:
            return None
        solve = getattr(self.controller, 'solve_ik', None)
        if not callable(solve):
            return None
        offset_z = 0.
        try:
            bounds = self.env.object_bounds(obj)
            offset_z = float(bounds[1][2] - bounds[0][2])
        except Exception:
            pass
        support_top = np.asarray(support_center, float) + np.array([0., 0., offset_z])
        best, best_gap = None, -1.
        for yaw in (0., 90., 180., 270.):
            candidate = Rotation.from_euler('z', yaw, degrees=True).as_matrix() @ GRASP_ROTATION
            site = support_top - candidate @ FINGERTIP_MIDPOINT[arm]
            solved, error, _ = solve(arm, site, candidate)
            if solved is None or error > .012:
                continue
            gap = float(np.linalg.norm(site - np.asarray(holder_ee, float)))
            if gap > best_gap:
                best, best_gap = candidate, gap
        return best

    def move_to_object(self, arm, obj, target, relation, distance_cm=None):
        def run():
            from backend.app.skills.spatial_placement import relative_destination
            self._require_hold(arm, obj)
            if target == obj or target not in self.env.frame().objects:
                raise SkillError("INVALID_TARGET", "Choose another observed cube as the reference")
            other_arm = "right" if arm == "left" else "left"
            regrasp = None
            strategy = None
            planner_yaw = None
            prepared_attitude = None
            is_held_stationary = (self._pinch_established(target, other_arm)
                                  and self.env.object_linear_speed(target) < .02)
            if not is_held_stationary:
                if self.env.object_contacts(target) or self.env.object_linear_speed(target) > .02:
                    raise SkillError("REFERENCE_MOVING", "The placement reference must be resting stationary on the table or held stationary by the other arm")
                self._align_for_placement(arm, obj)
            else:
                # Ask the model's own geometry, before moving anything, whether the holder's fingers leave
                # room above the face the cube must land on. Measured live 2026-11-07: the pads stand
                # 40.5 mm above a held cube's top face, so the placement would fail at the last step for a
                # reason that has nothing to do with the plan; naming it here is cheaper and honest.
                clearance = self._support_face_clearance(other_arm, target)
                blocked_by_grip = (clearance.get('clearance_m') is not None
                                   and clearances_blocks(clearance['clearance_m']))
                if blocked_by_grip and not SUPPORT_REGRASP_ENABLED:
                    self._raise_support_face_blocked(other_arm, target, clearance, None)
                # Bimanual in-hand stacking: stage the held support at the shared sweet spot
                # (x ≈ 0.45, y ≈ -0.04, z ≈ 1.06; both arms solve it to <3.2 mm and <0.8 deg),
                # then choose a placing attitude that reaches the top from the holder's opposite side.
                # Ask the body where this stack can happen, instead of inheriting the last measurement as
                # a constant: the staging point, the placing attitude and whether the holder's own fingers
                # cover the face are queries now (planning/strategy_search.py).
                from backend.app.planning.strategy_search import plan_stack_on_held_support
                strategy = plan_stack_on_held_support(self.env, self.controller, arm, target)
                if strategy.get('ok') is False:
                    if strategy['reason'] == 'SUPPORT_FACE_BLOCKED':
                        self._raise_support_face_blocked(other_arm, target,
                                                         {'clearance_m': strategy.get('clearance_m'),
                                                          'measured': strategy.get('measured')}, None)
                    error = SkillError(strategy['reason'], strategy.get('detail') or strategy['reason'])
                    error.evidence = {'strategy': strategy, 'reference_object': target}
                    raise error
                if strategy.get('ok') is True:
                    staging_pos = np.array(strategy['staging'], float)
                    planner_yaw = strategy['placer_yaw_deg']
                else:
                    # Unmeasured: keep the previous staging point rather than inventing a refusal.
                    staging_pos = np.array([0.45, 0.04 if arm == 'left' else -0.04, 1.06])
                    planner_yaw = None
                self._carry_to(other_arm, target, staging_pos, exclude_target=obj)
                # Free the support's top face before the placing arm arrives: the holder's pads sit above
                # the centre they pinch, so a centred grip would leave the stacked cube resting on them.
                # Best effort and recorded: a regrasp this robot cannot achieve leaves the grip as it was,
                # and the placement then has to prove itself against the verifier like any other.
                try:
                    regrasp = {'success': True, **self._regrasp(other_arm, target, -SUPPORT_REGRASP_DROP_M)}
                except SkillError as error:
                    regrasp = {'success': False, 'error': error.category, 'detail': str(error),
                               **({'evidence': error.evidence} if error.evidence else {})}
                if regrasp is not None and regrasp.get('success'):
                    after = self._support_face_clearance(other_arm, target)
                    if after.get('clearance_m') is not None and clearances_blocks(after['clearance_m']):
                        self._raise_support_face_blocked(other_arm, target, after, regrasp)
                staged_support = self.env.object_pose(target)[0]
                attitude = (attitude_for_yaw(planner_yaw) if planner_yaw is not None
                            else self._stacking_attitude(arm, obj, other_arm, staged_support))
                prepared_attitude = attitude
            desired, destination_search = self._reachable_destination(obj, target, relation, arm, distance_cm)
            if (destination_search.get('chosen') == 'unreachable'
                    and destination_search.get('stage_posture')):
                self._stage_to_posture(arm, destination_search['stage_posture'])
                desired, destination_search = self._reachable_destination(obj, target, relation, arm, distance_cm)
                destination_search['recovered_by_staging'] = True
            if destination_search.get('chosen') == 'unreachable':
                # No sampled pose was usable: refuse with the measurements, do not place somewhere
                # else and call it the same task. This is not a proof of physical impossibility.
                category = ('REGION_GEOMETRY_UNKNOWN' if destination_search.get('reason') == 'REGION_GEOMETRY_UNKNOWN'
                            else 'DESTINATION_UNREACHABLE')
                error = SkillError(category,
                                   f'No usable pose found in the bounded placement search inside {target} for {arm}')
                error.evidence = {'destination_search': destination_search, 'reference_object': target,
                                  'relation': relation,
                                  **({'support_regrasp': regrasp} if regrasp is not None else {})}
                raise error
            travel = desired.copy()
            travel[2] = min(1.15, desired[2] + .02 if is_held_stationary else max(1.14, desired[2] + .035))
            try:
                # Reorienting the grasp belongs to the same placement: a failure there is part of this
                # attempt, so the preparation's measurement must survive it as well.
                if prepared_attitude is not None:
                    self._align_for_placement(arm, obj, rotation=prepared_attitude)
                from backend.app.skills import placement_accuracy as _accuracy
                _allow = _accuracy.required_accuracy(self.env, obj, target, relation).get('required_m')
                self._carry_to(arm, obj, travel, exclude_target=target)
                placed = self._carry_to(arm, obj, desired, exclude_target=target, allow_error_m=_allow,
                                        q_init=destination_search.get('chosen_joints'))
            except SkillError as error:
                # Keep what the preparation step measured. A placement that fails later must not hide
                # whether the support regrasp happened (measured 2026-11-07: it did, and the report lost it).
                if regrasp is not None:
                    error.evidence = {**(error.evidence or {}), 'support_regrasp': regrasp,
                                      'reference_object': target, 'relation': relation}
                raise
            return {**placed, "reference_object": target, "relation": relation,
                    "destination_search": destination_search,
                    "support_bounds": self.env.object_bounds(target).tolist(),
                    "support_regrasp": regrasp if is_held_stationary else None,
                    "stack_strategy": strategy if is_held_stationary else None}
        return self._skill("move_to_object", run, time.perf_counter())

    def _receiver_frames(self, receiver: str, cube, cube_rotation, geometry, bias, *,
                         standoffs=RECEIVER_STANDOFF_CANDIDATES_M, target_obj: str | None = None):
        """The receiving hand's attitude and standoff, chosen by screening (turn, standoff) routes.

        The coupled solve gives one relative attitude; a cube is four-fold symmetric, so the same grasp exists
        at quarter turns. Each (turn, standoff) pair is screened from the receiver's current posture through its
        pre-grasp to the pinch, with the same clearance the pick uses; the highest-clearance candidate wins
        (breaking ties toward larger standoff), and the others are recorded with the reason they lost.
        """
        nominal = np.asarray(cube_rotation, float) @ np.asarray(geometry.receiver_relative_rotation, float)
        if (not callable(getattr(self.env, 'arm_kinematics', None))
                or not callable(getattr(self.controller, 'solve_ik', None))
                or not callable(getattr(self.env, 'arm_qpos', None))):
            # A body without kinematics cannot answer this question; keep the coupled solve's attitude rather
            # than failing the handover for want of a query.
            return nominal, {'searched': False, 'unknown': 'no kinematics on this body'}
        kin = self.env.arm_kinematics(receiver)
        check = getattr(kin, 'empty_arm_path_is_clear', None)
        measure = getattr(kin, 'path_minimum_clearance', None)
        from backend.app.planning.capability_queries import attitude as _attitude
        from backend.app.skills.motion_accuracy import required_clearance
        from backend.app.skills.approach import NONCONTACT_CLEARANCE_M
        needed = NONCONTACT_CLEARANCE_M + required_clearance(receiver)
        objects = {name: self.env.object_pose(name) for name in self.env.frame().objects}
        if target_obj:
            objects[target_obj] = (np.asarray(cube, float), np.asarray(cube_rotation, float))
        allowed = {receiver: {f'openarm_{receiver}_ee_inner_finger', f'openarm_{receiver}_ee_outer_finger'}}
        q_seed = getattr(geometry, 'receiver_seed', None)
        rec_qpos = self.env.arm_qpos(receiver)
        considered = []
        best = None
        for turn in (0., 90., -90., 180.):
            rotation = nominal if turn == 0. else _attitude(turn) @ nominal
            site = (np.asarray(cube, float) + rotation @ np.array([0., 0., bias])
                    - rotation @ FINGERTIP_MIDPOINT[receiver])
            q_site, err_site, _ = self.controller.solve_ik(receiver, site, rotation, q_init=q_seed)
            if q_site is None or (err_site is not None and err_site >= .012):
                considered.append({'turn_deg': turn, 'standoff_m': None, 'error': 'IK_FAILURE', 'stage': 'site'})
                continue
            for standoff in standoffs:
                pregrasp = site + rotation[:, 2] * float(standoff)
                q_pre, err_pre, _ = self.controller.solve_ik(receiver, pregrasp, rotation, q_init=q_seed)
                if q_pre is None or (err_pre is not None and err_pre >= .012):
                    considered.append({'turn_deg': turn, 'standoff_m': float(standoff),
                                       'error': 'IK_FAILURE', 'stage': 'pregrasp'})
                    continue
                route = [rec_qpos, q_pre, q_site]
                gap = measure(route, objects, ceiling=.05) if measure is not None else None
                screened = check is None or check(route, objects, allowed_contacts=allowed,
                                                  minimum_object_clearance=needed)
                considered.append({'turn_deg': turn, 'standoff_m': float(standoff),
                                   'clearance_m': gap, 'screened': bool(screened), 'needed_m': needed})
                if screened:
                    key = (gap if gap is not None else 0.0, float(standoff), -abs(turn))
                    if best is None or key > best[0]:
                        best = (key, rotation, gap, turn, float(standoff))
        if best is None:
            return nominal, {'chosen_turn_deg': 0., 'chosen_standoff_m': None, 'searched': True,
                             'considered': considered,
                             'fallback': 'nominal attitude (no candidate screened)'}
        return best[1], {'chosen_turn_deg': best[3], 'chosen_standoff_m': best[4], 'clearance_m': best[2],
                         'searched': True, 'considered': considered}

    def _stage_for_approach(self, arm: str, obj: str, centre, frames, evidence):
        """Find a posture from which the approach has a route, move there, and plan again.

        The question "is this object approachable at all" is answered from a fixed posture set, so the answer
        does not depend on where the arm is standing; "can I get there from here" is what the planning itself
        answers. When the second fails but the first says yes, the arm goes to the posture that works.
        """
        from backend.app.planning.capability_queries import canonical_postures
        from backend.app.skills.approach import plan_cube_approach
        for index, posture in enumerate(canonical_postures(self.env, arm)):
            try:
                trial, planning = plan_cube_approach(
                    self.env, self.controller, arm, obj, frames[0]['pinch'], frames[0]['standoff'],
                    APPROACH_OVERFLY, STAGING_ALTITUDE, frames=frames,
                    start_override=np.asarray(posture, float))
            except Exception:
                continue
            if trial is None:
                continue
            try:
                staged = self._stage_to_posture(arm, posture)
            except SkillError as error:
                error.evidence = {**(error.evidence or {}), 'stage_posture': index, 'phase': 'approach_staging'}
                raise
            # Plan again from the posture the arm is now in: the route has to start where the arm is.
            route, approach_evidence = plan_cube_approach(
                self.env, self.controller, arm, obj, frames[0]['pinch'], frames[0]['standoff'],
                APPROACH_OVERFLY, STAGING_ALTITUDE, frames=frames)
            approach_evidence = {**approach_evidence, 'recovered_by_staging': True,
                                 'stage_posture_index': index, 'staged_to': staged['position'],
                                 'layout_question_asked_from': index}
            return (route, approach_evidence) if route is not None else None
        return None

    def _stage_to_posture(self, arm: str, posture) -> dict:
        """Move the arm, holding its grasp, to a configuration from which the placement is reachable."""
        kin = self.env.arm_kinematics(arm)
        point, attitude, _, _ = kin.evaluate(np.asarray(posture, float))
        result = self.controller.move_to_site(arm, point, attitude,
                                              planned_joints=[self.env.arm_qpos(arm), np.asarray(posture, float)])
        if not result.success:
            error = SkillError(result.error or 'MOTION_BLOCKED', 'Could not stage the arm for this placement')
            error.evidence = self._motion_evidence(result, phase='staging')
            raise error
        return {'position': np.asarray(point, float).tolist(), 'posture': np.asarray(posture, float).tolist()}

    @staticmethod
    def _carry_trace(samples: list, desired: np.ndarray, *, keep: int = 40) -> dict:
        """Summarise where the carried object went, so "stopped short" can be told from "never tracked"."""
        if not samples:
            return {'samples': 0}
        distances = [float(np.linalg.norm(np.asarray(item['object'], float) - desired)) for item in samples]
        step = max(1, len(samples) // keep)
        tail = [{'object': [round(v, 4) for v in item['object']],
                 'distance_to_target_m': round(distance, 4)}
                for item, distance in list(zip(samples, distances))[::step]]
        moved_at_end = (float(np.linalg.norm(np.asarray(samples[-1]['object'], float)
                                             - np.asarray(samples[-2]['object'], float)))
                        if len(samples) > 1 else None)
        return {'samples': len(samples), 'closest_m': min(distances), 'final_m': distances[-1],
                'movement_at_end_m': moved_at_end, 'path': tail}

    def _carry_aim(self, arm: str, obj: str, desired, *, attitude: str = "pinned"):
        """The end-effector pose a carry to ``desired`` (the object's pose) commands, and its rotation.

        One owner for the grasp-offset arithmetic, because everything that asks whether a carry is
        possible must ask the same question the carry itself will command. Measured 2026-10-25 on
        OpenManipulator-X: the wind-up search asked the IK for the end effector to be at the *object*'s
        column, while the carry commanded the end effector held off from it by the grasp offset, so a
        wind-up passed the search and the carry stopped 92 mm short - the offset's own length.
        """
        ee, rotation = self.env.ee_pose(arm)
        offset = rotation.T @ (self.env.object_pose(obj)[0].copy() - ee)
        commanded_rotation = None if attitude == "free" else self.controller.target_rotations.get(arm, rotation)
        aim = rotation if commanded_rotation is None else commanded_rotation
        return np.asarray(desired) - aim @ offset, commanded_rotation, offset

    def _planned_carry(self, arm: str, obj: str, desired: np.ndarray, rotation):
        """A planner-solved joint path that carries the held object to ``desired``, and its attitude.

        Only for arms with fewer than six joints, where the controller's own damped local solver stops
        tens of millimetres short of poses the planner's IK solves with zero error: measured
        2026-10-25 on the four-joint OpenManipulator-X, the solver's position error on the wind-up
        candidates was 90-118 mm while ``launch_ready`` had already accepted the same targets below
        2 mm through the planner. The decision stays with ``move_to_site``, which validates the path it
        is handed (start continuity, joint limits, final pose) and refuses a plan that does not hold.
        """
        from backend.app.robots.urdf import solve_profile_ik

        env = self.env
        names = env.profile['chains'][arm]['joints']
        ee, held = env.ee_pose(arm)
        offset = held.T @ (env.object_pose(obj)[0].copy() - ee)
        aim = held if rotation is None else np.asarray(rotation, float)
        start = env.object_pose(obj)[0].copy()
        goal = np.asarray(desired, float)
        seed = env.arm_qpos(arm)
        path = [seed]
        count = max(1, int(np.ceil(np.linalg.norm(goal - start) / .025)))
        for alpha in np.linspace(0., 1., count + 1)[1:]:
            solution = solve_profile_ik(env.profile, arm, (1 - alpha) * start + alpha * goal - aim @ offset,
                                        None, model=env.model, q_init=seed, snapshot=env.joint_snapshot())
            if not solution['success']:
                return None
            seed = env.model.nearest_continuous(names, solution['q_rad'], seed)
            path.append(seed)
        return path, np.asarray(env.arm_kinematics(arm).evaluate(seed)[1], float)

    def _carry_to(self, arm: str, obj: str, desired: np.ndarray, *, attitude: str = "pinned",
                  exclude_target: str | None = None, allow_error_m: float | None = None,
                  q_init=None) -> dict:
        """Carry the held object to a pose. ``attitude="free"`` lets the arm choose its orientation.

        `allow_error_m` is how far off the target this *task* tolerates, from the region the object is landing
        in (`placement_accuracy`). Without it the carry's own 8 mm and the controller's 12 mm decide.
        A candidate's geometric slack may relax position precision only; it cannot waive a safety refusal.

        A six-joint arm carries the attitude its pinch was validated in, and that is the default. An arm
        whose pinch frame is only achievable near the object cannot carry it any higher while keeping
        that frame - measured 2026-10-25 on OpenManipulator-X, whose wind-up arrived but whose carry was
        refused with the held attitude. Free travel still requires the verified hold at every waypoint,
        the same fallback the grasp planning already uses below six joints.
        """
        self._require_hold(arm, obj)
        ee, rotation = self.env.ee_pose(arm)
        start = self.env.object_pose(obj)[0].copy()
        target, commanded_rotation, offset = self._carry_aim(arm, obj, desired, attitude=attitude)
        aim = rotation if commanded_rotation is None else commanded_rotation
        ignored = {obj}
        if exclude_target:
            ignored.add(exclude_target)
        stationary = {name: self.env.object_pose(name)[0].copy()
                      for name in self.env.frame().objects if name not in ignored}
        trace = []

        def guard_carry():
            self._require_hold(arm, obj)
            # Where the arm and the carried object actually are at this instant: a command that is not being
            # tracked shows up here as a gap that stops shrinking, which a final residual alone cannot tell
            # apart from a pose that could never be reached.
            try:
                ee_now, _rotation_now = self.env.ee_pose(arm)
                trace.append({'ee': [float(value) for value in ee_now],
                              'object': [float(value) for value in self.env.object_pose(obj)[0]]})
            except Exception:
                pass
            for name, position in stationary.items():
                displacement = float(np.linalg.norm(self.env.object_pose(name)[0] - position))
                if displacement > APPROACH_DISTURBANCE_TOLERANCE:
                    error = SkillError("CARRY_COLLISION",
                                       f"Carrying {obj} disturbed resting {name} by {displacement * 1000:.1f} mm; stopping")
                    error.evidence = {'object': name, 'carrying': obj, 'displacement_m': displacement,
                                      'tolerance_m': APPROACH_DISTURBANCE_TOLERANCE, 'phase': 'carry'}
                    raise error
        # Keep the carried cube on a Cartesian clearance path. A joint interpolation
        # between two high endpoints can still dip the palm through a table object.
        count = max(1, int(np.ceil(np.linalg.norm(np.asarray(desired) - start) / .025)))
        via = [(1 - alpha) * start + alpha * np.asarray(desired) - aim @ offset
               for alpha in np.linspace(0., 1., count + 1)[1:-1]]
        if self.controller.motion_speed == 1.:
            for waypoint in via:
                result = self.controller.move_to_site(arm, waypoint, commanded_rotation, phase='carry',
                                                     on_sample=guard_carry)
                if not result.success:
                    raise SkillError(result.error or "IK_FAILURE", "Cartesian carry was blocked")
                guard_carry()
            via = []
        # An imported arm with fewer than six joints is carried along a planner-solved path: its own
        # solver cannot reach the wind-up candidates the planner accepts (see ``_planned_carry``).
        # Six-joint arms - the official cell - keep exactly the motion they had, and so does an
        # environment that does not expose a profile at all: an unknown arm must not be assumed to be
        # the short one, or the official environment is silently handed a plan it never had.
        profile = getattr(self.env, 'profile', None)
        chain_joints = profile.get('chains', {}).get(arm, {}).get('joints') if isinstance(profile, dict) else None
        planned = (self._planned_carry(arm, obj, np.asarray(desired, float), commanded_rotation)
                   if chain_joints is not None and len(chain_joints) < 6 else None)
        for attempt in range(3):
            if attempt == 1 and planned is not None:
                result = self.controller.move_to_site(arm, target, planned[1], planned_joints=planned[0],
                                                      phase='carry',
                                                      on_sample=guard_carry)
            else:
                # The configuration the destination search already accepted is the seed for the motion's own
                # IK. Measured 2026-11-09: without it the motion re-solved from the current pose and landed on
                # a different local solution 27 mm short of the same aim the probe had solved to 2 mm.
                result = self.controller.move_to_site(arm, target, commanded_rotation,
                    via=via if attempt == 0 else None,
                    on_sample=guard_carry, **({'q_init': q_init} if q_init is not None else {}))
            guard_carry()
            if not result.success:
                # A controller refusal is measured against the *task's* requirement before it fails the task:
                # position precision can be relaxed only within this candidate's measured geometric slack.
                achieved = float(np.linalg.norm(self.env.object_pose(obj)[0] - np.asarray(desired, float)))
                position_only = (result.error == 'MOTION_BLOCKED'
                                 and result.position_error is not None
                                 and result.position_error > getattr(self.env, 'motion_position_tolerance', .012)
                                 and result.rotation_error is not None
                                 and result.rotation_error <= getattr(self.env, 'motion_rotation_tolerance', .15)
                                 and not (getattr(result, 'reflex', None) or {}).get('acted'))
                # A geometric tolerance may relax position precision, never a safety/stop/unknown refusal.
                if position_only and allow_error_m is not None and achieved <= allow_error_m:
                    return {"object": obj, "target": np.asarray(desired).tolist(),
                            "position": self.env.object_pose(obj)[0].tolist(), "position_error": achieved,
                            "accepted_within_task_tolerance_m": float(allow_error_m),
                            "accepted_controller_refusal": result.error,
                            "evidence": self._motion_evidence(result, phase='carry')}
                # The controller's own solve failing is what the planner-solved path is for: without this
                # the fallback sits behind a raise that never lets it run (measured: the residuals were
                # bit-identical with and without the plan, which is how the dead path was found).
                if (attempt == 0 and planned is not None
                        and result.error in {'IK_FAILURE', 'MOTION_BLOCKED'}
                        and not (getattr(result, 'reflex', None) or {}).get('acted')):
                    continue
                error = SkillError(result.error or "IK_FAILURE", f"Cannot carry {obj} to {np.round(desired, 4).tolist()} (EE {np.round(target, 4).tolist()}, position residual {result.position_error}, rotation residual {result.rotation_error})")
                error.evidence = self._motion_evidence(result, object=obj, phase='carry')
                # Ask the same question twice - once the way the destination search asked it, once the way the
                # motion asked it - so a disagreement between them is a number in the record instead of an
                # argument. Measured 2026-11-09: the search called a point reachable, the carry then reported
                # 28 mm without moving, and there was no way to see which solve produced which number.
                probes = {}
                for label, kwargs in (('unseeded', {}),
                                      ('seeded', {'q_init': q_init} if q_init is not None else None)):
                    if kwargs is None:
                        continue
                    try:
                        solution, residual, _ = self.controller.solve_ik(arm, target, commanded_rotation, **kwargs)
                        probes[label] = {'solved': solution is not None,
                                         'residual_m': None if residual is None else float(residual)}
                    except Exception as probe_error:
                        probes[label] = {'error': f'{type(probe_error).__name__}: {probe_error}'}
                error.evidence = {**error.evidence, 'achieved_offset_m': achieved,
                                  'carry_trace': self._carry_trace(trace, np.asarray(desired, float)),
                                  'carry_aim': np.asarray(target, float).tolist(),
                                  'carry_desired_object': np.asarray(desired, float).tolist(),
                                  'ik_probes': probes,
                                  'seeded': q_init is not None,
                                  **({'task_tolerance_m': allow_error_m} if allow_error_m is not None else {})}
                raise error
            self._require_hold(arm, obj)
            actual = self.env.object_pose(obj)[0]
            error = float(np.linalg.norm(actual - desired))
            # How far a carry lands from its target is a property of this body and this phase; the next
            # placement feasibility question is judged against it.
            from backend.app.skills import motion_accuracy
            motion_accuracy.record(arm, error, source='carry')
            if error <= (.008 if allow_error_m is None else allow_error_m):
                return {"object": obj, "target": np.asarray(desired).tolist(), "position": actual.tolist(),
                        "position_error": error,
                        **({'accepted_within_task_tolerance_m': float(allow_error_m)}
                           if allow_error_m is not None and error > .008 else {})}
            target += np.asarray(desired) - actual
        raise SkillError("GRASP_SLIP", f"{obj} deviated from carry target by {error * 1000:.1f} mm")

    def regrasp_object(self, arm: str, obj: str, drop_m: float = -SUPPORT_REGRASP_DROP_M) -> dict:
        """Slide this arm's pinch down the held object, so its top face becomes reachable.

        A cube gripped at its centre is held by pads that stand above that centre, so a second cube
        placed on top cannot reach the top face: measured 2026-11-07, the stacked cube stopped 7.15 mm
        above the support and rested on the holder's own fingers (`support_contact=false`). Gripping the
        support low is not possible while it rests on the table (the pads would hit the table), so the
        grip is lowered **after** the object is in the air.

        The jaws are opened only part way, so the object stays between the pads; the arm then slides
        down and closes again. Every step is verified: if the pinch is lost while opening, the skill stops
        before moving, and if the object shifts or does not follow a short lift, it raises rather than
        reporting a regrasp it did not achieve.
        """
        return self._skill("regrasp_object", lambda: self._regrasp(arm, obj, drop_m), time.perf_counter())

    def _regrasp(self, arm: str, obj: str, drop_m: float) -> dict:
        self._require_hold(arm, obj)
        if drop_m >= 0.:
            raise SkillError("INVALID_PLAN", "A regrasp lowers the pinch; the offset must be negative")
        before = self.env.object_pose(obj)[0].copy()
        closed_aperture = self.env.gripper_position(arm)
        open_aperture = self.env.gripper_target(arm, False)
        # How far the jaws may be relieved is a property of this object and this grip, not a constant:
        # measured 2026-11-07, relieving 35% of the travel dropped the cube from the pinch entirely.
        # Search upward in small steps and keep the last relief that still pinched.
        kept, kept_fraction = closed_aperture, 0.
        for step in SUPPORT_REGRASP_RELIEF_STEPS:
            candidate = closed_aperture + step * (open_aperture - closed_aperture)
            self.env.set_gripper(arm, candidate)
            self.env.step(max(1, round(120 / self.controller.motion_speed)))
            if not self._pinch_established(obj, arm):
                break
            kept, kept_fraction = candidate, step
        self.env.set_gripper(arm, kept)
        self.env.step(max(1, round(120 / self.controller.motion_speed)))
        if kept_fraction == 0. or not self._pinch_established(obj, arm):
            # Never slide on a lost pinch: close again and report, leaving the object where it was.
            self.controller.wait_gripper(arm, True, .5)
            raise SkillError("REGRASP_LOST", f"{obj} left the pinch when the jaws were relieved; not sliding")
        partial = kept
        ee, rotation = self.env.ee_pose(arm)
        slide = self.controller.target_rotations.get(arm, rotation)
        result = self.controller.move_to_site(arm, ee + np.array([0., 0., drop_m]), slide,
                                              on_sample=lambda: self._require_hold(arm, obj))
        if not result.success:
            raise SkillError(result.error or "IK_FAILURE", "Could not slide the pinch along the object")
        self.controller.wait_gripper(arm, True, .5)
        if not self._pinch_established(obj, arm):
            raise SkillError("REGRASP_NO_PINCH", f"{obj} is no longer pinched after closing at the lower point")
        after = self.env.object_pose(obj)[0]
        shifted = float(np.linalg.norm((after - before)[:2]))
        if shifted > SUPPORT_REGRASP_SHIFT_TOLERANCE:
            raise SkillError("REGRASP_MOVED", f"{obj} moved {shifted * 1000:.1f} mm sideways during the regrasp")
        dropped = float(before[2] - after[2])
        if dropped > SUPPORT_REGRASP_SHIFT_TOLERANCE:
            # The object rode down with the hand: the pads never slid along it, so the grip point on the
            # object is unchanged and the top face is still blocked.
            raise SkillError("REGRASP_NO_SLIDE",
                             f"{obj} followed the hand down {dropped * 1000:.1f} mm instead of staying put")
        lift = self.controller.move_to_site(arm, self.env.ee_pose(arm)[0] + np.array([0., 0., VERIFICATION_LIFT]),
                                           self.env.ee_pose(arm)[1], on_sample=lambda: self._require_hold(arm, obj))
        if not lift.success:
            raise SkillError(lift.error or "IK_FAILURE", "The hold did not survive the regrasp verification lift")
        self.controller.move_to_site(arm, self.env.ee_pose(arm)[0] - np.array([0., 0., VERIFICATION_LIFT]),
                                     self.env.ee_pose(arm)[1], on_sample=lambda: self._require_hold(arm, obj))
        self._require_hold(arm, obj)
        return {"object": obj, "arm": arm, "drop_m": drop_m, "relief_fraction": kept_fraction,
                "aperture_before": closed_aperture, "aperture_relieved": partial, "aperture_open": open_aperture,
                "sideways_shift_m": shifted, "vertical_shift_m": dropped,
                "pinch_contacts": sorted(self._contact_fingers(obj, arm))}

    def handover_object(self, arm: str | None, obj: str, receiver: str | None = None, *, exclude_meetings=()) -> dict:
        if arm is None:
            arm = next((side for side in ("left", "right") if self.held_object(side) == obj), None)
            if arm is None:
                raise SkillError("HOLD_NOT_FOUND", f"Neither hand holds {obj} for handover")
        if receiver is None:
            available = ["left", "right"]
            candidates = [side for side in available if side != arm and not self.held_object(side)]
            if not candidates:
                raise SkillError("NO_RECEIVER_AVAILABLE", f"No empty arm available opposite {arm} to receive {obj}")
            receiver = candidates[0]
        fn = (
            (lambda: self._handover(arm, obj, receiver, exclude_meetings=exclude_meetings))
            if exclude_meetings
            else (lambda: self._handover(arm, obj, receiver))
        )
        return self._skill("handover_object", fn, time.perf_counter())

    def _reachable_destination(self, obj: str, target: str, relation: str, arm: str, distance_cm=None):
        """Where to put the object, choosing among measured options inside the requested region.

        `relative_destination` gives the point the instruction asks for. It is used when the arm can reach it.
        When it cannot, the request is still satisfiable *inside the same region* (a zone has an area, a
        support has a face), so nearby points are tried and the one with the best measured IK margin wins.
        A point outside the region is never tried: that would be a different task.
        """
        from backend.app.skills.spatial_placement import relative_destination
        requested = relative_destination(self.env, obj, target, relation, arm, distance_cm)
        return self._search_destination(arm, obj, target, requested, relation)

    def _search_destination(self, arm: str, obj: str, target: str, requested, relation: str):
        """Bounded carry-pose screening. Neither IK nor typical error certifies physical transport."""
        from backend.app.planning.measurement_flags import enabled as _measured
        from backend.app.planning.body_solver import pose_feasible, solve_pose, canonical_postures
        from backend.app.skills import motion_accuracy, placement_accuracy
        from backend.app.skills.placement_geometry import measure

        requested = np.asarray(requested, float)
        search = {'requested': requested.tolist(), 'chosen': 'requested', 'considered': [], 'skipped': [],
                  'validation_scope': 'sampled_carry_pose_ik', 'estimate_only': True}
        if not _measured('destination_search'):
            search['search'] = 'disabled_by_flag'
            return requested, search
        if not callable(getattr(self.controller, 'solve_ik', None)):
            search.update(chosen='unmeasured', reason='IK_MEASUREMENT_UNKNOWN')
            return requested, search
        expected = motion_accuracy.expected_error(arm, 'carry')
        search['expected_carry_error_m'] = expected
        zones = getattr(self.env.frame(), 'zones', {}) or {}
        bounded = relation == 'in' or (relation == 'on' and target in zones)
        best = None

        def consider(point):
            nonlocal best
            offset = (point - requested).tolist()
            if bounded:
                geometry = measure(self.env, obj, target, point=point)
                if geometry['contained'] is not True:
                    reason = 'REGION_GEOMETRY_UNKNOWN' if geometry['contained'] is None else 'OUTSIDE_REQUESTED_REGION'
                    search['skipped'].append({'point': point.tolist(), 'offset': offset,
                                              'reason': reason, 'geometry': geometry})
                    return
            aim, rotation, _ = self._carry_aim(arm, obj, point)
            answer = pose_feasible(self.env, self.controller, arm, aim, rotation, posture='current')
            residual, limit = answer.get('residual_m'), answer.get('joint_limit_margin_rad')
            at_limit = limit is not None and limit < JOINT_LIMIT_MARGIN_RAD
            reason = ('IK_MEASUREMENT_UNKNOWN' if answer.get('feasible') is None
                      else 'NO_IK_SOLUTION' if answer.get('solution') is None
                      else 'JOINT_LIMIT_MARGIN' if at_limit else None)
            if residual is not None and not np.isfinite(residual):
                residual, reason = None, 'IK_MEASUREMENT_UNKNOWN'
            estimate = placement_accuracy.feasibility(
                self.env, obj, target, relation, point=point,
                probe_residual_m=residual, expected_error_m=expected)
            search['considered'].append({'point': point.tolist(), 'offset': offset,
                'margin_m': None if reason else (-residual if residual is not None else None),
                'blocked_by_joint_limit': bool(at_limit), 'joint_limit_margin_rad': limit,
                'blocked_reason': reason, 'feasibility': estimate})
            if np.array_equal(point, requested):
                search['feasibility'] = estimate
                search['feasible_within_tolerance'] = estimate['feasible']
            if (reason is None and residual is not None and residual <= PLACEMENT_REACH_TOLERANCE_M
                    and estimate['feasible'] is True and (best is None or residual < best[1])):
                best = (point.copy(), residual, answer['solution'], estimate)

        consider(requested)
        if best is None:
            half = np.zeros(2)
            try:
                region = np.asarray(self.env.object_bounds(target), float)
                search['region_bounds_m'] = region.tolist()
                half = (region[1, :2] - region[0, :2]) / 2.
                if relation == 'on' and not bounded:
                    held = np.asarray(self.env.object_bounds(obj), float)
                    half = np.maximum(0., half - (held[1, :2] - held[0, :2]) / 2. - .003)
            except Exception as error:
                search['region_unknown'] = f'{type(error).__name__}: {error}'
            reach = float(min(.02, np.max(half))) if np.any(half > 0) else 0.
            if relation not in {'in', 'on'}:
                reach = 0.  # A directional/distance request is not a region that may be shifted.
            if reach > 0:
                for step in (reach, reach / 2.):
                    for axis, sign in ((0, 1.), (0, -1.), (1, 1.), (1, -1.)):
                        point = requested.copy()
                        point[axis] += sign * step
                        consider(point)
                    if best is not None:
                        break
            else:
                reason = 'REGION_GEOMETRY_UNKNOWN' if search.get('region_unknown') else 'REGION_HAS_NO_ALTERNATIVE'
                search['reason'] = reason
                search['skipped'].append({'scope': 'region_offsets', 'reason': reason})

        if best is not None:
            point, residual, joints, estimate = best
            search.update(chosen='requested' if np.array_equal(point, requested) else 'offset_inside_region',
                          chosen_point=point.tolist(), chosen_joints=joints,
                          margin_m=-residual, feasibility=estimate, feasible_within_tolerance=estimate['feasible'])
            return point, search

        if not search['considered']:
            search['chosen'] = 'unreachable'
            if any(row.get('reason') == 'REGION_GEOMETRY_UNKNOWN' for row in search['skipped']):
                search['reason'] = 'REGION_GEOMETRY_UNKNOWN'
            search.setdefault('reason', 'NO_USABLE_SAMPLED_POINT')
            return requested, search

        # Seed-only staging proposals are not executed paths. The guarded staging motion owns execution.
        search['stage_posture'] = None
        search['staging_considered'] = []
        aim, rotation, _ = self._carry_aim(arm, obj, requested)
        for posture in canonical_postures(self.env, arm):
            answer = solve_pose(self.env, self.controller, arm, aim, rotation, seed=posture)
            search['staging_considered'].append({'posture': posture.tolist(), 'answer': answer})
            if answer.get('ok') is True:
                search['stage_posture'] = posture.tolist()
                search['stage_residual_m'] = answer['residual_m']
                break
        search['chosen'] = 'unreachable'
        search.setdefault('reason', 'NO_USABLE_SAMPLED_POINT')
        return requested, search

    def _handover(self, arm: str, obj: str, receiver: str, *, exclude_meetings=()) -> dict:
        if receiver not in {"left", "right"} or receiver == arm:
            raise SkillError("INVALID_PLAN", "Handover requires different giver and receiver arms")
        self._require_hold(arm, obj)
        if self.held_object(receiver):
            raise SkillError("HAND_OCCUPIED", f"The receiving {receiver} hand is occupied")
        from backend.app.simulation.openarm_v2.handover import plan_handover_candidates

        # A rearward table pinch leaves the other part of the face available to the receiver.
        # Derive bounded bias candidates from the observed grasp and object bounds instead of one fixed depth.
        ee, rotation = self.env.ee_pose(arm)
        cube, cube_rotation = self.env.object_pose(obj)
        pad_bias = float((cube_rotation.T @ (ee + rotation @ FINGERTIP_MIDPOINT[arm] - cube))[0])
        nominal_bias = float(np.clip(.03 + pad_bias, .015, .025))
        bias_candidates = [nominal_bias]
        half_span = None
        bounds_fn = getattr(self.env, 'object_bounds', None)
        if callable(bounds_fn):
            try:
                bounds = np.asarray(bounds_fn(obj), float)
                half_span = float(np.min((bounds[1] - bounds[0])[:2]) / 2.)
            except Exception:
                half_span = None
        lo_bias = .012
        hi_bias = max(lo_bias, min(.028, (half_span - .003) if half_span is not None else .025))
        alt_delta = -0.005 if nominal_bias > 0.018 else 0.005
        alt_bias = float(np.clip(nominal_bias + alt_delta, lo_bias, hi_bias))
        if abs(alt_bias - nominal_bias) > 1e-4:
            bias_candidates.append(alt_bias)

        try:
            candidates = plan_handover_candidates(
                self.env, arm, obj,
                receiver_biases=bias_candidates,
                exclude_meetings=exclude_meetings,
            )
        except ValueError as exc:
            raise SkillError("HANDOVER_UNREACHABLE", str(exc)) from None

        initial_grasp_rotation = rotation.T @ cube_rotation
        solve_ik = getattr(self.controller, 'solve_ik', None)
        can_prescreen = (
            callable(getattr(self.env, 'arm_kinematics', None))
            and callable(solve_ik)
            and callable(getattr(self.env, 'arm_qpos', None))
        )
        prescreen_log = []
        pred_offset = rotation.T @ (cube - ee)

        def _iter_handover_candidates():
            if not can_prescreen:
                yield from candidates
                return
            ik_ok_candidates = []
            unscreened_candidates = []
            for cand_idx, cand in enumerate(candidates):
                pred_rot = cand.donor_rotation @ initial_grasp_rotation
                pred_donor_site = cand.position - cand.donor_rotation @ pred_offset
                _, dq_err, _ = solve_ik(arm, pred_donor_site, cand.donor_rotation, q_init=cand.donor_seed)
                withdraw_target = pred_donor_site + cand.donor_rotation[:, 2] * .08
                wq, wq_err, _ = solve_ik(arm, withdraw_target, cand.donor_rotation, q_init=cand.donor_seed)
                donor_withdraw_ok = wq is not None and (wq_err is None or wq_err < .012)
                donor_site_ok = dq_err is None or dq_err < .012
                rec_rot, pre_search = self._receiver_frames(
                    receiver, cand.position, pred_rot, cand, cand.receiver_bias, target_obj=obj
                )
                clearance_ok = pre_search.get('chosen_standoff_m') is not None
                rec_standoff_ok = clearance_ok
                if not rec_standoff_ok:
                    rec_site = (
                        cand.position
                        + rec_rot @ np.array([0., 0., cand.receiver_bias])
                        - rec_rot @ FINGERTIP_MIDPOINT[receiver]
                    )
                    for dist in RECEIVER_STANDOFF_CANDIDATES_M:
                        rq, rq_err, _ = solve_ik(
                            receiver, rec_site + rec_rot[:, 2] * float(dist), rec_rot, q_init=cand.receiver_seed
                        )
                        if rq is not None and rq_err is not None and rq_err < .012:
                            rec_standoff_ok = True
                            break
                ik_ok = donor_site_ok and donor_withdraw_ok and rec_standoff_ok
                prescreen_log.append({
                    'rank': cand_idx,
                    'name': (cand.meeting or {}).get('chosen'),
                    'receiver_bias': cand.receiver_bias,
                    'residual': cand.residual,
                    'screened': clearance_ok and donor_withdraw_ok,
                    'ik_ok': ik_ok,
                    'donor_withdraw_ok': donor_withdraw_ok,
                    'receiver_standoff_ok': rec_standoff_ok,
                    'chosen_turn_deg': pre_search.get('chosen_turn_deg'),
                    'chosen_standoff_m': pre_search.get('chosen_standoff_m'),
                    'clearance_m': pre_search.get('clearance_m'),
                })
                if clearance_ok and donor_withdraw_ok:
                    yield cand
                elif ik_ok:
                    ik_ok_candidates.append(cand)
                else:
                    unscreened_candidates.append(cand)
            yield from ik_ok_candidates
            yield from unscreened_candidates

        tried_candidates = []
        last_error = None
        total_candidates = len(candidates)
        for idx, geometry in enumerate(_iter_handover_candidates()):
            cand_name = (geometry.meeting or {}).get('chosen')
            bias = float(geometry.receiver_bias)
            has_next = (idx + 1) < total_candidates

            def fail_or_next(err: SkillError, stage: str, *, retract_receiver_to=None):
                nonlocal last_error
                if retract_receiver_to is not None:
                    try:
                        self.controller.wait_gripper(receiver, False, .35)
                        self.controller.move_to_site(
                            receiver, retract_receiver_to, receiving_rotation,
                            trajectory_speed=1., phase='carry',
                        )
                    except Exception:
                        pass
                err.evidence = {
                    **(err.evidence or {}),
                    'object': obj,
                    'meeting': geometry.meeting,
                    'receiver_grasp_bias': bias,
                    'bias_candidates': bias_candidates,
                    'prescreened_candidates': list(prescreen_log),
                }
                tried_candidates.append({
                    'name': cand_name,
                    'receiver_bias': bias,
                    'stage': stage,
                    'error': err.category,
                    'detail': str(err),
                })
                err.evidence['tried_candidates'] = list(tried_candidates)
                last_error = err
                if has_next and self._pinch_established(obj, arm):
                    return True
                raise err

            ee_cur, rot_cur = self.env.ee_pose(arm)
            cube_cur, _ = self.env.object_pose(obj)
            offset = rot_cur.T @ (cube_cur - ee_cur)
            donor_site = geometry.position - geometry.donor_rotation @ offset
            donor_positions, donor_rotations = [], []
            if self.controller.motion_speed != 1.:
                from scipy.spatial.transform import Rotation, Slerp
                arc = Slerp([0., 1.], Rotation.from_matrix(np.stack([rot_cur, geometry.donor_rotation])))
                angle = Rotation.from_matrix(geometry.donor_rotation @ rot_cur.T).magnitude()
                count = max(2, int(np.ceil(max(angle / .25, np.linalg.norm(geometry.position - cube_cur) / .025))))
                for alpha in np.linspace(0., 1., count + 1)[1:-1]:
                    attitude = arc(alpha).as_matrix()
                    center = (1. - alpha) * cube_cur + alpha * geometry.position
                    donor_positions.append(center - attitude @ offset)
                    donor_rotations.append(attitude)
            # Nominal trajectory speed: a handover is a large, free-space swing, and at 6x the arm trailed its own
            # planned path by 110 mm on the park leg and 78 mm here (measured 2026-11-10). Speed buys nothing on a
            # leg that ends in a two-handed meeting, and the reflex refuses it.
            moved = self.controller.move_to_site(
                arm, donor_site, geometry.donor_rotation,
                q_init=geometry.donor_seed, via=donor_positions, via_rotations=donor_rotations,
                trajectory_speed=1., phase='carry', on_sample=lambda: self._require_hold(arm, obj),
            )
            if not moved.success:
                err = SkillError(moved.error or "IK_FAILURE", "Donor could not reach the coupled handover pose")
                err.evidence = self._motion_evidence(moved, object=obj, phase='handover_donor')
                if fail_or_next(err, 'donor_move'):
                    continue
            self.env.step(max(1, round(600 / self.controller.motion_speed)))
            self._require_hold(arm, obj)
            self.controller.wait_gripper(receiver, False, .5)
            cube, cube_rotation = self.env.object_pose(obj)
            # Which way the receiving hand comes in is a measured choice, the same way the pick attitude is: the
            # mirrored attitude from the coupled solve is the nominal one, and the other three quarter turns are
            # equivalent for a cube. Measured 2026-11-10: a fixed receiving attitude is what made handover fail
            # with HANDOVER_UNREACHABLE in layouts where another approach was clear.
            receiving_rotation, receiver_search = self._receiver_frames(
                receiver, cube, cube_rotation, geometry, bias, target_obj=obj
            )
            site = cube + receiving_rotation @ np.array([0., 0., bias]) - receiving_rotation @ FINGERTIP_MIDPOINT[receiver]
            pregrasp, receiver_standoff = None, {'candidates': [], 'chosen_m': None}
            chosen_standoff = receiver_search.get('chosen_standoff_m')
            if chosen_standoff is not None:
                pregrasp = site + receiving_rotation[:, 2] * float(chosen_standoff)
                receiver_standoff = {
                    'candidates': [
                        {
                            'distance_m': row.get('standoff_m'),
                            'turn_deg': row.get('turn_deg'),
                            'reachable': bool(row.get('screened')),
                            'clearance_m': row.get('clearance_m'),
                        }
                        for row in (receiver_search.get('considered') or [])
                        if row.get('standoff_m') is not None
                    ],
                    'chosen_m': float(chosen_standoff),
                    'from_receiver_frames': True,
                }
            else:
                solve = getattr(self.controller, 'solve_ik', None)
                if not callable(solve):
                    # A controller that cannot answer an IK question gets the nominal distance rather than a refusal:
                    # the question is unavailable, and unavailable is not a measured no.
                    pregrasp = site + receiving_rotation[:, 2] * RECEIVER_STANDOFF_CANDIDATES_M[0]
                    receiver_standoff.update({'chosen_m': RECEIVER_STANDOFF_CANDIDATES_M[0],
                                              'unsolved': 'controller has no IK solver'})
                for distance in (RECEIVER_STANDOFF_CANDIDATES_M if pregrasp is None and callable(solve) else ()):
                    candidate = site + receiving_rotation[:, 2] * distance
                    solved, residual, _ = self.controller.solve_ik(receiver, candidate, receiving_rotation,
                                                                  q_init=geometry.receiver_seed)
                    reachable = solved is not None and residual is not None and residual < .012
                    receiver_standoff['candidates'].append({'distance_m': float(distance), 'reachable': reachable})
                    if reachable:
                        pregrasp, receiver_standoff['chosen_m'] = candidate, float(distance)
                        break
            if pregrasp is None:
                err = SkillError("HANDOVER_UNREACHABLE", "Receiver cannot reach any handover standoff")
                err.evidence = {'receiver_standoff': receiver_standoff, 'receiver_search': receiver_search,
                                'phase': 'handover_standoff'}
                if fail_or_next(err, 'receiver_standoff'):
                    continue
            # A joint interpolation straight to the cube sweeps an open finger through it.
            # First stay outside the donor, then insert along a measured Cartesian line.
            result = self.controller.move_to_site(receiver, pregrasp, receiving_rotation,
                                                  q_init=geometry.receiver_seed, trajectory_speed=1.,
                                                  phase='carry')
            if not result.success:
                err = SkillError(result.error or "IK_FAILURE", "Receiver could not reach the handover standoff")
                err.evidence = {**self._motion_evidence(result, object=obj, phase='handover_receiver'),
                                'receiver_standoff': receiver_standoff, 'receiver_search': receiver_search}
                if fail_or_next(err, 'receiver_standoff_move', retract_receiver_to=pregrasp):
                    continue
            self.env.step(max(1, round(200 / self.controller.motion_speed)))
            self._require_hold(arm, obj)
            insertion = [(1 - alpha) * pregrasp + alpha * site for alpha in np.linspace(0., 1., 13)[1:]]
            destinations = insertion if self.controller.motion_speed == 1. else [site]
            insert_failed = None
            for target in destinations:
                result = self.controller.move_to_site(
                    receiver, target, receiving_rotation,
                    via=insertion[:-1] if self.controller.motion_speed != 1. else None,
                    trajectory_speed=1., phase='carry', on_sample=lambda: self._require_hold(arm, obj),
                )
                if not result.success:
                    insert_failed = result
                    break
                self._require_hold(arm, obj)
            if insert_failed is not None:
                err = SkillError(insert_failed.error or "IK_FAILURE", "Receiver was blocked during the straight insertion")
                err.evidence = {**self._motion_evidence(insert_failed, object=obj, phase='handover_insertion'),
                                'receiver_standoff': receiver_standoff, 'receiver_search': receiver_search}
                if fail_or_next(err, 'receiver_insertion', retract_receiver_to=pregrasp):
                    continue
            displacement = float(np.linalg.norm(self.env.object_pose(obj)[0] - cube))
            if displacement > .006:
                err = SkillError("HANDOVER_APPROACH_COLLISION", f"Receiver displaced the held cube by {displacement * 1000:.1f} mm")
                err.evidence = {'displacement_m': displacement, 'tolerance_m': .006, 'phase': 'handover_insertion',
                                'receiver_standoff': receiver_standoff, 'receiver_search': receiver_search}
                if fail_or_next(err, 'receiver_approach_collision', retract_receiver_to=pregrasp):
                    continue
            self.controller.wait_gripper(receiver, True, .65)
            receiving_contacts = sorted(self._contact_fingers(obj, receiver))
            # Adaptive pinch recovery for irregular contact geometry:
            # If the initial pinch touches only one finger pad (or misses slightly due to angle/offset),
            # do not rigidly abort. Perform local adaptive micro-adjustments in depth before giving up.
            if not self._pinch_established(obj, receiver):
                for retry in range(3):
                    self.controller.wait_gripper(receiver, False, .35)
                    self.env.step(max(1, round(50 / self.controller.motion_speed)))
                    cube_now, _ = self.env.object_pose(obj)
                    site_now = (cube_now + receiving_rotation @ np.array([0., 0., bias])
                                - receiving_rotation @ FINGERTIP_MIDPOINT[receiver])
                    adjustment = receiving_rotation @ np.array([0., 0., 0.003 * (retry + 1)])
                    self.controller.move_to_site(receiver, site_now + adjustment, receiving_rotation,
                                                 on_sample=lambda: self._require_hold(arm, obj))
                    self.controller.wait_gripper(receiver, True, .65)
                    receiving_contacts = sorted(self._contact_fingers(obj, receiver))
                    if self._pinch_established(obj, receiver):
                        break
            if not self._pinch_established(obj, receiver):
                err = SkillError("HANDOVER_NO_RECEIVER_PINCH", f"No two-finger pinch by {receiver}: {receiving_contacts}")
                err.evidence = {'receiving_contacts': receiving_contacts, 'phase': 'handover_pinch',
                                'receiver_standoff': receiver_standoff, 'receiver_search': receiver_search}
                if fail_or_next(err, 'receiver_pinch', retract_receiver_to=pregrasp):
                    continue

            tried_candidates.append({'name': cand_name, 'receiver_bias': bias, 'stage': 'succeeded'})
            donor_contacts = sorted(self._contact_fingers(obj, arm))
            self.controller.wait_gripper(arm, False, .4)
            donor_ee, donor_rotation = self.env.ee_pose(arm)
            result = self.controller.move_to_site(arm, donor_ee + donor_rotation[:, 2] * .08, donor_rotation)
            if not result.success:
                err = SkillError(result.error or "MOTION_BLOCKED", "Donor failed to withdraw after releasing")
                err.evidence = {**self._motion_evidence(result, object=obj, phase='handover_withdraw'),
                                'meeting': geometry.meeting, 'tried_candidates': tried_candidates,
                                'receiver_search': receiver_search, 'receiver_standoff': receiver_standoff}
                raise err
            if self.env.object_contacts(obj, arm):
                err = SkillError("HANDOVER_DONOR_CONTACT", "Donor still touches the transferred cube")
                err.evidence = {'meeting': geometry.meeting, 'tried_candidates': tried_candidates,
                                'receiver_search': receiver_search, 'receiver_standoff': receiver_standoff}
                raise err
            self._require_hold(receiver, obj)
            before = self.env.object_pose(obj)[0].copy()
            self._carry_to(receiver, obj, before + [0., 0., VERIFICATION_LIFT])
            after = self.env.object_pose(obj)[0]
            rose = float(after[2] - before[2])
            if rose < VERIFICATION_LIFT * VERIFICATION_FOLLOW_RATIO:
                err = SkillError("HANDOVER_LOST", "Cube did not follow the receiver after donor released")
                err.evidence = {'object_rose': rose, 'meeting': geometry.meeting, 'tried_candidates': tried_candidates,
                                'receiver_search': receiver_search, 'receiver_standoff': receiver_standoff}
                raise err
            return {
                "object": obj, "giver": arm, "receiver": receiver,
                "meeting": geometry.meeting,
                "tried_candidates": tried_candidates,
                "receiver_search": receiver_search,
                "receiver_standoff": receiver_standoff,
                "bias_candidates": bias_candidates,
                "prescreened_candidates": prescreen_log,
                "giver_contacts_before_release": donor_contacts, "receiver_pinch_contacts": receiving_contacts,
                "giver_released": True, "receiver_contacts_after_lift": sorted(self._contact_fingers(obj, receiver)),
                "object_rose": rose, "approach_displacement": displacement,
                "kinematic_residual": geometry.residual, "receiver_grasp_bias": bias,
                "grasp_mode": self.env.grasp_mode,
            }
        raise last_error or SkillError("HANDOVER_UNREACHABLE", "No handover candidate succeeded")

    def release_object(self, arm: str, obj: str) -> dict:
        started = time.perf_counter()
        return self._skill("release_object", lambda: self._release(arm, obj), started)

    def _release(self, arm: str, obj: str) -> dict:
        pos_before = self.env.object_pose(obj)[0].copy()
        # Opening the fingers ends the pinch; gravity carries the object the rest of the way.
        self.controller.wait_gripper(arm, False, 0.45)
        return {"position_before": pos_before.tolist(), "position_after": self.env.object_pose(obj)[0].tolist()}

    def _move_relative(self, arm: str, delta: list[float]) -> dict:
        pos, rotation = self.env.ee_pose(arm)
        rotation = self.controller.target_rotations.get(arm, rotation)
        obj = self.held_object(arm)
        before = self.env.object_pose(obj)[0].copy() if obj else None
        result = self.controller.move_to_site(arm, pos + np.asarray(delta), rotation)
        if not result.success:
            raise SkillError(result.error or "IK_FAILURE", "Relative move failed")
        actual_delta = self.env.ee_pose(arm)[0] - pos
        if obj:
            self._require_hold(arm, obj)
            follow_error = float(np.linalg.norm((self.env.object_pose(obj)[0] - before) - actual_delta))
            if follow_error > .018:
                raise SkillError("GRASP_SLIP", f"{obj} did not follow the {arm} gripper")
        return {"start": pos.tolist(), "final": result.final_position, "measured_delta": actual_delta.tolist()}

    def retreat(self, arm: str) -> dict:
        started = time.perf_counter()
        def run():
            _, rotation = self.env.ee_pose(arm)
            return self._move_relative(arm, rotation[:, 2] * .08 + [0., 0., .04])
        return self._skill("retreat", run, started)

    def park_empty_arm(self, arm: str) -> dict:
        def run():
            if self.held_object(arm):
                raise SkillError('HAND_OCCUPIED', 'Only an empty hand can be parked')
            frame = self.env.frame()
            for obj in frame.objects:
                if self.env.object_contacts(obj, arm):
                    raise SkillError('HAND_CONTACT', 'Release and retreat before parking an empty arm')
            others = {other: self.held_object(other) for other in ('left', 'right') if other != arm}
            stationary = {obj: self.env.object_pose(obj)[0].copy() for obj in frame.objects
                          if obj not in others.values()}
            from backend.app.skills.homing import plan_empty_arm_home
            route, planning = plan_empty_arm_home(self.env, self.controller, arm)
            if route is None:
                error = SkillError(planning['error'], 'No reachable clear route to the model home posture')
                error.evidence = planning
                raise error
            executed = []
            sampled = []

            def guard():
                for other, obj in others.items():
                    if obj:
                        self._require_hold(other, obj)
                # Where the arm actually is at this instant: a model that says the route has 30 mm has to be
                # checked against what the pads did, not against itself.
                ee, _ = self.env.ee_pose(arm)
                joints_now = [float(value) for value in self.env.arm_qpos(arm)]
                executed.append({'ee': [float(value) for value in ee], 'joints': joints_now})
                # Ask the same model about the segment just travelled, at every sample: that is what turns
                # "the model said 30 mm and it touched" into a curve showing where the two disagree.
                if sampled:
                    query = getattr(self.env.arm_kinematics(arm), 'path_clearance_detail', None)
                    if query is not None:
                        report = query([sampled[-1]['joints'], joints_now],
                                       {name: self.env.object_pose(name)
                                        for name in self.env.frame().objects}, ceiling=.02)
                        sampled.append({'joints': joints_now, 'ee': [float(v) for v in ee],
                                        'gap_m': None if report is None else report.get('gap_m')})
                    else:
                        sampled.append({'joints': joints_now, 'ee': [float(v) for v in ee], 'gap_m': None})
                else:
                    sampled.append({'joints': joints_now, 'ee': [float(v) for v in ee], 'gap_m': None})
                for obj, position in stationary.items():
                    if (self.env.object_contacts(obj, arm)
                            or np.linalg.norm(self.env.object_pose(obj)[0]-position) > .002):
                        error = SkillError('PARK_COLLISION', f'Empty-arm parking disturbed {obj}')
                        # Re-ask the model about the configurations the arm actually passed through, so
                        # "the model says 30 mm" can be compared with the same model on the real path.
                        joints = [item['joints'] for item in executed[-200:]]
                        detail = None
                        kin = self.env.arm_kinematics(arm)
                        query = getattr(kin, 'path_clearance_detail', None)
                        if query is not None and len(joints) >= 2:
                            detail = query(joints, {name: self.env.object_pose(name)
                                                    for name in self.env.frame().objects}, ceiling=.05)
                        error.evidence = {**planning,'object':obj,'contacts':self.env.object_contacts(obj,arm),
                                          'displacement_m':float(np.linalg.norm(self.env.object_pose(obj)[0]-position)),
                                          'executed_ee_path':[item['ee'] for item in executed[-200:]],
                                          'executed_path_clearance':detail,
                                          'clearance_trace':[{k: item[k] for k in ('ee', 'gap_m')}
                                                             for item in sampled[::max(1, len(sampled)//40)]],
                                          'object_position':[float(v) for v in self.env.object_pose(obj)[0]]}
                        raise error
            # Execute only an admitted route. Exact final joint targets preserve
            # the canonical home branch of a redundant arm; normal motors move it.
            previous = self.env.arm_qpos(arm)
            for joints in route[1:]:
                kin = self.env.arm_kinematics(arm)
                position, attitude, _, _ = kin.evaluate(joints)
                check = getattr(kin, 'empty_arm_path_is_clear', None)
                edge = [self.env.arm_qpos(arm), joints]
                if check and not check(edge, {o:self.env.object_pose(o) for o in self.env.frame().objects}):
                    raise SkillError('PARK_COLLISION', 'Home route is no longer clear in the observed scene')
                # Park is a free-space leg with nothing to be fast for, and the reflex showed what speed 6 costs
                # it: a single sample past 62 mm (110 mm at worst), which is 35 mm off plan on arrival - the
                # mechanism behind PARK_COLLISION. Drive it at the nominal trajectory speed instead.
                moved = self.controller.move_to_site(arm, position, attitude, planned_joints=edge,
                                                     phase='park_arrival', trajectory_speed=1.,
                                                     on_sample=guard)
                if not moved.success:
                    raise SkillError(moved.error or 'MOTION_BLOCKED', 'Empty arm could not clear the handover workspace')
                # A successful move_to_site means the *site* reached its target; it does not mean the arm
                # followed the planned joint path. Measured 2026-11-09: the planned route cleared the object
                # by 30.8 mm, the arm stopped short, and the posture it stopped in was 4.7 mm inside the cube
                # while the site read as arrived. So the traversed segment is screened and the arrival checked
                # against the plan, and the two failures are labelled apart.
                arrived = self.env.arm_qpos(arm)
                joint_error = float(np.max(np.abs(np.asarray(arrived) - np.asarray(joints))))
                if joint_error > .020 and callable(getattr(self.env, 'step', None)):
                    # `move_to_site` settles on Cartesian EE tolerances (`<= 4 mm`, `<= 0.06 rad`),
                    # which can return while a wrist-roll joint is still settling above 0.025 rad.
                    timestep = float(getattr(self.env, 'timestep', 0.001) or 0.001)
                    quantum = max(1, int(round(0.02 / timestep)))
                    max_settle_steps = max(quantum, int(round(0.60 / timestep)))
                    elapsed = 0
                    stagnant = 0
                    best_error = joint_error
                    while joint_error > .020 and elapsed < max_settle_steps:
                        if self.controller.stop_requested():
                            raise SkillError('STOPPED', 'Stopped while settling empty arm home posture')
                        self.env.step(quantum)
                        elapsed += quantum
                        guard()
                        arrived = self.env.arm_qpos(arm)
                        joint_error = float(np.max(np.abs(np.asarray(arrived) - np.asarray(joints))))
                        if joint_error < best_error - 1e-4:
                            best_error = joint_error
                            stagnant = 0
                        else:
                            stagnant += 1
                            if stagnant >= 3:
                                break
                objects_now = {o: self.env.object_pose(o) for o in self.env.frame().objects}
                detail = getattr(kin, 'path_clearance_detail', None)
                travelled = detail([previous, arrived], objects_now, ceiling=.05) if detail else None
                if travelled is not None and travelled.get('gap_m') is not None and travelled['gap_m'] < 0:
                    error = SkillError('PARK_PATH_UNCLEAR',
                                       'The arm passed through geometry that the planned route did not')
                    error.evidence = {'traversed': travelled, 'planned_joints': np.asarray(joints).tolist(),
                                      'arrived_joints': np.asarray(arrived).tolist(), **planning}
                    raise error
                actual_position, actual_attitude, _, _ = kin.evaluate(arrived)
                deviation = float(np.linalg.norm(actual_position - position))
                rotation_error = float(np.linalg.norm(orientation_error(actual_attitude, attitude)))
                if deviation > PARK_ARRIVAL_TOLERANCE_M or rotation_error > PARK_ARRIVAL_TOLERANCE_RAD:
                    error = SkillError('HOME_SHORT_STOP',
                                       f'Parking stopped {deviation*1000:.1f} mm short of the planned waypoint')
                    error.evidence = {'planned_position': np.asarray(position).tolist(),
                                      'actual_position': np.asarray(actual_position).tolist(),
                                      'deviation_m': deviation, 'rotation_error_rad': rotation_error,
                                      'joint_error_rad': joint_error,
                                      'planned_joints': np.asarray(joints).tolist(),
                                      'arrived_joints': np.asarray(arrived).tolist(),
                                      'traversed': travelled, **planning}
                    raise error
                # Every arrival is a free measurement of how far this body lands from its command.
                from backend.app.skills import motion_accuracy
                motion_accuracy.record(arm, deviation, source='park_arrival')
                previous = arrived
                guard()
            arrived_final = self.env.arm_qpos(arm)
            joint_error = float(np.max(abs(arrived_final-route[-1])))
            if joint_error > .025:
                error = SkillError('HOME_POSTURE_NOT_REACHED', f'Home joint residual {joint_error:.4f} rad')
                error.evidence = {**planning, 'joint_error_rad': joint_error,
                                  'planned_joints': np.asarray(route[-1]).tolist(),
                                  'arrived_joints': np.asarray(arrived_final).tolist()}
                raise error
            target = self.env.arm_kinematics(arm).evaluate(route[-1])[0]
            return {'target': target.tolist(), **planning, 'maximum_joint_error_rad':joint_error,
                    'stationary_object_displacements_m': {obj: float(np.linalg.norm(self.env.object_pose(obj)[0]-position)) for obj,position in stationary.items()}}
        return self._skill('park_empty_arm', run, time.perf_counter())

    def return_home(self, arm: str) -> dict:
        # Home is the model's joint posture, with clearance above current
        # objects, rather than a fixed point near the original cube locations.
        return {**self.park_empty_arm(arm),'skill':'return_home'}

    def throw_object(self, arm: str, obj: str, height_cm: float = 3.,
                     stroke_cm: float | None = None, release_speed_m_s: float | None = None,
                     target: str | None = None, flight_time_s: float | None = None,
                     back_off_cm: float | None = None) -> dict:
        from backend.app.skills.dynamic_skills import throw_up
        # An aimed throw names its target; the skill needs the point, and it reads it from the engine
        # rather than from the language.
        point = None if target is None else self.env.object_pose(target)[0]
        return self._skill("throw_object", lambda: throw_up(self, arm, obj, height_cm,
                                                           stroke_cm=stroke_cm,
                                                           release_speed_m_s=release_speed_m_s,
                                                           target_point=point,
                                                           flight_time_s=flight_time_s or .30,
                                                           back_off_cm=back_off_cm),
                           time.perf_counter())

    def pour_liquid(self, arm: str, obj: str, target: str, volume_ml: float) -> dict:
        from backend.app.skills.pouring import pour_wine
        return self._skill("pour_liquid", lambda: pour_wine(self, arm, obj, target, volume_ml), time.perf_counter())

    def execute_plan(self, plan: list[dict], progress=None) -> list[dict]:
        results = []
        for step in plan:
            skill = step["skill"]
            arm = step.get("arm", "left")
            if progress:
                progress(skill)
            if skill == "observe_scene":
                from backend.app.agent.world_state import build_world_state
                result = {"skill": skill, "success": True, "evidence": build_world_state(self.env)}
            elif skill == "park_empty_arm":
                result = self.park_empty_arm(arm)
            elif skill == "approach_object":
                result = self.approach_object(arm, step["object"], progress, step.get("fault_offset"), step.get("grasp_offset_x", 0.))
            elif skill == "grasp_object":
                result = self.grasp_object(arm, step["object"])
            elif skill == "lift_object":
                result = self.lift_object(arm, step["object"])
            elif skill == "move_to_target":
                result = self.move_to_target(arm, step["target"])
            elif skill == "move_to_object":
                result = self.move_to_object(arm, step["object"], step["target"], step["relation"], step.get("distance_cm"))
            elif skill == "release_object":
                result = self.release_object(arm, step["object"])
            elif skill == "retreat":
                result = self.retreat(arm)
            elif skill == "return_home":
                result = self.return_home(arm)
            elif skill == "open_gripper":
                result = self.open_gripper(arm)
            elif skill == "close_gripper":
                result = self.close_gripper(arm)
            elif skill == "move_relative":
                result = self.move_relative(
                    arm,
                    step.get("direction") or "",
                    float(step.get("distance_cm") or 0.0),
                )
            elif skill == "handover_object":
                exclude = tuple(step.get("exclude_meetings") or ())
                result = self.handover_object(
                    arm,
                    step["object"],
                    step.get("receiver") or "",
                    **({"exclude_meetings": exclude} if exclude else {}),
                )
            elif skill == "throw_object":
                result = self.throw_object(arm, step["object"], float(step.get("height_cm") or 3.),
                                           stroke_cm=step.get("stroke_cm"),
                                           release_speed_m_s=step.get("release_speed_m_s"),
                                           target=step.get("target"),
                                           flight_time_s=step.get("flight_time_s"),
                                           back_off_cm=step.get("back_off_cm"))
            elif skill == "pour_liquid":
                vol = step.get("volume_ml")
                if vol is None:
                    from backend.app.body.fluid import recommended_pour_volume_ml
                    vol, _ = recommended_pour_volume_ml({"fluid": self.env.fluid_state()})
                result = self.pour_liquid(arm, step["object"], step.get("target") or "wine_glass", float(vol))
            elif skill == "navigate_to":
                result = self.navigate_to(step["target_xy"], step.get("target_yaw"),
                                          exclude_object=step.get("object"))
            else:
                result = {"skill": skill, "success": False, "duration": 0.0, "error": "INVALID_PLAN", "detail": "Unknown skill"}
            results.append(result)
            if not result.get("success", False):
                break
        return results
