"""Typed, grounded task language. A language model chooses intentions, never joint poses.

The compiler simulates hand occupancy before *any* motion. The executor subsequently checks
the same transitions against Genesis contacts; a compiler's belief is not physical evidence.
"""
from __future__ import annotations

from copy import deepcopy
import re
from typing import Literal

from pydantic import field_validator, BaseModel, ConfigDict, Field, model_validator

import numpy as np

from backend.app.models.schemas import AgentPlan, PlanStep

SIDES = {"left", "right"}
TABLE_TARGETS = {
    "left_side": (0.46, 0.30, 1.008),
    "right_side": (0.46, -0.30, 1.008),
    "center": (0.50, 0.0, 1.008),
}


class TaskAction(BaseModel):
    model_config = ConfigDict(extra="forbid")
    op: Literal["pick", "handover", "place", "approach", "move", "open", "close", "home", "throw", "pour", "joint", "navigate"]
    object: str | None = None
    arm: Literal["left", "right"] | None = None
    receiver: Literal["left", "right"] | None = None
    target: str | None = None
    relation: Literal["on", "in", "left_of", "right_of", "front_of", "behind", "near"] | None = None
    direction: Literal["up", "down", "left", "right", "forward", "back"] | None = None
    distance_cm: float | None = Field(default=None, ge=1, le=45)
    height_cm: float | None = Field(default=None, ge=1, le=10)
    volume_ml: float | None = Field(default=None, ge=2, le=130)
    # Universal Brain -> Body intent modifiers applicable across all manipulation ops.
    speed: Literal["slow", "normal", "fast"] | None = None
    careful: bool | None = None
    keep_holding: bool | None = None
    pour_style: Literal["slow", "normal", "fast"] | None = None
    pour_all: bool | None = None
    # The throw's own design, decided by the planner instead of by a constant in the skill: how far the
    # arm travels before release, and how fast the object leaves it. The engine still measures the
    # flight, so a weak design cannot be reported as a successful throw.
    stroke_cm: float | None = Field(default=None, ge=2, le=30)
    release_speed_m_s: float | None = Field(default=None, ge=.2, le=3.)
    # The aim and the room to make it: how long the flight takes (a shorter time needs a flatter, faster
    # throw, a longer one a higher arc) and how far to back the arm off before the stroke. Both are the
    # agent's to choose when a throw reports it could not get the stroke it needed.
    flight_time_s: float | None = Field(default=None, ge=.10, le=1.0)
    back_off_cm: float | None = Field(default=None, ge=0., le=20.)
    joint: str | None = None
    position_deg: float | None = Field(default=None, allow_inf_nan=False)

    @model_validator(mode='before')
    @classmethod
    def accept_common_aliases(cls, values):
        """Read what a model writes: ``object_id``/``target_id`` are the same fields as ``object``/``target``.

        A planner that answers {"op":"throw","target":"blue_cube","object_id":"red_cube"} has said exactly
        the right thing; rejecting it for the field's name loses the plan. Measured 2026-10-26.
        """
        if not isinstance(values, dict):
            return values
        for alias, field in (('object_id', 'object'), ('target_id', 'target'), ('receiver_id', 'receiver')):
            if alias in values and field not in values:
                values[field] = values.pop(alias)
            elif alias in values:
                values.pop(alias, None)
        if values.get('pour_style') and not values.get('speed'):
            values['speed'] = values['pour_style']
        return values

    @field_validator('distance_cm', 'height_cm', 'stroke_cm', 'release_speed_m_s', 'volume_ml',
                     mode='before')
    @classmethod
    def drop_unusable_number(cls, value, info):
        """Treat an out-of-range optional number as "unspecified" instead of failing the whole plan.

        A model that returns the right actions with 0 for a distance has told us what to do; rejecting the
        program over that number loses the plan and reports nothing useful. Measured 2026-10-26 with a 3B
        planner: the aimed-throw actions were correct and the plan was dropped for distance_cm=0.
        """
        if value is None:
            return None
        try:
            number = float(value)
        except (TypeError, ValueError):
            return None
        low, high = {'distance_cm': (1., 45.), 'height_cm': (1., 10.), 'stroke_cm': (2., 30.),
                     'release_speed_m_s': (.2, 3.), 'volume_ml': (2., 130.)}[info.field_name]
        return number if low <= number <= high else None


class TaskGoal(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: Literal["holding", "placement", "relative_placement"]
    object: str
    arm: Literal["left", "right"] | None = None
    target: str | None = None
    relation: Literal["on", "in", "left_of", "right_of", "front_of", "behind", "near"] | None = None
    distance_cm: float | None = Field(default=None, ge=1, le=30)

    @model_validator(mode="after")
    def required_arguments(self):
        if self.type == "holding":
            if self.arm is None or self.target is not None or self.relation is not None or self.distance_cm is not None:
                raise ValueError("A holding goal needs one arm and no placement arguments")
        elif self.type == "placement":
            if self.target is None or self.arm is not None or self.relation is not None or self.distance_cm is not None:
                raise ValueError("A placement goal needs a table target and no relation")
        elif self.target is None or self.relation is None or self.arm is not None:
            raise ValueError("A relative placement goal needs a reference object and relation")
        return self


class TaskProgram(BaseModel):
    model_config = ConfigDict(extra="forbid", json_schema_extra={'oneOf': [
        {'required': ['actions'], 'properties': {'actions': {'minItems': 1}, 'goals': {'maxItems': 0}, 'error': {'type': 'null'}}},
        {'required': ['goals'], 'properties': {'goals': {'minItems': 1}, 'actions': {'maxItems': 0}, 'error': {'type': 'null'}}},
        {'required': ['error'], 'properties': {'error': {'type': 'string', 'minLength': 1}, 'actions': {'maxItems': 0}, 'goals': {'maxItems': 0}}},
    ]})
    actions: list[TaskAction] = Field(default_factory=list, max_length=24)
    goals: list[TaskGoal] = Field(default_factory=list, max_length=12)
    keep_in_place: list[str] = Field(default_factory=list, max_length=12)
    assumptions: list[str] = Field(default_factory=list, max_length=12)
    error: str | None = Field(default=None, max_length=300)

    @model_validator(mode="after")
    def actions_or_error(self):
        if sum(map(bool, (self.actions, self.goals, self.error))) != 1:
            raise ValueError("Return exactly one of actions, final goals, or an error; never a guessed partial task")
        if self.keep_in_place and not self.goals:
            raise ValueError("keep_in_place is a goal-program constraint")
        return self


class GroundingError(ValueError):
    def __init__(self, message, *, preparation=None):
        super().__init__(message)
        self.preparation = preparation


class ActionProposal(BaseModel):
    """One model output array, with a declared interpretation of its items.

    In the inspected Ollama setup, oneOf alone did not prevent responses from
    filling both optional actions/goals arrays. Each language stage now owns one
    array and item type, while the compiler-facing TaskProgram stays explicit.
    """
    model_config = ConfigDict(extra='forbid')
    mode: Literal['actions', 'error']
    items: list[TaskAction] = Field(default_factory=list, max_length=24)
    assumptions: list[str] = Field(default_factory=list, max_length=12)
    error: str | None = Field(default=None, max_length=300)

    def task_program(self) -> TaskProgram:
        if self.mode == 'error':
            if self.items or not self.error:
                raise ValueError('Error mode needs an error and empty items')
            return TaskProgram(error=self.error)
        if not self.items or self.error:
            raise ValueError('Action mode requires action items and no error')
        return TaskProgram(actions=self.items, assumptions=self.assumptions)


class InstructionMeaning(BaseModel):
    """Extract end-state meaning without exposing action recipes to the model."""
    model_config = ConfigDict(extra='forbid')
    interpretation: Literal['final_state', 'ordered_actions', 'unsupported']
    goals: list[TaskGoal] = Field(default_factory=list, max_length=12)
    keep_in_place: list[str] = Field(default_factory=list, max_length=12)
    # The model has to be able to state what it assumed when the instruction leaves a choice open;
    # without a field for it, an ambiguous instruction could only be refused or executed silently.
    assumptions: list[str] = Field(default_factory=list, max_length=12)
    error: str | None = Field(default=None, max_length=300)

    @model_validator(mode='after')
    def consistent_mode(self):
        if self.interpretation == 'final_state':
            if not self.goals or self.error:
                raise ValueError('Final-state interpretation needs goals and no error')
        elif self.goals or (self.keep_in_place and self.interpretation!='ordered_actions'):
            raise ValueError('Only final_state may contain goals; preservation may also constrain ordered actions')
        elif (self.interpretation == 'unsupported') != bool(self.error):
            raise ValueError('Only unsupported needs an error')
        return self


def check_container_fit(obj_info: dict, target_info: dict) -> tuple[bool, str | None]:
    """Check whether ``obj_info`` can physically fit through ``target_info``'s opening."""
    obj_id = obj_info.get("id", "object")
    target_id = target_info.get("id", "container")
    bounds = obj_info.get("bounds")
    if bounds is not None and len(bounds) == 2:
        ext = [abs(float(bounds[1][i]) - float(bounds[0][i])) for i in range(3)]
        obj_min_width = min(ext)
    elif obj_info.get("type", "cube") == "cube" or str(obj_id).endswith("_cube"):
        obj_min_width = 0.044
    elif obj_info.get("type") == "bottle" or "bottle" in str(obj_id):
        obj_min_width = 0.054
    else:
        obj_min_width = 0.030

    opening_diam = target_info.get("opening_diameter_m")
    if opening_diam is None:
        if target_id == "wine_glass" or target_info.get("type") == "glass":
            opening_diam = 0.038  # 2 * 0.019 m rim inner radius from GLASS_INNER_PROFILE * GLASS_SCALE
        else:
            tb = target_info.get("bounds")
            if tb is not None and len(tb) == 2:
                opening_diam = 0.75 * min(abs(float(tb[1][0]) - float(tb[0][0])), abs(float(tb[1][1]) - float(tb[0][1])))
            else:
                return True, None
    opening_diam = float(opening_diam)
    if obj_min_width >= opening_diam - 0.002:
        return (
            False,
            f"PHYSICAL_FIT_ERROR: {obj_id}（幅 {obj_min_width * 1000:.0f} mm）は "
            f"{target_id} の口径（内径 {opening_diam * 1000:.0f} mm）より大きいため物理的に中に入りません。"
            f"{target_id} の上に乗せる、または横・前・後ろに置く指示であれば実行できます。",
        )
    return True, None


def observed_holds(state: dict) -> dict[str, str | None]:
    robot = state.get("robot", {})
    return {side: robot.get(f"{side}_arm", {}).get("held_object") for side in SIDES}


def compile_program(
    program: TaskProgram,
    state: dict,
    *,
    acquire_arms: dict[int, str] | None = None,
    handover_grasp_offset_x: float = -.015,
    exclude_meetings: tuple[str, ...] | list[str] = (),
) -> AgentPlan:
    if program.error:
        raise GroundingError(program.error)
    if program.goals:
        from backend.app.planning.goal_search import compile_goal_program
        return compile_goal_program(program, state)
    from backend.app.planning.spatial_language import handover_prohibited

    excluded_meetings = [str(m) for m in (exclude_meetings or ())]
    instruction_text = state.get("instruction", "") or ""
    forbid_handover = handover_prohibited(instruction_text)
    objects = {item["id"]: deepcopy(item) for item in state["objects"]}
    targets = {item["id"] for item in state["targets"]} | set(TABLE_TARGETS)
    table_positions = {**TABLE_TARGETS, **{t["id"]: t["position"] for t in state.get("targets", []) if "position" in t}}
    held = observed_holds(state)
    discourse = state.get("discourse", {})
    last_object: str | None = discourse.get("last_object")
    last_arm: str = discourse.get("last_arm") or "left"
    available_arms = state.get('robot', {}).get('available_arms', ['left', 'right'])
    if last_arm not in available_arms:
        last_arm = available_arms[0] if available_arms else "left"
    steps: list[PlanStep] = []
    checks: dict[str, dict] = {obj: {"type": "holding", "object": obj, "arm": side} for side, obj in held.items() if obj}
    canonical: list[TaskAction] = []
    assumptions = list(program.assumptions)
    fluid_info = state.get("fluid") or {}
    remaining_wine = fluid_info.get("bottle_ml") if fluid_info else None
    current_glass_ml = float(fluid_info.get("glass_ml", 0.0) or 0.0) if fluid_info else 0.0

    def emit(skill: str, arm: str, index: int, **kwargs):
        allowed = state.get("capabilities", {}).get("skills")
        if allowed is not None and skill not in allowed:
            raise GroundingError(f"The selected robot does not offer {skill}; it offers "
                                 f"{', '.join(sorted(allowed)) if allowed else 'nothing yet'}")
        available = state.get("robot", {}).get("available_arms")
        if available is not None and arm not in available and skill != "navigate_to":
            raise GroundingError(f"The selected robot has arms {available}, not {arm}")
        steps.append(PlanStep(skill=skill, arm=arm, action_index=index, **kwargs))

    def owner(obj: str) -> str | None:
        owners = [side for side, item in held.items() if item == obj]
        if len(owners) > 1:
            raise GroundingError(f"{obj} touches both hands; finish/recover the handover first")
        return owners[0] if owners else None

    def auto_arm(obj: str) -> str:
        grippers = state.get("robot", {}).get("grippers")
        position = objects[obj].get("position")
        admitted = objects[obj].get('admitted_grasp_arm')
        if admitted in available_arms and (grippers is None or admitted in grippers) and not objects[obj].get('_projected_moved'):
            return admitted
        if grippers and len(grippers) == 1:
            return next(iter(grippers))
        if len(available_arms) == 1:
            return available_arms[0]
        return ("left" if position[1] >= 0 else "right") if position else ("right" if obj == "blue_cube" else "left")

    def needs_handover_after(index: int, obj: str, holder_arm: str) -> bool:
        for later in program.actions[index + 1:]:
            if later.object in {obj, "it", "それ", None}:
                if later.op == "handover":
                    return True
                if later.op in {"pick", "place"} and later.arm and later.arm != holder_arm:
                    return True
                if later.op in {"place", "throw", "pour"}:
                    return False
        return False

    def acquire(obj: str, arm: str, index: int, for_handover: bool = False):
        if not objects[obj].get("graspable", True):
            raise GroundingError(f"ROBOT_CAPABILITY: {obj} is fixed or this robot has no detected opposed actuated jaws")
        grippers = state.get("robot", {}).get("grippers")
        if grippers is not None and arm not in grippers:
            raise GroundingError(f"ROBOT_CAPABILITY: no opposed actuated jaws were detected for {arm}")
        if held[arm] and held[arm] != obj:
            raise GroundingError(f"{arm} hand already holds {held[arm]}; place it before picking {obj}",
                preparation={'kind':'free_hand','arm':arm,'object':held[arm],'action_index':index,
                             'resolved_action':{**program.actions[index].model_dump(),'object':obj,'arm':arm}})
        source = owner(obj)
        if source == arm:
            return
        if source:
            if obj == "wine_bottle":
                raise GroundingError("Bottle handover is not supported; use the current holder")
            if program.actions[index].op != "handover" and forbid_handover:
                raise GroundingError("The instruction prohibits handover")
            emit("handover_object", source, index, object=obj, receiver=arm,
                 **({"exclude_meetings": excluded_meetings} if excluded_meetings else {}))
            held[source] = None
        else:
            explicit_acquire = (acquire_arms or {}).get(index)
            picker = explicit_acquire or arm
            is_pick_or_handover = program.actions[index].op in {"pick", "handover"}
            if not explicit_acquire and is_pick_or_handover and auto_arm(obj) != arm and len(available_arms) == 2 and auto_arm(obj) in available_arms:
                picker = auto_arm(obj)
            if picker != arm and program.actions[index].op != "handover" and forbid_handover:
                raise GroundingError("The instruction prohibits handover")
            handover_next = (
                for_handover
                or (picker != arm)
                or program.actions[index].op == "handover"
                or needs_handover_after(index, obj, picker)
            )
            for skill in (("approach_object", "grasp_object") if obj == "wine_bottle" else ("approach_object", "grasp_object", "lift_object")):
                emit(skill, picker, index, object=obj,
                     grasp_offset_x=float(handover_grasp_offset_x) if skill == "approach_object" and handover_next else 0.)
            if picker != arm:
                emit("handover_object", picker, index, object=obj, receiver=arm,
                     **({"exclude_meetings": excluded_meetings} if excluded_meetings else {}))
                assumptions.append(f"Action {index + 1}: acquire with reachable {picker} arm, then transfer to requested {arm} arm")
        held[arm] = obj

    for index, original in enumerate(program.actions):
        action = original.model_copy(deep=True)
        if action.op != "handover":
            # Small models sometimes fill an irrelevant recipient on a pour.
            # It must not change discourse ownership after a completed action.
            action.receiver = None
        obj = action.object
        if obj in {"it", "that", "それ", "そのキューブ", "same"}:
            obj = last_object
        elif obj in {"held:left", "held:right"}:
            requested_hand = obj.split(':')[1]
            obj = held[requested_hand]
            if obj is None:
                raise GroundingError(f'REFERENCE_NOT_PRESENT: {requested_hand} hand is empty; specify or acquire a known object before using held:{requested_hand}')
        elif obj in {"left_cube", "right_cube"}:
            side = obj.split("_")[0]
            candidates = [v for v in objects.values() if "position" in v and v.get('type','cube')=='cube']
            obj = (max if side == "left" else min)(candidates, key=lambda x: x["position"][1])["id"] if candidates else None
        needs_object = action.op in {"pick", "handover", "place", "approach", "throw", "pour"}
        if obj is None and needs_object:
            obj = held.get(action.arm) if action.arm else None
            unique_held = list({item for item in held.values() if item})
            obj = obj or last_object or (unique_held[0] if len(unique_held) == 1 else None)
        if needs_object and obj not in objects:
            raise GroundingError(f"Action {index + 1}: specify a known object ({', '.join(objects)}); reference {obj!r} is ambiguous")
        if obj is not None and obj not in objects:
            raise GroundingError(f"Unknown object: {obj}")
        arm = action.arm or ((owner(obj) or auto_arm(obj)) if obj else last_arm)
        if action.op == "place" and action.relation and action.arm is None and action.target in objects:
            holder = owner(action.target)
            if holder:
                arm = 'right' if holder == 'left' else 'left'
            else:
                target_arm = auto_arm(action.target)
                carrier_arm = owner(obj) or auto_arm(obj) if obj else None
                arm = carrier_arm if (carrier_arm and carrier_arm == target_arm) else target_arm
        if action.op != "approach":
            checks.pop(f"approach:{arm}", None)
        action.object, action.arm = obj, arm
        if action.relation and action.op not in {"place", "throw"}:
            raise GroundingError("An object-relative relation belongs to a placement action")
        if action.op == "throw" and action.relation is not None:
            # "throw it at the red cube" is an aimed throw, not a placement predicate: the relation has no
            # meaning once the object leaves the hand, and the target is what carries the intent.
            action.relation = None
        if action.op == "pick":
            previous_owner = owner(obj)
            acquire(obj, arm, index)
            if previous_owner and previous_owner != arm:
                action.op, action.arm, action.receiver = "handover", previous_owner, arm
                last_arm = arm
            checks[obj] = {"type": "holding", "object": obj, "arm": arm}
        elif action.op == "handover":
            if obj == "wine_bottle":
                raise GroundingError("Bottle handover is not supported; pour with the current holder")
            receiver = action.receiver
            if receiver is None and len(available_arms) == 2 and arm in available_arms:
                receiver = next(side for side in available_arms if side != arm)
                action.receiver = receiver
                assumptions.append(f"Action {index + 1}: recipient hand unspecified; use the {receiver} robot hand opposite the {arm} holder")
            if receiver not in SIDES or receiver == arm:
                raise GroundingError(f"Action {index + 1}: handover needs two different hands")
            acquire(obj, arm, index)
            if held[receiver]:
                raise GroundingError(f"{receiver} hand holds {held[receiver]}; cannot receive {obj}",
                    preparation={'kind':'free_hand','arm':receiver,'object':held[receiver],'action_index':index,
                                 'resolved_action':action.model_dump()})
            emit("handover_object", arm, index, object=obj, receiver=receiver,
                 **({"exclude_meetings": excluded_meetings} if excluded_meetings else {}))
            held[arm], held[receiver] = None, obj
            checks[obj] = {"type": "holding", "object": obj, "arm": receiver}
            last_arm = receiver
        elif action.op == "navigate":
            if not state.get("capabilities", {}).get("navigation"):
                raise GroundingError("ROBOT_CAPABILITY: this robot has no mobile base to navigate with")
            base_pose = state.get("robot", {}).get("base_pose")
            if base_pose is None:
                raise GroundingError("ROBOT_CAPABILITY: the base pose is not observed in this scene")
            if obj is not None:
                destination = np.asarray(objects[obj]["position"], dtype=float)[:2]
                offset = np.asarray(base_pose[:2], dtype=float) - destination
                distance = float(np.linalg.norm(offset))
                # Stop at arm's reach from the object, on the side the base
                # already faces it from, and end facing the object.
                point = destination + (offset / distance * .32 if distance > 1e-6 else np.array([.32, 0.]))
                yaw = float(np.arctan2(destination[1] - point[1], destination[0] - point[0]))
            elif action.target is not None:
                named = {t["id"]: t["position"] for t in state.get("targets", [])}
                if action.target not in named:
                    raise GroundingError(f"Unknown navigation target: {action.target}")
                point = np.asarray(named[action.target], dtype=float)[:2]
                yaw = float(base_pose[2])
            else:
                raise GroundingError("Navigate needs an object or a named target")
            emit("navigate_to", arm, index, object=obj, target_xy=[float(point[0]), float(point[1])], target_yaw=yaw)
        elif action.op == "place":
            if obj == "wine_bottle":
                if (action.target is None and canonical and canonical[-1].op == "pour"
                        and canonical[-1].object == obj and not canonical[-1].keep_holding):
                    # Pour is an atomic serve-and-return skill. A following
                    # unspecified 'put the bottle back' is already fulfilled.
                    assumptions.append(f"Action {index + 1}: bottle return is included in the preceding pour")
                    canonical.append(action)
                    continue
                if action.target == "wine_glass":
                    raise GroundingError("Use pour to put wine into the glass, not place the bottle inside the glass")
            target = action.target or f"{arm}_side"
            if target in {"there", "そこ", "same_target"}:
                target = discourse.get("last_target")
            if action.target is None:
                assumptions.append(f"Action {index + 1}: unspecified placement means the {arm} side of the table")
            if action.relation is None and target in objects and objects[target].get("type") in {"glass", "cup"}:
                action.relation = "in"
            if action.relation:
                if target not in objects or target == obj:
                    raise GroundingError("Relative placement needs a different known reference object")
                if action.relation == "in":
                    fits, fit_err = check_container_fit(objects[obj], objects[target])
                    if not fits:
                        raise GroundingError(fit_err)
                holder = owner(target)
                if holder:
                    if holder == arm:
                        raise GroundingError(f"Action {index + 1}: {arm} hand cannot place onto an object it is already holding")
                    inst = state.get('instruction', '')
                    maintains_hold = bool(re.search(
                        r'持ったまま|維持したまま|持っている状態|掴んだまま|つかんだまま|握ったまま|保持したまま|'
                        r'掴んでいる状態|つかんでいる状態|握っている状態|保持している状態|while\s+holding|keep\s+holding',
                        inst))
                    if not maintains_hold:
                        raise GroundingError("REFERENCE_SUPPORT_HELD: ground the reference before relative placement",
                            preparation={'kind':'ground_held_reference', 'arm':holder, 'object':target,
                                         'action_index':index, 'resolved_action':action.model_dump()})
                    assumptions.append(f"Action {index + 1}: place directly onto {target} while {holder} arm maintains its in-hand hold")
            elif target not in targets:
                raise GroundingError(f"Unknown placement target: {target}")
            explicit_pick = (acquire_arms or {}).get(index)
            if owner(obj) is None and explicit_pick and explicit_pick != arm:
                if forbid_handover:
                    raise GroundingError("The instruction prohibits handover")
                acquire(obj, explicit_pick, index, for_handover=True)
                assumptions.append(f"Action {index + 1}: acquire with {explicit_pick}, then transfer to {arm} for {target}")
            elif action.relation and owner(obj) is None and auto_arm(obj) != arm:
                if forbid_handover:
                    raise GroundingError("The instruction prohibits handover")
                source_arm = auto_arm(obj)
                acquire(obj, source_arm, index, for_handover=True)
                assumptions.append(f"Action {index + 1}: acquire with {source_arm}, then transfer to {arm} near the reference")
            acquire(obj, arm, index)
            movement = ("move_to_object", {"object": obj, "target": target, "relation": action.relation,
                                           "distance_cm": action.distance_cm}) if action.relation else ("move_to_target", {"target": target})
            if action.keep_holding:
                emit(movement[0], arm, index, **movement[1])
                held[arm] = obj
                checks[obj] = {"type": "holding", "object": obj, "arm": arm}
            else:
                for skill, args in (movement, ("release_object", {"object": obj}), ("retreat", {})):
                    emit(skill, arm, index, **args)
                held[arm] = None
                # If a subsequent action uses a different arm, park the newly empty arm
                # to clear the shared workspace and prevent arm-to-arm self-collision.
                next_action = program.actions[index + 1] if index + 1 < len(program.actions) else None
                next_arm = ((acquire_arms or {}).get(index + 1)
                            or (next_action.arm or (auto_arm(next_action.object) if next_action.object in objects else None))) if next_action else None
                if next_arm and next_arm != arm and held[arm] is None:
                    emit("park_empty_arm", arm, index)
                checks[obj] = {"type": "relative_placement" if action.relation else "placement", "object": obj, "target": target}
                if action.relation:
                    checks[obj].update(relation=action.relation, distance_cm=action.distance_cm, arm=arm)
            action.target = target
            if action.relation:
                ref_pos = objects[target].get("position")
                if ref_pos:
                    objects[obj]["position"] = [ref_pos[0], ref_pos[1], ref_pos[2] + 0.05]
                    objects[obj]["_projected_moved"] = True
            elif target in table_positions:
                objects[obj]["position"] = list(table_positions[target])
                objects[obj]["_projected_moved"] = True
        elif action.op == "approach":
            if held[arm]:
                raise GroundingError(f"{arm} hand must be empty before approach")
            emit("approach_object", arm, index, object=obj)
            checks[f"approach:{arm}"] = {"type": "approach", "object": obj, "arm": arm}
        elif action.op == "pour":
            if obj != "wine_bottle" or action.target not in {None, "wine_glass"} or "wine_glass" not in objects:
                raise GroundingError("Pour requires the wine bottle and receiving glass")
            action.target = "wine_glass"
            from backend.app.simulation.genesis_backend.wine import GLASS_RIM_CAPACITY_ML
            glass_cap = float(fluid_info.get("glass_capacity_ml") or GLASS_RIM_CAPACITY_ML)
            if action.volume_ml is None:
                from backend.app.body.fluid import recommended_pour_volume_ml
                synth_fluid = dict(fluid_info)
                if remaining_wine is not None:
                    synth_fluid["bottle_ml"] = remaining_wine
                    synth_fluid.pop("bottle_pourable_ml", None)
                synth_fluid["glass_ml"] = current_glass_ml
                hint_text = (instruction_text + " 全部") if action.pour_all else instruction_text
                vol, reason = recommended_pour_volume_ml({"fluid": synth_fluid}, hint_text)
                action.volume_ml = vol
                assumptions.append(f"Action {index + 1}: {reason}")
            min_reserve = 0.5 if action.pour_all else 1.0
            if remaining_wine is not None and action.volume_ml + min_reserve > remaining_wine:
                if action.pour_all and remaining_wine > 1.5:
                    action.volume_ml = max(2.0, min(glass_cap - current_glass_ml, round(remaining_wine - 0.5, 1)))
                else:
                    raise GroundingError("The requested amount exceeds the bottle's available wine")
            if current_glass_ml + action.volume_ml > glass_cap:
                raise GroundingError("The requested amount exceeds the glass capacity")
            if remaining_wine is not None:
                remaining_wine -= action.volume_ml
            current_glass_ml += action.volume_ml
            acquire(obj, arm, index)
            emit("pour_liquid", arm, index, object=obj, target="wine_glass", volume_ml=action.volume_ml)
            upright_return = not bool(action.keep_holding)
            held[arm] = obj if action.keep_holding else None
            checks.pop(obj, None)
            checks.pop("wine_glass", None)
            checks[f"pour:{index}"] = {
                "type": "pour",
                "object": obj,
                "target": "wine_glass",
                "volume_ml": action.volume_ml,
                "action_index": index,
                "upright_return": upright_return,
                "arm": arm,
            }
        elif action.op == "throw":
            if objects[obj].get("type") != "cube":
                raise GroundingError("Only a cube can be thrown in this scene")
            if action.direction not in {None, "up"}:
                raise GroundingError("Only upward throws are supported")
            acquire(obj, arm, index)
            action.direction = "up"
            action.height_cm = action.height_cm or 3.
            aim = action.target
            if aim is not None:
                if aim == obj:
                    raise GroundingError("A thrown cube cannot be its own target")
                if aim not in objects:
                    raise GroundingError(f"The throw target {aim} is not in this scene")
            emit("throw_object", arm, index, object=obj, height_cm=action.height_cm,
                 stroke_cm=action.stroke_cm, release_speed_m_s=action.release_speed_m_s, target=aim,
                 flight_time_s=action.flight_time_s, back_off_cm=action.back_off_cm)
            held[arm] = None
            checks.pop(obj, None)
            if aim is None:
                checks[f"throw:{index}"] = {"type": "throw", "object": obj, "arm": arm,
                                           "min_height": action.height_cm / 100., "action_index": index}
            else:
                # An aimed throw is judged by whether it reaches the target. A height check would pass a
                # cube that arcs past it, and fail one that hits it without clearing the rise.
                checks[f"hit:{index}"] = {"type": "hit", "object": obj, "target": aim,
                                          "action_index": index}
        elif action.op == "move":
            if not action.direction or action.distance_cm is None:
                raise GroundingError("Relative motion requires a direction and distance (1–30 cm)")
            if obj:
                acquire(obj, arm, index)
                checks[obj] = {"type": "holding", "object": obj, "arm": arm}
            emit("move_relative", arm, index, direction=action.direction, distance_cm=action.distance_cm)
        elif action.op == "joint":
            joints = {j["name"]: j for j in state.get("robot", {}).get("joints", [])}
            if action.joint not in joints or action.position_deg is None:
                raise GroundingError("Name an imported robot joint and its target angle in degrees")
            spec = joints[action.joint]
            if spec.get("type") == "prismatic":
                raise GroundingError("Degree commands apply to rotary joints; this joint is prismatic")
            import math
            radians = math.radians(action.position_deg)
            if ((spec.get("lower") is not None and radians < spec["lower"])
                    or (spec.get("upper") is not None and radians > spec["upper"])):
                raise GroundingError("The target exceeds this URDF joint's limits")
            arm = next((side for side, chain in state["robot"]["chains"].items() if action.joint in chain["joints"]), None)
            if arm is None:
                arm = next((side for side, g in state["robot"].get("grippers", {}).items() if action.joint == g["joint"]), None)
            if arm is None:
                raise GroundingError("This joint is not in an exposed arm or gripper")
            action.arm = arm
            emit("move_joint", arm, index, joint=action.joint, position_deg=action.position_deg)
        else:
            skill = {"open": "open_gripper", "close": "close_gripper", "home": "return_home"}[action.op]
            if action.op == "home" and held[arm]:
                raise GroundingError(f"Place {held[arm]} before homing the {arm} arm")
            if action.op == "open" and held[arm]:
                released = held[arm]
                checks[released] = {"type": "released", "object": released}
                held[arm] = None
            emit(skill, arm, index)
        canonical.append(action)
        if obj:
            last_object = obj
        if action.op != "handover":
            last_arm = arm
    if not steps:
        # An already-held pick remains measurable; do not open and reacquire it.
        steps = [PlanStep(skill="lift_object", arm=last_arm, object=last_object)]
    first = canonical[0]
    goal: dict = {"type": "task_sequence", "checks": list(checks.values())}
    if len(canonical) == 1:
        if first.op == "place" and not first.relation:
            goal.update(type="place_in_zone", object=first.object, target=first.target)
        elif first.op == "place":
            goal.update(type="direct_command", action="relative_placement", object=first.object, target=first.target,
                        relation=first.relation)
        else:
            labels = {"pick": "grasp", "approach": "approach", "move": "grasp_and_move" if first.object else "move_relative",
                      "open": "open_gripper", "close": "close_gripper", "home": "return_home", "handover": "handover",
                      "throw": "throw", "pour": "pour", "joint": "joint", "navigate": "navigate"}
            goal.update(type="direct_command", action=labels[first.op], arm=first.arm)
            if first.object:
                goal["object"] = first.object
    elif all(a.op == "pick" for a in canonical):
        goal.update(type="direct_command", action="multi_pick", objects=[a.object for a in canonical])
    return AgentPlan(goal=goal, arm=first.arm, steps=steps,
                     program=TaskProgram(actions=canonical, assumptions=assumptions).model_dump(), assumptions=assumptions)


def resolve_program_arms(
    program: TaskProgram,
    state: dict,
    preflight: dict | None,
    *,
    instruction: str = "",
    explicit_arms: set[str] | None = None,
    excluded_pairs: set[tuple[str, str, str]] | None = None,
) -> tuple[TaskProgram, dict[int, str], list[dict]]:
    """Resolve unspecified pick/place hands jointly from measured object and zone reachability.

    Candidate `(pick_arm, place_arm)` pairs are ranked from preflight object-approach yaws/residuals and
    destination residuals (preferring single-arm transport when both endpoints are feasible, and falling
    back to cross-arm handover when needed). `excluded_pairs` skips a previously failed `(obj, pick, place)`
    combination when an alternative candidate exists.
    """
    resolved = program.model_copy(deep=True)
    if resolved.error or resolved.goals or not preflight or not preflight.get("available", True):
        return resolved, {}, []

    zones = preflight.get("zones") or {}
    arm_rows = preflight.get("arms") or []
    available_arms = list(state.get("robot", {}).get("available_arms", ["left", "right"]))
    grippers = state.get("robot", {}).get("grippers")
    allowed_skills = state.get("capabilities", {}).get("skills")
    excluded = set(excluded_pairs or ())
    from backend.app.planning.spatial_language import handover_prohibited

    handover_allowed = (
        len(available_arms) == 2
        and (allowed_skills is None or "handover_object" in allowed_skills)
        and not handover_prohibited(instruction)
    )

    obj_reach: dict[str, dict[str, str]] = {}
    obj_metrics: dict[str, dict[str, dict]] = {}
    for row in arm_rows:
        name = row.get("object")
        if not name:
            continue
        per_arm = obj_reach.setdefault(name, {})
        per_metrics = obj_metrics.setdefault(name, {})
        for side in available_arms:
            scr = (row.get("screen") or {}).get(side) or {}
            alt = (row.get("alternatives") or {}).get(side) or {}
            if scr.get("feasible") is False or (alt.get("asked_yaws", 0) > 0 and alt.get("reachable_yaws", 0) == 0):
                per_arm[side] = "bad"
            elif scr.get("feasible") is not False and alt.get("asked_yaws", 0) > 0 and alt.get("reachable_yaws", 0) > 0:
                per_arm.setdefault(side, "ok")
            per_metrics[side] = {
                "reachable_yaws": int(alt.get("reachable_yaws") or 0),
                "asked_yaws": int(alt.get("asked_yaws") or 0),
                "best_position_error_m": alt.get("best_position_error_m"),
            }

    def arm_ok(obj: str, side: str) -> bool:
        return obj_reach.get(obj, {}).get(side) == "ok"

    def arm_bad(obj: str, side: str) -> bool:
        return obj_reach.get(obj, {}).get(side) == "bad"

    def pick_score(obj: str, side: str) -> tuple[int, int, float]:
        status = 2 if arm_ok(obj, side) else (1 if not arm_bad(obj, side) else 0)
        m = obj_metrics.get(obj, {}).get(side) or {}
        yaws = int(m.get("reachable_yaws") or 0)
        err = m.get("best_position_error_m")
        return (status, yaws, -(float(err) if isinstance(err, (int, float)) else 1.0))

    def dest_score(target_name: str, side: str) -> tuple[int, float]:
        info = (zones.get(target_name) or {}).get(side) or {}
        reach = info.get("reachable")
        rank = 2 if reach is True else (1 if reach is None else 0)
        res = info.get("best_residual_m")
        return (rank, -(float(res) if isinstance(res, (int, float)) else 1.0))

    def is_fixed(action: TaskAction) -> bool:
        return action.arm is not None and (explicit_arms is None or action.arm in explicit_arms)

    objects = {item["id"]: deepcopy(item) for item in state.get("objects", [])}
    table_positions = {**TABLE_TARGETS, **{t["id"]: t["position"] for t in state.get("targets", []) if "position" in t}}
    held = observed_holds(state)
    discourse = state.get("discourse", {})
    last_object: str | None = discourse.get("last_object")
    last_arm: str = discourse.get("last_arm") or "left"
    if last_arm not in available_arms:
        last_arm = available_arms[0] if available_arms else "left"
    last_target: str | None = discourse.get("last_target")

    def owner(obj: str) -> str | None:
        owners = [side for side, item in held.items() if item == obj]
        return owners[0] if len(owners) == 1 else None

    def auto_arm(obj: str) -> str:
        position = objects[obj].get("position")
        admitted = objects[obj].get("admitted_grasp_arm")
        if admitted in available_arms and (grippers is None or admitted in grippers) and not objects[obj].get("_projected_moved"):
            return admitted
        if grippers and len(grippers) == 1:
            return next(iter(grippers))
        if len(available_arms) == 1:
            return available_arms[0]
        return ("left" if position[1] >= 0 else "right") if position else ("right" if obj == "blue_cube" else "left")

    def resolve_obj(action: TaskAction) -> str | None:
        obj = action.object
        if obj in {"it", "that", "それ", "そのキューブ", "same"}:
            obj = last_object
        elif obj in {"held:left", "held:right"}:
            obj = held.get(obj.split(":")[1])
        elif obj in {"left_cube", "right_cube"}:
            side = obj.split("_")[0]
            candidates = [v for v in objects.values() if "position" in v and v.get("type", "cube") == "cube"]
            obj = (max if side == "left" else min)(candidates, key=lambda x: x["position"][1])["id"] if candidates else None
        if obj is None and action.op in {"pick", "handover", "place", "approach", "throw", "pour"}:
            obj = held.get(action.arm) if action.arm else None
            unique_held = list({item for item in held.values() if item})
            obj = obj or last_object or (unique_held[0] if len(unique_held) == 1 else None)
        return obj

    def pick_arm_for(obj: str, preferred: str | None = None) -> str:
        candidates = sorted(
            available_arms,
            key=lambda a: (*pick_score(obj, a), int(a == preferred)),
            reverse=True,
        )
        return candidates[0] if candidates else (preferred or "left")

    def rank_pick_place(
        obj: str,
        target_name: str,
        default_arm: str,
        *,
        fixed_pick: str | None = None,
        fixed_place: str | None = None,
        current_owner: str | None = None,
    ) -> tuple[str, str, list[dict]]:
        dest_ok = [a for a in available_arms if (zones[target_name].get(a) or {}).get("reachable") is True]
        picks = [current_owner] if current_owner else ([fixed_pick] if fixed_pick else list(available_arms))
        places = [fixed_place] if fixed_place else (dest_ok if dest_ok else list(available_arms))

        raw_pairs: list[tuple[tuple, str, str]] = []
        for p in picks:
            for d in places:
                if p != d and not (handover_allowed and obj != "wine_bottle"):
                    continue
                if not dest_ok and not fixed_place and p != d:
                    continue
                p_status, p_yaws, p_err = pick_score(obj, p)
                d_rank, d_err = dest_score(target_name, d)
                # Prefer direct single-arm when both endpoints are viable; otherwise score pick+dest quality.
                both_viable = int(p_status > 0 and (d_rank >= 2 or not dest_ok))
                same_arm = int(p == d)
                score = (
                    both_viable,
                    same_arm if (p_status > 0 and d_rank >= 2) else 0,
                    min(p_status, d_rank),
                    p_status + d_rank,
                    p_yaws,
                    round(p_err + d_err, 6),
                    int(p == default_arm),
                )
                raw_pairs.append((score, p, d))

        if not raw_pairs:
            p = current_owner or fixed_pick or pick_arm_for(obj, default_arm)
            d = fixed_place or p
            return p, d, []

        raw_pairs.sort(key=lambda item: item[0], reverse=True)
        non_excluded = [item for item in raw_pairs if (obj, item[1], item[2]) not in excluded]
        active = non_excluded or raw_pairs
        summary = [
            {
                "pick_arm": p,
                "place_arm": d,
                "handover": p != d,
                "excluded": (obj, p, d) in excluded,
                "pick_error_m": (obj_metrics.get(obj, {}).get(p) or {}).get("best_position_error_m"),
                "pick_yaws": (obj_metrics.get(obj, {}).get(p) or {}).get("reachable_yaws"),
                "dest_residual_m": ((zones.get(target_name) or {}).get(d) or {}).get("best_residual_m"),
            }
            for _, p, d in raw_pairs
        ]
        _, best_p, best_d = active[0]
        return best_p, best_d, summary

    acquire_arms: dict[int, str] = {}
    choices: list[dict] = []
    paired_places: set[int] = set()

    for index, action in enumerate(resolved.actions):
        obj = resolve_obj(action)
        if obj not in objects:
            if action.arm and action.op != "handover":
                last_arm = action.arm
            continue
        current_owner = owner(obj)
        default_arm = action.arm or (current_owner or auto_arm(obj))

        if action.op == "pick":
            paired_index = None
            sim_last_obj = obj
            for later_index in range(index + 1, len(resolved.actions)):
                later = resolved.actions[later_index]
                later_obj = later.object
                if later_obj in {"it", "that", "それ", "そのキューブ", "same"}:
                    later_obj = sim_last_obj
                elif later_obj in {"held:left", "held:right"} or later_obj in {"left_cube", "right_cube"}:
                    later_obj = None
                elif later_obj is None and later.op in {"pick", "handover", "place", "approach", "throw", "pour"}:
                    later_obj = sim_last_obj
                if later_obj == obj:
                    if later.op == "place":
                        paired_index = later_index
                        break
                    if later.op in {"handover", "throw", "pour"}:
                        break
                if later_obj in objects:
                    sim_last_obj = later_obj

            chosen_pick = default_arm
            if paired_index is not None:
                place_action = resolved.actions[paired_index]
                target_j = place_action.target or f"{default_arm}_side"
                if target_j in {"there", "そこ", "same_target"}:
                    target_j = last_target
                if target_j and isinstance(zones.get(target_j), dict):
                    orig_place = place_action.arm or default_arm
                    chosen_pick, chosen_place, ranked_candidates = rank_pick_place(
                        obj,
                        target_j,
                        default_arm,
                        fixed_pick=action.arm if is_fixed(action) else None,
                        fixed_place=place_action.arm if is_fixed(place_action) else None,
                        current_owner=current_owner,
                    )

                    if not is_fixed(action):
                        action.arm = chosen_pick
                        if chosen_pick != auto_arm(obj) or arm_ok(obj, chosen_pick):
                            acquire_arms[index] = chosen_pick
                    if not is_fixed(place_action):
                        place_action.arm = chosen_place
                    paired_places.add(paired_index)
                    if (
                        chosen_pick != default_arm
                        or chosen_place != orig_place
                        or any(c.get("excluded") for c in ranked_candidates)
                    ):
                        choices.append({
                            "kind": "pick_place_handover" if chosen_pick != chosen_place else "arm_choice",
                            "object": obj,
                            "target": target_j,
                            "pick_arm": chosen_pick,
                            "place_arm": chosen_place,
                            "from": default_arm,
                            "to": chosen_place,
                            "handover": chosen_pick != chosen_place,
                            "basis": (
                                "pick and destination require different hands; using reachable pick arm and handing over"
                                if chosen_pick != chosen_place
                                else "the other arm reaches both object and destination"
                            ),
                            "residual_m": (zones[target_j].get(chosen_place) or {}).get("best_residual_m"),
                            "candidates": ranked_candidates,
                        })
            if paired_index is None and current_owner is None and not is_fixed(action):
                alt = sorted(
                    [a for a in available_arms if a != default_arm and arm_ok(obj, a)],
                    key=lambda a: pick_score(obj, a),
                    reverse=True,
                )
                if arm_bad(obj, default_arm) and alt:
                    chosen_pick = alt[0]
                    action.arm = chosen_pick
                    acquire_arms[index] = chosen_pick
                    choices.append({
                        "kind": "arm_choice",
                        "object": obj,
                        "from": default_arm,
                        "to": chosen_pick,
                        "basis": "the hand was not requested; the other one has a screened approach",
                    })
            if current_owner and current_owner != chosen_pick:
                held[current_owner] = None
            held[chosen_pick] = obj
            last_object = obj
            last_arm = chosen_pick

        elif action.op == "handover":
            giver = action.arm or (current_owner or auto_arm(obj))
            receiver = action.receiver
            if receiver is None and len(available_arms) == 2 and giver in available_arms:
                receiver = next(side for side in available_arms if side != giver)
            if current_owner and current_owner != giver:
                held[current_owner] = None
            held[giver] = None
            if receiver:
                held[receiver] = obj
                last_arm = receiver
            last_object = obj

        elif action.op == "place":
            target = action.target or f"{default_arm}_side"
            if target in {"there", "そこ", "same_target"}:
                target = last_target
            chosen_place = default_arm
            if index in paired_places:
                chosen_place = action.arm or default_arm
            elif target and isinstance(zones.get(target), dict) and not is_fixed(action):
                dest_ok = [a for a in available_arms if (zones[target].get(a) or {}).get("reachable") is True]
                if dest_ok:
                    chosen_pick, chosen_place, ranked_candidates = rank_pick_place(
                        obj,
                        target,
                        default_arm,
                        current_owner=current_owner,
                    )
                    if current_owner:
                        if chosen_place != default_arm or chosen_place != current_owner or (obj, current_owner, default_arm) in excluded:
                            action.arm = chosen_place
                            choices.append({
                                "kind": "pick_place_handover" if chosen_place != current_owner else "arm_choice",
                                "object": obj,
                                "target": target,
                                "pick_arm": current_owner,
                                "place_arm": chosen_place,
                                "from": current_owner,
                                "to": chosen_place,
                                "handover": chosen_place != current_owner,
                                "basis": (
                                    "destination requires the other hand; handing over held object before placement"
                                    if chosen_place != current_owner
                                    else "holder can reach destination directly"
                                ),
                                "residual_m": (zones[target].get(chosen_place) or {}).get("best_residual_m"),
                                "candidates": ranked_candidates,
                            })
                    elif chosen_pick == chosen_place:
                        if chosen_place != default_arm:
                            action.arm = chosen_place
                            choices.append({
                                "kind": "arm_choice",
                                "object": obj,
                                "target": target,
                                "from": default_arm,
                                "to": chosen_place,
                                "basis": "destination arm can also reach the object directly",
                                "residual_m": (zones[target].get(chosen_place) or {}).get("best_residual_m"),
                                "candidates": ranked_candidates,
                            })
                    elif handover_allowed and obj != "wine_bottle":
                        action.arm = chosen_place
                        acquire_arms[index] = chosen_pick
                        choices.append({
                            "kind": "pick_place_handover",
                            "object": obj,
                            "target": target,
                            "pick_arm": chosen_pick,
                            "place_arm": chosen_place,
                            "from": default_arm,
                            "to": chosen_place,
                            "handover": True,
                            "basis": "pick and destination require different hands; acquiring with reachable arm and handing over",
                            "residual_m": (zones[target].get(chosen_place) or {}).get("best_residual_m"),
                            "candidates": ranked_candidates,
                        })
            elif current_owner is None and not is_fixed(action):
                alt = sorted(
                    [a for a in available_arms if a != default_arm and arm_ok(obj, a)],
                    key=lambda a: pick_score(obj, a),
                    reverse=True,
                )
                if arm_bad(obj, default_arm) and alt and (not action.relation or target not in objects):
                    chosen_place = alt[0]
                    action.arm = chosen_place
                    choices.append({
                        "kind": "arm_choice",
                        "object": obj,
                        "from": default_arm,
                        "to": chosen_place,
                        "basis": "the hand was not requested; the other one has a screened approach",
                    })
            if current_owner and current_owner != chosen_place:
                held[current_owner] = None
            held[chosen_place] = None
            if action.relation and target in objects:
                ref_pos = objects[target].get("position")
                if ref_pos:
                    objects[obj]["position"] = [ref_pos[0], ref_pos[1], ref_pos[2] + 0.05]
                    objects[obj]["_projected_moved"] = True
            elif target in table_positions:
                objects[obj]["position"] = list(table_positions[target])
                objects[obj]["_projected_moved"] = True
            last_target = target
            last_object = obj
            last_arm = chosen_place

        elif action.op == "approach":
            if current_owner is None and not is_fixed(action):
                alt = sorted(
                    [a for a in available_arms if a != default_arm and arm_ok(obj, a)],
                    key=lambda a: pick_score(obj, a),
                    reverse=True,
                )
                if arm_bad(obj, default_arm) and alt:
                    action.arm = alt[0]
                    choices.append({
                        "kind": "arm_choice",
                        "object": obj,
                        "from": default_arm,
                        "to": alt[0],
                        "basis": "the hand was not requested; the other one has a screened approach",
                    })
            last_object = obj
            last_arm = action.arm or default_arm

        elif action.op in {"throw", "pour"}:
            if current_owner and current_owner != default_arm:
                held[current_owner] = None
            held[default_arm] = None
            last_object = obj
            last_arm = default_arm

        else:
            last_object = obj
            last_arm = default_arm

    return resolved, acquire_arms, choices

