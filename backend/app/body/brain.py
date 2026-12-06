"""Brain layer: semantic goal, pose-freedom, and safety-constraint synthesis.

The Brain translates grounded TaskPrograms (or unfamiliar natural-language requests)
into declarative BodyGoals with PoseFreedom and SafetyConstraints, leaving joint angles,
standoffs, handover meeting points, and continuous pour curves to the Body layer.
"""
from __future__ import annotations

import re
import unicodedata

from backend.app.body.contracts import BodyGoal, PoseFreedom, SafetyConstraints
from backend.app.body.fluid import recommended_pour_volume_ml
from backend.app.models.schemas import AgentPlan, PlanStep
from backend.app.planning.language_fallback import arm_mentions, motion_distance_cm
from backend.app.planning.task_program import TaskAction, TaskProgram, observed_holds

BODY_SUPPORTED_OPS = frozenset({"pick", "place", "handover", "open", "pour", "home", "move", "approach"})


def _has_strict_spill_request(instruction: str) -> bool:
    return bool(
        re.search(
            r"こぼさず|こぼれない|きれいに|丁寧|without\s+spill|cleanly|no\s+spill|neatly",
            instruction,
            re.I,
        )
    )


def _extract_volume_ml(instruction: str) -> float | None:
    match = re.search(r"(\d+(?:\.\d+)?)\s*(?:ml(?![a-z])|ミリリットル)", instruction, re.I)
    return float(match.group(1)) if match else None


def _infer_speed(instruction: str, explicit: str | None = None, fallback_style: str | None = None) -> str:
    for val in (explicit, fallback_style):
        if val in {"slow", "normal", "fast"}:
            return val
    if re.search(r"ゆっくり|慎重|静かに|そっと|丁寧|\bslow(?:ly)?\b|\bgentl[ey]\b|\bcareful(?:ly)?\b|\bsoftly\b", instruction or "", re.I):
        return "slow"
    if re.search(r"勢いよく|速く|早く|さっと|素早く|急いで|\bfast\b|\bquick(?:ly)?\b|\bbrisk(?:ly)?\b", instruction or "", re.I):
        return "fast"
    return "normal"


def _infer_careful(instruction: str, explicit: bool | None = None) -> bool:
    if explicit is not None:
        return bool(explicit)
    return bool(
        re.search(
            r"慎重|そっと|丁寧に|ぶつからない|当てない|こぼさず|静かに|\bcareful(?:ly)?\b|\bgentl[ey]\b|\bavoid\s+(?:hitting|bumping)\b",
            instruction or "",
            re.I,
        )
    )


def _infer_keep_holding(instruction: str, explicit: bool | None = None) -> bool:
    if explicit is not None:
        return bool(explicit)
    return bool(re.search(r"持ったまま|戻さず|戻さない|置かずに|離さず|\bkeep\s+holding\b|\bdon'?t\s+(?:put|set)\s+(?:it\s+)?down\b", instruction or "", re.I))


def _infer_pour_all(instruction: str, explicit: bool | None = None) -> bool:
    if explicit is not None:
        return bool(explicit)
    return bool(re.search(r"全部|すべて|全て|残り全部|空になるまで|\b(?:all|everything|empty)\b", instruction or "", re.I))


def _safety_for_action(base: SafetyConstraints, careful: bool) -> SafetyConstraints:
    if not careful:
        return base
    return SafetyConstraints(
        min_obstacle_clearance_m=max(base.min_obstacle_clearance_m, 0.030),
        target_body_clearance_m=base.target_body_clearance_m,
        joint_limit_margin_rad=max(base.joint_limit_margin_rad, 0.03),
        preserve_stationary=base.preserve_stationary,
        max_disturbance_m=min(base.max_disturbance_m, 0.003),
        careful=True,
    )


def _freedom_for_object(obj_id: str | None, objs: dict[str, dict]) -> PoseFreedom:
    info = objs.get(obj_id or "") or {}
    otype = str(info.get("type") or "")
    if otype in {"bottle", "glass", "cup", "cylinder"} or (obj_id and ("bottle" in obj_id or "glass" in obj_id)):
        return PoseFreedom(free_z_rot=True, symmetric_faces=0)
    return PoseFreedom(free_z_rot=True, symmetric_faces=4)


def _available_objects(state: dict) -> dict[str, dict]:
    return {item["id"]: item for item in (state.get("objects") or []) if "id" in item}


def _choose_default_arm(obj_id: str, state: dict) -> str:
    holds = observed_holds(state)
    for side in ("left", "right"):
        if holds.get(side) == obj_id:
            return side
    obj = _available_objects(state).get(obj_id) or {}
    pos = obj.get("position") or [0.45, 0.0, 1.0]
    return "left" if float(pos[1]) >= 0.0 else "right"


class Brain:
    """Translates semantic requests and TaskPrograms into declarative BodyGoals."""

    @staticmethod
    def supports_program(program: TaskProgram | None) -> bool:
        if program is None or program.error:
            return False
        if program.goals:
            return all(g.type in {"placement", "relative_placement", "holding"} for g in program.goals)
        if program.actions:
            return all(a.op in BODY_SUPPORTED_OPS for a in program.actions)
        return False

    @classmethod
    def goals_from_program(
        cls,
        program: TaskProgram,
        state: dict,
        *,
        instruction: str = "",
        explicit_arms: set[str] | None = None,
    ) -> list[BodyGoal]:
        safety = SafetyConstraints(
            min_obstacle_clearance_m=0.020,
            target_body_clearance_m=0.003,
            joint_limit_margin_rad=0.02,
            preserve_stationary=True,
            max_disturbance_m=0.005,
        )
        goals: list[BodyGoal] = []

        if program.goals:
            for idx, g in enumerate(program.goals):
                if g.type == "placement":
                    goals.append(
                        BodyGoal(
                            kind="place",
                            obj=g.object,
                            target=g.target,
                            arm=None,
                            receiver=None,
                            relation="in",
                            freedom=PoseFreedom(free_z_rot=True, symmetric_faces=4),
                            safety=safety,
                            action_index=idx,
                        )
                    )
                elif g.type == "relative_placement":
                    goals.append(
                        BodyGoal(
                            kind="place",
                            obj=g.object,
                            target=g.target,
                            relation=g.relation or "near",
                            distance_cm=g.distance_cm,
                            freedom=PoseFreedom(free_z_rot=True, symmetric_faces=4),
                            safety=safety,
                            action_index=idx,
                        )
                    )
                elif g.type == "holding":
                    goals.append(
                        BodyGoal(
                            kind="hold",
                            obj=g.object,
                            arm=g.arm,
                            freedom=PoseFreedom(free_z_rot=True, symmetric_faces=4),
                            safety=safety,
                            action_index=idx,
                        )
                    )
            return goals

        actions = list(program.actions or [])
        allow_auto_arms = not bool(explicit_arms)
        i = 0
        objs_map = _available_objects(state)
        while i < len(actions):
            act = actions[i]
            act_speed = _infer_speed(instruction, getattr(act, "speed", None), getattr(act, "pour_style", None))
            act_careful = _infer_careful(instruction, getattr(act, "careful", None))
            act_safety = _safety_for_action(safety, act_careful)
            if act.op == "home":
                goals.append(
                    BodyGoal(
                        kind="safe_retreat",
                        arm=None if allow_auto_arms else act.arm,
                        safety=act_safety,
                        speed=act_speed,
                        careful=act_careful,
                        action_index=i,
                    )
                )
                i += 1
                continue

            if act.op == "move":
                goals.append(
                    BodyGoal(
                        kind="move_relative",
                        obj=act.object,
                        arm=None if allow_auto_arms else act.arm,
                        direction=act.direction,
                        distance_cm=act.distance_cm,
                        safety=act_safety,
                        speed=act_speed,
                        careful=act_careful,
                        keep_holding=bool(getattr(act, "keep_holding", False)),
                        action_index=i,
                    )
                )
                i += 1
                continue

            if act.op == "approach":
                goals.append(
                    BodyGoal(
                        kind="approach",
                        obj=act.object,
                        arm=None if allow_auto_arms else act.arm,
                        freedom=_freedom_for_object(act.object, objs_map),
                        safety=act_safety,
                        speed=act_speed,
                        careful=act_careful,
                        action_index=i,
                    )
                )
                i += 1
                continue

            if act.op == "pour":
                pour_all = _infer_pour_all(instruction, getattr(act, "pour_all", None))
                keep_holding = _infer_keep_holding(instruction, getattr(act, "keep_holding", None))
                pour_vol = float(act.volume_ml) if act.volume_ml is not None else recommended_pour_volume_ml(state, instruction)[0]
                goals.append(
                    BodyGoal(
                        kind="pour",
                        obj=act.object or "wine_bottle",
                        target=act.target or "wine_glass",
                        arm=None if allow_auto_arms else act.arm,
                        volume_ml=pour_vol,
                        max_spill_ml=0.1,
                        upright_return=not keep_holding,
                        keep_holding=keep_holding,
                        speed=act_speed,
                        careful=act_careful,
                        pour_style=act_speed,
                        pour_all=pour_all,
                        freedom=PoseFreedom(free_z_rot=True, symmetric_faces=0),
                        safety=act_safety,
                        action_index=i,
                    )
                )
                i += 1
                continue

            if act.op == "pick":
                obj = act.object
                arm = None if allow_auto_arms else act.arm
                obj_freedom = _freedom_for_object(obj, objs_map)
                # Collapse [pick(obj), (handover(obj)?), place(obj, target)] -> single semantic place goal
                if i + 1 < len(actions) and actions[i + 1].object == obj and actions[i + 1].op == "place":
                    nxt = actions[i + 1]
                    nxt_speed = _infer_speed(instruction, getattr(nxt, "speed", None) or getattr(act, "speed", None))
                    nxt_careful = _infer_careful(instruction, getattr(nxt, "careful", None) if getattr(nxt, "careful", None) is not None else getattr(act, "careful", None))
                    nxt_keep = bool(getattr(nxt, "keep_holding", False))
                    goals.append(
                        BodyGoal(
                            kind="place",
                            obj=obj,
                            target=nxt.target,
                            arm=arm,
                            receiver=None if allow_auto_arms else nxt.arm,
                            relation=nxt.relation or "in",
                            distance_cm=nxt.distance_cm,
                            freedom=obj_freedom,
                            safety=_safety_for_action(safety, nxt_careful),
                            speed=nxt_speed,
                            careful=nxt_careful,
                            keep_holding=nxt_keep,
                            action_index=i + 1,
                        )
                    )
                    i += 2
                    continue
                if (
                    i + 2 < len(actions)
                    and actions[i + 1].object == obj
                    and actions[i + 1].op == "handover"
                    and actions[i + 2].object == obj
                    and actions[i + 2].op == "place"
                ):
                    ho = actions[i + 1]
                    pl = actions[i + 2]
                    pl_speed = _infer_speed(instruction, getattr(pl, "speed", None) or getattr(ho, "speed", None) or getattr(act, "speed", None))
                    pl_careful = _infer_careful(instruction, getattr(pl, "careful", None))
                    goals.append(
                        BodyGoal(
                            kind="place",
                            obj=obj,
                            target=pl.target,
                            arm=arm or (None if allow_auto_arms else ho.arm),
                            receiver=None if allow_auto_arms else (pl.arm or ho.receiver),
                            relation=pl.relation or "in",
                            distance_cm=pl.distance_cm,
                            freedom=obj_freedom,
                            safety=_safety_for_action(safety, pl_careful),
                            speed=pl_speed,
                            careful=pl_careful,
                            keep_holding=bool(getattr(pl, "keep_holding", False)),
                            action_index=i + 2,
                        )
                    )
                    i += 3
                    continue
                if i + 1 < len(actions) and actions[i + 1].object == obj and actions[i + 1].op == "pour":
                    pr = actions[i + 1]
                    pour_all = _infer_pour_all(instruction, getattr(pr, "pour_all", None))
                    pr_speed = _infer_speed(instruction, getattr(pr, "speed", None), getattr(pr, "pour_style", None))
                    pr_careful = _infer_careful(instruction, getattr(pr, "careful", None))
                    keep_holding = _infer_keep_holding(instruction, getattr(pr, "keep_holding", None))
                    pour_vol = float(pr.volume_ml) if pr.volume_ml is not None else recommended_pour_volume_ml(state, instruction)[0]
                    goals.append(
                        BodyGoal(
                            kind="pour",
                            obj=obj or "wine_bottle",
                            target=pr.target or "wine_glass",
                            arm=arm or (None if allow_auto_arms else pr.arm),
                            volume_ml=pour_vol,
                            max_spill_ml=0.1,
                            upright_return=not keep_holding,
                            keep_holding=keep_holding,
                            speed=pr_speed,
                            careful=pr_careful,
                            pour_style=pr_speed,
                            pour_all=pour_all,
                            freedom=PoseFreedom(free_z_rot=True, symmetric_faces=0),
                            safety=_safety_for_action(safety, pr_careful),
                            action_index=i + 1,
                        )
                    )
                    i += 2
                    continue
                if i + 1 < len(actions) and actions[i + 1].object == obj and actions[i + 1].op == "handover":
                    ho = actions[i + 1]
                    ho_speed = _infer_speed(instruction, getattr(ho, "speed", None) or getattr(act, "speed", None))
                    ho_careful = _infer_careful(instruction, getattr(ho, "careful", None))
                    goals.append(
                        BodyGoal(
                            kind="handover",
                            obj=obj,
                            arm=arm or (None if allow_auto_arms else ho.arm),
                            receiver=ho.receiver,
                            freedom=obj_freedom,
                            safety=_safety_for_action(safety, ho_careful),
                            speed=ho_speed,
                            careful=ho_careful,
                            action_index=i + 1,
                        )
                    )
                    i += 2
                    continue
                goals.append(
                    BodyGoal(
                        kind="hold",
                        obj=obj,
                        arm=arm,
                        freedom=obj_freedom,
                        safety=act_safety,
                        speed=act_speed,
                        careful=act_careful,
                        action_index=i,
                    )
                )
                i += 1
                continue

            if act.op == "open":
                goals.append(
                    BodyGoal(
                        kind="release",
                        obj=act.object,
                        arm=None if allow_auto_arms else act.arm,
                        safety=act_safety,
                        speed=act_speed,
                        careful=act_careful,
                        action_index=i,
                    )
                )
                i += 1
                continue

            if act.op == "place":
                goals.append(
                    BodyGoal(
                        kind="place",
                        obj=act.object,
                        target=act.target,
                        arm=None if allow_auto_arms else act.arm,
                        receiver=None if allow_auto_arms else act.arm,
                        relation=act.relation or "in",
                        distance_cm=act.distance_cm,
                        freedom=_freedom_for_object(act.object, objs_map),
                        safety=act_safety,
                        speed=act_speed,
                        careful=act_careful,
                        keep_holding=bool(getattr(act, "keep_holding", False)),
                        action_index=i,
                    )
                )
                i += 1
                continue

            if act.op == "handover":
                goals.append(
                    BodyGoal(
                        kind="handover",
                        obj=act.object,
                        arm=act.arm,
                        receiver=act.receiver,
                        freedom=_freedom_for_object(act.object, objs_map),
                        safety=act_safety,
                        speed=act_speed,
                        careful=act_careful,
                        action_index=i,
                    )
                )
                i += 1
                continue

            i += 1

        return goals

    @classmethod
    def compile_instruction(cls, instruction: str, state: dict) -> tuple[TaskProgram, list[BodyGoal], list[str]] | None:
        """Minimal offline fallback when no AI planner parsed the request."""
        norm = unicodedata.normalize("NFKC", instruction).lower().strip()
        objs = _available_objects(state)
        explicit_arms = set(arm_mentions(instruction))
        arm_hint = arm_mentions(instruction)[0] if len(set(arm_mentions(instruction))) == 1 else None
        assumptions: list[str] = []

        # 1) Pouring / filling intent (including misspelled "grass" for "glass")
        pour_intent = bool(re.search(r"注(?:ぐ|いで|げ)|そそ(?:ぐ|いで)|\bpour\b|\bfill\b", norm))
        if pour_intent or ("wine_bottle" in objs and "wine_glass" in objs and re.search(r"wine|ワイン|ボトル", norm) and re.search(r"glass|grass|グラス", norm)):
            src = "wine_bottle" if "wine_bottle" in objs else next((k for k in objs if "bottle" in k), None)
            dst = "wine_glass" if "wine_glass" in objs else next((k for k in objs if "glass" in k), None)
            if src and dst:
                vol = _extract_volume_ml(norm)
                pour_all = _infer_pour_all(norm)
                pour_style = _infer_speed(norm)
                keep_holding = _infer_keep_holding(norm)
                if vol is None:
                    vol, pour_reason = recommended_pour_volume_ml(state, norm)
                    assumptions.append(pour_reason)
                else:
                    from backend.app.simulation.genesis_backend.wine import GLASS_RIM_CAPACITY_ML
                    fluid = state.get("fluid") or {}
                    glass_cap = float(fluid.get("glass_capacity_ml") or GLASS_RIM_CAPACITY_ML)
                    glass_ml = float(fluid.get("glass_ml", 0.0) or 0.0)
                    bottle_ml = fluid.get("bottle_ml")
                    min_res = 0.5 if pour_all else 1.0
                    if vol < 2.0 or vol > 130.0 or glass_ml + vol > glass_cap:
                        return None
                    if bottle_ml is not None and vol + min_res > float(bottle_ml):
                        return None
                if _has_strict_spill_request(norm):
                    assumptions.append("Clean/no-spill phrasing enforces closed-loop max_spill <= 0.1 mL")
                if "grass" in norm and "glass" not in norm:
                    assumptions.append("Normalized 'grass' to observed scene vessel 'wine_glass'")
                prog = TaskProgram(
                    actions=[TaskAction(
                        op="pour",
                        object=src,
                        target=dst,
                        arm=arm_hint,
                        volume_ml=vol,
                        pour_style=pour_style,
                        keep_holding=keep_holding if keep_holding else None,
                        pour_all=pour_all if pour_all else None,
                    )],
                    assumptions=assumptions,
                )
                goals = cls.goals_from_program(prog, state, instruction=instruction, explicit_arms=explicit_arms)
                return prog, goals, assumptions

        # 2) Multi-object / single-object placement phrasing fallback
        clauses = [c.strip() for c in re.split(r"[、,\n]|それから|そして|\bthen\b", norm) if c.strip()]
        actions: list[TaskAction] = []
        zone_map = {t["id"]: t["id"] for t in (state.get("targets") or []) if "id" in t}
        for clause in clauses:
            obj = None
            if "red_cube" in objs and re.search(r"\bred\b|赤", clause):
                obj = "red_cube"
            elif "blue_cube" in objs and re.search(r"\bblue\b|青", clause):
                if not re.search(r"blue[ _]*(?:zone|target)|青(?:い|の)?(?:ゾーン|エリア)", clause) or re.search(r"青(?:を|は)|blue(?:_cube)?\s+(?:in|to|on)", clause):
                    obj = "blue_cube"
            if obj is None:
                continue
            target = None
            if "blue_zone" in zone_map and re.search(r"blue[ _]*(?:zone|target)|青(?:い|の)?(?:ゾーン|エリア|に|へ)", clause):
                target = "blue_zone"
            elif "green_zone" in zone_map and re.search(r"green[ _]*(?:zone|target)|緑(?:の|色の)?(?:ゾーン|エリア|に|へ)", clause):
                target = "green_zone"
            if target:
                dist = motion_distance_cm(clause)
                actions.append(TaskAction(op="place", object=obj, target=target, arm=arm_hint, distance_cm=dist))
        if actions:
            prog = TaskProgram(actions=actions, assumptions=assumptions)
            goals = cls.goals_from_program(prog, state, instruction=instruction, explicit_arms=explicit_arms)
            return prog, goals, assumptions

        # 3) Explicit home / initial posture return request
        if re.fullmatch(
            r"(?:(?:両|[左右]の?)(?:手|腕|アーム)|(?:手|腕|アーム))?(?:を|は)?\s*"
            r"(?:(?:初期姿勢|初期位置|ホーム|元の?(?:姿勢|位置)|home)(?:に|へ)?\s*)?"
            r"(?:戻(?:って|して|す|る)|帰(?:って|る))(?:ください|下さい|お願い(?:します)?)?[。.!！\s]*"
            r"|(?:初期姿勢|初期位置|ホーム|\b(?:return|go)\s+home\b|\bhome\b)[。.!！\s]*",
            norm,
            re.I,
        ):
            prog = TaskProgram(actions=[TaskAction(op="home", arm=arm_hint)], assumptions=assumptions)
            goals = cls.goals_from_program(prog, state, instruction=instruction, explicit_arms=explicit_arms)
            return prog, goals, assumptions
        return None

    @staticmethod
    def serialize_goals(goals: list[BodyGoal]) -> list[dict]:
        return [
            {
                "kind": g.kind,
                "obj": g.obj,
                "target": g.target,
                "arm": g.arm,
                "receiver": g.receiver,
                "relation": g.relation,
                "distance_cm": g.distance_cm,
                "volume_ml": g.volume_ml,
                "max_spill_ml": g.max_spill_ml,
                "direction": g.direction,
                "upright_return": g.upright_return,
                "speed": g.speed,
                "careful": g.careful,
                "keep_holding": g.keep_holding,
                "pour_style": g.pour_style,
                "pour_all": g.pour_all,
                "action_index": g.action_index,
                "freedom": {
                    "free_z_rot": g.freedom.free_z_rot,
                    "symmetric_faces": g.freedom.symmetric_faces,
                    "upright_only": g.freedom.upright_only,
                    "allowed_tilt_deg": list(g.freedom.allowed_tilt_deg),
                },
                "safety": {
                    "min_obstacle_clearance_m": g.safety.min_obstacle_clearance_m,
                    "target_body_clearance_m": g.safety.target_body_clearance_m,
                    "joint_limit_margin_rad": g.safety.joint_limit_margin_rad,
                    "preserve_stationary": g.safety.preserve_stationary,
                    "max_disturbance_m": g.safety.max_disturbance_m,
                    "careful": g.safety.careful,
                },
            }
            for g in goals
        ]

    @staticmethod
    def deserialize_goals(specs: list[dict]) -> list[BodyGoal]:
        out: list[BodyGoal] = []
        for s in specs:
            f = s.get("freedom") or {}
            sf = s.get("safety") or {}
            tilt = f.get("allowed_tilt_deg") or [0.0, 0.0]
            out.append(
                BodyGoal(
                    kind=s["kind"],
                    obj=s.get("obj"),
                    target=s.get("target"),
                    arm=s.get("arm"),
                    receiver=s.get("receiver"),
                    relation=s.get("relation") or "in",
                    distance_cm=s.get("distance_cm"),
                    volume_ml=float(s.get("volume_ml", 20.0)),
                    max_spill_ml=float(s.get("max_spill_ml", 0.1)),
                    direction=s.get("direction"),
                    upright_return=bool(s.get("upright_return", True)),
                    speed=s.get("speed") or s.get("pour_style") or "normal",
                    careful=bool(s.get("careful", sf.get("careful", False))),
                    keep_holding=bool(s.get("keep_holding", False)),
                    pour_style=s.get("pour_style") or s.get("speed") or "normal",
                    pour_all=bool(s.get("pour_all", False)),
                    action_index=s.get("action_index"),
                    freedom=PoseFreedom(
                        free_z_rot=bool(f.get("free_z_rot", False)),
                        symmetric_faces=int(f.get("symmetric_faces", 1)),
                        upright_only=bool(f.get("upright_only", True)),
                        allowed_tilt_deg=(float(tilt[0]), float(tilt[1])),
                    ),
                    safety=SafetyConstraints(
                        min_obstacle_clearance_m=float(sf.get("min_obstacle_clearance_m", 0.020)),
                        target_body_clearance_m=float(sf.get("target_body_clearance_m", 0.003)),
                        joint_limit_margin_rad=float(sf.get("joint_limit_margin_rad", 0.05)),
                        preserve_stationary=bool(sf.get("preserve_stationary", True)),
                        max_disturbance_m=float(sf.get("max_disturbance_m", 0.005)),
                        careful=bool(sf.get("careful", s.get("careful", False))),
                    ),
                )
            )
        return out

    @classmethod
    def build_agent_plan(
        cls,
        instruction: str,
        program: TaskProgram,
        state: dict,
        goals: list[BodyGoal],
        *,
        base_plan: AgentPlan | None = None,
        assumptions: list[str] | None = None,
    ) -> AgentPlan:
        """Build a TaskContract-compatible AgentPlan backed by Brain goals."""
        steps: list[PlanStep] = []
        checks: list[dict] = []
        allowed_motion: set[str] = set()

        for idx, goal in enumerate(goals):
            act_idx = goal.action_index if goal.action_index is not None else idx
            if goal.kind == "place":
                arm = goal.receiver or goal.arm or _choose_default_arm(goal.obj or "", state)
                rel = None if goal.relation == "in" else goal.relation
                steps.append(
                    PlanStep(
                        skill="move_to_target",
                        arm=arm,
                        object=goal.obj,
                        target=goal.target,
                        relation=rel,
                        distance_cm=goal.distance_cm,
                        action_index=act_idx,
                    )
                )
                if goal.keep_holding:
                    checks.append({"type": "holding", "object": goal.obj, "arm": arm})
                elif rel is not None:
                    checks.append(
                        {
                            "type": "relative_placement",
                            "object": goal.obj,
                            "target": goal.target,
                            "relation": rel,
                            "distance_cm": goal.distance_cm,
                            "arm": arm,
                        }
                    )
                else:
                    checks.append({"type": "placement", "object": goal.obj, "target": goal.target})
                if goal.obj:
                    allowed_motion.add(goal.obj)
            elif goal.kind == "pour":
                arm = goal.arm or _choose_default_arm(goal.obj or "wine_bottle", state)
                steps.append(
                    PlanStep(
                        skill="pour_liquid",
                        arm=arm,
                        object=goal.obj or "wine_bottle",
                        target=goal.target or "wine_glass",
                        volume_ml=goal.volume_ml,
                        action_index=act_idx,
                    )
                )
                checks.append(
                    {
                        "type": "pour",
                        "object": goal.obj or "wine_bottle",
                        "target": goal.target or "wine_glass",
                        "volume_ml": float(goal.volume_ml),
                        "action_index": act_idx,
                        "upright_return": bool(goal.upright_return),
                        "arm": arm,
                    }
                )
                allowed_motion.add(goal.obj or "wine_bottle")
                allowed_motion.add(goal.target or "wine_glass")
            elif goal.kind == "move_relative":
                arm = goal.arm or _choose_default_arm(goal.obj or "", state)
                steps.append(
                    PlanStep(
                        skill="move_relative",
                        arm=arm,
                        object=goal.obj,
                        direction=goal.direction,
                        distance_cm=goal.distance_cm,
                        action_index=act_idx,
                    )
                )
                checks.append(
                    {
                        "type": "move",
                        "arm": arm,
                        "direction": goal.direction,
                        "distance_cm": goal.distance_cm,
                    }
                )
                if goal.obj:
                    allowed_motion.add(goal.obj)
            elif goal.kind == "approach":
                arm = goal.arm or _choose_default_arm(goal.obj or "", state)
                steps.append(
                    PlanStep(
                        skill="approach_object",
                        arm=arm,
                        object=goal.obj,
                        action_index=act_idx,
                    )
                )
                checks.append({"type": "approach", "object": goal.obj, "arm": arm})
            elif goal.kind == "handover":
                arm = goal.arm or _choose_default_arm(goal.obj or "", state)
                rec = goal.receiver or ("right" if arm == "left" else "left")
                steps.append(
                    PlanStep(
                        skill="handover_object",
                        arm=arm,
                        receiver=rec,
                        object=goal.obj,
                        action_index=act_idx,
                    )
                )
                checks.append({"type": "holding", "object": goal.obj, "arm": rec})
                if goal.obj:
                    allowed_motion.add(goal.obj)
            elif goal.kind == "hold":
                arm = goal.arm or _choose_default_arm(goal.obj or "", state)
                steps.append(
                    PlanStep(
                        skill="grasp_object",
                        arm=arm,
                        object=goal.obj,
                        action_index=act_idx,
                    )
                )
                checks.append({"type": "holding", "object": goal.obj, "arm": arm})
                if goal.obj:
                    allowed_motion.add(goal.obj)
            elif goal.kind == "release":
                arm = goal.arm or _choose_default_arm(goal.obj or "", state)
                steps.append(
                    PlanStep(
                        skill="release_object",
                        arm=arm,
                        object=goal.obj,
                        action_index=act_idx,
                    )
                )
                if goal.obj:
                    checks.append({"type": "released", "object": goal.obj})
                    allowed_motion.add(goal.obj)
            elif goal.kind == "safe_retreat":
                steps.append(PlanStep(skill="park_empty_arm", arm=goal.arm or "left", action_index=act_idx))

        # Deduplicate final-state checks per object so a later place/handover/release supersedes an earlier hold.
        _FINAL_STATE_TYPES = {"placement", "relative_placement", "holding", "released"}
        last_final_idx: dict[str, int] = {}
        for idx_c, chk in enumerate(checks):
            if chk.get("type") in _FINAL_STATE_TYPES and chk.get("object"):
                last_final_idx[chk["object"]] = idx_c
        checks = [
            chk
            for idx_c, chk in enumerate(checks)
            if not (chk.get("type") in _FINAL_STATE_TYPES and chk.get("object") and last_final_idx.get(chk["object"]) != idx_c)
        ]

        for kept in (program.keep_in_place or []):
            obj_info = _available_objects(state).get(kept)
            if obj_info and obj_info.get("position") is not None:
                checks.append({"type": "preserved", "object": kept, "position": list(obj_info["position"])})

        goal_type = (
            "pour"
            if any(g.kind == "pour" for g in goals)
            else ("place_in_zone" if len(checks) == 1 and checks[0].get("type") == "placement" else "composite")
        )
        goal_dict: dict = {
            "type": goal_type,
            "checks": checks,
            "allowed_object_motion": sorted(allowed_motion),
        }
        if len(checks) == 1 and checks[0].get("type") == "placement":
            goal_dict["object"] = checks[0]["object"]
            goal_dict["target"] = checks[0]["target"]

        goal_specs = cls.serialize_goals(goals)
        plan = AgentPlan(
            goal=goal_dict,
            arm=steps[0].arm if steps else "left",
            steps=steps,
            provider=getattr(base_plan, "provider", "brain_body_prototype"),
            model=getattr(base_plan, "model", None),
            program=program.model_dump() if program.actions else None,
            goal_program=program.model_dump() if program.goals else None,
            assumptions=list(assumptions or getattr(base_plan, "assumptions", None) or []),
            planning_evidence={
                **((getattr(base_plan, "planning_evidence", None) or {})),
                "body_architecture": True,
                "body_goal_specs": goal_specs,
                "body_goals": [
                    {
                        "kind": g.kind,
                        "obj": g.obj,
                        "target": g.target,
                        "arm": g.arm,
                        "receiver": g.receiver,
                        "relation": g.relation,
                        "volume_ml": g.volume_ml if g.kind == "pour" else None,
                        "free_z_rot": g.freedom.free_z_rot,
                    }
                    for g in goals
                ],
            },
        )
        return plan
