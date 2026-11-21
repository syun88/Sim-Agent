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

BODY_SUPPORTED_OPS = frozenset({"pick", "place", "handover", "open", "pour", "home"})


_ACTION_VERB_RE = re.compile(
    r"置(?:い|け|く)|拾(?:っ|え|う)|掴(?:ん|め|む)|持(?:っ|て|つ)|取(?:っ|れ|る)|"
    r"渡(?:し|せ|す)|放(?:し|せ|す)|離(?:し|せ|す)|積(?:ん|め|む)|乗(?:せ|せる)|重ね|"
    r"注(?:い|げ|ぐ)|そそ(?:い|ぐ)|戻(?:っ|し|す|る)|帰(?:っ|る)|投げ|"
    r"\b(?:put|place|move|pick|grab|grasp|hold|hand|pass|release|drop|stack|pour|fill|throw|toss|return|go\s+home)\b",
    re.I,
)
_STATE_QUERY_RE = re.compile(
    r"今どうなっ|今の状態|状態を教え|状況(?:を教え|は)|何を持っ|手に(?:は)?何|"
    r"どこ(?:にあ|です|だ|\?|？)|位置(?:を教え|は)|"
    r"(?:ワイン|ボトル|グラス).*(?:何\s*ml|残|入っ|量)|(?:残量|どれくらい残)|"
    r"\b(?:what(?:'s|\s+is)\s+(?:the\s+)?(?:current\s+)?(?:state|status)|status\s*\?|"
    r"what\s+are\s+you\s+holding|where\s+is\b|how\s+much\s+(?:wine|liquid))\b",
    re.I,
)
_PRONOUN_RE = re.compile(r"それ|これ|さっきの|その(?:物体|キューブ|ボトル)|\b(?:it|that|that\s+one)\b", re.I)
_OTHER_HAND_RE = re.compile(r"反対の?手|もう片方の?手|逆の?手|別の?手|\b(?:other|opposite)\s+(?:hand|arm)\b", re.I)


def _match_object_in_text(text: str, objs: dict[str, dict], *, exclude: set[str] | None = None) -> str | None:
    skip = exclude or set()
    candidates: list[tuple[int, str]] = []
    patterns = (
        ("red_cube", r"red[ _]*cube|赤い?(?:キューブ|ブロック|箱|やつ)?(?!の?ゾーン)|\bred\b"),
        ("blue_cube", r"blue[ _]*cube|青い?(?:キューブ|ブロック|箱|やつ)|(?!.*(?:blue[ _]*(?:zone|target)|青(?:い|の)?(?:ゾーン|エリア)))(?:\bblue\b|青(?:を|は|が))"),
        ("wine_bottle", r"wine[ _]*bottle|ワインボトル|ボトル|\bbottle\b|ワイン|\bwine\b"),
        ("wine_glass", r"wine[ _]*glass|ワイングラス|グラス|\bglass\b|\bgrass\b"),
    )
    for oid, pat in patterns:
        if oid in objs and oid not in skip:
            m = re.search(pat, text, re.I)
            if m:
                candidates.append((m.start(), oid))
    for oid in objs:
        if oid not in skip and oid.lower() in text:
            candidates.append((text.index(oid.lower()), oid))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0])
    return candidates[0][1]


def _extract_relative_pair(
    clause: str,
    objs: dict[str, dict],
    last_obj: str | None,
) -> tuple[str, str, str] | None:
    """Parse relative/stacking placement in Japanese or English.

    Returns (moving_obj, reference_obj, relation) or None.
    """
    rel_patterns_ja = (
        ("on", r"の?(?:上|うえ)に"),
        ("left_of", r"の?(?:左|ひだり)(?:側|横)?(?:\d+(?:\.\d+)?\s*(?:cm|センチ))?に"),
        ("right_of", r"の?(?:右|みぎ)(?:側|横)?(?:\d+(?:\.\d+)?\s*(?:cm|センチ))?に"),
        ("front_of", r"の?(?:手前|前)(?:側)?(?:\d+(?:\.\d+)?\s*(?:cm|センチ))?に"),
        ("behind", r"の?(?:奥|後ろ|うしろ)(?:側)?(?:\d+(?:\.\d+)?\s*(?:cm|センチ))?に"),
        ("near", r"の?(?:隣|となり|横|よこ|近く|そば)(?:\d+(?:\.\d+)?\s*(?:cm|センチ))?に"),
    )
    for rel, pat in rel_patterns_ja:
        m = re.search(pat, clause)
        if not m:
            continue
        before = clause[: m.start()]
        after = clause[m.end() :]
        # Pattern A: "<obj>を<ref>の上に積んで" -> before has both obj and ref
        if "を" in before:
            left_part, ref_part = before.rsplit("を", 1)
            ref_obj = _match_object_in_text(ref_part, objs)
            mov_obj = _match_object_in_text(left_part, objs, exclude={ref_obj} if ref_obj else set())
            if mov_obj is None and _PRONOUN_RE.search(left_part) and last_obj in objs and last_obj != ref_obj:
                mov_obj = last_obj
            if mov_obj and ref_obj and mov_obj != ref_obj:
                return mov_obj, ref_obj, rel
        # Pattern B: "<ref>の上に<obj>を乗せて" -> ref in before, obj in after
        ref_obj = _match_object_in_text(before, objs)
        mov_obj = _match_object_in_text(after, objs, exclude={ref_obj} if ref_obj else set())
        if mov_obj is None and _PRONOUN_RE.search(after) and last_obj in objs and last_obj != ref_obj:
            mov_obj = last_obj
        if mov_obj and ref_obj and mov_obj != ref_obj:
            return mov_obj, ref_obj, rel

    rel_patterns_en = (
        ("on", r"\b(?:on\s+top\s+of|onto|on)\b"),
        ("left_of", r"\b(?:to\s+the\s+)?left\s+of\b"),
        ("right_of", r"\b(?:to\s+the\s+)?right\s+of\b"),
        ("front_of", r"\b(?:in\s+)?front\s+of\b"),
        ("behind", r"\bbehind\b"),
        ("near", r"\b(?:next\s+to|beside|near)\b"),
    )
    for rel, pat in rel_patterns_en:
        m = re.search(pat, clause, re.I)
        if not m:
            continue
        before = clause[: m.start()]
        after = clause[m.end() :]
        ref_obj = _match_object_in_text(after, objs)
        mov_obj = _match_object_in_text(before, objs, exclude={ref_obj} if ref_obj else set())
        if mov_obj is None and _PRONOUN_RE.search(before) and last_obj in objs and last_obj != ref_obj:
            mov_obj = last_obj
        if mov_obj and ref_obj and mov_obj != ref_obj:
            return mov_obj, ref_obj, rel
    return None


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
        while i < len(actions):
            act = actions[i]
            if act.op == "home":
                goals.append(
                    BodyGoal(
                        kind="safe_retreat",
                        arm=None if allow_auto_arms else act.arm,
                        safety=safety,
                        action_index=i,
                    )
                )
                i += 1
                continue

            if act.op == "pour":
                pour_vol = float(act.volume_ml) if act.volume_ml is not None else recommended_pour_volume_ml(state, instruction)[0]
                goals.append(
                    BodyGoal(
                        kind="pour",
                        obj=act.object or "wine_bottle",
                        target=act.target or "wine_glass",
                        arm=None if allow_auto_arms else act.arm,
                        volume_ml=pour_vol,
                        max_spill_ml=0.1,
                        upright_return=True,
                        freedom=PoseFreedom(free_z_rot=True, symmetric_faces=0),
                        safety=SafetyConstraints(
                            min_obstacle_clearance_m=0.020,
                            target_body_clearance_m=0.003,
                            joint_limit_margin_rad=0.02,
                            preserve_stationary=True,
                            max_disturbance_m=0.005,
                        ),
                        action_index=i,
                    )
                )
                i += 1
                continue

            if act.op == "pick":
                obj = act.object
                arm = None if allow_auto_arms else act.arm
                # Collapse [pick(obj), (handover(obj)?), place(obj, target)] -> single semantic place goal
                if i + 1 < len(actions) and actions[i + 1].object == obj and actions[i + 1].op == "place":
                    nxt = actions[i + 1]
                    goals.append(
                        BodyGoal(
                            kind="place",
                            obj=obj,
                            target=nxt.target,
                            arm=arm,
                            receiver=None if allow_auto_arms else nxt.arm,
                            relation=nxt.relation or "in",
                            distance_cm=nxt.distance_cm,
                            freedom=PoseFreedom(free_z_rot=True, symmetric_faces=4),
                            safety=safety,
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
                    goals.append(
                        BodyGoal(
                            kind="place",
                            obj=obj,
                            target=pl.target,
                            arm=arm or (None if allow_auto_arms else ho.arm),
                            receiver=None if allow_auto_arms else (pl.arm or ho.receiver),
                            relation=pl.relation or "in",
                            distance_cm=pl.distance_cm,
                            freedom=PoseFreedom(free_z_rot=True, symmetric_faces=4),
                            safety=safety,
                            action_index=i + 2,
                        )
                    )
                    i += 3
                    continue
                if i + 1 < len(actions) and actions[i + 1].object == obj and actions[i + 1].op == "pour":
                    pr = actions[i + 1]
                    pour_vol = float(pr.volume_ml) if pr.volume_ml is not None else recommended_pour_volume_ml(state, instruction)[0]
                    goals.append(
                        BodyGoal(
                            kind="pour",
                            obj=obj or "wine_bottle",
                            target=pr.target or "wine_glass",
                            arm=arm or (None if allow_auto_arms else pr.arm),
                            volume_ml=pour_vol,
                            max_spill_ml=0.1,
                            upright_return=True,
                            freedom=PoseFreedom(free_z_rot=True, symmetric_faces=0),
                            safety=safety,
                            action_index=i + 1,
                        )
                    )
                    i += 2
                    continue
                if i + 1 < len(actions) and actions[i + 1].object == obj and actions[i + 1].op == "handover":
                    ho = actions[i + 1]
                    goals.append(
                        BodyGoal(
                            kind="handover",
                            obj=obj,
                            arm=arm or (None if allow_auto_arms else ho.arm),
                            receiver=ho.receiver,
                            freedom=PoseFreedom(free_z_rot=True, symmetric_faces=4),
                            safety=safety,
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
                        freedom=PoseFreedom(free_z_rot=True, symmetric_faces=4),
                        safety=safety,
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
                        safety=safety,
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
                        freedom=PoseFreedom(free_z_rot=True, symmetric_faces=4),
                        safety=safety,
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
                        freedom=PoseFreedom(free_z_rot=True, symmetric_faces=4),
                        safety=safety,
                        action_index=i,
                    )
                )
                i += 1
                continue

            i += 1

        return goals

    @classmethod
    def answer_state_query(cls, instruction: str, state: dict) -> dict | None:
        """Answer a pure observation/status question strictly from live Genesis world state.

        Never matches action requests or greetings (e.g. 'こんにちは').
        """
        norm = unicodedata.normalize("NFKC", instruction).strip()
        if not norm or _ACTION_VERB_RE.search(norm) or not _STATE_QUERY_RE.search(norm):
            return None
        holds = observed_holds(state)
        objs = state.get("objects") or []
        fluid = state.get("fluid")
        supports = state.get("support_relations") or []
        is_english = bool(re.search(r"[a-zA-Z]{4,}", norm)) and not bool(re.search(r"[ぁ-んァ-ヶ一-龯]", norm))

        if is_english:
            parts = [
                f"Hands: left={holds.get('left') or 'empty'}, right={holds.get('right') or 'empty'}."
            ]
            for o in objs:
                pos = o.get("position")
                if pos is not None:
                    coords = ", ".join(f"{float(v):.3f}" for v in pos)
                    parts.append(f"{o['id']}: ({coords}) m")
            if fluid:
                parts.append(
                    f"Fluid: bottle={float(fluid.get('bottle_ml', 0.0)):.2f} mL, "
                    f"glass={float(fluid.get('glass_ml', 0.0)):.2f} mL, "
                    f"spilled={float(fluid.get('spilled_ml', 0.0)):.2f} mL, "
                    f"in_flight={float(fluid.get('in_flight_ml', 0.0)):.2f} mL."
                )
            answer = " ".join(parts)
        else:
            parts = [
                f"把持状態: 左手={holds.get('left') or '空'} / 右手={holds.get('right') or '空'}"
            ]
            for o in objs:
                pos = o.get("position")
                if pos is not None:
                    coords = ", ".join(f"{float(v):.3f}" for v in pos)
                    parts.append(f"{o['id']}: ({coords}) m")
            if supports:
                rel_txt = ", ".join(f"{s.get('upper')} on {s.get('lower')}" for s in supports if s.get("upper") and s.get("lower"))
                if rel_txt:
                    parts.append(f"支持関係: {rel_txt}")
            if fluid:
                parts.append(
                    f"流体: ボトル {float(fluid.get('bottle_ml', 0.0)):.2f} mL / "
                    f"グラス {float(fluid.get('glass_ml', 0.0)):.2f} mL / "
                    f"こぼれ {float(fluid.get('spilled_ml', 0.0)):.2f} mL / "
                    f"空中 {float(fluid.get('in_flight_ml', 0.0)):.2f} mL"
                )
            answer = " / ".join(parts)

        return {
            "answer": answer,
            "observed": {
                "holds": holds,
                "objects": [{k: o.get(k) for k in ("id", "position", "held_by")} for o in objs],
                "support_relations": supports,
                **({"fluid": fluid} if fluid else {}),
            },
        }

    @classmethod
    def compile_instruction(cls, instruction: str, state: dict) -> tuple[TaskProgram, list[BodyGoal], list[str]] | None:
        """Synthesize declarative goals & TaskProgram directly for unfamiliar natural phrasing.

        Supports single- and multi-clause Japanese/English requests including:
        - Pouring (`"wineをgrassにこぼさずにきれいに注ぐ"`, `"ワインを少し注いで"`, `"20ml注いで"`)
        - Zone placement, stacking (`"青を赤の上に積んで"`), relative placement (`"赤を青の左に置いて"`)
        - Direct pick/hold, handover (`"それを右手に渡して"`, `"反対の手に渡して"`), release (`"放して"`)
        - Multi-turn pronouns (`"それ"`, `"it"`) grounded via observed holds and `state["discourse"]`
        - Mixed-scene compound instructions and explicit home return
        """
        norm = unicodedata.normalize("NFKC", instruction).lower().strip()
        objs = _available_objects(state)
        zone_map = {t["id"]: t["id"] for t in (state.get("targets") or []) if "id" in t}
        holds = observed_holds(state)
        discourse = state.get("discourse") or {}
        held_pairs = [(side, oid) for side, oid in holds.items() if oid]
        last_obj: str | None = held_pairs[0][1] if len(held_pairs) == 1 else discourse.get("last_object")
        last_arm: str | None = held_pairs[0][0] if len(held_pairs) == 1 else discourse.get("last_arm")
        explicit_arms = set(arm_mentions(instruction))
        assumptions: list[str] = []

        clauses = [
            c.strip()
            for c in re.split(r"[、,\n]|それから|そして|その後|ついでに|\band\s+then\b|\bthen\b", norm)
            if c.strip()
        ]
        if not clauses:
            return None

        actions: list[TaskAction] = []
        for clause in clauses:
            clause_arms = arm_mentions(clause)
            clause_arm = clause_arms[0] if len(set(clause_arms)) == 1 else None

            # 1) Pouring / filling intent (including misspelled "grass" for "glass")
            pour_intent = bool(re.search(r"注(?:ぐ|いで|げ)|そそ(?:ぐ|いで)|\bpour\b|\bfill\b", clause))
            wine_mention = bool(re.search(r"wine|ワイン|ボトル", clause)) and bool(re.search(r"glass|grass|グラス", clause))
            if pour_intent or ("wine_bottle" in objs and "wine_glass" in objs and wine_mention):
                src = "wine_bottle" if "wine_bottle" in objs else next((k for k in objs if "bottle" in k), None)
                dst = "wine_glass" if "wine_glass" in objs else next((k for k in objs if "glass" in k), None)
                if not (src and dst):
                    return None
                vol = _extract_volume_ml(clause)
                if vol is None:
                    vol, pour_reason = recommended_pour_volume_ml(state, clause)
                    assumptions.append(pour_reason)
                else:
                    from backend.app.simulation.genesis_backend.wine import GLASS_RIM_CAPACITY_ML
                    fluid = state.get("fluid") or {}
                    glass_cap = float(fluid.get("glass_capacity_ml") or GLASS_RIM_CAPACITY_ML)
                    glass_ml = float(fluid.get("glass_ml", 0.0) or 0.0)
                    bottle_ml = fluid.get("bottle_ml")
                    if vol < 5.0 or vol > 130.0 or glass_ml + vol > glass_cap:
                        return None
                    if bottle_ml is not None and vol + 2.0 > float(bottle_ml):
                        return None
                if _has_strict_spill_request(clause):
                    assumptions.append("Clean/no-spill phrasing enforces closed-loop max_spill <= 0.1 mL")
                if "grass" in clause and "glass" not in clause:
                    assumptions.append("Normalized 'grass' to observed scene vessel 'wine_glass'")
                actions.append(TaskAction(op="pour", object=src, target=dst, arm=clause_arm, volume_ml=vol))
                last_obj = src
                if clause_arm:
                    last_arm = clause_arm
                continue

            # 2) Explicit home / initial posture return
            if re.fullmatch(
                r"(?:(?:両|[左右]の?)(?:手|腕|アーム)|(?:手|腕|アーム))?(?:を|は)?\s*"
                r"(?:(?:初期姿勢|初期位置|ホーム|元の?(?:姿勢|位置)|home)(?:に|へ)?\s*)?"
                r"(?:戻(?:って|して|す|る)|帰(?:って|る))(?:ください|下さい|お願い(?:します)?)?[。.!！\s]*"
                r"|(?:初期姿勢|初期位置|ホーム|\b(?:return|go)\s+home\b|\bhome\b)[。.!！\s]*",
                clause,
                re.I,
            ):
                actions.append(TaskAction(op="home", arm=clause_arm))
                continue

            # 3) Release / drop held object
            if re.search(r"放(?:し|せ|す)|離(?:し|せ|す)|手を開(?:い|け)|\brelease\b|\bdrop\b|\blet\s+go\b", clause, re.I):
                obj = _match_object_in_text(clause, objs)
                if obj is None and (last_obj in objs or held_pairs):
                    obj = last_obj if last_obj in objs else held_pairs[0][1]
                if obj is not None:
                    actions.append(TaskAction(op="open", object=obj, arm=clause_arm))
                    last_obj = obj
                    continue

            # 4) Handover to specified or opposite hand
            if re.search(r"渡(?:し|せ|す)|わたし|\bhand(?:\s+it)?\s*over\b|\bhand\b.*\bto\b|\bpass\b.*\bto\b|\bhandover\b", clause, re.I):
                obj = _match_object_in_text(clause, objs)
                if obj is None and last_obj in objs:
                    obj = last_obj
                if obj is not None:
                    giver = None
                    receiver = None
                    if len(clause_arms) >= 2 and clause_arms[0] != clause_arms[-1]:
                        giver, receiver = clause_arms[0], clause_arms[-1]
                    elif len(clause_arms) == 1:
                        receiver = clause_arms[0]
                    elif _OTHER_HAND_RE.search(clause):
                        cur_holder = next((s for s, o in holds.items() if o == obj), None) or last_arm or _choose_default_arm(obj, state)
                        giver = cur_holder
                        receiver = "right" if cur_holder == "left" else "left"
                    if receiver is not None:
                        actions.append(TaskAction(op="handover", object=obj, arm=giver, receiver=receiver))
                        last_obj = obj
                        last_arm = receiver
                        continue

            # 5) Stacking or relative placement between two objects
            rel_match = _extract_relative_pair(clause, objs, last_obj)
            if rel_match is not None:
                mov_obj, ref_obj, rel = rel_match
                dist = motion_distance_cm(clause)
                actions.append(
                    TaskAction(op="place", object=mov_obj, target=ref_obj, arm=clause_arm, relation=rel, distance_cm=dist)
                )
                last_obj = mov_obj
                if clause_arm:
                    last_arm = clause_arm
                continue

            # 6) Zone placement
            target = None
            if "blue_zone" in zone_map and re.search(r"blue[ _]*(?:zone|target)|青(?:い|の)?(?:ゾーン|エリア|に|へ)", clause):
                target = "blue_zone"
            elif "green_zone" in zone_map and re.search(r"green[ _]*(?:zone|target)|緑(?:の|色の)?(?:ゾーン|エリア|に|へ)", clause):
                target = "green_zone"
            if target:
                obj = _match_object_in_text(clause, objs)
                if obj is None and (_PRONOUN_RE.search(clause) or (last_obj in objs and not re.search(r"キューブ|cube|ボトル|bottle", clause))):
                    obj = last_obj if last_obj in objs else None
                if obj is not None:
                    dist = motion_distance_cm(clause)
                    actions.append(TaskAction(op="place", object=obj, target=target, arm=clause_arm, distance_cm=dist))
                    last_obj = obj
                    if clause_arm:
                        last_arm = clause_arm
                    continue

            # 7) Direct pick / hold
            if re.search(r"拾(?:っ|え|う)|掴(?:ん|め|む)|持(?:っ|て|つ)|取(?:っ|れ|る)|\b(?:pick\s*up|pick|grab|grasp|hold)\b", clause, re.I):
                obj = _match_object_in_text(clause, objs)
                if obj is None and _PRONOUN_RE.search(clause) and last_obj in objs:
                    obj = last_obj
                if obj is not None:
                    actions.append(TaskAction(op="pick", object=obj, arm=clause_arm))
                    last_obj = obj
                    if clause_arm:
                        last_arm = clause_arm
                    continue

            # An unrecognized clause means we should not silently drop part of the user's request.
            return None

        if actions:
            prog = TaskProgram(actions=actions, assumptions=assumptions)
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
                if rel is not None:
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
                    }
                )
                allowed_motion.add(goal.obj or "wine_bottle")
                allowed_motion.add(goal.target or "wine_glass")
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
