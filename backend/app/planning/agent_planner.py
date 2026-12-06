from __future__ import annotations

import json
import os
import re
import time
import unicodedata
import numpy as np

from backend.app.models.schemas import AgentPlan
from backend.app.planning.language_fallback import VERBS, arm_mentions, motion_distance_cm, named_objects, parse_fallback
from backend.app.planning.references import allowed_category_objects
from backend.app.planning.task_program import ActionProposal, GroundingError, InstructionMeaning, TABLE_TARGETS, TaskProgram, compile_program
from backend.app.planning.spatial_language import validate_instruction_relations, placement_references, preservation_spans, strip_preservation, resolve_relative_pronouns
from backend.app.planning.goal_language import holding_conditions, relative_conditions, unsupported_group_request
from backend.app.planning.language_schema import meaning_schema
from backend.app.planning.preparation import compile_prepared_program
from backend.app.agent.scene_reasoning import SceneReferenceError
from backend.app.planning.grounding import ground
from backend.app.planning.policy_provider import policy_backend_from_env


class PlannerProviderError(Exception):
    def __init__(self, category: str, message: str):
        super().__init__(message)
        self.category = category


def _credential(name: str) -> str:
    value = os.getenv(name, "").strip()
    return "" if value.startswith("replace-") else value


#: What a re-planned continuation must carry over from the plan it continues. A recovery that rebuilds
#: the steps through ``compile_prepared_program`` constructs a fresh ``AgentPlan``, so without this the
#: ledger of a model-planned task reads as "no model was consulted" the moment it recovers - measured
#: 2026-10-25, where the top-level plan of a task the model had planned showed ``model_called=False``
#: while the attempt's own plan showed ``True``. One list, so a new provenance field cannot be
#: half-wired.
PROVENANCE_FIELDS = ('provider', 'model', 'provider_error', 'model_called', 'skipped_because',
                     'capability_mode', 'fallback_verdict', 'model_verdict', 'agree', 'shadow')


#: Words by which a model states that something *happened*, rather than what it decided. An
#: assumption is a recorded choice; an outcome claim is unobserved evidence and is discarded.
_OUTCOME_WORDS = re.compile(r'\b(?:success(?:ful(?:ly)?)?|succeeded|completed?|accomplished|verified|'
                            r'achieved|done|finished)\b|成功|完了|できました|済み', re.I)


def _is_choice_not_outcome(text: str) -> bool:
    """Keep an assumption that records a decision; drop one that claims an observed result."""
    return not _OUTCOME_WORDS.search(text)


#: A requested operation the plan must actually contain, with the words that ask for it. A placement is
#: not a throw and a pour is not a place: substituting one for the other satisfies the compiled goal
#: checks while doing a different task, so the plan is refused instead.
_OBLIGATIONS = (
    ("throw_object", re.compile(r"投げ|放り投げ|ほうり|\bthrow\b|\btoss\b", re.I)),
    ("pour_liquid", re.compile(r"注い|ついで|そそい|\bpour\b", re.I)),
    ("handover_object", re.compile(r"渡し|わたし|\bhand\s*(?:it|over)\b|\bhandover\b", re.I)),
)


def missing_obligations(instruction: str, plan) -> list[str]:
    """Operations the instruction asks for that the compiled plan does not perform."""
    skills = {step.skill for step in plan.steps}
    return [skill for skill, pattern in _OBLIGATIONS if pattern.search(instruction) and skill not in skills]


def grounded_recovery_reason(decision: str, failure: dict, raw_reason: str | None = None) -> str:
    category = failure.get('category') or 'TASK_FAILURE'
    explanations = {
        'resume': f'{category}の後、成立済みの配置・保持を維持し、残りの未完了手順を継続します。',
        'recover_in_place': f'{category}を受け、接触のない空の腕を退避・初期化し、同じ配置から再計画します。',
        'alternate_arm': f'{category}のため、未指定だった把持手をもう一方の利用可能な腕に切り替えて再試行します。',
        'replan': f'{category}の測定値に基づき、新しい動作計画を作成して再試行します。',
        'reset_and_retry': f'{category}により机上での継続が困難なため、シーンを初期化して再試行します。',
    }
    base = explanations.get(decision, f'{category}から復旧します。')
    if raw_reason and isinstance(raw_reason, str):
        cleaned = raw_reason.strip()
        unsupported = ('握力', '力不足', '壊れ', '故障', 'カメラ', '見えない', '滑り落ちた', '重すぎ', 'パワー')
        if not any(w in cleaned for w in unsupported) and len(cleaned) < 100:
            return f"{base} ({cleaned})"
    return base


def compact_scene(state: dict) -> dict:
    """The part of a world state a planner needs: what exists, where it is, what the hands hold, what the
    robot can do. Everything else is evidence for verification, not context for choosing a skill."""
    def r3(values):
        return [round(float(v), 3) for v in (values or [])]

    def _size_mm(obj):
        bounds = obj.get('bounds')
        if bounds is not None and len(bounds) == 2:
            return [round(abs(float(bounds[1][i]) - float(bounds[0][i])) * 1000) for i in range(3)]
        return None

    objects = [{k: value for k, value in {
        'id': obj.get('id'), 'type': obj.get('type'), 'color': obj.get('color'),
        'position': r3(obj.get('position')), 'size_mm': _size_mm(obj),
        'opening_mm': 38 if (obj.get('id') == 'wine_glass' or obj.get('type') == 'glass') else None,
        'graspable': obj.get('graspable', True),
        'held_by': obj.get('held_by') or [], 'admitted_grasp_arm': obj.get('admitted_grasp_arm'),
    }.items() if value is not None} for obj in (state.get('objects') or [])]
    robot = state.get('robot') or {}
    compact = {
        'objects': objects,
        'targets': [{'id': target.get('id'), 'position': r3(target.get('position'))}
                    for target in (state.get('targets') or [])],
        'robot': {'available_arms': robot.get('available_arms'),
                  'held': {side: (robot.get(f'{side}_arm') or {}).get('held_object')
                           for side in ('left', 'right')}},
        'skills': (state.get('capabilities') or {}).get('skills') or [],
        'workspace': {'table_height_m': (state.get('workspace') or {}).get('table_height_m')},
        'grasp_mode': state.get('grasp_mode'),
    }
    for key in ('fluid', 'discourse', 'support_relations'):
        if state.get(key):
            compact[key] = state[key]
    return {key: value for key, value in compact.items() if value not in (None, [], {})}


def program_signature(plan) -> list:
    """The physical intentions a compiled program carries, for comparing two of them.

    After compilation: 'pick then hand over' and an auto-acquiring handover are equivalent, and an
    already-held pick may be an explicit no-op, so raw action text cannot be compared directly.
    """
    return [(s.skill, s.object, s.arm, s.receiver, s.target, s.direction, s.distance_cm,
             s.height_cm, s.volume_ml, s.relation, s.joint, s.position_deg,
             s.stroke_cm, s.release_speed_m_s) for s in plan.steps]


class AgentPlanner:
    """Language -> typed intentions -> grounded/validated skills, without fine tuning.

    Both providers use the same task language. Unsupported language is an explicit failure,
    rather than an unrelated default pick-and-place. Provider output never drives motors.
    """

    def __init__(self):
        self.api_key = _credential("AI_AND_API_KEY")
        self.base_url = _credential("AI_AND_BASE_URL")
        self.model = _credential("AI_AND_MODEL")
        self.local_model = os.getenv("OPENARM_OLLAMA_MODEL", "qwen3.5:4b").strip()
        self.local_enabled = os.getenv("OPENARM_LOCAL_PLANNER", "").lower() in {"1", "true", "yes"} and bool(self.local_model)
        self.enabled = bool(self.api_key and self.base_url and self.model) or self.local_enabled
        self.exact_grammar_fast_path = os.getenv("OPENARM_FAST_LANGUAGE", "0").strip() == "1"
        # Capability mode stops the planner from answering out of the deterministic grammar: the model is
        # asked even when the sentence parses, and the rules are demoted to a labelled fallback. Shadow
        # mode asks the model anyway after the deterministic path has answered, and records only.
        self.capability_mode = os.getenv("OPENARM_CAPABILITY_MODE", "0").strip() == "1"
        self.shadow_mode = os.getenv("OPENARM_SHADOW_PLAN", "0").strip() == "1"
        self._repair_feedback: str | None = None
        self._ollama_raw_chatml: bool | None = None
        self._ollama_supports_thinking: bool | None = None
        self._interpret_meaning = False

    def set_local_model(self, model_name: str, *, enable: bool = True) -> None:
        cleaned = (model_name or "").strip()
        if not cleaned:
            return
        if cleaned != self.local_model:
            self.local_model = cleaned
            self._ollama_raw_chatml = None
            self._ollama_supports_thinking = None
        if enable:
            self.local_enabled = True
            self.enabled = True
            if os.getenv("OPENARM_CAPABILITY_MODE", "").strip() != "0":
                self.capability_mode = True

    @property
    def configured_provider(self) -> str:
        if self.api_key and self.base_url and self.model:
            return "ai&"
        return "local_ollama" if self.local_enabled else "deterministic_fallback"

    def _extract_json(self, text: str) -> dict:
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
        match = re.search(r"\{.*\}", text, re.S)
        if not match:
            raise PlannerProviderError("PROVIDER_ERROR", "No JSON object in response")
        return json.loads(match.group())

    def _ai_plan(self, instruction: str, state: dict, memory: list[dict]) -> dict:
        # What exists is read from the scene, with the catalog as the vocabulary: a new object needs a
        # catalog entry, not another sentence in this prompt.
        from backend.app.planning import catalog as scene_catalog
        vocabulary = scene_catalog.load()
        observed = [item.get('id') for item in (state or {}).get('objects', []) if item.get('id')]
        if not observed:
            observed = [entry.id for entry in vocabulary.objects]
        # Same wording the model has always been given (absent objects stay qualified as "when present"), but
        # built from the catalog: adding a cup does not require editing this sentence.
        absent = [entry.id for entry in vocabulary.objects if entry.id not in observed]
        from backend.app.planning import task_templates
        # Only offer a procedure when the instruction hints at one: the prompt for every other request stays
        # byte-identical, which is what keeps the model's established behaviour (and its tests) stable.
        entries = task_templates.load()
        hinted = task_templates.phrase_hint(instruction, entries)
        templates_line = task_templates.prompt_line({name: entries[name] for name in hinted}) if hinted else ''
        objects = ', '.join(entry.id for entry in vocabulary.objects if entry.id in observed)
        if absent:
            objects += ', and when present ' + ', '.join(absent)
        zones = vocabulary.prompt_zones()
        system = (
            "Translate informal Japanese, English or mixed language into an ordered task program for the robot in world_state. "
            "Return one JSON envelope with mode, items, assumptions and error. Never return separate actions/goals arrays or keep_in_place. "
            "Mode actions: items are ordered TaskAction objects with op. "
            "Mode error: items is empty and error explains why. Preserve EVERY requested task, order, object, hand and destination. "
            "Use mode actions for the complete requested sequence. Preservation is checked independently from source text and physical state. "
            "Emit only the operations this instruction asks for; do not add a handover or a second pick. "
            "To make a cube reach another object (投げて当てて, hit, knock), use op throw with target=<that object>: "
            "throw is the skill that launches the held cube, and target aims it. Never use pour for that. "
            "Operations: pick (grasp and hold), handover (giver arm + receiver), place (put any graspable object on table, "
            "in a zone, or relative to another object), approach, move (direction + distance_cm 1-45), open, close, home, "
            "throw (upward cube toss + height_cm). "
            "Any operation may set optional Body modifiers without computing physics: speed (slow|normal|fast), "
            "careful (true ONLY when the user explicitly asks to be careful/gentle/avoid hitting things), and "
            "keep_holding (true to keep holding after place/pour/move). "
            "A throw that must HIT an object (投げて当てて, ぶつけて) is op throw with target=<that object id>: "
            "the cube is aimed so that it reaches it, and the engine verifies the closest approach. Never "
            "replace an aimed throw by a placement or a drop onto the object - that is a different task and "
            "it is judged differently. "
            "For throw you also design the launch: optional stroke_cm (2-30, how far the arm travels before "
            "release) and release_speed_m_s (0.2-3.0). A free rise of h metres needs about sqrt(2*9.81*h) m/s "
            "at release; short ramp with a long stroke is how to reach it. The skill returns the design and the "
            "measured release speed, so if a throw falls short, raise release_speed_m_s (or stroke_cm) and retry. "
            "pour (wine_bottle into wine_glass, optional volume_ml 2 to 130 or null so Body computes the safe volume from "
            "live fluid state, optional pour_all true when asked to pour everything; use speed/careful/keep_holding as needed). "
            "navigate (drive the mobile base to a known object, stopping at arm's reach from it; only when "
            "capabilities.navigation is true). "
            "For imported robots, read capabilities.skills and detected grippers; never invent an unavailable skill or gripper. "
            "When the user omits a hand, prefer the object's admitted_grasp_arm if present: its spawn approach passed IK. "
            "Operation joint uses joint=<exact URDF joint name>,position_deg=<requested rotary angle>. "
            "Honor negations and preservation: 'do not pass' forbids a handover; 'leave red where it is' is not a placement. "
            "A request to move a cube INTO a zone means place. A request just to pick means hold. "
            f"Use only objects in world_state: {objects}. "
            f"Destinations {zones}, left_side, right_side, center, wine_glass for pour. "
            "For a placement relative to another object, target is that object's ID and relation is one of "
            "on, in, left_of, right_of, front_of, behind, near (works with any observed object including cubes, "
            "wine_glass, or wine_bottle; use relation=in to put an object inside a container/vessel if it physically fits, "
            "and check size_mm vs opening_mm). 'On', 'on top', 'stack', '上に乗せる', "
            "'重ねる' mean place with relation=on. 'In', 'into', 'inside', '中に入れる', '入れて' for a solid object into "
            "a container mean place with relation=in. A support/reference noun is NEVER another pick command. "
            "For 'blue on red', object=blue_cube,target=red_cube,relation=on. "
            "In '左側の赤いキューブの上', left describes red's location; the destination is ON red, not left_side. "
            "World +Y is left, -Y is right, +X is forward. Spatial relations use observed object positions. "
            "The glass is a fixed receiving vessel, not graspable. Throw only cubes, upward; default free-flight rise 3 cm. "
            "Putting wine into a glass means pour liquid, never place the bottle in the glass. When the user omits mL, "
            "choose a clean spill-free volume up to world_state.fluid.glass_remaining_comfortable_ml capped by "
            "bottle_pourable_ml (or a smaller amount if 'little'/'少し' is asked), and explain the choice in assumptions. "
            "Pour automatically returns the bottle upright to its starting table position and releases it; no extra place action is needed for that. "
            "Object 'it' means the last mentioned object; held:left/held:right mean what that hand actually holds. "
            "Optional arm null means current holder or nearer arm. A hand can hold one cube. "
            f"{templates_line}"
            "For handover, arm is the GIVER and receiver is the destination hand. Read hand_occupancy. "
            "If right holds blue and user says give it to left, arm MUST be right, receiver left. Never use the same arm twice. "
            "If another hand takes a held cube, use handover, never a second independent table pick. "
            "If destination is omitted on place, leave target null (the holder's side). "
            "Never invent objects, destinations, geometry, joint angles or successful outcomes. "
            "Return only operations requested in the CURRENT instruction. Do not add a second object's pick, "
            "an extra handover, or a destination absent from it. Resolve each clause independently, in order. "
            "A single place action automatically acquires its object; a handover automatically acquires if needed. "
            "Refuse with mode error ONLY when the requested action is physically unsupported: an object "
            "not in world_state, a skill this robot does not have, or impossible geometry. Never refuse "
            "because the instruction is vague. If objects, hands or destinations are unspecified but the "
            "observed scene admits a sensible interpretation, choose concrete ones from world_state and "
            "record EVERY choice you made in assumptions, one short Japanese line each (which object, "
            "which destination, which hand, and why the scene admits it). 'Tidy up' means place each "
            "graspable cube on a distinct free destination. An assumption on the record is required; a "
            "silent guess is not allowed, and neither is inventing an object that is not observed."
        )
        # Setup diagnostics include many numerical IK candidates. They belong in the
        # evidence API, not the language context where they waste the model budget.
        # A compact scene, not the whole world: the full state is 24,845 characters of bounds,
        # rotations, contacts and IK diagnostics, and a 3B planner answers a plan in under a second when
        # the context is the ids, the positions, the hands and the skills. Measured 2026-10-26: with the
        # full state the same instruction produced a pour for a two-cube throw scene, or nothing at all.
        language_state = compact_scene(state)
        user = {"instruction": instruction, "world_state": language_state, "relevant_experience": memory[-3:]}
        user["literal_spatial_constraints"] = [{"target": item["target"], "relation": item["relation"],
                                                "source": instruction[slice(*item["span"])]}
                                               for item in placement_references(instruction, state)]
        user["leave_in_place"] = [name for _, _, name in preservation_spans(instruction, state)]
        occupancy = {s: state.get("robot", {}).get(f"{s}_arm", {}).get("held_object") for s in ("left", "right")}
        user["hand_occupancy"] = occupancy
        held_objects = {obj for obj in occupancy.values() if obj}
        user["pronoun_it"] = state.get("discourse", {}).get("last_object") or (next(iter(held_objects)) if len(held_objects) == 1 else None)
        schema = ActionProposal.model_json_schema()
        if self._interpret_meaning:
            # Do not put action examples/recipes in this context: a small model
            # otherwise copies two impossible handovers instead of stating the
            # desired ownership. Planning the preparation is the solver's job.
            system = (
                'Read the instruction and identify its meaning, without proposing any robot procedure. '
                'Return interpretation final_state if the user describes how objects should end up, '
                'an arrangement, ownership, or asks to exchange what the hands contain without prescribing steps. '
                'For final_state, express only desired predicates: holding(object,arm), placement(object,target), '
                'relative_placement(object,target,relation,distance_cm optional). Relations on,in,left_of,right_of,front_of,behind,near. '
                'Any graspable object may be placed on, in, or beside any other observed object. '
                'When the user refers to a generic category (e.g. キューブ / a cube) without specifying color, pick one matching observed object and record your choice in assumptions. '
                'On another cube ALWAYS means type relative_placement, target that cube ID and relation on, never placement in a coloured zone. '
                'required_relative_conditions gives literal object/reference bindings: preserve them; a support is not another goal subject. '
                'A request to exchange held cubes means each ends in the opposite hand. Read actual hand_occupancy. '
                'Observed hand_occupancy describes the CURRENT state, never the requested final state. '
                'required_final_holders gives literal bindings from the instruction; preserve them exactly. '
                'Never try to describe temporary steps. The solver can free occupied hands using table buffers. '
                'Use interpretation ordered_actions with empty goals when the user prescribes a temporal sequence, '
                'an explicit manipulation procedure, or asks for a primitive pick, grasp, approach, movement, throw, pour, open, close or joint angle. '
                'A requested final holder is not a prescribed manipulation procedure. Arm belongs only to holding goals, not placement goals. '
                'Do not reduce requested ordered actions to their final states. '
                'keep_in_place lists objects explicitly required to stay where they are. '
                'Return the minimum requested goals. Registered objects are available references, not a list of tasks. '
                'Never add a holding or placement goal for an object the user did not ask to manipulate, EXCEPT when '
                'the user asks for the scene to be arranged, tidied or cleaned: then include each graspable object and '
                'record the choice. '
                'A negative clause adds a constraint, never a positive goal. '
                'Use only registered objects and targets. A reference cube is a target, not another manipulated subject. '
                'An unspecified but feasible outcome is NOT unsupported. If the instruction does not say which objects, '
                'which destinations or which hands, choose concrete ones from objects and targets (for tidying, one '
                'distinct free target per graspable object) and write EVERY choice into assumptions, one short Japanese '
                'line each. Unsupported means the physical action cannot be done by this robot: an unknown object, a '
                'skill it does not have, or impossible geometry - never mere vagueness. '
                'Return JSON matching the supplied schema, no invented object poses or successful outcomes.'
            )
            user = {'instruction': strip_preservation(instruction,state), 'objects': [
                {key: obj[key] for key in ('id', 'type', 'graspable', 'position') if key in obj}
                for obj in state['objects']], 'targets': state['targets'], 'hand_occupancy': occupancy,
                'available_arms': state.get('robot', {}).get('available_arms', ['left', 'right']),
                'discourse': state.get('discourse', {}), 'literal_spatial_constraints': user['literal_spatial_constraints'],
                'leave_in_place': user['leave_in_place']}
            user['coordinate_frame'] = '+Y is left, -Y is right, +X is forward. Object location is not the acting hand.'
            schema = meaning_schema(state)
        user["output_schema"] = schema
        user['required_final_holders'] = holding_conditions(instruction, state)
        user['required_relative_conditions'] = relative_conditions(instruction, state)
        if self._interpret_meaning and user['required_relative_conditions']:
            # Do not offer unrelated coloured zones to a model interpreting an
            # explicitly object-relative request. The compiler still validates IDs.
            user['targets'] = [t for t in state['targets'] if t['id'] in instruction]
        if self._repair_feedback:
            user["previous_validation_error"] = self._repair_feedback
        # A failed attempt is only useful if the next plan differs. The measurements a skill reports (how far
        # it could travel, how fast the object left) are given to the model, and this says what they mean:
        # repeating the same operations would repeat the failure. It states the constraint, not the solution.
        recent = [row for row in (user.get("relevant_experience") or []) if row.get("recent_failure")]
        if recent:
            user["previous_attempt"] = {
                "failure": recent[-1].get("recent_failure"),
                "measurements": recent[-1].get("measured"),
                "hands": recent[-1].get("hands"),
                "failed_values": (recent[-1].get("measured") or {}).get("used"),
                "note": "The previous plan failed with these measurements. Repeating the same operations will "
                        "fail again. Different operations, or preparation before them, are allowed and expected. "
                        "This new plan starts from the observed hands: if an object is not held, include the "
                        "operations that acquire it, and put any preparation BEFORE the operation it enables. "
                        "If failed_values lists a value for a lever, do NOT reuse it: choose a different value "
                        "inside that lever's range.",
                "action_shapes": {"move": {"direction": "up|down|left|right|forward|back", "distance_cm": "1-30",
                                           "object": "omit this for arm motion"},
                                  "home": {"object": "omit"}, "approach": {"object": "<id>"},
                                  "place": {"object": "<id>", "target": "<zone id or cube id>"},
                                  # A throw needs BOTH ids: the cube that leaves the hand and the object it is
                                  # aimed at. Measured 2026-10-27: given only the failure numbers, the model wrote
                                  # {"op":"throw","target":"blue_cube"} and the compiler refused it for a missing
                                  # object - the shape belongs where the model reads it, not only in prose.
                                  "throw": {"object": "<the cube to throw>", "target": "<the object to hit>",
                                            "height_cm": "1-10", "flight_time_s": "0.10-1.00",
                                            "back_off_cm": "0-20"}}}
        messages = [{"role": "system", "content": system}, {"role": "user", "content": json.dumps(user, ensure_ascii=False)}]
        content = self._complete(messages, schema)
        payload = self._extract_json(content)
        # A composite procedure may be requested by name. It is expanded here and then goes through the same
        # grounding, compiler and contract as any other plan: a template cannot widen what the body can do.
        if payload.get('template'):
            from backend.app.planning import task_templates
            templates = task_templates.load()
            chosen = templates.get(payload['template'])
            if chosen is None:
                raise PlannerProviderError('PROVIDER_INVALID_PROGRAM',
                                           f'Unknown template {payload["template"]!r}; known: {sorted(templates)}')
            try:
                expansion = task_templates.expand(chosen, payload.get('slots') or {}, state,
                                                  (state or {}).get('capabilities') or {})
            except task_templates.TemplateError as error:
                raise PlannerProviderError('PROVIDER_INVALID_PROGRAM', str(error)) from None
            payload = expansion['envelope']
        if self._interpret_meaning:
            for goal in payload.get('goals',[]):
                # "on" is a support/contact predicate, not a configurable gap.
                # Some backends ignore decoder bounds and emit a redundant 0.
                if goal.get('type')=='relative_placement' and goal.get('relation')=='on' and goal.get('distance_cm')==0:
                    goal.pop('distance_cm')
            meaning = InstructionMeaning.model_validate(payload)
            if meaning.interpretation == 'ordered_actions':
                return {'needs_actions': True, 'raw': content}
            program = (TaskProgram(error=meaning.error) if meaning.interpretation == 'unsupported' else
                       TaskProgram(goals=meaning.goals, keep_in_place=meaning.keep_in_place))
            return {'payload': program.model_dump(), 'raw': content}
        proposal = ActionProposal.model_validate(payload)
        return {"payload": proposal.task_program().model_dump(), "raw": content}

    def _complete(self, messages, schema, *, timeout=20., max_tokens=1600):
        # Timeouts measured on this host, 2026-10-25, with the local model on the Radeon RX 7800 XT
        # through ROCm: a one-word reply takes 1.8 s cold (including loading 3.6 GB) and 0.12 s warm,
        # and a 220-token planning-shaped generation takes 2.8 s. The previous 60 s and 25 s were sized
        # for CPU inference, where the same one-word reply took 43 s. 20 s and 12 s keep several times
        # the measured margin while a stalled provider falls back faster instead of stalling a task.
        if self.configured_provider == "local_ollama":
            # Ollama's native schema decoder constrains the entire program, rather than just
            # asking a small local model to produce something JSON-shaped.
            import httpx
            if self._ollama_raw_chatml is None or self._ollama_supports_thinking is None:
                info = httpx.post("http://127.0.0.1:11434/api/show", json={"model": self.local_model}, timeout=5).json()
                # Imported Qwen GGUFs can have '{{ .Prompt }}' as their Ollama template.
                # /api/chat then omits the role delimiters and ignores think=false;
                # the installed model spent its entire output budget in thinking. Supply
                # Qwen's role format only for this positively identified template defect.
                self._ollama_raw_chatml = (info.get("model_info", {}).get("general.architecture") == "qwen3vl"
                                           and info.get("template", "").strip() == "{{ .Prompt }}")
                capabilities = info.get("capabilities")
                if isinstance(capabilities, list):
                    self._ollama_supports_thinking = "thinking" in capabilities
                else:
                    lowered = self.local_model.lower()
                    self._ollama_supports_thinking = any(
                        token in lowered for token in ("qwen3", "deepseek-r1", "gemma4", "lfm3")
                    )
            request = {"model": self.local_model, "stream": False,
                       "format": schema,
                       "options": {"temperature": 0, "num_predict": max_tokens, "num_ctx": 8192,
                                   "stop": ["<|im_end|>", "<|endoftext|>"]}}
            if self._ollama_raw_chatml:
                request.update(raw=True, prompt="".join(
                    f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages
                ) + "<|im_start|>assistant\n<think>\n\n</think>\n")
                endpoint = "generate"
            else:
                request["messages"] = messages
                if self._ollama_supports_thinking:
                    request["think"] = False
                endpoint = "chat"
            response = httpx.post(f"http://127.0.0.1:11434/api/{endpoint}", timeout=timeout, json=request)
            if response.status_code == 400 and "think" in request and "thinking" in response.text.lower():
                self._ollama_supports_thinking = False
                request.pop("think", None)
                response = httpx.post(f"http://127.0.0.1:11434/api/{endpoint}", timeout=timeout, json=request)
            response.raise_for_status()
            content = response.json()["response"] if self._ollama_raw_chatml else response.json()["message"]["content"]
        else:
            from openai import OpenAI
            client = OpenAI(api_key=self.api_key, base_url=self.base_url, timeout=35.0, max_retries=0)
            response = client.chat.completions.create(
                model=self.model, messages=messages, response_format={"type": "json_object"},
                max_tokens=max_tokens, temperature=0,
            )
            content = response.choices[0].message.content or ""
        return content

    def _monitor_recovery(self, instruction, state, failure, legal_actions):
        """Ask the local decision model which legal recovery fits, with typed answers.

        A decision model reads a distribution over named options instead of writing prose, so its answer
        cannot be malformed - only illegal, which the caller checks. Measured on d1-omni-600M
        (2026-10-25, CPU): 3.8 s for two questions over a scene state. Deliberately advisory: an
        unavailable or low-confidence judgement returns None and the caller keeps its deterministic path.
        """
        from backend.app.planning import decision_model

        criteria = {
            'resume': 'Continue the uncompleted operations from the observed state; meaningful progress exists.',
            'recover_in_place': 'Open or retreat the empty contacting gripper, return the free arm home, '
                                'then replan from the SAME scene.',
            'replan': 'The failure reported measurements (how far the arm could travel, how fast the object '
                      'left). Write a NEW plan that respects them - for example approach or back off first, '
                      'then perform the action with the room it needs.',
            'alternate_arm': 'Use the other hand because the requested hand cannot do it.',
            'reset_and_retry': 'Restart the whole scene and retry, discarding all progress.',
        }
        criteria = {name: criteria[name] for name in legal_actions if name in criteria}
        # A monitor that is not asked must say so, for the same reason a skipped model does: "no
        # judgement" and "judged and overruled" are different facts about a recovery.
        if len(criteria) < 2:
            return {'provider': 'local_decision', 'asked': False, 'used': False,
                    'skipped_because': 'fewer_than_two_legal_options', 'legal_actions': legal_actions}
        occupancy = {s: state.get('robot', {}).get(s + '_arm', {}).get('held_object') for s in ('left', 'right')}
        arms = state.get('robot', {}).get('available_arms', [])
        objects = ', '.join(f"{o['id']} at {[round(v, 3) for v in o.get('position', [])]}"
                            f"{' held by ' + str(o['held_by']) if o.get('held_by') else ''}"
                            for o in state.get('objects', []))
        text = (f"Robot arms available: {arms}. Hand occupancy: {occupancy}. Objects: {objects}. "
                f"Instruction: {instruction}. Failure: {failure.get('category')} - {failure.get('detail')}")
        questions = {'next': {'type': 'choice', 'instructions': 'Which legal recovery best fits this failure?',
                              'criteria': criteria}}
        answer = decision_model.ask(text, questions, timeout=15.)
        if not answer:
            return {'provider': 'local_decision', 'asked': False, 'used': False,
                    'skipped_because': 'no_answer' if decision_model.available() else 'not_configured'}
        result = answer['answers'].get('next') or {}
        decision, confidence = result.get('choice'), float(result.get('confidence') or 0.)
        return {'asked': True, 'decision': decision, 'confidence': confidence, 'provider': 'local_decision',
                'probabilities': result.get('probabilities'),
                'reason': f'local_decision: {decision} ({confidence:.2f})'}

    def assess_failure(self, instruction, state, failure, legal_actions):
        """Choose among physically admitted recovery operations, never a new goal."""
        verdict = self._monitor_recovery(instruction, state, failure, legal_actions)
        if verdict and verdict.get('asked'):
            # A judgement that was considered and NOT used must stay visible. "The monitor said
            # recover_in_place at 0.49 and was overruled" is provenance; dropping it makes an unused
            # monitor indistinguishable from an absent one.
            verdict['used'] = bool(verdict['decision'] in legal_actions and verdict['confidence'] >= .5)
            if verdict['used']:
                return verdict
        if not self.enabled:
            return {'decision':legal_actions[0], 'reason':'現在の状態で実行可能な復旧手順を選びます。',
                    'provider':'deterministic_fallback', 'monitor':verdict}
        schema = {'type':'object','properties':{
            'decision':{'enum':legal_actions},'reason':{'type':'string'},
            'requirements':{'type':'array','items':{'type':'string'},'maxItems':5}},
            'required':['decision','reason'],'additionalProperties':False}
        facts = {'hand_occupancy':{s:state.get('robot',{}).get(s+'_arm',{}).get('held_object') for s in ('left','right')},
                 'objects':[{k:o.get(k) for k in ('id','position','held_by','touching','linear_speed_m_s')} for o in state['objects']]}
        messages = [{'role':'system','content':
            'Diagnose a robot task failure from measured facts. Choose exactly one legal recovery. '
            'resume means continue uncompleted operations from the observed state, without replaying completed steps. '
            'recover_in_place means open/retreat only empty contacting grippers, return free arms home, '
            'then replan from the SAME unchanged scene. alternate_arm uses another available hand only when the user omitted a hand. '
            'reset_and_retry means visibly restart the simulation scene and retry the SAME bound object/task, discarding progress. '
            'Reset is a last resort; it is legal only after in-place alternatives are exhausted and the caller records an unrecoverable scene condition. '
            'Prefer resume if meaningful progress exists and its remaining plan is valid; ordinary grasp, IK or path failures do not justify resetting the scene. '
            'Choose replan when the failure reported measurements that a different plan can respect - a skill '
            'that could only travel a short distance, or that left the object too slowly to reach its target. '
            'resume would repeat that same plan, and recover_in_place only clears the arms. '
            'Explain the observed obstacle and required next preparation in Japanese. Reasons for failure are hypotheses; do not invent observations, tools, successful grasps or capabilities.'},
            {'role':'user','content':json.dumps({'instruction':instruction,'observed':facts,'failure':failure,
                'legal_recoveries':legal_actions,'output_schema':schema},ensure_ascii=False)}]
        try:
            assessment = self._extract_json(self._complete(messages,schema,timeout=12.,max_tokens=450))
            if assessment.get('decision') not in legal_actions or not isinstance(assessment.get('reason'),str):
                raise ValueError('Invalid recovery choice')
            reason = grounded_recovery_reason(assessment['decision'], failure, assessment.get('reason'))
            return {**assessment, 'reason': reason, 'provider': self.configured_provider, 'monitor': verdict}
        except Exception:
            reason = grounded_recovery_reason(legal_actions[0], failure, None)
            return {'decision':legal_actions[0],'reason':reason,
                    'provider':'deterministic_fallback','provider_error':'RECOVERY_REASONING_UNAVAILABLE',
                    'monitor':verdict}

    def _check_coverage(self, instruction, candidate, state):
        """Independent semantic audit for compound clauses the grammar could not cover."""
        clauses = [c.strip() for c in re.split(r'(?<=て)から|(?<=た)後(?:に)?|そのあと|その後|それから|[。;；]|\bthen\b',
            strip_preservation(instruction,state),flags=re.I) if c.strip(' 、,.!?！？')]
        unknown = [c for c in clauses if not VERBS.search(c) and not re.search(r'ないで|\b(?:do not|don.t|never)\b',c,re.I)]
        unknown = [c for c in unknown if not re.fullmatch(
            r'(?:手順|やり方|方法|途中(?:の置き方|の手順)?)(?:は|を)?(?:全部)?(?:任せる|任せます|任せた)[.!。\s]*'
            r'|(?:work out|figure out|choose)\s+(?:the\s+)?(?:intermediate steps|steps|procedure)(?:\s+yourself)?[.!\s]*',c,re.I)]
        if len(clauses)<2 or not unknown:
            return None
        if not any(VERBS.search(c) for c in clauses) and not re.search(r'てから|た後|そのあと|その後|それから|\bthen\b',instruction,re.I):
            # Pure final-state prose plus "work out the steps" is not an
            # unhandled sequence of physical verbs.
            return None
        schema = {'type':'object','properties':{'covered':{'type':'boolean'},
            'omitted_or_unsupported':{'type':'array','items':{'type':'string'}},'reason':{'type':'string'}},
            'required':['covered','omitted_or_unsupported','reason'],'additionalProperties':False}
        system = ('Judge whether EACH isolated requested clause can be implemented with the listed robot controllers. '
            'Return covered=false if ANY clause requires unsupported physical work. '
            'Available operations only: pick/hold a known cube, handover, place, approach, move an arm, '
            'open/close/home, upward throw, wine pour, named rotary joint. There is no wiping, rubbing, cleaning, '
            'cutting or arbitrary new contact controller. Negated/protected clauses are constraints, not extra actions. '
            'Do not replace an unsupported interaction by grasping or moving an object. '
            'List each unsupported clause verbatim in omitted_or_unsupported. Return JSON only.')
        output = self._extract_json(self._complete([{'role':'system','content':system},
            {'role':'user','content':json.dumps({'isolated_clauses':unknown,'capabilities':state.get('capabilities',{}),
                'output_schema':schema},ensure_ascii=False)}],timeout=12.,max_tokens=450))
        if output.get('covered') is not True or output.get('omitted_or_unsupported') != []:
            raise GroundingError('INCOMPLETE_SEMANTIC_COVERAGE: '+str(output.get('reason','uncovered requested work')))
        return output

    def answer_observation(self, instruction: str, state: dict) -> dict | None:
        """Let the configured AI model answer a pure scene-observation question strictly from live state.

        Scene- and language-agnostic: uses no hardcoded phrase regexes or object tables.
        Returns None when no AI model is enabled or when the request is not an observation question.
        """
        if not self.enabled or not (instruction or "").strip():
            return None
        schema = {
            "type": "object",
            "properties": {
                "is_query": {"type": "boolean"},
                "answer": {"type": ["string", "null"]},
            },
            "required": ["is_query", "answer"],
            "additionalProperties": False,
        }
        system = (
            "Decide whether the user's message is a pure question asking about the current observed scene "
            "(positions, held objects, support relations, fluid volumes, available capabilities) rather than a "
            "robot motion request, an unsupported physical task, or a plain greeting. "
            "If and only if it is a pure scene-observation question, set is_query=true and answer concisely "
            "in the user's language using ONLY values present in the provided observed scene JSON. Never invent "
            "unobserved facts or claim an action occurred. Otherwise set is_query=false and answer=null. "
            "Return JSON only."
        )
        scene_view = compact_scene(state)
        try:
            raw = self._complete(
                [
                    {"role": "system", "content": system},
                    {
                        "role": "user",
                        "content": json.dumps(
                            {"instruction": instruction, "observed_scene": scene_view, "output_schema": schema},
                            ensure_ascii=False,
                        ),
                    },
                ],
                timeout=12.0,
                max_tokens=300,
            )
            output = self._extract_json(raw)
        except Exception:
            return None
        if output.get("is_query") is True and isinstance(output.get("answer"), str) and output["answer"].strip():
            return {"answer": output["answer"].strip(), "observed": scene_view}
        return None

    def _shadow_plan(self, instruction, state, memory, fallback):
        """Ask the model what it would have said, on a request the rules already answered. Record only.

        The deterministic plan is what runs: this cannot change a step, a hand, or a verdict. That is
        the point - it measures the model's contribution on requests that never used it, which is the
        only way to see whether rules and model agree where the rules were confident.
        """
        saved = (self._interpret_meaning, self._repair_feedback)
        try:
            self._interpret_meaning = False
            self._repair_feedback = None
            response = self._ai_plan(instruction, state, memory)
            if response.get('needs_actions'):
                return {'attempted': True, 'ok': False, 'error': 'PROVIDER_REQUESTED_ACTIONS'}
            shadow_plan = compile_prepared_program(TaskProgram.model_validate(response['payload']), state)
            return {'attempted': True, 'ok': True, 'steps': len(shadow_plan.steps),
                    'deterministic_steps': None if fallback is None else len(fallback.steps),
                    'agree': (program_signature(shadow_plan) == program_signature(fallback)
                              if fallback is not None else None)}
        except Exception as exc:
            # A shadow call must never fail the request it is shadowing.
            return {'attempted': True, 'ok': False, 'error': f'{type(exc).__name__}: {str(exc)[:200]}'}
        finally:
            self._interpret_meaning, self._repair_feedback = saved

    def plan(self, instruction: str, state: dict, memory: list[dict] | None = None) -> AgentPlan:
        started = time.perf_counter()
        # Keep the caller's original wording available to the compiler: grounding rewrites the
        # sentence, and phrases like 掴んでいる状態の disappear from the resolved text, so a maintain-hold
        # request would stop being recognised if this were overwritten with the resolved form.
        state = {**state, 'instruction': state.get('instruction') or instruction}
        try:
            observed_binding = ground(instruction, state)
            instruction = observed_binding['instruction']
        except SceneReferenceError as error:
            raise PlannerProviderError('REFERENCE_NOT_PRESENT',str(error)) from None
        except GroundingError as error:
            # An unrecorded or contradictory rewrite is a planning refusal, not a parse quirk.
            raise PlannerProviderError('INSTRUCTION_GROUNDING_INCONSISTENT', str(error)) from None
        if unsupported_group_request(instruction):
            raise PlannerProviderError('UNSUPPORTED_TASK', 'GROUP_GRASP_UNSUPPORTED: one-hand grouped or simultaneous multi-cube acquisition has no executable contact contract')
        # An unnamed robot hand may be selected; an explicitly human recipient cannot
        # be reinterpreted as the other gripper when no human-transfer skill exists.
        if re.search(r'(?:人|私|あなた|ユーザー)(?:の)?手?(?:に|へ)[^。、,]*?(?:渡|手渡)|'
                     r'\b(?:hand|pass|give)\b[^.!]*?\b(?:person|human|me|user)\b',instruction,re.I):
            raise PlannerProviderError('ROBOT_CAPABILITY','Human handover is not a supported physical action')
        literal_holders = holding_conditions(instruction, state)
        for name in {c['object'] for c in literal_holders}:
            if len({c['arm'] for c in literal_holders if c['object']==name}) > 1:
                raise PlannerProviderError('AMBIGUOUS_INSTRUCTION', 'One registered object cannot finish in two separate hands: '+name)
        memory = memory or []
        fallback = None
        fallback_source = None
        fallback_error = None
        required_holders = []
        try:
            fallback_source = parse_fallback(instruction, state)
            # Retain independently explicit holders even when another source action is infeasible.
            # A later source placement supersedes acquisition; do not promote an intermediate pick.
            last_source = {a.object: (i, a) for i, a in enumerate(fallback_source.actions) if a.object}
            inst = state.get('instruction', '')
            maintains_hold = bool(re.search(
                r'持ったまま|維持したまま|持っている状態|掴んだまま|つかんだまま|握ったまま|保持したまま|'
                r'掴んでいる状態|つかんでいる状態|握っている状態|保持している状態|while\s+holding|keep\s+holding',
                inst))
            # A preceding acquisition is preparation when that object later becomes a
            # placement support, UNLESS the user explicitly requested maintaining the held state!
            final_holders = {(a.object, a.arm) for i, a in last_source.values()
                             if a.op in {'pick', 'lift'} and (
                                 maintains_hold or not any(
                                     later.op == 'place' and later.relation and later.target == a.object
                                     for later in fallback_source.actions[i + 1:]))}
            required_holders = [c for c in literal_holders if (c['object'], c['arm']) in final_holders]
            candidate_fallback = compile_prepared_program(fallback_source, state)
            validate_instruction_relations(candidate_fallback, instruction, state, required_holders=required_holders)
            fallback = candidate_fallback
        except (ValueError, KeyError) as exc:
            fallback_error = str(exc)
            if fallback_error.startswith("This scene has only"):
                raise PlannerProviderError("UNKNOWN_OBJECT", fallback_error) from None
        # A configured learned backend proposes, and only as a proposal. It is compared against the same
        # grounded interpretation the grammar produced and then goes through the relation, obligation and
        # plan checks - it has no path that skips them, and Genesis still measures success.
        policy_attempt = None
        try:
            backend = policy_backend_from_env()
        except Exception as error:
            backend, policy_attempt = None, {'ok': False, 'error': f'{type(error).__name__}: {error}'}
        if backend is not None:
            try:
                proposed = compile_prepared_program(backend.propose(instruction, state), state)
                validate_instruction_relations(proposed, instruction, state, required_holders=required_holders)
                missing = missing_obligations(instruction, proposed)
                if missing:
                    raise GroundingError('policy proposal omits ' + ', '.join(missing))
                if fallback is not None:
                    requested_objects = {a.get('object') for a in fallback.program['actions'] if a.get('object')}
                    proposed_objects = {a.get('object') for a in proposed.program['actions'] if a.get('object')}
                    if requested_objects != proposed_objects:
                        raise GroundingError(f'policy proposal changed the requested objects: '
                                             f'{sorted(proposed_objects)} vs {sorted(requested_objects)}')
                    if program_signature(proposed) != program_signature(fallback):
                        raise GroundingError('policy proposal changes the grounded actions/hands; '
                                             'refusing it rather than executing a different task')
                valid, errors = validate_plan(proposed, state)
                if not valid:
                    raise GroundingError('; '.join(errors))
                proposed.provider = f'policy:{backend.name}'
                proposed.model_called = False
                proposed.planning_evidence = {**(proposed.planning_evidence or {}),
                                              'policy_backend': {'ok': True, 'backend': backend.name},
                                              'grounding': {k: observed_binding[k] for k in
                                                            ('original', 'instruction', 'steps', 'observed')}}
                return proposed
            except Exception as error:
                policy_attempt = {'ok': False, 'backend': getattr(backend, 'name', 'unknown'),
                                  'error': f'{type(error).__name__}: {str(error)[:300]}'}
        plan = None
        model_plan = None
        provider_error = None
        raw = None
        self._repair_feedback = None
        # A failed parse/grounding does not turn a procedure into a final state.
        # In particular 'after picking ... pass ... put ...' and numeric arm
        # movement need action interpretation even when the fallback cannot parse.
        temporal = bool(re.search(r'\b(?:after|then|before)\b|てから|た後|渡して|その後', instruction, re.I))
        verbs = [m.lastgroup for m in VERBS.finditer(instruction)]
        procedural = (temporal and len(verbs)>1) or ('move' in verbs and motion_distance_cm(instruction) is not None)
        # A final-state interpretation cannot express a primitive action: its goals are holding, placement
        # and relative placement, so an instruction that names a throw, a pour or a joint has no goal to
        # describe it with and comes back as a placement. Measured 2026-10-25: "throw the blue cube up and
        # hit the red one" produced a carry-and-drop plan, which the goal checks then passed. When the
        # instruction names a primitive, the ordered-actions path is the one that can express it.
        primitive = bool(re.search(r'投げ|放り|\bthrow\b|\btoss\b|注い|ついで|\bpour\b|関節|度に|'
                                   r'開けて|閉じて|\bopen\b|\bclose\b', instruction, re.I))
        self._interpret_meaning = not ((fallback_source and fallback_source.actions) or procedural or primitive)
        language_stages = []
        # Why the model is not asked, stated rather than left implicit. The previous behaviour answered a
        # single direct command from the grammar and recorded nothing, so a request that used no model at
        # all looked exactly like one where the model agreed.
        if not self.enabled:
            skipped_because = "provider_not_configured"
        elif fallback and self.exact_grammar_fast_path:
            skipped_because = "exact_grammar_fast_path"
        elif fallback and len(fallback.program["actions"]) == 1 and fallback.goal["type"] == "direct_command":
            skipped_because = "single_direct_command"
        else:
            skipped_because = None
        fallback_verdict = {"ok": fallback is not None, "actions": len(fallback.program["actions"]) if fallback else 0,
                            "goal": fallback.goal["type"] if fallback else None, "error": fallback_error}
        # The launcher can immediately execute a fully parsed/grounded request.
        # Unrecognised language still uses the model and the same validation.
        # This avoids a model round trip just to reconfirm an identical program.
        use_ai = self.enabled and (self.capability_mode or skipped_because is None)
        shadow = self._shadow_plan(instruction, state, memory, fallback) if (self.shadow_mode and self.enabled
                                                                              and not use_ai) else None
        if use_ai:
            for _ in range(3 if self._interpret_meaning else 2):
                try:
                    language_stages.append('meaning' if self._interpret_meaning else 'actions')
                    response = self._ai_plan(instruction, state, memory)
                    if response.get('needs_actions'):
                        self._interpret_meaning = False
                        self._repair_feedback = None
                        continue
                    program = TaskProgram.model_validate(response["payload"])
                    binding_repairs = []
                    if program.error:
                        if fallback:
                            provider_error = "PROVIDER_UNSUPPORTED_LANGUAGE"
                            break
                        raise PlannerProviderError("UNSUPPORTED_TASK", program.error)
                    if program.goals:
                        if fallback_source and fallback_source.actions:
                            raise GroundingError('Keep the explicitly understood ordered actions; do not replace them by final goals')
                        program.keep_in_place = sorted(set(program.keep_in_place) |
                            {name for _, _, name in preservation_spans(instruction, state)})
                        mentioned = set(named_objects(instruction, state))
                        represented = {g.object for g in program.goals} | {g.target for g in program.goals}
                        if mentioned - represented - set(program.keep_in_place):
                            raise GroundingError('Final goals omit explicitly mentioned objects: ' + str(sorted(mentioned-represented-set(program.keep_in_place))))
                        allowed_for_goals = mentioned | allowed_category_objects(instruction, state)
                        if allowed_for_goals:
                            extras = {g.object for g in program.goals} - allowed_for_goals
                            if extras:
                                raise GroundingError('Do not invent tasks for unrequested objects: '+str(sorted(extras)))
                        conditions = holding_conditions(instruction, state)
                        required = {(c['object'], c['arm']) for c in conditions}
                        for obj in {obj for obj, _ in required}:
                            requested = {arm for name, arm in required if name == obj}
                            if len(requested) != 1:
                                raise GroundingError('Conflicting literal final holders for ' + obj)
                            goal = next((g for g in program.goals if g.object == obj and g.type == 'holding'), None)
                            if goal is not None and goal.arm not in requested:
                                # Like literal mL quantities, an unambiguous
                                # source binding is authoritative over model bias.
                                target_arm = next(iter(requested))
                                binding_repairs.append({'object': obj, 'model_arm': goal.arm, 'requested_arm': target_arm,
                                    'source': next(c['source'] for c in conditions if c['object'] == obj)})
                                goal.arm = target_arm
                        actual = {(g.object, g.arm) for g in program.goals if g.type == 'holding'}
                        if required-actual:
                            raise GroundingError('Preserve requested FINAL holders, not observed current ownership: ' +
                                json.dumps(sorted(required), ensure_ascii=False))
                        relative = relative_conditions(instruction, state)
                        for requested_relation in relative:
                            for goal in program.goals:
                                if (goal.type=='relative_placement' and goal.object==requested_relation['target']
                                        and goal.target==requested_relation['object']):
                                    binding_repairs.append({'type':'relative_roles','model_object':goal.object,
                                        'model_target':goal.target,'requested':requested_relation})
                                    goal.object,goal.target,goal.relation = (requested_relation[k] for k in ('object','target','relation'))
                        expected_relative = {(r['object'],r['target'],r['relation']) for r in relative}
                        actual_relative = {(g.object,g.target,g.relation) for g in program.goals if g.type=='relative_placement'}
                        references_only = {r['target'] for r in relative}-{r['object'] for r in relative}
                        if expected_relative-actual_relative or any(g.object in references_only for g in program.goals):
                            raise GroundingError('Use the requested final relative goals; do not manipulate support-only objects: '+json.dumps(relative, ensure_ascii=False))
                    normalized = unicodedata.normalize("NFKC", instruction)
                    amounts = re.findall(r"(-?\d+(?:\.\d+)?)\s*(?:ml(?![a-z])|ミリリットル)", normalized, re.I)
                    pours = [a for a in program.actions if a.op == "pour"]
                    if amounts:
                        if len(amounts) != len(pours):
                            raise GroundingError("Preserve each explicitly requested mL amount as one ordered pour")
                        for action, amount in zip(pours, amounts):
                            action.volume_ml = float(amount)
                    if not arm_mentions(instruction):
                        # A language model's arbitrary default must not pick the
                        # far arm for the bottle. Let observed ownership/geometry
                        # choose when the human did not specify a hand.
                        for action in program.actions:
                            if action.op in {"pour", "place"} and action.object in {"wine_bottle", "it"}:
                                action.arm = None
                    if not re.search(r"[左右](?:手|腕|アーム)|[左右]で|\b(?:left|right)\s+(?:hand|arm)\b", instruction, re.I):
                        for action in program.actions:
                            if action.op == "place" and action.relation:
                                action.arm = None
                    # The compiler explains concrete choices from the scene; the model's own choices are
                    # kept and labelled, because they are the record of what it assumed. They were
                    # previously discarded outright, which left an ambiguous instruction either refused
                    # or executed with no trace of the interpretation behind it.
                    model_assumptions = [a.strip() for a in (program.assumptions or [])
                                         if isinstance(a, str) and a.strip() and _is_choice_not_outcome(a)][:5]
                    program.assumptions = []
                    # Revalidate anchored quantities, including the supported range.
                    program = TaskProgram.model_validate(program.model_dump())
                    candidate = compile_prepared_program(program, state)
                    if model_assumptions:
                        candidate.assumptions = [f'モデルが選んだ前提: {a}' for a in model_assumptions] + candidate.assumptions
                        candidate.planning_evidence = {**(candidate.planning_evidence or {}),
                            'model_assumptions': model_assumptions}
                    if binding_repairs:
                        candidate.planning_evidence = {**(candidate.planning_evidence or {}),
                            'semantic_binding_repairs': binding_repairs}
                        candidate.assumptions.append('文章で指定された物体・保持者・支持物の対応を優先しました。補正内容は実行ログに記録します。')
                    validate_instruction_relations(candidate, instruction, state, required_holders=required_holders)
                    missing = missing_obligations(instruction, candidate)
                    if missing:
                        raise GroundingError("The program omits an operation the instruction asks for: "
                                             + ", ".join(missing) + ". A placement or a handover does not "
                                             "stand in for it; perform the requested operation.")
                    if not fallback_source:
                        audit = self._check_coverage(instruction,candidate,state)
                        if audit:
                            candidate.planning_evidence = {**(candidate.planning_evidence or {}),'semantic_coverage_audit':audit}
                    if fallback:
                        fallback_objs = {a.get('object') for a in fallback.program['actions'] if a.get('object')}
                        candidate_objs = {a.get('object') for a in candidate.program['actions'] if a.get('object')}
                        if fallback_objs != candidate_objs:
                            raise GroundingError(f"Model changed requested objects: {candidate_objs} != {fallback_objs}")
                        fallback_preps = (fallback.planning_evidence or {}).get('preparations', [])
                        candidate_preps = (candidate.planning_evidence or {}).get('preparations', [])
                        if fallback_preps and not candidate_preps and len(program.actions) > len(fallback_source.actions):
                            raise GroundingError("Model invented explicit setdown actions bypassing canonical preparation")
                        if not self.capability_mode:
                            def signature(p):
                                sig = program_signature(p)
                                if not amounts:
                                    sig = [
                                        (row[:8] + (None,) + row[9:]) if row[0] == "pour_liquid" else row
                                        for row in sig
                                    ]
                                return sig
                            if signature(candidate) != signature(fallback):
                                raise GroundingError("Program changes explicit actions/hands in instruction. Expected: " + json.dumps(fallback.program, ensure_ascii=False))
                    valid, errors = validate_plan(candidate, state)
                    if not valid:
                        raise GroundingError("; ".join(errors))
                    plan = candidate
                    model_plan = candidate
                    plan.provider = self.configured_provider
                    provider_error = None
                    raw = response["raw"]
                    break
                except (ValueError, KeyError) as exc:
                    msg = str(exc)
                    if "PHYSICAL_FIT_ERROR:" in msg:
                        clean_msg = msg.split("PHYSICAL_FIT_ERROR:", 1)[1].strip()
                        raise PlannerProviderError("UNSUPPORTED_TASK", clean_msg) from exc
                    self._repair_feedback = msg[:3000]
                    if fallback:
                        self._repair_feedback += "\nThe complete explicit instruction grounds to: " + json.dumps(fallback.program, ensure_ascii=False)
                    provider_error = "PROVIDER_INVALID_PROGRAM"
                except PlannerProviderError as exc:
                    if exc.category == "UNSUPPORTED_TASK":
                        raise
                    # Keep WHY the provider failed, so a request that reached the model is not reported with
                    # the grammar's parse error. Measured 2026-10-26: an aimed throw failed with "Unrecognised
                    # instruction suffix" while the model had in fact been asked and had returned nothing
                    # usable, which points a reader at the language fallback instead of at the model.
                    self._repair_feedback = f'model provider failed: {exc.category}: {str(exc)[:300]}'
                    provider_error = "PROVIDER_UNAVAILABLE"
                    break
                except Exception as exc:
                    # Provider exception strings can include URLs, request data or secrets; the type and a
                    # short message are enough to say which component failed.
                    self._repair_feedback = f'model provider raised {type(exc).__name__}: {str(exc)[:300]}'
                    provider_error = "PROVIDER_UNAVAILABLE"
                    break
            if plan is None:
                raw = f"AI provider failed: {provider_error}"
        if plan is None:
            plan = fallback
        if plan is None:
            # Report the failure of the path that actually ran. When the model was asked, its own
            # validation error is why there is no plan - the grammar's parse error is background, kept in
            # fallback_verdict. Without this a scene the solver could not satisfy was reported as
            # "instruction not understood", which points a reader at the wrong component.
            model_detail = self._repair_feedback if use_ai else None
            if model_detail and model_detail.startswith("model provider"):
                detail = model_detail
            elif fallback_error and model_detail:
                detail = f"{fallback_error}; model repair rejected: {model_detail}"
            elif model_detail:
                detail = str(model_detail)
            else:
                detail = str(fallback_error or provider_error)
            if "ROBOT_CAPABILITY:" in detail:
                category = "ROBOT_CAPABILITY"
            elif detail.startswith("GOAL_UNREACHABLE"):
                category = "GOAL_UNREACHABLE"
            else:
                category = "INSTRUCTION_NOT_UNDERSTOOD"
            via = "after the model was asked" if use_ai else "without asking the model"
            raise PlannerProviderError(category, f"Cannot ground the full instruction ({via}): {detail[:600]}")
        plan.provider_error = provider_error
        if policy_attempt is not None:
            plan.planning_evidence = {**(plan.planning_evidence or {}), 'policy_backend': policy_attempt}
        if observed_binding['decisions']:
            plan.planning_evidence = {**(plan.planning_evidence or {}),
                                      'scene_bindings':observed_binding['decisions'],
                                      'grounding':{k:observed_binding[k] for k in ('original','instruction','steps','observed')}}
            plan.assumptions += [d['explanation'] for d in observed_binding['decisions'] if d['explanation']]
        plan.raw_response = raw
        plan.model_called = bool(use_ai)
        # 'skipped_because' answers one question only: why the model was not called.
        plan.skipped_because = None if use_ai else skipped_because
        plan.capability_mode = self.capability_mode
        plan.fallback_verdict = fallback_verdict
        plan.model_verdict = {"ok": model_plan is not None,
                              "actions": len(model_plan.steps) if model_plan is not None else 0,
                              "error": provider_error}
        plan.agree = (program_signature(model_plan) == program_signature(fallback)
                      if model_plan is not None and fallback is not None else None)
        plan.shadow = shadow
        plan.model = (self.model if plan.provider == "ai&" else
                      self.local_model if plan.provider == "local_ollama" else None)
        plan.memory_used = memory[-3:]
        plan.memory_decision = "Use live geometry and contacts; past experience never overrides physical preconditions."
        plan.planning_latency = time.perf_counter() - started
        if language_stages:
            plan.planning_evidence = {**(plan.planning_evidence or {}), 'language_stages': language_stages}
        # An idempotent place: the requested condition already holds, so there is nothing to move, but the
        # request itself is unchanged. Measured 2026-11-09: rewriting the goal to `already_at_target` and
        # planning only a return_home froze a contract whose allowed motion was empty, so the next attempt
        # ("place blue into the green zone", already inside it) was refused as manipulating an unrequested
        # object. The goal stays a placement, the steps become empty, and the physical check still runs.
        if plan.goal["type"] == "place_in_zone" and self._already_at_target(state, plan.goal["object"], plan.goal["target"]):
            plan.goal["already_satisfied"] = True
            plan.goal["already_satisfied_basis"] = self._already_at_target_basis(state, plan.goal["object"], plan.goal["target"])
            # Nothing to move, so nothing is planned. Homing is not part of this request: measured
            # 2026-11-09, a homing step made an already-satisfied placement fail when the arm could not home.
            plan.steps = []
        return plan

    @staticmethod
    def _find_objects(instruction: str, state: dict) -> list[str]:
        return named_objects(instruction, state)

    @staticmethod
    def _find_object(instruction: str, state: dict) -> str | None:
        return next(iter(named_objects(instruction, state)), None)

    @staticmethod
    def _already_at_target(state: dict, obj: str, target: str) -> bool:
        return AgentPlanner._already_at_target_basis(state, obj, target).get('satisfied') is True

    @staticmethod
    def _already_at_target_basis(state: dict, obj: str, target: str) -> dict:
        """Whether the placement already holds, and the numbers that decided it."""
        item = next((x for x in state["objects"] if x["id"] == obj), {})
        a = item.get('position')
        b = next((x.get("position") for x in state["targets"] if x["id"] == target), None)
        if a is None or b is None:
            return {'satisfied': False, 'reason': 'NOT_OBSERVED'}
        held = next((s for s in ("left", "right")
                     if state.get("robot", {}).get(f"{s}_arm", {}).get("held_object") == obj), None)
        planar = sum((a[i] - b[i]) ** 2 for i in (0, 1)) ** .5
        from backend.app.skills.placement_geometry import measure_snapshot
        geometry = measure_snapshot(state, obj, target)
        speed = float(item.get('linear_speed_m_s', 0.))
        basis = {'satisfied': bool(geometry['contained'] is True and abs(a[2] - b[2]) <= .05
                                   and held is None and speed < .02),
                 'linear_speed_m_s': speed,
                 'placement_geometry': geometry,
                 'distance_m': float(planar), 'height_offset_m': float(abs(a[2] - b[2])),
                 'tolerance_m': .04 if geometry.get('region', {}).get('kind') == 'point' else None,
                 'height_tolerance_m': .05, 'object_position': list(a),
                 'target_position': list(b), 'held_by': held}
        if held is not None:
            basis['reason'] = 'HELD_BY_ARM'
        return basis


def validate_plan(plan: AgentPlan, state: dict) -> tuple[bool, list[str]]:
    from backend.app.planning.task_program import observed_holds
    errors = []
    objects = {x["id"] for x in state["objects"]}
    targets = {x["id"] for x in state["targets"]} | set(TABLE_TARGETS)
    object_skills = {"approach_object", "grasp_object", "lift_object", "release_object", "handover_object", "throw_object", "pour_liquid", "move_to_object"}
    held = observed_holds(state)
    approached = {}
    satisfied_without_motion = plan.goal.get('already_satisfied') is True and plan.goal.get('type') == 'place_in_zone'
    if (not plan.steps and not satisfied_without_motion) or len(plan.steps) > 144:
        errors.append("Plan must contain 1–144 compiled skills")
    for i, step in enumerate(plan.steps):
        allowed = state.get("capabilities", {}).get("skills")
        if allowed is not None and step.skill not in allowed:
            errors.append(f"Selected robot does not support {step.skill}")
        if step.arm not in state.get("robot", {}).get("available_arms", ["left", "right"]):
            errors.append(f"Selected robot has no {step.arm} chain")
        if step.skill in object_skills and step.object not in objects:
            errors.append(f"Unknown object at step {i}: {step.object}")
        if step.skill == "move_to_target" and step.target not in targets:
            errors.append(f"Unknown target at step {i}: {step.target}")
        if step.skill == "move_to_object" and (step.target not in objects or step.target == step.object or not step.relation):
            errors.append(f"Invalid object-relative placement at step {i}")
        if step.skill == "handover_object" and (step.receiver not in {"left", "right"} or step.receiver == step.arm):
            errors.append(f"Handover needs two hands at step {i}")
        if step.skill == "move_relative" and (step.direction is None or step.distance_cm is None or not 1 <= step.distance_cm <= 30):
            errors.append(f"Invalid relative motion at step {i}")
        if step.skill == 'move_joint':
            specs = {j['name']: j for j in state.get('robot', {}).get('joints', [])}
            chain = state.get('robot', {}).get('chains', {}).get(step.arm, {}).get('joints', [])
            g = state.get('robot', {}).get('grippers', {}).get(step.arm, {})
            chain = [*chain, *([g['joint']] if g.get('joint') else [])]
            spec = specs.get(step.joint)
            if spec is None or step.joint not in chain or step.position_deg is None or not np.isfinite(step.position_deg):
                errors.append(f'Invalid imported joint at step {i}')
            elif spec['type'] == 'prismatic':
                errors.append(f'Joint {step.joint} is linear; degree commands are unsupported')
            elif spec.get('lower') is not None and not spec['lower'] <= np.deg2rad(step.position_deg) <= spec['upper']:
                errors.append(f'Joint limit exceeded at step {i}')
        if step.skill == "approach_object":
            if held[step.arm]:
                errors.append(f"Step {i}: {step.arm} hand is occupied")
            approached[step.arm] = step.object
        elif step.skill == "grasp_object":
            if held[step.arm] or approached.get(step.arm) != step.object:
                errors.append(f"Step {i}: grasp needs an empty hand aligned with the object")
            held[step.arm] = step.object
        elif step.skill in {"lift_object", "release_object", "handover_object", "throw_object", "pour_liquid"}:
            if held[step.arm] != step.object:
                errors.append(f"Step {i}: {step.arm} does not hold {step.object}")
            if step.skill in {"release_object", "throw_object", "pour_liquid"}:
                held[step.arm] = None
            elif step.skill == "handover_object" and step.receiver in held:
                if held[step.receiver]:
                    errors.append(f"Step {i}: receiving hand is occupied")
                held[step.receiver], held[step.arm] = step.object, None
        elif step.skill in {"move_to_target", "move_to_object"} and not held[step.arm]:
            errors.append(f"Step {i}: transport needs a physical hold")
        elif step.skill == "move_to_object" and held[step.arm] != step.object:
            errors.append(f"Step {i}: relative placement must move the actually held object")
        elif step.skill == "open_gripper":
            held[step.arm] = None
        elif step.skill in {"return_home", "park_empty_arm"} and held[step.arm]:
            errors.append(f"Step {i}: place the held object before homing")
    return not errors, errors
