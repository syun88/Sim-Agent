"""Joint pick-to-place arm resolution and cross-side handover tests."""
from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from backend.app.agent.task_agent import TaskAgent
from backend.app.planning.agent_planner import AgentPlanner, validate_plan
from backend.app.planning.preflight import run_preflight
from backend.app.planning.spatial_language import handover_prohibited
from backend.app.planning.task_program import GroundingError, TaskAction, TaskProgram, compile_program, resolve_program_arms


def _cross_side_world():
    return {
        "objects": [
            {"id": "red_cube", "type": "cube", "position": [0.57, -0.208, 1.031]},
            {"id": "blue_cube", "type": "cube", "position": [0.577, 0.203, 1.031]},
        ],
        "targets": [
            {"id": "blue_zone", "position": [0.48, 0.18, 1.008]},
            {"id": "green_zone", "position": [0.48, -0.20, 1.008]},
        ],
        "robot": {
            "available_arms": ["left", "right"],
            "left_arm": {"held_object": None},
            "right_arm": {"held_object": None},
        },
        "workspace": {"table_height_m": 1.008},
    }


def _seed22_preflight(
    *,
    red_arms: dict[str, bool] | None = None,
    blue_arms: dict[str, bool] | None = None,
    blue_zone: dict[str, bool] | None = None,
    green_zone: dict[str, bool] | None = None,
) -> dict:
    red_arms = red_arms or {"right": True, "left": False}
    blue_arms = blue_arms or {"left": True, "right": False}
    blue_zone = blue_zone or {"left": True, "right": False}
    green_zone = green_zone or {"right": True, "left": False}

    def arm_row(obj, reach):
        return {
            "op": "place",
            "object": obj,
            "arm": "right" if reach["right"] else "left",
            "screen": {
                arm: {"feasible": ok, "reason": None if ok else "APPROACH_PATH_UNAVAILABLE"}
                for arm, ok in reach.items()
            },
            "alternatives": {
                arm: (
                    {"reachable_yaws": 1, "asked_yaws": 4, "best_position_error_m": 0.002}
                    if ok
                    else {"reachable_yaws": 0, "asked_yaws": 1, "best_position_error_m": None}
                )
                for arm, ok in reach.items()
            },
        }

    return {
        "available": True,
        "arms": [arm_row("red_cube", red_arms), arm_row("blue_cube", blue_arms)],
        "zones": {
            "blue_zone": {
                arm: {"reachable": ok, "best_residual_m": 0.003 if ok else None, "asked": 12}
                for arm, ok in blue_zone.items()
            },
            "green_zone": {
                arm: {"reachable": ok, "best_residual_m": 0.003 if ok else None, "asked": 12}
                for arm, ok in green_zone.items()
            },
        },
    }


class _PreflightFakeExecutor:
    def __init__(self, world, outcomes, *, preflight_map=None):
        self.state = deepcopy(world)
        self.default = deepcopy(world)
        self.outcomes = iter(outcomes)
        self.calls = []
        self.resets = 0
        self.env = SimpleNamespace(reset=self.reset, step=lambda n: None, scene_profile="cubes")
        self.controller = object()
        self._preflight = preflight_map or _seed22_preflight()

    def reset(self):
        self.resets += 1
        self.state = deepcopy(self.default)

    def reset_context(self):
        self.state.pop("discourse", None)

    def world_state(self):
        return deepcopy(self.state)

    def home_empty_arms(self, **kwargs):
        return {"success": True, "status": "SUCCEEDED", "arms": []}

    def run(self, plan, **kwargs):
        self.calls.append(plan)
        outcome = next(self.outcomes)
        if callable(outcome):
            return outcome(self, plan)
        return {
            "success": outcome,
            "status": "SUCCEEDED" if outcome else "FAILED",
            "plan": plan.model_dump(),
            "skills": [
                {
                    "skill": s.skill,
                    "object": s.object,
                    "arm": s.arm,
                    "action_index": s.action_index,
                    "success": outcome,
                    "error": None if outcome else "MOTION_BLOCKED",
                }
                for s in plan.steps[: None if outcome else 1]
            ],
            "verification": {"success": outcome, "failure_category": None if outcome else "MOTION_BLOCKED"},
            "retry_count": 0,
        }


@pytest.fixture
def clean_env(monkeypatch):
    for key in (
        "AI_AND_API_KEY",
        "AI_AND_BASE_URL",
        "AI_AND_MODEL",
        "OPENARM_LOCAL_PLANNER",
        "OPENARM_FAST_LANGUAGE",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(
        "backend.app.verification.goal_verification.verify_task_goal",
        lambda *a, **k: {"success": True, "failure_category": None},
    )


def test_cross_side_zone_place_resolves_to_pick_handover_place(clean_env, monkeypatch):
    world = _cross_side_world()
    pf = _seed22_preflight()
    monkeypatch.setattr("backend.app.planning.preflight.run_preflight", lambda *a, **k: deepcopy(pf))

    executor = _PreflightFakeExecutor(world, [True])
    result = TaskAgent(executor, AgentPlanner()).run("赤いキューブを拾って青いゾーンに置いて")

    assert result["success"]
    plan = executor.calls[0]
    valid, errors = validate_plan(plan, world)
    assert valid, errors
    skills = [(s.skill, s.arm, getattr(s, "receiver", None)) for s in plan.steps]
    assert skills[0] == ("approach_object", "right", None)
    assert plan.steps[0].grasp_offset_x == pytest.approx(-0.015)
    assert ("handover_object", "right", "left") in skills
    assert ("move_to_target", "left", None) in skills
    assert any(d.get("kind") == "arm_choice" for d in result["agent_trace"])
    assert plan.planning_evidence["arm_choice"][0]["handover"] is True


def test_cross_side_two_action_pick_place_resolves_with_handover(clean_env, monkeypatch):
    from backend.app.planning.preparation import compile_prepared_program

    world = _cross_side_world()
    pf = _seed22_preflight()
    monkeypatch.setattr("backend.app.planning.preflight.run_preflight", lambda *a, **k: deepcopy(pf))

    def two_action_planner(inst, state, memory):
        return compile_prepared_program(
            TaskProgram(
                actions=[
                    TaskAction(op="pick", object="blue_cube"),
                    TaskAction(op="place", object="blue_cube", target="green_zone"),
                ]
            ),
            state,
        )

    executor = _PreflightFakeExecutor(world, [True])
    result = TaskAgent(executor, AgentPlanner(), plan_call=two_action_planner).run(
        "青いキューブを拾って緑のゾーンに置いて"
    )

    assert result["success"], result
    plan = executor.calls[0]
    valid, errors = validate_plan(plan, world)
    assert valid, errors
    assert plan.program["actions"][0]["arm"] == "left"
    assert plan.program["actions"][1]["arm"] == "right"
    assert plan.steps[0].skill == "approach_object" and plan.steps[0].arm == "left"
    assert plan.steps[0].grasp_offset_x == pytest.approx(-0.015)
    assert any(s.skill == "handover_object" and s.arm == "left" and s.receiver == "right" for s in plan.steps)
    assert any(s.skill == "move_to_target" and s.arm == "right" and s.target == "green_zone" for s in plan.steps)


def test_same_arm_feasible_skips_handover():
    world = _cross_side_world()
    pf = _seed22_preflight(red_arms={"left": True, "right": True}, blue_zone={"left": True, "right": False})
    program = TaskProgram(
        actions=[
            TaskAction(op="pick", object="red_cube"),
            TaskAction(op="place", object="red_cube", target="blue_zone"),
        ]
    )
    resolved, acquire_arms, choices = resolve_program_arms(program, world, pf, explicit_arms=set())
    plan = compile_program(resolved, world, acquire_arms=acquire_arms or None)
    assert [a["arm"] for a in plan.program["actions"]] == ["left", "left"]
    assert not any(s.skill == "handover_object" for s in plan.steps)
    assert plan.steps[0].grasp_offset_x == 0.0
    assert choices and choices[0]["handover"] is False


def test_recovery_preserves_handover_when_object_already_held_in_recover_in_place(clean_env, monkeypatch):
    world = _cross_side_world()
    pf = _seed22_preflight()
    monkeypatch.setattr("backend.app.planning.preflight.run_preflight", lambda *a, **k: deepcopy(pf))

    def fail_midway_holding_right(executor, plan):
        executor.state["robot"]["right_arm"]["held_object"] = "red_cube"
        executor.state["objects"][0]["held_by"] = ["right"]
        return {
            "success": False,
            "status": "FAILED",
            "skills": [
                {"skill": "approach_object", "arm": "right", "object": "red_cube", "action_index": 0, "success": True},
                {"skill": "grasp_object", "arm": "right", "object": "red_cube", "action_index": 0, "success": True},
                {"skill": "lift_object", "arm": "right", "object": "red_cube", "action_index": 0, "success": True},
                {
                    "skill": "handover_object",
                    "arm": "right",
                    "receiver": "left",
                    "object": "red_cube",
                    "action_index": 0,
                    "success": False,
                    "error": "HANDOVER_FAILED",
                },
            ],
            "verification": {"success": False, "failure_category": "HANDOVER_FAILED"},
        }

    executor = _PreflightFakeExecutor(world, [fail_midway_holding_right, True])
    result = TaskAgent(
        executor,
        AgentPlanner(),
        recovery_call=lambda *a: {"decision": "recover_in_place", "reason": "retry handover"},
    ).run("赤いキューブを拾って青いゾーンに置いて")

    assert result["success"]
    assert len(executor.calls) == 2
    retry_plan = executor.calls[1]
    assert any(s.skill == "handover_object" and s.arm == "right" and s.receiver == "left" for s in retry_plan.steps)
    assert any(s.skill == "move_to_target" and s.arm == "left" and s.target == "blue_zone" for s in retry_plan.steps)


def test_resume_continuation_preserves_handover_for_two_action_program(clean_env, monkeypatch):
    from backend.app.planning.preparation import compile_prepared_program

    world = _cross_side_world()
    pf = _seed22_preflight()
    monkeypatch.setattr("backend.app.planning.preflight.run_preflight", lambda *a, **k: deepcopy(pf))

    def two_action_planner(inst, state, memory):
        return compile_prepared_program(
            TaskProgram(
                actions=[
                    TaskAction(op="pick", object="red_cube"),
                    TaskAction(op="place", object="red_cube", target="blue_zone"),
                ]
            ),
            state,
        )

    def fail_on_place_after_pick(executor, plan):
        executor.state["robot"]["right_arm"]["held_object"] = "red_cube"
        executor.state["objects"][0]["held_by"] = ["right"]
        pick_steps = [s for s in plan.steps if s.action_index == 0]
        return {
            "success": False,
            "status": "FAILED",
            "skills": [
                {"skill": s.skill, "arm": s.arm, "object": s.object, "action_index": 0, "success": True}
                for s in pick_steps
            ]
            + [
                {
                    "skill": "handover_object",
                    "arm": "right",
                    "receiver": "left",
                    "object": "red_cube",
                    "action_index": 1,
                    "success": False,
                    "error": "HANDOVER_FAILED",
                }
            ],
            "verification": {"success": False, "failure_category": "HANDOVER_FAILED"},
        }

    executor = _PreflightFakeExecutor(world, [fail_on_place_after_pick, True])
    seen_legal = []

    def choose_resume(inst, obs, failure, legal):
        seen_legal.append(list(legal))
        return {"decision": "resume", "reason": "continue with handover"}

    result = TaskAgent(executor, AgentPlanner(), plan_call=two_action_planner, recovery_call=choose_resume).run(
        "赤いキューブを拾って青いゾーンに置いて"
    )

    assert result["success"], result
    assert seen_legal and "resume" in seen_legal[0]
    resumed = executor.calls[1]
    assert any(s.skill == "handover_object" and s.arm == "right" and s.receiver == "left" for s in resumed.steps)
    assert any(s.skill == "move_to_target" and s.arm == "left" and s.target == "blue_zone" for s in resumed.steps)


def test_reset_and_retry_reapplies_joint_arm_resolution(clean_env, monkeypatch):
    world = _cross_side_world()
    pf = _seed22_preflight()
    monkeypatch.setattr("backend.app.planning.preflight.run_preflight", lambda *a, **k: deepcopy(pf))

    def drop_below_table(executor, plan):
        executor.state["objects"][0]["position"][2] = 0.5
        return {
            "success": False,
            "status": "FAILED",
            "skills": [{"skill": "move_to_target", "arm": "left", "object": "red_cube", "action_index": 0, "success": False, "error": "MOTION_BLOCKED"}],
            "verification": {"success": False, "failure_category": "MOTION_BLOCKED"},
        }

    executor = _PreflightFakeExecutor(world, [False, drop_below_table, True])
    result = TaskAgent(
        executor,
        AgentPlanner(),
        recovery_call=lambda *a: {"decision": "reset_and_retry" if "reset_and_retry" in a[-1] else a[-1][0], "reason": "recover"},
    ).run("赤いキューブを拾って青いゾーンに置いて")

    assert result["success"], result
    assert executor.resets == 1
    retry_plan = executor.calls[-1]
    assert any(s.skill == "handover_object" and s.arm == "right" and s.receiver == "left" for s in retry_plan.steps)
    assert any(s.skill == "move_to_target" and s.arm == "left" and s.target == "blue_zone" for s in retry_plan.steps)


def test_explicit_hand_is_not_silently_overridden(clean_env, monkeypatch):
    from backend.app.planning import measurement_flags

    world = _cross_side_world()
    pf = _seed22_preflight()
    monkeypatch.setattr("backend.app.planning.preflight.run_preflight", lambda *a, **k: deepcopy(pf))

    # When destination_hand is enabled (default), an explicit impossible hand raises rather than silently switching.
    with pytest.raises(GroundingError, match="ARM_CANNOT_REACH"):
        TaskAgent(_PreflightFakeExecutor(world, [True]), AgentPlanner()).run("赤いキューブを右手で青いゾーンに置いて")

    # Even with destination_hand disabled, the explicit hand stays 'right' and does not silently insert a handover.
    monkeypatch.setattr(measurement_flags, "enabled", lambda name: False)
    executor = _PreflightFakeExecutor(world, [True])
    result = TaskAgent(executor, AgentPlanner()).run("赤いキューブを右手で青いゾーンに置いて")

    assert result["success"]
    plan = executor.calls[0]
    assert plan.program["actions"][0]["arm"] == "right"
    assert not any(s.skill == "handover_object" for s in plan.steps)
    assert not any(d.get("kind") == "arm_choice" for d in result["agent_trace"])


def test_negative_handover_forbids_handover_and_still_parses_place(clean_env, monkeypatch):
    world = _cross_side_world()
    pf = _seed22_preflight()
    monkeypatch.setattr("backend.app.planning.preflight.run_preflight", lambda *a, **k: deepcopy(pf))

    assert handover_prohibited("赤いキューブを拾って、渡さずに青いゾーンに置いて") is True
    assert handover_prohibited("Place the red cube in the blue zone without passing it") is True

    executor = _PreflightFakeExecutor(world, [True])
    result = TaskAgent(executor, AgentPlanner()).run("赤いキューブを拾って、渡さずに青いゾーンに置いて")

    assert result["success"]
    plan = executor.calls[0]
    assert not any(s.skill == "handover_object" for s in plan.steps)

    with pytest.raises(GroundingError, match="prohibits handover"):
        compile_program(
            TaskProgram(
                actions=[
                    TaskAction(op="pick", object="red_cube", arm="right"),
                    TaskAction(op="place", object="red_cube", arm="left", target="blue_zone"),
                ]
            ),
            {**world, "instruction": "赤いキューブを拾って、渡さずに青いゾーンに置いて"},
        )


def test_resolved_pick_arm_beats_auto_arm_y_sign_heuristic():
    world = _cross_side_world()
    # Cube has positive y (auto_arm='left'), yet preflight says only 'right' can approach it.
    world["objects"][0]["position"] = [0.55, 0.02, 1.031]
    pf = _seed22_preflight(red_arms={"right": True, "left": False}, blue_zone={"left": True, "right": False})
    program = TaskProgram(
        actions=[
            TaskAction(op="pick", object="red_cube"),
            TaskAction(op="place", object="red_cube", target="blue_zone"),
        ]
    )
    resolved, acquire_arms, choices = resolve_program_arms(program, world, pf, explicit_arms=set())
    plan = compile_program(resolved, world, acquire_arms=acquire_arms or None)

    assert plan.steps[0].skill == "approach_object" and plan.steps[0].arm == "right"
    assert plan.steps[0].grasp_offset_x == pytest.approx(-0.015)
    assert sum(s.skill == "handover_object" for s in plan.steps) == 1
    assert any(s.skill == "handover_object" and s.arm == "right" and s.receiver == "left" for s in plan.steps)
    assert any(s.skill == "move_to_target" and s.arm == "left" and s.target == "blue_zone" for s in plan.steps)
    assert choices[0]["handover"] is True


def test_preflight_after_handover_resolution_does_not_false_flag_receiver_arm():
    def solve(arm, target, rotation, **kwargs):
        return (np.zeros(7), 0.002, 0.0) if arm == "right" else (None, 0.08, 0.0)

    env = SimpleNamespace(
        object_pose=lambda name: (np.array([0.57, -0.208, 1.031]), np.eye(3)),
        zone_position=lambda name: np.array([0.48, 0.18, 1.008]),
        frame=lambda: SimpleNamespace(objects={"red_cube": [0.57, -0.208, 1.031]}, zones={"blue_zone": {}}),
        home_arm_qpos=lambda arm: np.zeros(7),
        arm_limits=lambda arm: np.array([[-3.0, 3.0]] * 7),
    )
    controller = SimpleNamespace(solve_ik=solve)

    from backend.app.planning import capability_queries

    orig_approach = capability_queries.approach_feasible
    try:
        capability_queries.approach_feasible = lambda e, c, arm, obj: {
            "feasible": arm == "right",
            "reason": None if arm == "right" else "APPROACH_PATH_UNAVAILABLE",
        }
        world = _cross_side_world()
        plan = compile_program(
            TaskProgram(
                actions=[
                    TaskAction(op="pick", object="red_cube", arm="right"),
                    TaskAction(op="place", object="red_cube", arm="left", target="blue_zone"),
                ]
            ),
            world,
        )
        pf = run_preflight(env, controller, plan.model_dump())
        assert [row["verdict"] for row in pf["arms"]] == ["REQUESTED_ARM_REACHABLE"]

        single = compile_program(
            TaskProgram(actions=[TaskAction(op="place", object="red_cube", arm="left", target="blue_zone")]),
            world,
            acquire_arms={0: "right"},
        )
        pf_single = run_preflight(env, controller, single.model_dump())
        assert [row["verdict"] for row in pf_single["arms"]] == ["REQUESTED_ARM_REACHABLE"]
    finally:
        capability_queries.approach_feasible = orig_approach


def test_resolve_program_arms_ranks_candidates_by_metrics_and_excludes_failed_pairs():
    world = _cross_side_world()
    world["objects"][0]["position"] = [0.57, 0.20, 1.031]  # geometric default_arm='left'
    pf = _seed22_preflight(
        red_arms={"left": True, "right": True},
        blue_zone={"left": True, "right": True},
    )
    # Give right+right strictly better preflight yaws and lower residuals than left+left.
    pf["arms"][0]["alternatives"]["right"] = {"reachable_yaws": 4, "asked_yaws": 4, "best_position_error_m": 0.001}
    pf["arms"][0]["alternatives"]["left"] = {"reachable_yaws": 1, "asked_yaws": 4, "best_position_error_m": 0.006}
    pf["zones"]["blue_zone"]["right"]["best_residual_m"] = 0.001
    pf["zones"]["blue_zone"]["left"]["best_residual_m"] = 0.007

    program = TaskProgram(
        actions=[
            TaskAction(op="pick", object="red_cube"),
            TaskAction(op="place", object="red_cube", target="blue_zone"),
        ]
    )
    resolved, acquire_arms, choices = resolve_program_arms(program, world, pf, explicit_arms=set())
    assert resolved.actions[0].arm == "right"
    assert resolved.actions[1].arm == "right"
    assert choices and choices[0]["candidates"][0]["pick_arm"] == "right"

    # Excluding ('red_cube', 'right', 'right') must move to the next ranked viable pair.
    resolved_alt, _, choices_alt = resolve_program_arms(
        program, world, pf, explicit_arms=set(), excluded_pairs={("red_cube", "right", "right")}
    )
    assert (resolved_alt.actions[0].arm, resolved_alt.actions[1].arm) == ("left", "left")
    assert any(c.get("excluded") for c in choices_alt[0]["candidates"])


def test_task_agent_adapts_handover_meetings_and_grasp_offset_on_recovery(clean_env, monkeypatch):
    from backend.app.planning.preparation import compile_prepared_program

    world = _cross_side_world()
    pf = _seed22_preflight()
    monkeypatch.setattr("backend.app.planning.preflight.run_preflight", lambda *a, **k: deepcopy(pf))

    def two_action_planner(inst, state, memory):
        return compile_prepared_program(
            TaskProgram(
                actions=[
                    TaskAction(op="pick", object="red_cube"),
                    TaskAction(op="place", object="red_cube", target="blue_zone"),
                ]
            ),
            state,
        )

    def fail_pinch_with_meeting(executor, plan):
        executor.state["robot"]["right_arm"]["held_object"] = "red_cube"
        executor.state["objects"][0]["held_by"] = ["right"]
        pick_steps = [s for s in plan.steps if s.action_index == 0]
        return {
            "success": False,
            "status": "FAILED",
            "skills": [
                {"skill": s.skill, "arm": s.arm, "object": s.object, "action_index": 0, "success": True}
                for s in pick_steps
            ]
            + [
                {
                    "skill": "handover_object",
                    "arm": "right",
                    "receiver": "left",
                    "object": "red_cube",
                    "action_index": 1,
                    "success": False,
                    "error": "HANDOVER_NO_RECEIVER_PINCH",
                    "evidence": {
                        "meeting": {"chosen": "legacy_clip"},
                        "tried_candidates": [{"name": "legacy_clip", "stage": "receiver_pinch"}],
                    },
                }
            ],
            "verification": {"success": False, "failure_category": "HANDOVER_NO_RECEIVER_PINCH"},
        }

    executor = _PreflightFakeExecutor(world, [fail_pinch_with_meeting, True])
    result = TaskAgent(
        executor,
        AgentPlanner(),
        plan_call=two_action_planner,
        recovery_call=lambda inst, obs, fail, legal: {"decision": "resume" if "resume" in legal else legal[0], "reason": "adapt handover"},
    ).run("赤いキューブを拾って青いゾーンに置いて")

    assert result["success"], result
    assert any(d.get("kind") == "handover_adaptation" for d in result["agent_trace"])
    resumed_plan = executor.calls[1]
    handover_step = next(s for s in resumed_plan.steps if s.skill == "handover_object")
    assert "legacy_clip" in handover_step.exclude_meetings

    # Verify approach collision with grasp_offset_x=-0.015 adapts to grasp_offset_x=0.0 on retry.
    def fail_approach_offset(executor_in, plan):
        return {
            "success": False,
            "status": "FAILED",
            "skills": [
                {
                    "skill": "approach_object",
                    "arm": "right",
                    "object": "red_cube",
                    "action_index": 0,
                    "step_index": 0,
                    "success": False,
                    "error": "APPROACH_COLLISION",
                    "evidence": {"displacement_m": 0.02},
                }
            ],
            "verification": {"success": False, "failure_category": "APPROACH_COLLISION"},
        }

    executor2 = _PreflightFakeExecutor(_cross_side_world(), [fail_approach_offset, True])
    result2 = TaskAgent(
        executor2,
        AgentPlanner(),
        recovery_call=lambda inst, obs, fail, legal: {"decision": "recover_in_place", "reason": "reset offset"},
    ).run("赤いキューブを拾って青いゾーンに置いて")

    assert result2["success"], result2
    assert executor2.calls[0].steps[0].grasp_offset_x == pytest.approx(-0.015)
    assert executor2.calls[1].steps[0].grasp_offset_x == pytest.approx(0.0)
    assert any(d.get("kind") == "handover_adaptation" and d.get("handover_grasp_offset_x") == 0.0
               for d in result2["agent_trace"])
