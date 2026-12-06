"""Unit tests for the Brain + Body/Cerebellum architecture prototype."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from backend.app.body import (
    BodyExecutor,
    Brain,
    FluidPourModel,
    PourConstraint,
    VesselProfile,
    path_is_clear_generic,
    plan_minimal_handover,
    plan_minimal_safe_retreat,
    plan_minimal_transit,
    solve_minimal_ik,
)
from backend.app.planning.task_contract import TaskContract, requested_program
from backend.app.planning.task_program import TaskAction, TaskProgram
from backend.app.simulation.base import Frame
from backend.app.simulation.genesis_backend.wine import BOTTLE_MOUTH, BOTTLE_START, GLASS_START
from backend.app.simulation.openarm_v2.kinematics import OfficialArmKinematics
from backend.app.simulation.openarm_v2.scene import resolved_scene_xml


@dataclass
class _StubMoveResult:
    success: bool = True
    error: str | None = None
    position_error: float = 0.0
    rotation_error: float = 0.0


class _KinematicMockEnv:
    """Fast MuJoCo-kinematic simulation stub for solver, transit, and closed-loop pour tests."""

    def __init__(self, *, scene_profile: str = "cubes", initial_objects: dict[str, np.ndarray] | None = None):
        import mujoco
        from backend.app.simulation.openarm_v2.definition import ARM_JOINTS

        self.scene_profile = scene_profile
        self.timestep = 0.004
        self._sim_time = 0.0
        self.table_height = 1.006 if scene_profile == "wine" else 1.000
        model = mujoco.MjModel.from_xml_string(resolved_scene_xml())
        qpos0 = model.key_qpos[0].astype(float).copy()
        self._kins = {
            side: OfficialArmKinematics(model, qpos0, side) for side in ("left", "right")
        }
        self._homes = {
            side: np.asarray(qpos0[self._kins[side]._positions], float).copy() for side in ("left", "right")
        }
        self._limits = {}
        self._vel_limits = {}
        for side in ("left", "right"):
            jids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in ARM_JOINTS[side]]
            self._limits[side] = model.jnt_range[jids].astype(float).copy()
            self._vel_limits[side] = np.full(len(ARM_JOINTS[side]), 2.0, dtype=float)
        self._q = {side: self._homes[side].copy() for side in ("left", "right")}
        self._grippers = {"left": 0.7854, "right": -0.7854}
        self._held: dict[str, str | None] = {"left": None, "right": None}
        if initial_objects is not None:
            self._objects = {k: (np.asarray(v, float).copy(), np.eye(3)) for k, v in initial_objects.items()}
        elif scene_profile == "wine":
            self._objects = {
                "wine_bottle": (BOTTLE_START.copy(), np.eye(3)),
                "wine_glass": (GLASS_START.copy(), np.eye(3)),
            }
        else:
            self._objects = {
                "red_cube": (np.array([0.46, 0.20, 1.022]), np.eye(3)),
                "blue_cube": (np.array([0.46, -0.20, 1.022]), np.eye(3)),
            }
        self._zones = {
            "blue_zone": np.array([0.46, -0.22, 1.002]),
            "green_zone": np.array([0.46, 0.22, 1.002]),
            "wine_glass": GLASS_START + np.array([0.0, 0.0, 0.143]),
        }
        # Mock fluid state for closed-loop pour tests
        self._bottle_ml = 60.0
        self._glass_ml = 0.0
        self._spilled_ml = 0.0
        self._in_flight_ml = 0.0

    def arm_kinematics(self, arm: str):
        return self._kins[arm]

    def arm_qpos(self, arm: str) -> np.ndarray:
        return self._q[arm].copy()

    def home_arm_qpos(self, arm: str) -> np.ndarray:
        return self._homes[arm].copy()

    def arm_limits(self, arm: str) -> np.ndarray:
        return self._limits[arm].copy()

    def arm_velocity_limits(self, arm: str) -> np.ndarray:
        return self._vel_limits[arm].copy()

    def ee_pose(self, arm: str) -> tuple[np.ndarray, np.ndarray]:
        pos, rot, _, _ = self._kins[arm].evaluate(self._q[arm])
        return np.asarray(pos, float), np.asarray(rot, float)

    def object_pose(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        p, r = self._objects[name]
        return p.copy(), r.copy()

    def object_bounds(self, name: str) -> np.ndarray:
        p, _ = self._objects[name]
        if name == "wine_bottle":
            return np.stack([p - np.array([0.028, 0.028, 0.085]), p + np.array([0.028, 0.028, 0.125])])
        if name == "wine_glass":
            return np.stack([p - np.array([0.032, 0.032, 0.0]), p + np.array([0.032, 0.032, 0.143])])
        half = np.array([0.022, 0.022, 0.022])
        return np.stack([p - half, p + half])

    def zone_position(self, name: str) -> np.ndarray:
        return self._zones[name].copy()

    def placement_region(self, name: str) -> dict:
        return {"kind": "circle", "centre": self._zones[name].tolist(), "radius_m": 0.055}

    def object_linear_speed(self, name: str) -> float:
        return 0.0

    def object_contacts(self, obj: str, arm: str | None = None) -> list[str]:
        if arm is not None:
            return [f"finger|{obj}"] if self._held.get(arm) == obj else []
        for s in ("left", "right"):
            if self._held.get(s) == obj:
                return [f"{s}_finger|{obj}"]
        return []

    def pinch_established(self, obj: str, arm: str) -> bool:
        return self._held.get(arm) == obj

    def contact_names(self) -> list[str]:
        return []

    def configure_motion_response(self, speed: float) -> None:
        pass

    def set_arm(self, side: str, targets, velocities=None) -> None:
        old_ee, old_rot = self.ee_pose(side)
        self._q[side] = np.asarray(targets, float).copy()
        new_ee, new_rot = self.ee_pose(side)
        held = self._held.get(side)
        if held is not None:
            op, orot = self._objects[held]
            rel_p = old_rot.T @ (op - old_ee)
            rel_r = old_rot.T @ orot
            self._objects[held] = (new_ee + new_rot @ rel_p, new_rot @ rel_r)

    def _update_fluid(self, dt: float) -> None:
        if self.scene_profile != "wine":
            return
        bp, br = self._objects["wine_bottle"]
        tilt_rad = float(np.arccos(np.clip(br[2, 2], -1.0, 1.0)))
        tilt_deg = float(np.rad2deg(tilt_rad))
        # Realistic smooth flow onset above 74 deg
        if tilt_deg > 74.0 and self._bottle_ml > 0.0:
            rate = min(8.0, 0.38 * (tilt_deg - 74.0))
            out = min(self._bottle_ml, rate * dt)
            self._bottle_ml -= out
            self._in_flight_ml += out
        # Droplets in flight settle into glass if mouth is near rim
        if self._in_flight_ml > 0.0:
            land = min(self._in_flight_ml, max(0.05, 6.0 * dt))
            self._in_flight_ml -= land
            mouth_w = bp + br @ BOTTLE_MOUTH
            rim = self._zones["wine_glass"]
            if np.linalg.norm(mouth_w[:2] - rim[:2]) < 0.095:
                self._glass_ml += land
            else:
                self._spilled_ml += land

    def step(self, steps: int = 1) -> None:
        dt = steps * self.timestep
        self._sim_time += dt
        self._update_fluid(dt)

    def fluid_state(self) -> dict:
        return {
            "solver": "SPH",
            "pressure_solver": "WCSPH",
            "particle_count": 3600,
            "initial_ml": 60.0,
            "ml_per_particle": 60.0 / 3600.0,
            "bottle_ml": self._bottle_ml,
            "glass_ml": self._glass_ml,
            "spilled_ml": self._spilled_ml,
            "in_flight_ml": self._in_flight_ml,
            "finite": True,
        }

    def frame(self) -> Frame:
        return Frame(
            sim_time=self._sim_time,
            qpos=[],
            objects={k: v[0].tolist() for k, v in self._objects.items()},
            zones={k: v.tolist() for k, v in self._zones.items()},
            ee={s: self.ee_pose(s)[0].tolist() for s in ("left", "right")},
            grippers=dict(self._grippers),
            contacts=[],
            fluid=self.fluid_state() if self.scene_profile == "wine" else None,
            scene_profile=self.scene_profile,
        )


class _StubController:
    motion_speed = 1.0

    def __init__(self, env: _KinematicMockEnv):
        self.env = env
        self.cancelled = False
        self.should_stop = None

    def stop_requested(self) -> bool:
        return bool(self.cancelled or (self.should_stop and self.should_stop()))

    def wait_gripper(self, arm: str, close: bool, timeout: float = 0.5):
        self.env._grippers[arm] = 0.0 if close else (0.7854 if arm == "left" else -0.7854)
        if not close:
            self.env._held[arm] = None
        else:
            ee, rot = self.env.ee_pose(arm)
            for name, (pos, _) in self.env._objects.items():
                if np.linalg.norm(pos - ee) < 0.25:
                    self.env._held[arm] = name
                    break
        self.env.step(10)
        return _StubMoveResult(success=True)

    def set_gripper(self, arm: str, close: bool):
        self.env._grippers[arm] = 0.0 if close else (0.7854 if arm == "left" else -0.7854)

    def move_to_site(
        self,
        arm: str,
        target_position,
        target_rotation,
        *,
        planned_joints=None,
        duration: float = 0.5,
        scale_speed: bool = True,
        trajectory_speed: float = 1.0,
        phase: str = "",
        on_sample=None,
    ):
        if planned_joints is not None and len(planned_joints) >= 2:
            steps = max(2, int(round(duration / self.env.timestep)))
            # Sub-step along route so fluid flow & guards run continuously
            chunks = 4
            for i in range(1, chunks + 1):
                frac = i / chunks
                idx = min(len(planned_joints) - 2, int(frac * (len(planned_joints) - 1)))
                local_f = frac * (len(planned_joints) - 1) - idx
                q = (1.0 - local_f) * np.asarray(planned_joints[idx]) + local_f * np.asarray(planned_joints[idx + 1])
                self.env.set_arm(arm, q)
                self.env.step(max(1, steps // chunks))
                if on_sample is not None:
                    on_sample()
        return _StubMoveResult(success=True)


def test_solve_minimal_ik_q_now_and_free_z_rot():
    env = _KinematicMockEnv()
    ctrl = _StubController(env)
    # Perturb left arm slightly away from home so q_now != home
    q_pert = env.home_arm_qpos("left") + np.array([0.15, -0.10, 0.20, 0.10, -0.15, 0.10, -0.25])
    env.set_arm("left", q_pert)
    ee_now, rot_now = env.ee_pose("left")

    # Small translation + 60-deg Z rotation: with free_z_rot=True, wrist doesn't need to twist 60 deg!
    target_pos = ee_now + np.array([0.03, -0.02, 0.02])
    twisted_rot = Rotation.from_euler("z", 60.0, degrees=True).as_matrix() @ rot_now

    sol_fixed = solve_minimal_ik(env, ctrl, "left", target_pos, twisted_rot, q_now=q_pert, free_z_rot=False)
    sol_free = solve_minimal_ik(env, ctrl, "left", target_pos, twisted_rot, q_now=q_pert, free_z_rot=True)

    assert sol_fixed is not None
    assert sol_free is not None
    assert sol_free.effort_l1 < sol_fixed.effort_l1
    assert abs(sol_free.yaw_deg - (-60.0)) <= 15.1


def test_plan_minimal_transit_clear_vs_blocked_external_object():
    env = _KinematicMockEnv(scene_profile="wine")
    ctrl = _StubController(env)
    q_start = env.home_arm_qpos("left")
    ee_start, rot_start = env.ee_pose("left")

    # Near translation well away from bottle/glass -> should stay a 2-point direct spline
    sol_near = solve_minimal_ik(env, ctrl, "left", ee_start + np.array([0.0, 0.0, 0.08]), rot_start, q_now=q_start)
    assert sol_near is not None
    route_clear, _ = plan_minimal_transit(env, ctrl, "left", sol_near.q, q_start=q_start)
    assert route_clear is not None
    assert len(route_clear) == 2

    # External AABB check must flag a straight line passing directly through wine_bottle
    sol_through = solve_minimal_ik(
        env,
        ctrl,
        "left",
        BOTTLE_START + np.array([0.0, 0.0, 0.16]),
        rot_start,
        q_now=q_start,
    )
    assert sol_through is not None
    sol_side_a = solve_minimal_ik(
        env, ctrl, "left", BOTTLE_START + np.array([-0.08, -0.06, 0.16]), rot_start, q_now=q_start
    )
    sol_side_b = solve_minimal_ik(
        env, ctrl, "left", BOTTLE_START + np.array([0.08, 0.06, 0.16]), rot_start, q_now=q_start
    )
    if sol_side_a is not None and sol_side_b is not None:
        is_clr, _ = path_is_clear_generic(env, "left", [sol_side_a.q, sol_side_b.q], min_clearance_m=0.020)
        assert not is_clr


def test_plan_minimal_handover_anchors_to_q_now():
    env = _KinematicMockEnv()
    ctrl = _StubController(env)
    # Place red_cube held by left arm near left workspace
    ee_l, rot_l = env.ee_pose("left")
    env._held["left"] = "red_cube"
    env._objects["red_cube"] = (ee_l + rot_l @ np.array([-0.0066, 0.0, -0.1634]), np.eye(3))
    plan = plan_minimal_handover(
        env, ctrl, "left", "red_cube", destination_hint=np.array([0.46, -0.22, 1.002])
    )
    assert plan is not None
    assert plan.coupled_residual <= 0.004
    assert plan.total_joint_l1 < 12.0
    unweighted_l1 = float(
        np.sum(np.abs(plan.donor_q - env.arm_qpos("left")))
        + np.sum(np.abs(plan.receiver_q_standoff - env.arm_qpos("right")))
        + np.sum(np.abs(plan.receiver_q_pinch - plan.receiver_q_standoff))
    )
    assert unweighted_l1 < 10.0


def test_plan_minimal_safe_retreat_skips_unnecessary_home_swing():
    env = _KinematicMockEnv()
    ctrl = _StubController(env)
    # Pose right arm slightly offset from home, already well clear of both cubes
    q_offset = env.home_arm_qpos("right") + np.array([0.1, 0.1, -0.1, 0.1, 0.0, 0.0, 0.0])
    env.set_arm("right", q_offset)
    route, effort, mode = plan_minimal_safe_retreat(env, ctrl, "right", min_clearance_m=0.040)
    assert mode == "already_clear"
    assert effort == 0.0
    assert np.allclose(route[-1], q_offset)


def test_body_executor_closed_loop_pour_mock_fluid():
    env = _KinematicMockEnv(scene_profile="wine")
    ctrl = _StubController(env)
    body = BodyExecutor(env, ctrl)

    # Simulate holding wine_bottle at BOTTLE_START
    ee_l, rot_l = env.ee_pose("left")
    # Put left EE near bottle neck in upright grasp orientation so IK along pour stays comfortable
    q_grasp = solve_minimal_ik(
        env,
        ctrl,
        "left",
        BOTTLE_START + np.array([0.0, 0.0, 0.12]) - rot_l @ np.array([-0.0066, 0.0, -0.1634]),
        np.array([[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]], dtype=float),
        q_now=env.home_arm_qpos("left"),
        free_z_rot=True,
    )
    assert q_grasp is not None
    env.set_arm("left", q_grasp.q)
    env._held["left"] = "wine_bottle"

    res = body.transport_constrained(
        "left",
        "wine_bottle",
        PourConstraint(target_vessel="wine_glass", target_volume_ml=20.0, max_spill_ml=0.1, upright_return=True),
    )
    assert res["poured_ml"] == pytest.approx(20.0, abs=5.0)
    assert res["spilled_ml"] <= 0.1
    assert res["bottle_released"] is True
    assert min(row["vessel_clearance_mm"] for row in res["fluid_trace"] if "vessel_clearance_mm" in row) >= 0.0


def test_brain_compiles_unknown_wine_grass_instruction_and_contract():
    state = {
        "sim_time": 0.0,
        "objects": [
            {"id": "wine_bottle", "position": BOTTLE_START.tolist(), "type": "bottle"},
            {"id": "wine_glass", "position": GLASS_START.tolist(), "type": "glass"},
        ],
        "targets": [{"id": "wine_glass", "position": (GLASS_START + np.array([0.0, 0.0, 0.143])).tolist()}],
        "robot": {
            "available_arms": ["left", "right"],
            "left_arm": {"held_object": None},
            "right_arm": {"held_object": None},
        },
    }
    compiled = Brain.compile_instruction("wineをgrassにこぼさずにきれいに注ぐ", state)
    assert compiled is not None
    program, goals, assumptions = compiled
    assert len(goals) == 1
    assert goals[0].kind == "pour"
    assert goals[0].obj == "wine_bottle"
    assert goals[0].target == "wine_glass"
    assert goals[0].max_spill_ml <= 0.1
    assert any("grass" in a for a in assumptions)

    plan = Brain.build_agent_plan("wineをgrassにこぼさずにきれいに注ぐ", program, state, goals, assumptions=assumptions)
    source = requested_program(plan)
    contract = TaskContract.freeze("wineをgrassにこぼさずにきれいに注ぐ", plan, source)
    assert plan.planning_evidence["body_architecture"] is True
    assert len(Brain.deserialize_goals(plan.planning_evidence["body_goal_specs"])) == 1
    assert len(contract.checks()) == 1


def test_brain_and_body_support_pour_style_keep_holding_pour_all_and_small_volume():
    state_full = {
        "sim_time": 0.0,
        "objects": [
            {"id": "wine_bottle", "type": "bottle", "position": [0.44, 0.29, 1.091]},
            {"id": "wine_glass", "type": "glass", "position": [0.62, 0.06, 1.006]},
        ],
        "targets": [{"id": "wine_glass", "position": [0.62, 0.06, 1.149]}],
        "robot": {
            "available_arms": ["left", "right"],
            "left_arm": {"held_object": None},
            "right_arm": {"held_object": None},
        },
        "fluid": {"bottle_ml": 85.0, "glass_ml": 0.0, "glass_capacity_ml": 132.16, "glass_comfortable_ml": 73.08},
    }
    compiled_all = Brain.compile_instruction("ゆっくりワインを全部注いで、ボトルは持ったままにして", state_full)
    assert compiled_all is not None
    _, goals_all, _ = compiled_all
    assert goals_all[0].pour_style == "slow"
    assert goals_all[0].pour_all is True
    assert goals_all[0].upright_return is False
    assert goals_all[0].volume_ml >= 80.0

    # Round-trip serialize/deserialize preserves pour_style and pour_all
    rt = Brain.deserialize_goals(Brain.serialize_goals(goals_all))
    assert rt[0].pour_style == "slow" and rt[0].pour_all is True and rt[0].upright_return is False

    # Small 3 mL pour works (previously rejected below 5 mL)
    compiled_small = Brain.compile_instruction("ワインをグラスに3ml素早く注いで", state_full)
    assert compiled_small is not None
    _, goals_small, _ = compiled_small
    assert goals_small[0].volume_ml == pytest.approx(3.0)
    assert goals_small[0].pour_style == "fast"
    assert goals_small[0].upright_return is True

    # Mock closed-loop pour with keep_holding (upright_return=False) keeps holding the bottle
    env = _KinematicMockEnv(scene_profile="wine")
    ctrl = _StubController(env)
    body = BodyExecutor(env, ctrl)
    _, rot_l = env.ee_pose("left")
    q_grasp = solve_minimal_ik(
        env,
        ctrl,
        "left",
        BOTTLE_START + np.array([0.0, 0.0, 0.12]) - rot_l @ np.array([-0.0066, 0.0, -0.1634]),
        np.array([[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]], dtype=float),
        q_now=env.home_arm_qpos("left"),
        free_z_rot=True,
    )
    assert q_grasp is not None
    env.set_arm("left", q_grasp.q)
    env._held["left"] = "wine_bottle"
    res = body.transport_constrained(
        "left",
        "wine_bottle",
        PourConstraint(
            target_vessel="wine_glass",
            target_volume_ml=15.0,
            max_spill_ml=0.1,
            upright_return=False,
            pour_style="slow",
        ),
    )
    assert res["poured_ml"] == pytest.approx(15.0, abs=4.0)
    assert res["bottle_released"] is False
    assert res["bottle_held"] is True
    assert env.pinch_established("wine_bottle", "left") is True


def test_universal_brain_body_modifiers_and_ops_work_across_all_actions():
    from backend.app.body.contracts import BodyGoal, PoseFreedom, SafetyConstraints
    from backend.app.planning.task_program import TaskAction, TaskProgram, compile_program

    mixed_state = {
        "sim_time": 0.0,
        "objects": [
            {"id": "red_cube", "type": "cube", "position": [0.46, 0.20, 1.022]},
            {"id": "blue_cube", "type": "cube", "position": [0.46, -0.20, 1.022]},
            {"id": "wine_bottle", "type": "bottle", "position": [0.44, 0.29, 1.091]},
            {"id": "wine_glass", "type": "glass", "position": [0.62, 0.06, 1.006], "graspable": False},
        ],
        "targets": [
            {"id": "blue_zone", "position": [0.46, -0.22, 1.002]},
            {"id": "green_zone", "position": [0.46, 0.22, 1.002]},
            {"id": "center", "position": [0.50, 0.0, 1.008]},
        ],
        "robot": {
            "available_arms": ["left", "right"],
            "left_arm": {"held_object": None},
            "right_arm": {"held_object": None},
        },
    }

    # 1) Universal speed/careful/keep_holding across place, handover, move, approach, and bottle placement
    prog = TaskProgram(
        actions=[
            TaskAction(op="approach", object="red_cube", arm="left", speed="slow", careful=True),
            TaskAction(op="pick", object="red_cube", arm="left", speed="slow"),
            TaskAction(op="move", arm="left", direction="up", distance_cm=10.0, speed="slow", careful=True),
            TaskAction(op="place", object="red_cube", target="wine_glass", relation="left_of", speed="slow", careful=True, keep_holding=True),
            TaskAction(op="open", object="red_cube", arm="left"),
            TaskAction(op="place", object="wine_bottle", target="center", arm="left", speed="slow", careful=True),
        ]
    )
    assert Brain.supports_program(prog) is True
    compiled = compile_program(prog, mixed_state)
    assert compiled is not None
    goals = Brain.goals_from_program(prog, mixed_state, instruction="ゆっくり慎重に動かして")
    assert [g.kind for g in goals] == ["approach", "hold", "move_relative", "place", "release", "place"]
    assert all(g.speed == "slow" for g in goals)
    assert goals[0].careful is True and goals[0].safety.min_obstacle_clearance_m >= 0.030
    assert goals[3].keep_holding is True
    assert goals[5].freedom.symmetric_faces == 0  # cylindrical wine bottle auto-freedom

    # Round-trip serialize/deserialize preserves all universal modifiers & new goal kinds
    rt = Brain.deserialize_goals(Brain.serialize_goals(goals))
    assert [g.kind for g in rt] == [g.kind for g in goals]
    assert rt[0].careful is True and rt[3].keep_holding is True and rt[2].direction == "up"

    # 2) Execute move_relative & approach & keep_holding place on kinematic mock BodyExecutor
    env = _KinematicMockEnv(scene_profile="cubes")
    ctrl = _StubController(env)
    body = BodyExecutor(env, ctrl)
    records = body.run_goals([
        BodyGoal(kind="approach", obj="red_cube", arm="left", speed="slow", careful=True),
        BodyGoal(kind="hold", obj="red_cube", arm="left", speed="slow"),
        BodyGoal(kind="move_relative", arm="left", direction="up", distance_cm=8.0, speed="slow", careful=True),
    ])
    assert len(records) == 3
    assert records[0]["skill"] == "approach_object"
    assert records[2]["skill"] == "move_relative"
    assert records[2]["achieved_displacement_m"] == pytest.approx(0.08, abs=0.015)
    assert env.pinch_established("red_cube", "left") is True

    # 3) Cluttered mixed-scene wine_bottle grasp, careful move_relative, and tall-object table release height
    mixed_env = _KinematicMockEnv(scene_profile="wine")
    mixed_env._objects["red_cube"] = (np.array([0.44, 0.15, 1.032]), np.eye(3))
    mixed_env._objects["blue_cube"] = (np.array([0.50, -0.22, 1.032]), np.eye(3))
    mixed_ctrl = _StubController(mixed_env)
    mixed_body = BodyExecutor(mixed_env, mixed_ctrl)
    # 3a) Table release height adapts to object geometry (tall bottle does not slam into table)
    assert mixed_body._table_release_z("wine_bottle", np.array([0.50, 0.0, 1.008])) == pytest.approx(1.099, abs=0.008)
    assert mixed_body._table_release_z("red_cube", np.array([0.46, 0.22, 1.002])) == pytest.approx(1.040, abs=0.008)
    # 3b) Careful move_relative up from tight home (23.8 mm above red_cube) succeeds cleanly
    rec_up = mixed_body.run_goals([
        BodyGoal(kind="move_relative", arm="left", direction="up", distance_cm=8.0, speed="slow", careful=True)
    ])[0]
    assert rec_up["achieved_displacement_m"] == pytest.approx(0.08, abs=0.015)
    # 3c) Reset and verify wine_bottle grasp succeeds even with careful=True (30 mm preferred clearance)
    mixed_env.set_arm("left", mixed_env.home_arm_qpos("left"))
    engaged = mixed_body.engage_contact(
        "left",
        "wine_bottle",
        PoseFreedom(free_z_rot=True, symmetric_faces=0),
        SafetyConstraints(min_obstacle_clearance_m=0.030, joint_limit_margin_rad=0.03, careful=True),
        preferred_yaw_deg=35.0,
    )
    assert mixed_env.pinch_established("wine_bottle", "left") is True
    assert engaged["object_rose_m"] > 0.015

    # 3d) Absent XML props (e.g. red_cube in wine-only scene or held cube) must never cause phantom collisions
    wine_only = _KinematicMockEnv(scene_profile="wine")
    wine_ctrl = _StubController(wine_only)
    _, rot_wine_home = wine_only.ee_pose("left")
    sol_cube_spot = solve_minimal_ik(
        wine_only, wine_ctrl, "left", np.array([0.44, 0.15, 1.14]), rot_wine_home, q_now=wine_only.home_arm_qpos("left")
    )
    assert sol_cube_spot is not None
    clear_no_ghost, _ = path_is_clear_generic(
        wine_only, "left", [wine_only.home_arm_qpos("left"), sol_cube_spot.q],
        objects={"blue_cube": (np.array([0.50, -0.22, 1.032]), np.eye(3))}, min_clearance_m=0.015,
    )
    assert clear_no_ghost is True


def test_generic_category_nouns_container_fit_and_non_cube_goal_domain(monkeypatch):
    from backend.app.planning.agent_planner import AgentPlanner, PlannerProviderError
    from backend.app.planning.goal_search import compile_goal_program
    from backend.app.planning.references import allowed_category_objects
    from backend.app.planning.task_program import TaskAction, TaskGoal, TaskProgram, compile_program

    mixed_state = {
        "objects": [
            {"id": "red_cube", "type": "cube", "position": [0.44, 0.15, 1.032], "bounds": [[0.418, 0.128, 1.010], [0.462, 0.172, 1.054]]},
            {"id": "blue_cube", "type": "cube", "position": [0.50, -0.22, 1.032], "bounds": [[0.478, -0.242, 1.010], [0.522, -0.198, 1.054]]},
            {"id": "wine_bottle", "type": "bottle", "position": [0.44, 0.29, 1.091], "bounds": [[0.413, 0.263, 1.006], [0.467, 0.317, 1.216]]},
            {"id": "wine_glass", "type": "glass", "graspable": False, "position": [0.62, 0.06, 1.006], "bounds": [[0.588, 0.028, 1.006], [0.652, 0.092, 1.149]]},
        ],
        "targets": [
            {"id": "blue_zone", "position": [0.46, -0.22, 1.002]},
            {"id": "green_zone", "position": [0.46, 0.22, 1.002]},
            {"id": "wine_glass", "position": [0.62, 0.06, 1.149]},
        ],
        "robot": {"available_arms": ["left", "right"], "left_arm": {"held_object": None}, "right_arm": {"held_object": None}},
        "workspace": {"table_height_m": 1.006},
    }

    # 1) Generic category noun unlocks matching objects without weakening specific-color rejection
    assert allowed_category_objects("キューブをグラスにいれて", mixed_state) == {"red_cube", "blue_cube"}
    assert allowed_category_objects("赤いキューブを左へ", mixed_state) == set()
    assert allowed_category_objects("青いやつを右手で保持して", mixed_state) == set()

    # 2) GoalDomain supports non-cube targets (wine_glass) & non-cube graspable objects (wine_bottle)
    plan_near_glass = compile_goal_program(
        TaskProgram(goals=[TaskGoal(type="relative_placement", object="red_cube", target="wine_glass", relation="near")]),
        mixed_state,
    )
    assert any(s.skill == "move_to_object" and s.target == "wine_glass" and s.relation == "near" for s in plan_near_glass.steps)

    plan_bottle = compile_goal_program(
        TaskProgram(goals=[TaskGoal(type="placement", object="wine_bottle", target="center")]),
        mixed_state,
    )
    assert any(s.skill == "move_to_target" and s.target == "center" for s in plan_bottle.steps)

    # 3) Container 'in' checks real physical geometry: 44 mm cube refused cleanly for 38 mm glass,
    #    while a 24 mm small object compiles cleanly to relation='in'
    planner = AgentPlanner()
    planner.enabled = planner.local_enabled = True
    monkeypatch.setattr(
        planner,
        "_ai_plan",
        lambda *args: {
            "payload": {"goals": [{"type": "relative_placement", "object": "red_cube", "target": "wine_glass", "relation": "in"}]},
            "raw": "cube_in_glass",
        },
    )
    with pytest.raises(PlannerProviderError, match="38 mm") as exc_info:
        planner.plan("キューブをグラスにいれて", mixed_state)
    assert exc_info.value.category == "UNSUPPORTED_TASK"

    small_state = {
        **mixed_state,
        "objects": [
            *mixed_state["objects"],
            {"id": "ice_cube", "type": "cube", "position": [0.44, 0.10, 1.018], "bounds": [[0.428, 0.088, 1.006], [0.452, 0.112, 1.030]]},
        ],
    }
    plan_small_in = compile_program(
        TaskProgram(actions=[TaskAction(op="place", object="ice_cube", target="wine_glass", relation="in")]),
        small_state,
    )
    assert any(s.skill == "move_to_object" and s.target == "wine_glass" and s.relation == "in" for s in plan_small_in.steps)


def test_held_object_swept_collision_detects_obstacles_table_and_plans_detour():
    from backend.app.body.solver import HeldObjectSpec

    # Set up mixed scene where left arm holds tall wine_bottle (~21 cm) at y=+0.29,
    # while red_cube sits directly along the horizontal carry path at y=+0.15.
    env = _KinematicMockEnv(scene_profile="wine")
    env._objects["red_cube"] = (np.array([0.44, 0.15, 1.032]), np.eye(3))
    ctrl = _StubController(env)

    # Pose left arm holding wine_bottle upright 3.5 cm above table (bottle bottom ~1.041, red_cube top ~1.054)
    q_home = env.home_arm_qpos("left")
    _, rot_h = env.ee_pose("left")
    bottle_start = np.array([0.44, 0.28, 1.126])
    grasp_off = np.array([-0.0066, 0.0, -0.1634])
    sol_start = solve_minimal_ik(
        env, ctrl, "left", bottle_start, rot_h, q_now=q_home, free_z_rot=False,
        pos_offset_in_rot=grasp_off, obj_center=bottle_start,
    )
    assert sol_start is not None
    env.set_arm("left", sol_start.q)
    ee_s, rot_s = env.ee_pose("left")
    env._objects["wine_bottle"] = (ee_s + rot_s @ grasp_off, np.eye(3))
    env._held["left"] = "wine_bottle"

    spec = HeldObjectSpec.from_env(env, "left", "wine_bottle")
    # Destination on the opposite side of red_cube at the same low height:
    # the ARM itself is high (EE z ~ 1.29), so without held_object it looks clear,
    # but the BOTTLE BASE sweeps straight through red_cube!
    bottle_dest = np.array([0.44, 0.04, 1.126])
    sol_dest = solve_minimal_ik(
        env, ctrl, "left", bottle_dest, rot_s, q_now=sol_start.q, free_z_rot=False,
        pos_offset_in_rot=grasp_off, obj_center=bottle_dest,
    )
    assert sol_dest is not None
    carry_objs = {"red_cube": env.object_pose("red_cube"), "wine_glass": env.object_pose("wine_glass")}

    # Direct line WITHOUT held_object misses the bottle-base collision; WITH held_object catches it!
    direct_with_held, gap_direct = path_is_clear_generic(
        env, "left", [sol_start.q, sol_dest.q], objects=carry_objs, min_clearance_m=0.005, held_object=spec
    )
    assert direct_with_held is False and gap_direct < 0.005

    # plan_minimal_transit with held_object automatically inserts a lifted detour (> 2 waypoints)
    route, gap_route = plan_minimal_transit(
        env, ctrl, "left", sol_dest.q, q_start=sol_start.q, objects=carry_objs,
        min_clearance_m=0.015, allow_clearance_exit=True, held_object=spec,
    )
    assert route is not None
    assert len(route) >= 3
    assert gap_route >= 0.005

    # Held-object table penetration check: lowering bottle 6 cm into the table must be rejected!
    bottle_into_table = np.array([0.44, 0.28, 1.045])  # bottom = 1.045 - 0.085 = 0.960 < table 1.006
    sol_table = solve_minimal_ik(
        env, ctrl, "left", bottle_into_table, rot_s, q_now=sol_start.q, free_z_rot=False,
        pos_offset_in_rot=grasp_off, obj_center=bottle_into_table,
    )
    assert sol_table is not None
    table_ok, table_gap = path_is_clear_generic(
        env, "left", [sol_start.q, sol_table.q], objects=carry_objs, min_clearance_m=0.005, held_object=spec
    )
    assert table_ok is False and table_gap < 0.0


def test_brain_collapses_pick_handover_place_with_free_z_rot():
    state = {
        "objects": [
            {"id": "red_cube", "position": [0.46, 0.22, 1.022], "type": "cube"},
            {"id": "blue_cube", "position": [0.46, -0.22, 1.022], "type": "cube"},
        ],
        "targets": [
            {"id": "blue_zone", "position": [0.46, -0.22, 1.002]},
            {"id": "green_zone", "position": [0.46, 0.22, 1.002]},
        ],
        "robot": {
            "available_arms": ["left", "right"],
            "left_arm": {"held_object": None},
            "right_arm": {"held_object": None},
        },
    }
    prog = TaskProgram(
        actions=[
            TaskAction(op="pick", object="red_cube"),
            TaskAction(op="place", object="red_cube", target="blue_zone"),
            TaskAction(op="pick", object="blue_cube"),
            TaskAction(op="place", object="blue_cube", target="green_zone"),
        ]
    )
    goals = Brain.goals_from_program(prog, state, instruction="赤を青に置いて、青を緑に置いて")
    assert len(goals) == 2
    assert goals[0].kind == "place"
    assert goals[0].obj == "red_cube"
    assert goals[0].target == "blue_zone"
    assert goals[0].freedom.free_z_rot is True
    assert goals[0].arm is None


def test_fluid_pour_model_hydrostatics_ballistics_and_slosh():
    bottle = VesselProfile.wine_bottle(particle_size=0.0035)
    model = FluidPourModel(bottle, target_inner_radius_m=0.019)

    # Full bottle must spill at a shallower tilt than a nearly empty bottle
    onset_full = model.spillover_onset_angle_deg(150.0)
    onset_mid = model.spillover_onset_angle_deg(42.26)
    onset_low = model.spillover_onset_angle_deg(20.0)
    assert 60.0 < onset_full < onset_mid < onset_low < 120.0

    # Below onset -> zero hydrostatic head & zero exit speed; above onset -> positive flow & carry
    below = model.predict_jet_carry(onset_mid - 3.0, 42.26, 0.024)
    above = model.predict_jet_carry(onset_mid + 8.0, 42.26, 0.024)
    assert below.head_m == 0.0 and below.exit_speed_m_s == 0.0 and below.est_flow_ml_s == 0.0
    assert above.head_m > 0.004 and above.exit_speed_m_s > 0.2 and above.est_flow_ml_s > 2.0
    assert 0.005 < above.jet_carry_m < 0.035

    # Mouth aiming offset must vary smoothly across onset (no discontinuous jump) and stay inside glass radius
    offsets = [model.recommended_mouth_offset_xy(a, 42.26, 0.024) for a in np.linspace(0.0, onset_mid + 12.0, 40)]
    assert offsets[0] > model.target_inner_radius_m + bottle.outer_radius
    assert all(abs(offsets[i + 1] - offsets[i]) < 0.015 for i in range(len(offsets) - 1))
    assert 0.002 <= offsets[-1] <= 0.65 * model.target_inner_radius_m

    max_omega, max_alpha = model.slosh_angular_limits()
    assert 10.0 <= max_omega <= 45.0
    assert 30.0 <= max_alpha <= 150.0

    # Generic unseen cylindrical pitcher built strictly from AABB bounds
    generic = VesselProfile.from_bounds(
        lower=[0.40, 0.20, 1.00],
        upper=[0.48, 0.28, 1.16],
        origin=[0.44, 0.24, 1.06],
    )
    gen_model = FluidPourModel(generic, target_inner_radius_m=0.030)
    assert gen_model.total_cavity_ml > 200.0
    assert 50.0 < gen_model.spillover_onset_angle_deg(120.0) < 100.0


def test_path_is_clear_generic_strict_when_exit_disabled_and_at_destination():
    env = _KinematicMockEnv(scene_profile="wine")
    home_l = env.home_arm_qpos("left")
    # Left model_home has ~23.8 mm clearance from wine_bottle: must fail 40 mm, pass 15 mm
    clr_40, gap_40 = path_is_clear_generic(env, "left", [home_l, home_l], min_clearance_m=0.040, allow_clearance_exit=False)
    assert not clr_40 and gap_40 < 0.040

    q_far = home_l + np.array([0.0, -0.3, 0.0, 0.0, 0.0, 0.0, 0.0])
    clr_dest_40, _ = path_is_clear_generic(env, "left", [q_far, home_l], min_clearance_m=0.040, allow_clearance_exit=True)
    assert not clr_dest_40

    clr_15, gap_15 = path_is_clear_generic(env, "left", [home_l, home_l], min_clearance_m=0.015, allow_clearance_exit=False)
    assert clr_15 and gap_15 >= 0.015


def test_plan_minimal_safe_retreat_wine_and_blocked_park_above_home():
    # 1) In wine scene, prefer_home=True returns cleanly to model_home even from a clear perturbed pose
    env_wine = _KinematicMockEnv(scene_profile="wine")
    ctrl_wine = _StubController(env_wine)
    home_l = env_wine.home_arm_qpos("left")
    _, rot_h = env_wine.arm_kinematics("left").evaluate(home_l)[:2]
    sol_pert = solve_minimal_ik(
        env_wine, ctrl_wine, "left", np.array([0.42, 0.05, 1.24]), rot_h, q_now=home_l, free_z_rot=False
    )
    assert sol_pert is not None
    env_wine.set_arm("left", sol_pert.q)
    route, _, mode = plan_minimal_safe_retreat(env_wine, ctrl_wine, "left", prefer_home=True)
    assert mode in {"model_home", "transit_home"}
    assert np.allclose(route[-1], home_l)

    # 2) When model_home itself is blocked (stacked cube under home), park upright above home (no wrist twist)
    env_blk = _KinematicMockEnv(
        initial_objects={
            "red_cube": np.array([0.44, 0.15, 1.031]),
            "blue_cube": np.array([0.44, 0.15, 1.083]),
        }
    )
    ctrl_blk = _StubController(env_blk)
    home_blk = env_blk.home_arm_qpos("left")
    _, rot_blk = env_blk.arm_kinematics("left").evaluate(home_blk)[:2]
    sol_blk_start = solve_minimal_ik(
        env_blk, ctrl_blk, "left", np.array([0.44, 0.24, 1.24]), rot_blk, q_now=home_blk, free_z_rot=False
    )
    assert sol_blk_start is not None
    env_blk.set_arm("left", sol_blk_start.q)
    route_blk, _, mode_blk = plan_minimal_safe_retreat(env_blk, ctrl_blk, "left", prefer_home=True)
    assert mode_blk.startswith("park_above_home_")
    _, home_rot = env_blk.arm_kinematics("left").evaluate(env_blk.home_arm_qpos("left"))[:2]
    _, end_rot = env_blk.arm_kinematics("left").evaluate(route_blk[-1])[:2]
    # Upright rotation matches model_home orientation cleanly
    assert np.linalg.norm(end_rot - home_rot) < 0.05


def test_brain_compiles_home_instruction_and_arm_scope():
    from backend.app.planning.language_fallback import parse_fallback

    state = {
        "objects": [{"id": "red_cube", "position": [0.46, 0.20, 1.022], "type": "cube"}],
        "targets": [{"id": "blue_zone", "position": [0.46, -0.22, 1.002]}],
        "robot": {"available_arms": ["left", "right"], "left_arm": {"held_object": None}, "right_arm": {"held_object": None}},
    }
    prog_all = parse_fallback("ホームに戻って", state)
    assert prog_all.actions[0].op == "home" and prog_all.actions[0].arm is None
    goals_all = Brain.goals_from_program(prog_all, state, instruction="ホームに戻って", explicit_arms=set())
    assert len(goals_all) == 1 and goals_all[0].kind == "safe_retreat" and goals_all[0].arm is None

    prog_left = parse_fallback("左腕をホームに戻して", state)
    assert prog_left.actions[0].op == "home" and prog_left.actions[0].arm == "left"
    goals_left = Brain.goals_from_program(prog_left, state, instruction="左腕をホームに戻して", explicit_arms={"left"})
    assert len(goals_left) == 1 and goals_left[0].kind == "safe_retreat" and goals_left[0].arm == "left"


def test_plan_minimal_safe_retreat_two_stage_around_tall_bottle():
    env = _KinematicMockEnv(scene_profile="wine")
    orig_bounds = env.object_bounds

    def _tall_wine_bounds(name: str) -> np.ndarray:
        if name == "wine_bottle":
            p = env.object_pose("wine_bottle")[0]
            return np.array([[p[0] - 0.027, p[1] - 0.027, 1.006], [p[0] + 0.027, p[1] + 0.027, 1.216]])
        return orig_bounds(name)

    env.object_bounds = _tall_wine_bounds  # type: ignore[method-assign]
    ctrl = _StubController(env)
    home_l = env.home_arm_qpos("left")
    rot_start = np.array([
        [0.1190, -0.0474, -0.9918],
        [0.0530, 0.9977, -0.0413],
        [0.9915, -0.0477, 0.1213],
    ])
    sol_start = solve_minimal_ik(
        env, ctrl, "left", np.array([0.2538, 0.2652, 1.2380]), rot_start, q_now=home_l, free_z_rot=False
    )
    assert sol_start is not None
    env.set_arm("left", sol_start.q)
    route, _, mode = plan_minimal_safe_retreat(env, ctrl, "left", prefer_home=True)
    assert mode == "transit_home"
    assert len(route) >= 3
    assert np.allclose(route[-1], home_l)
    clear, _ = path_is_clear_generic(env, "left", route, min_clearance_m=0.015, allow_clearance_exit=True)
    assert clear


def test_brain_pour_capacity_selection_and_bounds():
    from backend.app.simulation.genesis_backend.wine import BOTTLE_START, GLASS_START, glass_capacity_metrics

    state = {
        "sim_time": 0.0,
        "objects": [
            {"id": "wine_bottle", "position": BOTTLE_START.tolist(), "type": "bottle"},
            {"id": "wine_glass", "position": GLASS_START.tolist(), "type": "glass"},
        ],
        "targets": [{"id": "wine_glass", "position": (GLASS_START + np.array([0.0, 0.0, 0.143])).tolist()}],
        "robot": {
            "available_arms": ["left", "right"],
            "left_arm": {"held_object": None},
            "right_arm": {"held_object": None},
        },
        "fluid": {"bottle_ml": 42.26, "glass_ml": 0.0, **glass_capacity_metrics(0.0, 42.26)},
    }
    compiled = Brain.compile_instruction("wineをgrassにこぼさずにきれいに注ぐ", state)
    assert compiled is not None
    _, goals, _ = compiled
    assert len(goals) == 1 and goals[0].kind == "pour"
    assert goals[0].volume_ml == pytest.approx(37.0)

    # Explicit out-of-reserve amount must fail closed rather than falling back to default
    assert Brain.compile_instruction("wineをgrassに80ml注ぐ", state) is None
    assert Brain.compile_instruction("wineをgrassに200ml注ぐ", state) is None


def test_plan_minimal_handover_upright_only_keeps_cube_flat():
    env = _KinematicMockEnv()
    ctrl = _StubController(env)
    ee_r, rot_r = env.ee_pose("right")
    env._held["right"] = "blue_cube"
    env._objects["blue_cube"] = (ee_r + rot_r @ np.array([-0.0066, 0.0, -0.1634]), np.eye(3))
    plan = plan_minimal_handover(
        env,
        ctrl,
        "right",
        "blue_cube",
        destination_hint=np.array([0.46, 0.20, 1.07]),
        upright_only=True,
    )
    assert plan is not None
    env.set_arm("right", plan.donor_q)
    _, cube_rot_at_handover = env.object_pose("blue_cube")
    up_alignment = float(np.max(np.abs(cube_rot_at_handover[2, :])))
    assert up_alignment > np.cos(np.deg2rad(10.0))


def test_transport_place_levels_tilted_cube_and_descends_vertically_on_stack():
    from backend.app.body.contracts import PlaceConstraint, PoseFreedom

    env = _KinematicMockEnv(
        initial_objects={
            "red_cube": np.array([0.46, 0.20, 1.022]),
            "blue_cube": np.array([0.40, 0.26, 1.12]),
        }
    )

    def _rot_aware_bounds(name: str) -> np.ndarray:
        p, r = env.object_pose(name)
        half = np.abs(r) @ np.array([0.022, 0.022, 0.022])
        return np.stack([p - half, p + half])

    env.object_bounds = _rot_aware_bounds  # type: ignore[method-assign]
    phases: list[tuple[str, np.ndarray]] = []

    class _TrackingCtrl(_StubController):
        def move_to_site(self, arm, target_position, target_rotation, *, planned_joints=None, phase="", **kwargs):
            res = super().move_to_site(
                arm, target_position, target_rotation, planned_joints=planned_joints, phase=phase, **kwargs
            )
            phases.append((phase, env.object_pose("blue_cube")[0].copy()))
            return res

    ctrl = _TrackingCtrl(env)
    body = BodyExecutor(env, ctrl)

    # Pose left arm tilted by 28 deg around X while holding blue_cube
    q_home = env.home_arm_qpos("left")
    _, rot_h = env.arm_kinematics("left").evaluate(q_home)[:2]
    tilted_rot = Rotation.from_euler("x", 28.0, degrees=True).as_matrix() @ rot_h
    sol_tilt = solve_minimal_ik(
        env,
        ctrl,
        "left",
        np.array([0.40, 0.26, 1.12]),
        tilted_rot,
        q_now=q_home,
        free_z_rot=False,
        pos_offset_in_rot=np.array([-0.0066, 0.0, -0.1634]),
        obj_center=np.array([0.40, 0.26, 1.12]),
    )
    assert sol_tilt is not None
    env.set_arm("left", sol_tilt.q)
    ee_l, rot_l = env.ee_pose("left")
    cube_pos = ee_l + rot_l @ np.array([-0.0066, 0.0, -0.1634])
    cube_rot_tilted = Rotation.from_euler("x", 28.0, degrees=True).as_matrix()
    env._objects["blue_cube"] = (cube_pos, cube_rot_tilted)
    env._held["left"] = "blue_cube"

    res = body.transport_constrained(
        "left",
        "blue_cube",
        PlaceConstraint(target="red_cube", relation="on", freedom=PoseFreedom(free_z_rot=True, upright_only=True)),
    )
    final_pos, final_rot = env.object_pose("blue_cube")
    assert float(np.max(np.abs(final_rot[2, :]))) > np.cos(np.deg2rad(5.0))
    assert np.linalg.norm(final_pos[:2] - np.array([0.46, 0.20])) < 0.005
    # Must settle at flat stacked height (red_cube top 1.044 + flat half 0.022 + 0.003 = 1.069), not inflated ~1.078
    assert res["desired"][2] == pytest.approx(1.069, abs=0.003)
    assert any(p == "carry_level" for p, _ in phases)
    assert any(p == "carry_descend" for p, _ in phases)
    carry_pos = next(pos for p, pos in phases if p == "carry")
    descend_pos = next(pos for p, pos in phases if p == "carry_descend")
    assert carry_pos[2] - descend_pos[2] >= 0.030
    assert np.linalg.norm(carry_pos[:2] - descend_pos[:2]) < 0.004


def test_release_contact_keeps_orientation_and_approach_unavailable_recoverable():
    from backend.app.agent.task_agent import RECOVERABLE

    assert "APPROACH_PATH_UNAVAILABLE" in RECOVERABLE

    env = _KinematicMockEnv()
    ctrl = _StubController(env)
    body = BodyExecutor(env, ctrl)
    q_h = env.home_arm_qpos("left")
    _, rot_before = env.ee_pose("left")
    env.set_arm("left", q_h)
    body.release_contact("left", None, retreat_dist_m=0.05)
    _, rot_after = env.ee_pose("left")
    rot_err = float(np.arccos(np.clip((np.trace(rot_before.T @ rot_after) - 1.0) * 0.5, -1.0, 1.0)))
    assert np.rad2deg(rot_err) < 2.5


def test_fluid_pour_model_onset_lut_matches_exact_bisection():
    bottle = VesselProfile.wine_bottle(particle_size=0.0035)
    model = FluidPourModel(bottle, target_inner_radius_m=0.019)

    volumes = [5.0, 12.0, 20.0, 30.0, 42.26, 80.0, 140.0]
    onsets = [model.spillover_onset_angle_deg(v) for v in volumes]
    # Monotonically non-increasing with volume
    assert all(onsets[i] >= onsets[i + 1] - 1e-6 for i in range(len(onsets) - 1))

    for vol, onset_lut in zip(volumes, onsets):
        lo, hi = 0.0, 160.0
        for _ in range(28):
            mid = 0.5 * (lo + hi)
            if model.hydrostatic_head_m(mid, vol) > 1e-5:
                hi = mid
            else:
                lo = mid
        onset_exact = 0.5 * (lo + hi)
        assert abs(onset_lut - onset_exact) < 0.6, f"vol={vol}: lut={onset_lut:.3f} vs exact={onset_exact:.3f}"


def test_wait_gripper_early_exits_on_settle_and_handles_minimal_mock():
    from backend.app.control.motion import OpenArmV2Controller

    class _SettlingEnv:
        timestep = 0.003

        def __init__(self):
            self.steps = 0
            self.pos = 0.044
            self.target = 0.044

        def gripper_target(self, side, closed):
            return 0.0 if closed else 0.044

        def set_gripper(self, side, value):
            self.target = float(value)

        def gripper_position(self, side):
            return self.pos

        def step(self, count=1):
            self.steps += count
            # Converge quickly toward target
            self.pos += (self.target - self.pos) * min(1.0, 0.35 * count)

    env = _SettlingEnv()
    ctrl = OpenArmV2Controller(env, motion_speed=1.0, configure_motors=False)
    res_close = ctrl.wait_gripper("left", closed=True, seconds=0.65)
    assert res_close.success
    assert env.steps * env.timestep >= 0.18
    assert env.steps * env.timestep < 0.40  # exited early instead of idling full 0.65 s

    steps_before_open = env.steps
    res_open = ctrl.wait_gripper("left", closed=False, seconds=0.65)
    assert res_open.success
    open_elapsed = (env.steps - steps_before_open) * env.timestep
    assert open_elapsed >= 0.04 and open_elapsed < 0.25

    class _MinimalMockEnv:
        timestep = 0.003

        def __init__(self):
            self.steps = 0

        def gripper_target(self, side, closed):
            return 0.0 if closed else 0.044

        def set_gripper(self, side, value):
            pass

        def step(self, count=1):
            self.steps += count

    minimal = _MinimalMockEnv()
    ctrl_min = OpenArmV2Controller(minimal, motion_speed=1.0, configure_motors=False)
    assert ctrl_min.wait_gripper("left", closed=True, seconds=0.15).success
    assert minimal.steps == int(0.15 / minimal.timestep)


def test_brain_lowers_typed_program_for_arbitrary_objects_and_deduplicates_checks():
    from backend.app.planning.task_program import TaskAction, TaskProgram

    generic_state = {
        "objects": [
            {"id": "beaker_alpha", "position": [0.44, 0.20, 1.022], "type": "vessel"},
            {"id": "tray_beta", "position": [0.46, -0.18, 1.022], "type": "tray"},
        ],
        "targets": [{"id": "zone_gamma", "position": [0.55, -0.25, 1.000]}],
        "robot": {"left_arm": {"held_object": None}, "right_arm": {"held_object": None}},
    }

    # 1) pick + handover collapses into single handover goal with non-conflicting final check
    prog_ho = TaskProgram(
        actions=[
            TaskAction(op="pick", object="beaker_alpha", arm="left"),
            TaskAction(op="handover", object="beaker_alpha", arm="left", receiver="right"),
        ]
    )
    assert Brain.supports_program(prog_ho) is True
    goals_ho = Brain.goals_from_program(prog_ho, generic_state, explicit_arms={"left", "right"})
    assert len(goals_ho) == 1 and goals_ho[0].kind == "handover"
    assert goals_ho[0].obj == "beaker_alpha" and goals_ho[0].receiver == "right"
    plan_ho = Brain.build_agent_plan("transfer beaker_alpha", prog_ho, generic_state, goals_ho)
    assert plan_ho.goal["checks"] == [{"type": "holding", "object": "beaker_alpha", "arm": "right"}]

    # 2) pick + open lowers to hold -> release and deduplicates final check to released
    prog_rel = TaskProgram(
        actions=[
            TaskAction(op="pick", object="beaker_alpha"),
            TaskAction(op="open", object="beaker_alpha"),
        ]
    )
    assert Brain.supports_program(prog_rel) is True
    goals_rel = Brain.goals_from_program(prog_rel, generic_state)
    assert [g.kind for g in goals_rel] == ["hold", "release"]
    plan_rel = Brain.build_agent_plan("pick and release", prog_rel, generic_state, goals_rel)
    assert plan_rel.goal["checks"] == [{"type": "released", "object": "beaker_alpha"}]

    # 3) relative placement on arbitrary objects + home
    prog_rel_place = TaskProgram(
        actions=[
            TaskAction(op="place", object="beaker_alpha", target="tray_beta", relation="on"),
            TaskAction(op="home"),
        ]
    )
    goals_rp = Brain.goals_from_program(prog_rel_place, generic_state)
    assert [g.kind for g in goals_rp] == ["place", "safe_retreat"]
    assert goals_rp[0].obj == "beaker_alpha" and goals_rp[0].target == "tray_beta" and goals_rp[0].relation == "on"


def test_agent_planner_answer_observation_is_llm_backed_and_scene_agnostic(monkeypatch):
    import json
    from backend.app.planning.agent_planner import AgentPlanner, compact_scene

    state = {
        "objects": [{"id": "beaker_alpha", "position": [0.44, 0.20, 1.05], "held_by": []}],
        "targets": [{"id": "tray_beta", "position": [0.55, -0.20, 1.00]}],
        "robot": {"available_arms": ["left", "right"], "left_arm": {"held_object": None}, "right_arm": {"held_object": None}},
        "support_relations": [{"upper": "beaker_alpha", "lower": "tray_beta"}],
        "discourse": {"last_object": "beaker_alpha", "last_arm": "left"},
    }
    compact = compact_scene(state)
    assert compact["support_relations"] == [{"upper": "beaker_alpha", "lower": "tray_beta"}]
    assert compact["discourse"]["last_object"] == "beaker_alpha"

    # Disabled planner must return None (no canned regex answers)
    monkeypatch.delenv("AI_AND_API_KEY", raising=False)
    monkeypatch.delenv("AI_AND_BASE_URL", raising=False)
    monkeypatch.delenv("AI_AND_MODEL", raising=False)
    monkeypatch.setenv("OPENARM_LOCAL_PLANNER", "0")
    disabled = AgentPlanner()
    assert disabled.answer_observation("Where is beaker_alpha?", state) is None

    # Enabled planner delegates cleanly to the LLM using compact_scene
    monkeypatch.setenv("AI_AND_API_KEY", "sk-test")
    monkeypatch.setenv("AI_AND_BASE_URL", "https://example.invalid/v1")
    monkeypatch.setenv("AI_AND_MODEL", "test-model")
    enabled = AgentPlanner()
    seen = {}

    def fake_complete(messages, **kwargs):
        seen["payload"] = json.loads(messages[-1]["content"])
        if "Where" in seen["payload"]["instruction"]:
            return json.dumps({"is_query": True, "answer": "beaker_alpha is on tray_beta at (0.44, 0.20, 1.05) m."})
        return json.dumps({"is_query": False, "answer": None})

    monkeypatch.setattr(enabled, "_complete", fake_complete)
    reply = enabled.answer_observation("Where is beaker_alpha?", state)
    assert reply is not None and "beaker_alpha" in reply["answer"]
    assert seen["payload"]["observed_scene"]["support_relations"] == [{"upper": "beaker_alpha", "lower": "tray_beta"}]
    assert enabled.answer_observation("hello", state) is None


def test_body_executor_handover_from_unheld_and_release():
    from backend.app.body.contracts import BodyGoal, PoseFreedom, SafetyConstraints

    env = _KinematicMockEnv()
    ctrl = _StubController(env)
    body = BodyExecutor(env, ctrl)

    # Handover from unheld state must auto-acquire red_cube with left and transfer to right
    rec_ho = body.run_goals([BodyGoal(kind="handover", obj="red_cube", receiver="right")])[0]
    assert rec_ho["success"] is True
    assert env.pinch_established("red_cube", "right")
    assert not env.pinch_established("red_cube", "left")

    # Release must open right hand and leave red_cube unheld
    rec_rel = body.run_goals([BodyGoal(kind="release", obj="red_cube")])[0]
    assert rec_rel["success"] is True
    assert not env.pinch_established("red_cube", "right")


def test_amd_compat_globals_are_independent_and_macos_safe(monkeypatch):
    from pathlib import Path
    from backend.app.simulation import amd_compat

    assert hasattr(amd_compat, "_applied") and hasattr(amd_compat, "_egl_installed")
    assert amd_compat._applied is not amd_compat._egl_installed or amd_compat._applied is None

    monkeypatch.setattr(amd_compat.sys, "platform", "darwin")
    assert amd_compat.preload_system_libdrm()["preloaded"] is False
    assert amd_compat.install_ctypes_egl_platform()["installed"] is False

    # Ensure wine fast coupling avoids float atomic_max (unsupported on Apple Metal) and host-specific paths
    wine_src = (Path(__file__).resolve().parents[1] / "app" / "simulation" / "genesis_backend" / "wine.py").read_text()
    assert "qd.atomic_max" not in wine_src
    assert "/home/" not in wine_src and "/Users/" not in wine_src
    spec_src = (Path(__file__).resolve().parents[2] / "specs" / "brain-body-architecture.md").read_text()
    assert "/home/" not in spec_src and "/Users/" not in spec_src


def test_body_mode_preserves_destination_hand_preflight_refusal(monkeypatch):
    from backend.app.agent.task_agent import TaskAgent
    from backend.app.planning.agent_planner import AgentPlanner
    from backend.app.planning.task_program import GroundingError

    env = _KinematicMockEnv()
    ctrl = _StubController(env)

    class _MockExecutor:
        def __init__(self):
            self.env = env
            self.controller = ctrl

        def world_state(self):
            return {
                "sim_time": 0.0,
                "objects": [
                    {"id": "red_cube", "position": [0.44, 0.20, 1.022], "held_by": [], "touching": []},
                    {"id": "blue_cube", "position": [0.46, -0.18, 1.022], "held_by": [], "touching": []},
                ],
                "targets": [
                    {"id": "blue_zone", "position": [0.55, 0.25, 1.000]},
                    {"id": "green_zone", "position": [0.55, -0.25, 1.000]},
                ],
                "robot": {
                    "available_arms": ["left", "right"],
                    "left_arm": {"held_object": None},
                    "right_arm": {"held_object": None},
                },
                "support_relations": [],
                "capabilities": {"skills": ["approach_object", "grasp_object", "move_to_target", "release_object"]},
            }

    monkeypatch.setenv("OPENARM_BODY_PROTOTYPE", "1")
    monkeypatch.setenv("OPENARM_MEASURE_DESTINATION_HAND", "1")
    monkeypatch.setattr(
        "backend.app.agent.task_agent._run_preflight_safe",
        lambda ex, plan: {
            "available": True,
            "zones": {"green_zone": {"left": {"reachable": False, "best_residual_m": 0.12}, "right": {"reachable": True}}},
            "arms": [],
        },
    )
    agent = TaskAgent(_MockExecutor(), AgentPlanner())
    with pytest.raises(GroundingError, match="ARM_CANNOT_REACH"):
        agent.run("左手で赤いキューブを緑のゾーンに置いて")





