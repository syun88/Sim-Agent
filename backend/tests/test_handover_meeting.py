"""Where the hands meet is chosen by trying the candidates and keeping the best measured residual."""
import numpy as np
import pytest

from backend.app.simulation.openarm_v2 import handover


def test_the_candidates_include_the_point_the_cell_used_to_hard_code():
    points = dict(handover._meeting_points(np.array([0.30, 0.15, 1.05])))
    assert 'legacy_clip' in points
    # The legacy point is the old clip box, now expressed as a candidate rather than as the answer.
    assert points['legacy_clip'] == pytest.approx([0.40, 0.0, 1.10])
    assert any(name.startswith('offset_') for name in points)


def test_the_held_objects_own_position_is_a_candidate():
    cube = np.array([0.45, 0.02, 1.09])
    assert dict(handover._meeting_points(cube))['offset_+0.00_+0.00_+0.00'] == pytest.approx(cube)


def test_a_candidate_that_never_solved_cannot_win():
    solved = object()
    evaluations = [
        {'name': 'unsolvable', 'error': 0.001, 'solved': None},
        {'name': 'worse', 'error': 0.0025, 'solved': solved},
        {'name': 'best', 'error': 0.0009, 'solved': solved},
    ]
    winner = handover.select_winner(evaluations)
    assert winner['name'] == 'best'


def test_no_solvable_candidate_returns_none_instead_of_the_least_bad_label():
    assert handover.select_winner([{'name': 'a', 'error': 0.4, 'solved': None},
                                   {'name': 'b', 'error': None, 'solved': None}]) is None


def test_the_legacy_point_wins_only_if_it_measures_better():
    solved = object()
    evaluations = [{'name': 'legacy_clip', 'error': 0.002, 'solved': solved},
                   {'name': 'offset_+0.00_+0.03_+0.00', 'error': 0.0011, 'solved': solved}]
    assert handover.select_winner(evaluations)['name'] == 'offset_+0.00_+0.03_+0.00'


def test_the_meeting_evidence_can_be_returned_by_the_api():
    """A task failed once because this evidence held arrays: it has to serialise as it stands."""
    import json
    import numpy as np
    from backend.app.simulation.openarm_v2.handover import HandoverGeometry

    geometry = HandoverGeometry(np.zeros(3), np.eye(3), np.zeros(7), np.zeros(7), np.eye(3), .015, .001,
                                meeting={'point': [0.4, 0.0, 1.1], 'measured': True, 'chosen': 'legacy_clip',
                                         'residual': 0.001,
                                         'evaluations': [{'name': 'legacy_clip', 'point': [0.4, 0.0, 1.1],
                                                          'error': 0.001, 'collision_rejections': 0}]})
    assert json.loads(json.dumps(geometry.meeting))['chosen'] == 'legacy_clip'


def test_plan_handover_candidates_returns_ranked_list_and_excludes_meetings():
    from types import SimpleNamespace

    cube_pos = np.array([0.46, 0.01, 1.12])
    env = SimpleNamespace(
        ee_pose=lambda side: (np.array([0.40, 0.14, 1.12]), np.eye(3)),
        object_pose=lambda name: (cube_pos.copy(), np.eye(3)),
        frame=lambda: SimpleNamespace(grippers={'left': 0.7854, 'right': -0.7854}),
    )
    candidates = handover.plan_handover_candidates(
        env, 'left', 'red_cube', receiver_biases=(0.015, 0.020), exclude_meetings=('legacy_clip',)
    )
    assert len(candidates) >= 2
    assert all(c.meeting['chosen'] != 'legacy_clip' for c in candidates)
    assert 'legacy_clip' in candidates[0].meeting['excluded']
    residuals = [c.residual for c in candidates]
    assert residuals == sorted(residuals)


def test_receiver_frames_screens_turn_and_standoff_jointly():
    from types import SimpleNamespace
    from backend.app.planning.capability_queries import attitude as _attitude
    from backend.app.skills.robot_skills import SkillRunner
    from backend.app.simulation.openarm_v2.definition import FINGERTIP_MIDPOINT
    from backend.app.simulation.openarm_v2.handover import HandoverGeometry

    geometry = HandoverGeometry(np.array([0.45, 0.0, 1.13]), np.eye(3), np.zeros(7), np.zeros(7), np.eye(3), .015, .001)
    bias = 0.015
    nominal = geometry.receiver_relative_rotation
    rot_90 = _attitude(90.0) @ nominal
    site_90 = geometry.position + rot_90 @ np.array([0., 0., bias]) - rot_90 @ FINGERTIP_MIDPOINT['right']
    pre_90_07 = site_90 + rot_90[:, 2] * 0.07

    kin = SimpleNamespace(
        empty_arm_path_is_clear=lambda route, objects, **kw: bool(np.allclose(route[1], pre_90_07, atol=1e-4)),
        path_minimum_clearance=lambda route, objects, ceiling=0.05: (
            0.032 if np.allclose(route[1], pre_90_07, atol=1e-4) else 0.001
        ),
    )

    def solve_ik(arm, target, rotation, q_init=None):
        # Return target vector as q so empty_arm_path_is_clear can inspect which standoff/turn produced route[1].
        return np.asarray(target, float), 0.001, 0.0

    env = SimpleNamespace(
        arm_kinematics=lambda arm: kin,
        arm_qpos=lambda arm: np.zeros(3),
        object_pose=lambda name: (geometry.position.copy(), np.eye(3)),
        frame=lambda: SimpleNamespace(objects={'red_cube': geometry.position.tolist()}),
    )
    controller = SimpleNamespace(solve_ik=solve_ik)
    skills = SkillRunner(env, controller)
    chosen_rot, search = skills._receiver_frames('right', geometry.position, np.eye(3), geometry, bias, target_obj='red_cube')
    assert search['searched'] is True
    assert search['chosen_turn_deg'] == 90.0
    assert search['chosen_standoff_m'] == pytest.approx(0.07)
    assert np.allclose(chosen_rot, rot_90)


def test_handover_falls_back_to_next_candidate_when_first_fails(monkeypatch):
    from types import SimpleNamespace
    from backend.app.skills.robot_skills import SkillRunner
    from backend.app.simulation.openarm_v2 import handover as handover_mod
    from backend.app.simulation.openarm_v2.handover import HandoverGeometry

    c1 = HandoverGeometry(
        np.array([0.44, 0.02, 1.14]), np.eye(3), np.zeros(7), np.zeros(7), np.eye(3), .015, .001,
        meeting={'chosen': 'cand_1', 'point': [0.44, 0.02, 1.14], 'measured': True, 'residual': 0.001, 'evaluations': []},
    )
    c2 = HandoverGeometry(
        np.array([0.45, -0.02, 1.14]), np.eye(3), np.zeros(7), np.zeros(7), np.eye(3), .020, .0015,
        meeting={'chosen': 'cand_2', 'point': [0.45, -0.02, 1.14], 'measured': True, 'residual': 0.0015, 'evaluations': []},
    )
    monkeypatch.setattr(handover_mod, 'plan_handover_candidates', lambda *a, **k: [c1, c2])

    cube_pos = np.array([0.44, 0.0, 1.14])
    donor_released = [False]
    receiver_closed = [False]
    donor_attempts = [0]

    def move_to_site(arm, target, rotation=None, **kwargs):
        if arm == 'left' and not donor_released[0]:
            donor_attempts[0] += 1
            if donor_attempts[0] == 1:
                return SimpleNamespace(success=False, error='MOTION_BLOCKED', final_position=list(target),
                                       position_error=0.04, rotation_error=0.0, tolerance_m=0.012, rotation_tolerance_m=0.15)
            cube_pos[:] = c2.position
        elif arm == 'right' and donor_released[0]:
            cube_pos[2] = target[2] - 0.03
        return SimpleNamespace(success=True, final_position=list(target))

    def wait_gripper(arm, closed, duration):
        if arm == 'left' and not closed:
            donor_released[0] = True
        elif arm == 'right':
            receiver_closed[0] = bool(closed)

    def object_contacts(obj, arm=None):
        if arm == 'left':
            return [] if donor_released[0] else ['openarm_left_ee_inner_finger|blue_cube', 'openarm_left_ee_outer_finger|blue_cube']
        if arm == 'right':
            return ['openarm_right_ee_inner_finger|blue_cube', 'openarm_right_ee_outer_finger|blue_cube'] if receiver_closed[0] else []
        return []

    env = SimpleNamespace(
        ee_pose=lambda side: (np.array([0.40, 0.14, 1.14]) if side == 'left' else np.array([0.40, -0.14, 1.14]), np.eye(3)),
        object_pose=lambda name: (cube_pos.copy(), np.eye(3)),
        frame=lambda: SimpleNamespace(objects={'blue_cube': cube_pos.tolist()}, grippers={'left': 0.02, 'right': 0.7854}),
        object_contacts=object_contacts,
        pinch_established=lambda obj, arm: (not donor_released[0]) if arm == 'left' else receiver_closed[0],
        step=lambda n: None,
        timestep=0.002,
        grasp_mode='physical-friction-pinch',
    )
    controller = SimpleNamespace(motion_speed=6., wait_gripper=wait_gripper, move_to_site=move_to_site, target_rotations={})
    result = SkillRunner(env, controller)._handover('left', 'blue_cube', 'right')
    assert result['meeting']['chosen'] == 'cand_2'
    assert [row['name'] for row in result['tried_candidates']] == ['cand_1', 'cand_2']
    assert result['tried_candidates'][0]['stage'] == 'donor_move'
    assert result['tried_candidates'][1]['stage'] == 'succeeded'


def test_handover_prescreens_candidates_lazily(monkeypatch):
    from types import SimpleNamespace
    from backend.app.skills.robot_skills import SkillRunner
    from backend.app.simulation.openarm_v2 import handover as handover_mod
    from backend.app.simulation.openarm_v2.handover import HandoverGeometry

    cands = [
        HandoverGeometry(
            np.array([0.44, 0.02 * (idx - 1), 1.14]), np.eye(3), np.zeros(7), np.zeros(7), np.eye(3), .015, .001 * (idx + 1),
            meeting={'chosen': f'cand_{idx + 1}', 'point': [0.44, 0.02 * (idx - 1), 1.14], 'measured': True, 'residual': .001 * (idx + 1), 'evaluations': []},
        )
        for idx in range(3)
    ]
    monkeypatch.setattr(handover_mod, 'plan_handover_candidates', lambda *a, **k: list(cands))

    prescreen_points = []
    cube_pos = np.array([0.44, 0.0, 1.14])
    donor_released = [False]
    receiver_closed = [False]
    donor_attempts = [0]

    kin = SimpleNamespace(
        empty_arm_path_is_clear=lambda route, objects, **kw: True,
        path_minimum_clearance=lambda route, objects, ceiling=0.05: 0.03,
    )

    def solve_ik(arm, target, rotation, q_init=None):
        return np.asarray(target, float), 0.001, 0.0

    def move_to_site(arm, target, rotation=None, **kwargs):
        if arm == 'left' and not donor_released[0]:
            donor_attempts[0] += 1
            if donor_attempts[0] == 1:
                return SimpleNamespace(success=False, error='MOTION_BLOCKED', final_position=list(target),
                                       position_error=0.04, rotation_error=0.0, tolerance_m=0.012, rotation_tolerance_m=0.15)
            cube_pos[:] = cands[1].position
        elif arm == 'right' and donor_released[0]:
            cube_pos[2] = target[2] - 0.03
        return SimpleNamespace(success=True, final_position=list(target))

    def wait_gripper(arm, closed, duration):
        if arm == 'left' and not closed:
            donor_released[0] = True
        elif arm == 'right':
            receiver_closed[0] = bool(closed)

    def object_contacts(obj, arm=None):
        if arm == 'left':
            return [] if donor_released[0] else ['openarm_left_ee_inner_finger|blue_cube', 'openarm_left_ee_outer_finger|blue_cube']
        if arm == 'right':
            return ['openarm_right_ee_inner_finger|blue_cube', 'openarm_right_ee_outer_finger|blue_cube'] if receiver_closed[0] else []
        return []

    env = SimpleNamespace(
        arm_kinematics=lambda arm: kin,
        arm_qpos=lambda arm: np.zeros(3),
        ee_pose=lambda side: (np.array([0.40, 0.14, 1.14]) if side == 'left' else np.array([0.40, -0.14, 1.14]), np.eye(3)),
        object_pose=lambda name: (cube_pos.copy(), np.eye(3)),
        frame=lambda: SimpleNamespace(objects={'blue_cube': cube_pos.tolist()}, grippers={'left': 0.02, 'right': 0.7854}),
        object_contacts=object_contacts,
        pinch_established=lambda obj, arm: (not donor_released[0]) if arm == 'left' else receiver_closed[0],
        step=lambda n: None,
        timestep=0.002,
        grasp_mode='physical-friction-pinch',
    )
    controller = SimpleNamespace(motion_speed=6., solve_ik=solve_ik, wait_gripper=wait_gripper, move_to_site=move_to_site, target_rotations={})
    runner = SkillRunner(env, controller)
    orig_receiver_frames = runner._receiver_frames

    def spy_receiver_frames(receiver, cube, cube_rotation, geometry, bias, target_obj=None):
        if target_obj is not None and not donor_released[0] and geometry.meeting.get('chosen') not in prescreen_points:
            prescreen_points.append(geometry.meeting.get('chosen'))
        return orig_receiver_frames(receiver, cube, cube_rotation, geometry, bias, target_obj=target_obj)

    monkeypatch.setattr(runner, '_receiver_frames', spy_receiver_frames)
    result = runner._handover('left', 'blue_cube', 'right')
    assert result['meeting']['chosen'] == 'cand_2'
    # cand_1 failed and triggered lazy prescreen of cand_2; cand_3 was never prescreened.
    assert prescreen_points == ['cand_1', 'cand_2']


def test_handover_residual_orientation_error_matches_scipy_rotvec():
    from scipy.spatial.transform import Rotation
    from backend.app.simulation.transform import orientation_error

    rng = np.random.default_rng(7)
    for _ in range(25):
        r_cur = Rotation.random(random_state=rng).as_matrix()
        r_des = Rotation.random(random_state=rng).as_matrix()
        vec_fast = orientation_error(r_cur, r_des)
        vec_ref = Rotation.from_matrix(r_des @ r_cur.T).as_rotvec()
        assert np.allclose(vec_fast, vec_ref, atol=1e-10)

