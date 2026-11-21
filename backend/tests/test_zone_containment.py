"""The complete collision footprint, not just its centre, must fit a circular zone."""
from types import SimpleNamespace

import numpy as np
import pytest

from backend.app.planning.agent_planner import AgentPlanner
from backend.app.planning.goal_search import goal_holds
from backend.app.planning.task_program import TaskGoal
from backend.app.verification.goal_verification import verify_place_goal


def circle_scene(offset=.0, angle=0.):
    centre = np.array([.48, .18, 1.008])
    position = centre + [offset, 0., .024]
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    vertices = np.array([[x, y] for x in (-.026, .026) for y in (-.026, .026)]) @ rotation.T + position[:2]
    region = {'kind': 'circle', 'centre': centre.tolist(), 'radius_m': .055}
    env = SimpleNamespace(
        name='synthetic', grasp_mode='synthetic', timestep=.001, step=lambda n: None,
        zone_position=lambda name: centre.copy(), object_pose=lambda name: (position.copy(), np.eye(3)),
        object_footprint=lambda name: vertices.copy(), placement_region=lambda name: region,
        object_linear_speed=lambda name: 0., object_contacts=lambda *a: [])
    state = {'robot': {'type': 'openarm_v2', 'left_arm': {'held_object': None}, 'right_arm': {'held_object': None}},
             'objects': [{'id': 'red_cube', 'position': position.tolist(), 'footprint': vertices.tolist(),
                          'linear_speed_m_s': 0., 'held_by': []}],
             'targets': [{'id': 'blue_zone', 'position': centre.tolist(), 'region': region}]}
    return env, state


@pytest.mark.parametrize('consumer', ['live', 'goal_search', 'already_satisfied'])
@pytest.mark.parametrize('offset,angle,inside', [(0., 0., True), (.020, 0., True), (.039, 0., False),
                                               (.020, np.pi / 4, False)])
def test_live_and_snapshot_use_the_same_complete_footprint(offset, angle, inside, consumer):
    env, state = circle_scene(offset, angle)
    if consumer == 'live':
        answer = verify_place_goal(env, 'red_cube', 'blue_zone')['success']
    elif consumer == 'goal_search':
        answer = goal_holds(TaskGoal(type='placement', object='red_cube', target='blue_zone'), state)
    else:
        answer = AgentPlanner._already_at_target(state, 'red_cube', 'blue_zone')
    assert answer is inside


def test_an_old_official_snapshot_without_region_metadata_cannot_certify_placement():
    _, state = circle_scene()
    state['targets'][0].pop('region')
    assert goal_holds(TaskGoal(type='placement', object='red_cube', target='blue_zone'), state) is False
    assert AgentPlanner._already_at_target(state, 'red_cube', 'blue_zone') is False


def test_arrival_rechecks_the_actual_footprint_even_if_the_motion_claims_success():
    from backend.app.skills.robot_skills import SkillError, SkillRunner
    env, state = circle_scene(.020)
    angle = {'value': 0.}
    env.object_footprint = lambda name: circle_scene(.020, angle['value'])[1]['objects'][0]['footprint']
    env.frame = lambda: SimpleNamespace(objects={'red_cube': state['objects'][0]['position']})
    skills = SkillRunner.__new__(SkillRunner)
    skills.env = env
    skills.held_object = lambda arm: 'red_cube'
    skills._align_for_placement = lambda *a: None
    skills._search_destination = lambda arm, obj, target, requested, relation: (
        requested + [.020, 0., 0.], {'chosen': 'offset_inside_region'})
    calls = []

    def carry(arm, obj, point, **kwargs):
        calls.append(point)
        if len(calls) == 2:
            angle['value'] = np.pi / 4
        return {'position': np.asarray(point).tolist(), 'position_error': 0.}

    skills._carry_to = carry
    with pytest.raises(SkillError) as failed:
        skills._move_to_zone('left', 'blue_zone')
    assert failed.value.category == 'OUTSIDE_REQUESTED_REGION'
    assert failed.value.evidence['placement_geometry']['contained'] is False
    assert len(calls) == 2


def test_missing_footprint_cannot_certify_a_circle_placement():
    env, state = circle_scene()
    env.object_footprint = lambda name: (_ for _ in ()).throw(RuntimeError('missing vertices'))
    state['objects'][0].pop('footprint')
    assert verify_place_goal(env, 'red_cube', 'blue_zone')['success'] is False
    assert goal_holds(TaskGoal(type='placement', object='red_cube', target='blue_zone'), state) is False


def test_snapshot_placement_is_not_already_satisfied_while_moving_or_held():
    _, state = circle_scene()
    item = state['objects'][0]
    item['linear_speed_m_s'] = .03
    goal = TaskGoal(type='placement', object='red_cube', target='blue_zone')
    assert goal_holds(goal, state) is False
    assert AgentPlanner._already_at_target(state, 'red_cube', 'blue_zone') is False
    item['linear_speed_m_s'] = 0.
    item['held_by'] = ['left']
    state['robot']['left_arm']['held_object'] = 'red_cube'
    assert goal_holds(goal, state) is False
    assert AgentPlanner._already_at_target(state, 'red_cube', 'blue_zone') is False


@pytest.mark.parametrize('angle', [0., np.pi / 4])
def test_world_state_carries_observed_geometry_into_planning(angle):
    from backend.app.agent.world_state import build_world_state
    env, source = circle_scene(.039, angle)
    position = np.asarray(source['objects'][0]['position'])
    footprint = env.object_footprint('red_cube')
    env.table_height = 1.
    env.pinch_established = lambda *a: False
    env.contact_names = lambda: []
    env.arm_qpos = lambda side: np.zeros(7)
    env.ee_pose = lambda side: (np.zeros(3), np.eye(3))
    env.object_bounds = lambda name: np.array([
        [*np.min(footprint, axis=0), position[2] - .026],
        [*np.max(footprint, axis=0), position[2] + .026]])
    env.frame = lambda: SimpleNamespace(
        objects={'red_cube': position.tolist()}, zones={'blue_zone': source['targets'][0]['position']},
        ee={'left': [0., 0., 0.], 'right': [0., 0., 0.]}, grippers={'left': .02, 'right': .02},
        sim_time=1., scene_profile='cubes', fluid=None)
    state = build_world_state(env)
    assert state['targets'][0]['region'] == source['targets'][0]['region']
    np.testing.assert_array_equal(state['objects'][0]['footprint'], footprint)
    assert not any(r['relation'] == 'inside' and r['object'] == 'blue_zone' for r in state['spatial_relations'])
    assert goal_holds(TaskGoal(type='placement', object='red_cube', target='blue_zone'), state) is False


def test_genesis_adapter_projects_collision_vertices_not_the_rotated_aabb():
    from backend.app.simulation.genesis_backend.environment import GenesisOpenArmV2Environment
    env, state = circle_scene(angle=np.pi / 4)
    vertices = np.column_stack([env.object_footprint('red_cube'), np.ones(4)])

    class Vertices:
        def cpu(self):
            return self

        def numpy(self):
            return vertices.copy()

    backend = GenesisOpenArmV2Environment.__new__(GenesisOpenArmV2Environment)
    backend._links = {'red_cube': SimpleNamespace(get_verts=Vertices)}
    np.testing.assert_array_equal(backend.object_footprint('red_cube'), state['objects'][0]['footprint'])


def test_an_inside_footprint_still_requires_release_and_stability():
    env, _ = circle_scene()
    env.object_contacts = lambda *a: ['finger']
    assert verify_place_goal(env, 'red_cube', 'blue_zone')['success'] is False
    env.object_contacts = lambda *a: []
    env.object_linear_speed = lambda name: .03
    assert verify_place_goal(env, 'red_cube', 'blue_zone')['success'] is False


def test_zone_site_spec_drives_both_radius_and_visual_markers(genesis_env):
    from backend.app.simulation.openarm_v2.definition import ZONES
    from backend.app.simulation.openarm_v2.scene import zone_site_radius, zone_site_spec

    for name in ZONES:
        spec = zone_site_spec(name)
        assert spec is not None
        assert spec["radius"] == pytest.approx(zone_site_radius(name))
        assert len(spec["pos"]) == 3 and len(spec["rgba"]) == 4
        assert name in genesis_env._zone_visuals
        marker, default_pos = genesis_env._zone_visuals[name]
        assert len(marker.geoms) == 0  # visual-only, zero collision geometry
        assert len(marker.vgeoms) == 1
        np.testing.assert_allclose(marker.get_pos().cpu().numpy(), genesis_env.zone_position(name), atol=1e-4)
        np.testing.assert_allclose(default_pos, genesis_env.zone_position(name), atol=1e-4)

