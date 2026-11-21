"""One owner answers "where can this hand go", and it answers the same way every time."""
from types import SimpleNamespace

import numpy as np
import pytest

from backend.app.planning import body_solver


def _body(*, residual=0.002, solution=None, limits=None):
    limits = np.array([[-3., 3.]] * 7) if limits is None else limits
    config = np.zeros(7) if solution is None else np.asarray(solution, float)

    def solve(arm, target, rotation, **kwargs):
        # A body whose solve does not depend on the seed: the answer is about the pose, not the starting point.
        return config.copy(), residual, 0.

    env = SimpleNamespace(home_arm_qpos=lambda arm: np.zeros(7), arm_limits=lambda arm: limits)
    return env, SimpleNamespace(solve_ik=solve), config


def test_the_same_question_twice_gives_the_same_answer():
    body_solver.clear_cache()
    env, controller, _ = _body()
    first = body_solver.solve_pose(env, controller, 'left', [0.45, 0.0, 1.05], np.eye(3))
    second = body_solver.solve_pose(env, controller, 'left', [0.45, 0.0, 1.05], np.eye(3))
    assert first['ok'] == second['ok']
    assert first['solution'] == second['solution']
    assert second.get('cached') is True


def test_the_answer_does_not_depend_on_where_the_arm_is_standing():
    body_solver.clear_cache()
    env, controller, config = _body()
    asked = [body_solver.solve_pose(env, controller, 'left', [0.45, 0.0, 1.05], np.eye(3),
                                    posture='canonical') for _ in range(3)]
    assert len({(item['ok'], tuple(item['solution'])) for item in asked}) == 1


@pytest.mark.parametrize('posture', ['current', 'canonical'])
def test_current_posture_answer_is_measured_again_after_moving(posture, monkeypatch):
    # With no fixed postures, canonical queries fall back to an implicit current seed too.
    if posture == 'canonical':
        monkeypatch.setattr(body_solver, 'canonical_postures', lambda *a: [])
    state = {'q': 0., 'calls': 0}
    env, controller, _ = _body()
    env.arm_qpos = lambda arm: np.full(7, state['q'])

    def solve(arm, target, rotation, **kwargs):
        state['calls'] += 1
        return env.arm_qpos(arm), .001 if state['q'] == 0. else .05, 0.

    controller.solve_ik = solve
    first = body_solver.solve_pose(env, controller, 'left', [.45, 0., 1.05], np.eye(3), posture=posture)
    state['q'] = 1.
    second = body_solver.solve_pose(env, controller, 'left', [.45, 0., 1.05], np.eye(3), posture=posture)
    assert first['ok'] is True and second['ok'] is False
    assert second['solution'] == [1.] * 7
    assert state['calls'] == 2


def test_canonical_sweep_keeps_measuring_after_a_seed_returns_no_solution():
    env, controller, _ = _body()

    def solve(arm, target, rotation, **kwargs):
        seed = kwargs['q_init']
        return (None, float('inf'), 0.) if np.all(seed == 0.) else (seed, .05, 0.)

    controller.solve_ik = solve
    answer = body_solver.solve_pose(env, controller, 'left', [.45, 0., 1.05], np.eye(3))
    assert answer['ok'] is False
    assert answer['asked'] == 3
    assert answer['residual_m'] == .05 and answer['solution'] is not None


def test_a_pose_on_a_joint_limit_is_not_feasible():
    body_solver.clear_cache()
    env, controller, _ = _body(solution=np.array([3.0 - 0.01, 0., 0., 0., 0., 0., 0.]))
    answer = body_solver.solve_pose(env, controller, 'left', [0.45, 0.0, 1.05], np.eye(3))
    assert answer['ok'] is False
    assert answer['joint_limit_margin_rad'] is not None and answer['joint_limit_margin_rad'] < body_solver.LIMIT_MARGIN_RAD


def test_the_capability_query_and_the_solver_agree_on_the_same_pose():
    body_solver.clear_cache()
    from backend.app.planning.capability_queries import reachable
    env, controller, _ = _body()
    solver = body_solver.solve_pose(env, controller, 'left', [0.45, 0.0, 1.05], np.eye(3))
    query = reachable(env, controller, 'left', [0.45, 0.0, 1.05], 0.)
    assert query['ok'] == solver['ok']
    assert query['position_error_m'] == solver['residual_m']


def test_a_solver_that_cannot_answer_says_unknown_rather_than_reachable():
    env = SimpleNamespace(home_arm_qpos=lambda arm: np.zeros(7), arm_limits=lambda arm: np.array([[-3., 3.]] * 7))
    body_solver.clear_cache()
    answer = body_solver.solve_pose(env, SimpleNamespace(), 'left', [0.45, 0.0, 1.05], np.eye(3))
    assert answer['ok'] is None and 'unknown' in answer
