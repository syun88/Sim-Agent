"""Containment precedes IK; a feasible pose cannot rescue an invalid placement point."""
import numpy as np

from backend.tests.test_destination_search import OFFSET, SUPPORT, _runner


def test_candidates_outside_a_rotated_circle_footprint_are_skipped_before_ik():
    skills = _runner(lambda distance: distance > .004)
    angle = np.pi / 4
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    vertices = np.array([[x, y] for x in (-.026, .026) for y in (-.026, .026)]) @ rotation.T + SUPPORT[:2]
    skills.env.object_footprint = lambda name: vertices.copy()
    skills.env.placement_region = lambda name: {'kind': 'circle', 'centre': SUPPORT.tolist(), 'radius_m': .055}
    calls = []
    solve = skills.controller.solve_ik

    def record(arm, point, rotation, **kwargs):
        calls.append(float(np.linalg.norm((np.asarray(point) + OFFSET - SUPPORT)[:2])))
        return solve(arm, point, rotation, **kwargs)

    skills.controller.solve_ik = record
    _, search = skills._search_destination('left', 'red_cube', 'blue_zone', SUPPORT, 'in')
    skipped = [row for row in search['skipped'] if row.get('reason') == 'OUTSIDE_REQUESTED_REGION']
    assert len(skipped) == 4
    assert all(distance < .015 for distance in calls)  # no 20 mm candidate was sent to IK
    assert search['chosen'] == 'unreachable'  # remaining points fail the typical-error screen, not a proof


def test_unknown_footprint_is_not_ik_failure_or_a_reason_to_stage_the_arm():
    skills = _runner(lambda distance: True)
    skills.env.placement_region = lambda name: {'kind': 'circle', 'centre': SUPPORT.tolist(), 'radius_m': .055}
    skills.env.object_footprint = lambda name: (_ for _ in ()).throw(RuntimeError('no vertices'))
    _, search = skills._search_destination('left', 'red_cube', 'blue_zone', SUPPORT, 'in')
    assert search['reason'] == 'REGION_GEOMETRY_UNKNOWN'
    assert search['considered'] == []
    assert not search.get('stage_posture')
