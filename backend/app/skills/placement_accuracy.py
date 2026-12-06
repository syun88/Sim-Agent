"""Candidate-local geometric slack and a labelled, non-certifying tracking-error estimate.

Geometry is shared with the final verifier. A median carry error is a heuristic for candidate
screening, not a bound on future errors, physical reachability, or collision-free transport.
"""
from __future__ import annotations

import numpy as np

from backend.app.skills.placement_geometry import measure, target_region


def region_half_extent(env, target: str) -> tuple[float, float]:
    bounds = np.asarray(env.object_bounds(target), float)
    return tuple((bounds[1, :2] - bounds[0, :2]) / 2.)


def required_accuracy(env, obj: str, target: str, relation: str, *, point=None) -> dict:
    """Translation slack at this candidate under the observed orientation, or an explicit unknown."""
    try:
        zones = (getattr(env.frame(), 'zones', {}) or {}) if relation == 'on' else {}
        if relation == 'on' and target not in zones:
            # Support-face placement retains its separate centre-over-support semantics.
            half = region_half_extent(env, target)
            return {'required_m': float(min(half)), 'basis': {'support_half_m': list(half),
                    'reason': 'the object must keep its centre over the support'}}
        candidate = target_region(env, target)['centre'] if point is None else point
        geometry = measure(env, obj, target, point=candidate)
        clearance = geometry['clearance_m']
        return {'required_m': None if clearance is None else max(0., clearance),
                'basis': {'region': geometry.get('region'), 'reason': 'candidate-local placement containment'},
                'geometry': geometry,
                **({'unknown': geometry['unknown']} if geometry.get('unknown') else {})}
    except Exception as error:
        return {'required_m': None, 'basis': None, 'unknown': f'{type(error).__name__}: {error}'}


def feasibility(env, obj: str, target: str, relation: str, *, probe_residual_m: float | None,
                expected_error_m: float, point=None) -> dict:
    """A geometric/typical-error screen only. The executed, released pose remains authoritative."""
    requirement = required_accuracy(env, obj, target, relation, point=point)
    needed = None if probe_residual_m is None else float(probe_residual_m) + float(expected_error_m)
    feasible = None
    if requirement['required_m'] is not None and needed is not None:
        contained = requirement.get('geometry', {}).get('contained')
        feasible = bool(contained is not False and needed <= requirement['required_m'])
    return {'required_m': requirement['required_m'], 'basis': requirement.get('basis'),
            'probe_residual_m': probe_residual_m, 'expected_error_m': expected_error_m,
            'estimated_landing_error_m': needed, 'feasible': feasible, 'estimate_only': True,
            **({'unknown': requirement['unknown']} if requirement.get('unknown') else {})}
