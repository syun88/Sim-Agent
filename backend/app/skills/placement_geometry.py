"""One containment calculation for live placement, candidate poses and observed snapshots.

For a convex circular/rectangular region, containing every projected collision vertex contains the
whole footprint. Clearance is the radius of an isotropic translation-error ball at this candidate,
not a typical tracking error and not a claim about a collision-free transport.
Point targets have no bounded surface; their existing centre tolerance is a separate region kind.
"""
from __future__ import annotations

import numpy as np


def box_footprint(bounds):
    low, high = np.asarray(bounds, float)
    return np.array([[x, y] for x in (low[0], high[0]) for y in (low[1], high[1])])


def containment(region: dict, position, footprint=None) -> dict:
    try:
        point = np.asarray(position, float)[:2]
        centre = np.asarray(region['centre'], float)[:2]
        if point.shape != (2,) or centre.shape != (2,) or not np.isfinite([point, centre]).all():
            raise ValueError('non-finite placement position')
        if region['kind'] == 'point':
            clearance = float(region['tolerance_m']) - float(np.linalg.norm(point - centre))
        else:
            vertices = np.asarray(footprint, float)
            if vertices.ndim != 2 or vertices.shape[1] != 2 or len(vertices) == 0 or not np.isfinite(vertices).all():
                raise ValueError('missing or non-finite collision footprint')
            if region['kind'] == 'circle':
                radius = float(region['radius_m'])
                if not np.isfinite(radius) or radius <= 0:
                    raise ValueError('invalid circle radius')
                clearance = radius - float(np.max(np.linalg.norm(vertices - centre, axis=1)))
            elif region['kind'] == 'rectangle':
                low, high = np.asarray(region['bounds'], float)[:, :2]
                if not np.isfinite([low, high]).all() or np.any(high < low):
                    raise ValueError('invalid region bounds')
                clearance = float(min(np.min(vertices - low), np.min(high - vertices)))
            else:
                raise ValueError('unknown placement region')
        if not np.isfinite(clearance):
            raise ValueError('non-finite placement clearance')
        return {'contained': bool(clearance >= 0.), 'clearance_m': clearance, 'region': region}
    except (KeyError, TypeError, ValueError) as error:
        return {'contained': None, 'clearance_m': None, 'unknown': f'{type(error).__name__}: {error}'}


def target_region(env, target: str) -> dict:
    reader = getattr(env, 'placement_region', None)
    if callable(reader):
        return reader(target)
    # Duck-typed point-target backends share the base backend's historical point-goal contract.
    return {'kind': 'point', 'centre': np.asarray(env.zone_position(target), float).tolist(), 'tolerance_m': .04}


def measure(env, obj: str, target: str, *, point=None, point_tolerance=None) -> dict:
    try:
        region = target_region(env, target)
        if region['kind'] == 'point' and point_tolerance is not None:
            region = {**region, 'tolerance_m': point_tolerance}
        current = np.asarray(env.object_pose(obj)[0], float)
        desired = current if point is None else np.asarray(point, float)
        footprint = None
        if region['kind'] != 'point':
            footprint = np.asarray(env.object_footprint(obj), float) + (desired[:2] - current[:2])
        return containment(region, desired, footprint)
    except Exception as error:
        return {'contained': None, 'clearance_m': None, 'unknown': f'{type(error).__name__}: {error}'}


def measure_snapshot(state: dict, obj: str, target: str) -> dict:
    item = next((x for x in state['objects'] if x['id'] == obj), None)
    destination = next((x for x in state['targets'] if x['id'] == target), None)
    if item is None or destination is None:
        return {'contained': None, 'clearance_m': None, 'unknown': 'placement object or target not observed'}
    region = destination.get('region')
    if region is None:
        # Old official snapshots cannot establish containment of a circular zone from its centre alone.
        if state.get('robot', {}).get('type') == 'openarm_v2' and target in {'blue_zone', 'green_zone'}:
            return {'contained': None, 'clearance_m': None, 'unknown': 'zone region not observed'}
        region = {'kind': 'point', 'centre': destination['position'], 'tolerance_m': .04}
    return containment(region, item['position'], item.get('footprint'))
