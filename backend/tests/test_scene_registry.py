"""Which scenes exist is one list, and a new one is a data edit plus a builder that follows it."""
from types import SimpleNamespace

import pytest

from backend.app.planning.scene_selection import scene_for_instruction
from backend.app.simulation import scenes


def test_the_registry_lists_every_scene_with_what_it_contains():
    listed = {entry['id']: entry for entry in scenes.describe()}
    assert {'cubes', 'wine', 'mixed'} <= set(listed)
    assert 'red_cube' in listed['cubes']['objects'] and listed['wine']['objects'] == ['wine_bottle', 'wine_glass']
    assert set(listed['mixed']['objects']) == {'red_cube', 'blue_cube', 'wine_bottle', 'wine_glass'}


def test_the_mixed_scene_declares_both_builders_and_fluid():
    assert scenes.needs('mixed') == ('cubes', 'wine')
    assert scenes.has_fluid('mixed') is True
    assert scenes.needs('cubes') == ('cubes',) and scenes.has_fluid('cubes') is False


def test_the_active_scene_is_marked_in_the_listing():
    listed = scenes.describe(active='mixed')
    assert [entry['id'] for entry in listed if entry['active']] == ['mixed']


def test_only_scenes_that_have_actually_been_built_are_offered():
    """Measured 2026-11-10/13: mixed builds at 1.0 mm; wine builds at 0.7 mm / 240 without shoulder leaks."""
    listed = {entry['id']: entry for entry in scenes.describe()}
    assert listed['cubes']['selectable'] is True
    coarse = {'cell_mm': 1.0, 'min_res': 64, 'max_res': 160}
    wine_sdf = {'cell_mm': 0.7, 'min_res': 64, 'max_res': 240}
    assert listed['mixed']['selectable'] is True and scenes.sdf('mixed') == coarse
    assert listed['wine']['selectable'] is True and scenes.sdf('wine') == wine_sdf
    assert 'slower' in listed['mixed']['warnings'][0]
    # A scene still has to be built once before it is offered; forcing is for measuring that build.
    assert scenes.is_selectable('wine', force=True) is True


def test_an_unknown_scene_is_refused_by_name():
    with pytest.raises(ValueError, match='Unknown scene profile'):
        scenes.check('kitchen')
    assert scenes.is_valid('mixed') and not scenes.is_valid('kitchen')


def test_an_instruction_that_needs_both_kinds_of_object_asks_for_the_mixed_scene():
    assert scene_for_instruction('赤いキューブをワイングラスの横に置いて') == 'mixed'
    assert scene_for_instruction('ワインを注いで') == 'wine'
    assert scene_for_instruction('赤いキューブを左において') == 'cubes'
    assert scene_for_instruction('こんにちは', current='wine') == 'wine'


def test_a_selected_scene_is_not_replaced_by_an_instruction_it_can_already_host():
    """Measured 2026-11-10: a cube instruction rebuilt `cubes` over a person's chosen `mixed` scene."""
    assert scenes.hosts('mixed', 'cubes') is True
    assert scenes.hosts('mixed', 'wine') is True
    assert scenes.hosts('cubes', 'wine') is False
    assert scenes.hosts('cubes', 'cubes') is True


def test_in_place_scene_switch_places_and_parks_objects_without_rebuilding():
    import numpy as np
    from backend.app.simulation.genesis_backend.environment import GenesisOpenArmV2Environment

    calls = []
    env = object.__new__(GenesisOpenArmV2Environment)
    env._cube_names = ('red_cube', 'blue_cube')
    env._wine = object()
    env._active_cubes = True
    env._active_wine = False
    env.scene_profile = 'cubes'
    env._objects = ('red_cube', 'blue_cube')
    env.reset = lambda **kw: calls.append((env.scene_profile, env._active_cubes, env._active_wine, env._objects, kw))

    assert env.supports_scene_switch('cubes') is True
    assert env.supports_scene_switch('wine') is True
    assert env.supports_scene_switch('mixed') is True
    assert env.supports_scene_switch('kitchen') is False

    env.switch_scene('wine')
    assert env.scene_profile == 'wine'
    assert env._active_cubes is False and env._active_wine is True
    assert env._objects == ('wine_bottle', 'wine_glass')

    env.switch_scene('mixed')
    assert env.scene_profile == 'mixed'
    assert env._active_cubes is True and env._active_wine is True
    assert env._objects == ('red_cube', 'blue_cube', 'wine_bottle', 'wine_glass')

    env.switch_scene('cubes')
    assert env.scene_profile == 'cubes'
    assert env._active_cubes is True and env._active_wine is False
    assert env._objects == ('red_cube', 'blue_cube')
    assert len(calls) == 3

    # Verify in-place switch updates live viewer camera pose when a viewer is attached.
    cam_poses = []
    env._scene = SimpleNamespace(
        viewer=SimpleNamespace(
            is_alive=lambda: True,
            set_camera_pose=lambda **kw: cam_poses.append(kw),
        )
    )
    env.switch_scene('wine')
    env.switch_scene('cubes')
    assert len(cam_poses) == 2
    assert cam_poses[0]['pos'] != cam_poses[1]['pos']

    env._wine = None
    assert env.supports_scene_switch('wine') is False
    assert env.supports_scene_switch('cubes') is True

    # Ensure WineWorld.park() parks vessels and zeroes active particle flags.
    from backend.app.simulation.genesis_backend.wine import WineWorld
    recorded = {}

    class DummyEntity:
        def __init__(self, key):
            self.key = key

        def set_pos(self, pos, zero_velocity=False):
            recorded[(self.key, 'pos')] = (np.asarray(pos).tolist(), zero_velocity)

        def set_quat(self, quat, zero_velocity=False):
            recorded[(self.key, 'quat')] = (np.asarray(quat).tolist(), zero_velocity)

    class DummyLiquid:
        def set_particles_pos(self, pts):
            recorded['pts'] = pts

        def set_particles_vel(self, vel):
            recorded['vel'] = vel

        def set_particles_active(self, active):
            recorded['active'] = active

    w = object.__new__(WineWorld)
    w.glass = DummyEntity('glass')
    w.bottle = DummyEntity('bottle')
    w.liquid = DummyLiquid()
    w.initial_particles = np.zeros((4, 3), dtype=float)
    w.surface_renderer = SimpleNamespace(reset=lambda: recorded.__setitem__('surface_reset', True))
    w.park()
    assert recorded['surface_reset'] is True
    assert np.all(recorded['active'] == 0)
    assert recorded[('bottle', 'pos')][0][1] > 2.0
    assert recorded[('glass', 'pos')][0][1] > 2.0


def test_wine_fluid_settings_are_stable_and_multirate_aligned():
    from backend.app.simulation.genesis_backend.wine import validate_fluid_timestep

    cfg = scenes.fluid('wine')
    assert isinstance(cfg, dict) and scenes.has_fluid('wine') is True
    dt = float(cfg['dt_ms']) / 1000.0
    substeps = int(cfg['substeps'])
    particle_m = float(cfg['particle_mm']) / 1000.0
    mu = float(cfg['mu'])
    rigid_every = int(cfg['rigid_every'])

    assert substeps >= 1 and rigid_every >= 1
    assert substeps % rigid_every == 0
    limit = validate_fluid_timestep(particle_m, mu, dt / substeps)
    assert (dt / substeps) < limit


