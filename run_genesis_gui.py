#!/usr/bin/env python3
"""One native Genesis owner. The web process brokers commands and measured progress only."""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import time
import uuid

from dotenv import load_dotenv
import httpx
import numpy as np

from backend.app.agent.world_state import build_world_state
from backend.app.agent.task_agent import TaskAgent
from backend.app.execution.task_executor import TaskExecutor
from backend.app.planning.agent_planner import AgentPlanner, PlannerProviderError
from backend.app.planning.scene_selection import scene_for_instruction
from backend.app.simulation import create_backend
from backend.app.robots.registry import get_profile, selected_robot, remember_selection
from backend.app.simulation.randomization import SpawnSamplingError

BACKEND_URL = 'http://127.0.0.1:8000'


def make_executor(env):
    if getattr(env, 'robot_id', 'openarm_v2') == 'openarm_v2':
        return TaskExecutor(env)
    from backend.app.robots.executor import ImportedRobotExecutor
    return ImportedRobotExecutor(env)


def _install_thread_dump() -> bool:
    """Let SIGUSR1 dump every thread's stack.

    A hung viewer gives no Python-level clue, and attaching a profiler needs elevated ptrace permissions here.
    Registering faulthandler means `kill -USR1 <pid>` writes all stacks to stderr, which lands in the journal.
    """
    if os.environ.get('OPENARM_THREAD_DUMP', '0') == '0':
        return False
    import faulthandler
    import signal
    faulthandler.register(signal.SIGUSR1, all_threads=True)
    print('Thread dump enabled: kill -USR1 <pid>', flush=True)
    return True


def main() -> None:
    from backend.app.simulation.runtime_owner import acquire_genesis_owner
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--headless', action='store_true', help='Same real physics/executor without a native window')
    parser.add_argument('--once', action='store_true', help='Exit after executing one command (integration verification)')
    parser.add_argument('--backend-url', default=BACKEND_URL)
    parser.add_argument('--scene', choices=['cubes', 'wine', 'mixed'], default=None,
                        help='Initial Genesis scene (defaults to OPENARM_SCENE, then cubes)')
    parser.add_argument('--robot', help='Imported robot ID; default is the saved selection or OpenArm')
    args = parser.parse_args()
    acquire_genesis_owner()
    load_dotenv(Path(__file__).resolve().parent / '.env')
    # Fully grounded requests need no model round trip; unfamiliar language still
    # uses the configured model. An explicit shell/.env value takes precedence.
    os.environ.setdefault('OPENARM_FAST_LANGUAGE', '1')
    os.environ.setdefault('OPENARM_BODY_PROTOTYPE', '1')
    planner = AgentPlanner()
    viewer_id = str(uuid.uuid4())
    client = httpx.Client(base_url=args.backend_url, timeout=2.0)
    # Register before constructing a scene: a second launch cannot open a second viewer.
    response = client.post('/api/genesis/register', json={'viewer_id': viewer_id, 'provider': planner.configured_provider})
    response.raise_for_status()
    # The native window needs a working GL context, and on this host it does not get one: measured
    # 2026-10-26, the native path sat at "Building ... on Genesis" for minutes at ~26-58% CPU while the
    # identical scene built in 20 s with the viewer off (the same 14 s the test suite sees). So an
    # explicit decision in the environment is kept - GENESIS_SHOW_VIEWER=0 runs the same scene through
    # the web UI - and only an unset value follows --headless.
    if args.headless:
        os.environ['GENESIS_SHOW_VIEWER'] = '0'
    else:
        os.environ.setdefault('GENESIS_SHOW_VIEWER', '1')
    if os.environ.get('GENESIS_SHOW_VIEWER', '1') != '0' and os.environ.get('OPENARM_GL_ERROR_CHECKING', '0') == '0':
        try:
            # Keep OpenGL.error._ErrorChecker intact so OpenGL.EGL still initializes for
            # offscreen cameras without AttributeError, while clearing GL's checker before
            # OpenGL.GL imports so GL calls attach no glGetError errcheck wrapper.
            import OpenGL
            import OpenGL.error  # noqa: F401
            from OpenGL.raw.GL import _errors as gl_errors
            gl_errors._error_checker = None
            OpenGL.ERROR_CHECKING = False
        except Exception:
            pass
    robot_id = get_profile(args.robot or selected_robot())['id']
    _install_thread_dump()
    print(f'Building {robot_id} on Genesis...', flush=True)
    host_all_scenes = os.environ.get('OPENARM_HOST_ALL_SCENES', '0').strip().lower() in {'1', 'true', 'yes', 'on'}
    initial_scene = args.scene or os.environ.get('OPENARM_SCENE') or 'cubes'
    env = create_backend(
        initial_scene if robot_id == 'openarm_v2' else 'cubes',
        robot_id=robot_id,
        host_all_scenes=(host_all_scenes and robot_id == 'openarm_v2'),
    )
    env.step(200)
    # Ask the body itself whether it answers everything the skills will drive it with, and leave the answer
    # where a person or a port can read it. A real arm's backend is validated the same way.
    # A measurement harness, not a feature: bias what the planner reads so "would this survive a real camera?"
    # becomes a number. Loud on purpose - a harness that quietly lies to its own controller is worse than none.
    _perception_mm = os.environ.get('OPENARM_PERCEPTION_ERROR_MM')
    if _perception_mm:
        try:
            from backend.app.simulation import perception
            installed = perception.install(env, float(_perception_mm) / 1000.,
                                           seed=int(os.environ.get('OPENARM_PERCEPTION_SEED', '0')))
            print(f'PERCEPTION BIAS INSTALLED: {installed["error_m"]*1000:.1f} mm '
                  f'(seed {installed["seed"]}); verification still reads the truth', flush=True)
        except Exception as error:
            print(f'Perception bias could not be installed: {type(error).__name__}: {error}', flush=True)
    try:
        from backend.app.simulation import conformance
        problems = conformance.check(env)
        report = {'robot_id': robot_id, 'scene': env.scene_profile, 'problems': problems,
                  'contract_operations': len(conformance.describe())}
        path = os.environ.get('SIM_AGENT_CONFORMANCE_OUT', '/tmp/sim-agent-conformance.json')
        with open(path, 'w') as handle:
            json.dump(report, handle, ensure_ascii=False, indent=2)
        print(f'Body conformance: {len(problems)} problem(s) -> {path}', flush=True)
        for problem in problems[:6]:
            print(f'  {problem["operation"]}: {problem["problem"]} {problem["detail"]}', flush=True)
    except Exception as error:  # a conformance failure must never stop the cell from running
        print(f'Body conformance could not run: {type(error).__name__}: {error}', flush=True)
    executor = make_executor(env)
    active_id = None
    last_publish = 0.0
    last_control = 0.0
    last_viewer_refresh = 0.0
    stop_cache = False
    scene_has_tasks = False

    def publish(event=None, force=False, **payload):
        nonlocal last_publish
        if not force and time.monotonic() - last_publish < .75:
            return
        body = {'viewer_id': viewer_id, 'task_id': active_id, 'provider': planner.configured_provider,
                'world_state': build_world_state(env), **payload}
        if event:
            body['event'] = event
        try:
            response = client.post('/api/genesis/state', json=body)
            response.raise_for_status()
            last_publish = time.monotonic()
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 409:
                raise RuntimeError('Another viewer took ownership; stopping this simulation') from None
        except httpx.TransportError:
            pass

    def should_stop(refresh_viewer: bool = True):
        nonlocal last_control, stop_cache, last_viewer_refresh
        # Private IK/collision searches can run without advancing physics.
        # Pump the native window on the same main thread while they work.
        now = time.monotonic()
        if refresh_viewer and now - last_viewer_refresh > .016:
            env.refresh_viewer()
            last_viewer_refresh = now
        stream_frame()
        if active_id and now - last_control > .25:
            publish()
            try:
                stop_cache = client.get(f'/api/genesis/control/{active_id}', timeout=.5).json().get('stop', False)
                last_control = time.monotonic()
            except httpx.TransportError:
                pass
        return stop_cache

    # A live view for the browser: when the native desktop viewer is open, offscreen
    # FBO streaming steals the viewer's render lock and blocks on glReadPixels, so it
    # defaults to off unless OPENARM_STREAM_VIEW=1 is explicitly set.
    default_stream_view = '0' if os.environ.get('GENESIS_SHOW_VIEWER', '1') != '0' else '1'
    stream_view = os.environ.get('OPENARM_STREAM_VIEW', default_stream_view) != '0'
    stream_fps = max(1.0, float(os.environ.get('OPENARM_STREAM_FPS', '15')))
    stream_interval = 1.0 / stream_fps

    import io as _io
    import threading
    from PIL import Image

    class _FrameStreamer:
        def __init__(self, url: str):
            self._url = url
            self._cond = threading.Condition()
            self._pending: np.ndarray | None = None
            self._closed = False
            self._thread = threading.Thread(target=self._run, name='frame-streamer', daemon=True)
            self._thread.start()

        def submit(self, image: np.ndarray) -> None:
            snapshot = np.array(image, dtype=np.uint8, copy=True)
            with self._cond:
                self._pending = snapshot
                self._cond.notify()

        def _run(self) -> None:
            upload_client = httpx.Client(timeout=2.0)
            try:
                while True:
                    with self._cond:
                        while self._pending is None and not self._closed:
                            self._cond.wait()
                        if self._closed:
                            return
                        image = self._pending
                        self._pending = None
                    try:
                        buffer = _io.BytesIO()
                        Image.fromarray(image).save(buffer, format='JPEG', quality=75)
                        upload_client.post(self._url, content=buffer.getvalue())
                    except Exception:
                        pass
            finally:
                upload_client.close()

    frame_streamer = _FrameStreamer(f'{args.backend_url}/api/genesis/frame') if stream_view else None
    last_frame = 0.0

    def stream_frame(force: bool = False):
        nonlocal last_frame
        if not stream_view or frame_streamer is None:
            return
        now = time.monotonic()
        if not force and now - last_frame < stream_interval:
            return
        last_frame = now
        try:
            image = env.render(720, 480)
            if image is None:
                return
            frame_streamer.submit(image)
        except Exception:
            # A view that cannot be rendered must never disturb the run.
            pass

    def emit(event, **payload):
        status = payload.pop('status', 'VERIFYING' if event == 'verifying' else 'EXECUTING')
        publish(event, force=True, status=status, **payload)
        env.refresh_viewer()
        stream_frame(force=True)

    def observe_step():
        # SPH can make a 0.4s simulated gripper wait take many wall-clock seconds.
        # Keep the lease/control responsive even inside env.step(large_count).
        # scene.step() already updates the visualizer, so avoid a redundant refresh_viewer().
        should_stop(refresh_viewer=False)
        if active_id and stop_cache:
            raise InterruptedError('Task stopped between physics steps')

    env.step_observer = observe_step
    env.planning_pulse=should_stop

    #: Set when a person picked the scene; from then on an instruction may only rebuild the world if the
    #: current scene cannot host it (the objects it needs are missing).
    explicit_scene = None

    def prepare_scene(profile, *, user_selected: bool = False):
        nonlocal env, executor, last_publish, scene_has_tasks
        if profile == env.scene_profile and not user_selected:
            return
        state = executor.world_state()
        if any(state['robot'][side + '_arm']['held_object'] for side in ('left', 'right')):
            raise PlannerProviderError('SCENE_BUSY', 'Place the held object or reset before changing the scene')
        can_in_place = getattr(env, 'supports_scene_switch', lambda _: False)(profile)
        if can_in_place:
            publish('scene_preparing', force=True, status='PREPARING_SCENE', detail='Switching to ' + profile + ' scene')
            env.switch_scene(profile)
            executor.reset_context()
            scene_has_tasks = False
            env.step(20)
            stream_frame(force=True)
            last_publish = 0.
            publish('scene_ready', force=True, status='EXECUTING' if user_selected else 'PLANNING', detail=None)
            return
        if scene_has_tasks and not user_selected:
            raise PlannerProviderError('SCENE_CHANGE_REQUIRED',
                '現在の作業結果を維持しています。新しい指示のためにシーンを作り直しません。別のシーンは起動時に --scene で選択してください。')
        publish('scene_preparing', force=True, status='PREPARING_SCENE', detail='Preparing ' + profile + ' scene')
        client.post('/api/genesis/register', json={'viewer_id': viewer_id, 'provider': planner.configured_provider}).raise_for_status()
        env.close()
        try:
            env = create_backend(profile, host_all_scenes=host_all_scenes)
        except Exception:
            import genesis as gs
            gs.destroy()
            env = create_backend('cubes', host_all_scenes=host_all_scenes)
            env.step_observer = observe_step
            executor = make_executor(env)
            publish(force=True)
            raise
        executor = make_executor(env)
        scene_has_tasks = False
        env.step_observer = observe_step
        env.planning_pulse=should_stop
        env.step(200)
        stream_frame(force=True)
        last_publish = 0.
        publish('scene_ready', force=True, status='EXECUTING' if user_selected else 'PLANNING', detail=None)

    def prepare_robot(robot_id):
        nonlocal env, executor, last_publish, scene_has_tasks
        current_id = getattr(env, 'robot_id', 'openarm_v2')
        profile = get_profile(robot_id)
        robot_id = profile['id']
        if current_id == robot_id and (profile.get('builtin') or
                profile.get('configuration_sha256') == getattr(env, 'profile', {}).get('configuration_sha256')):
            return
        if any(executor.world_state()['robot'][side + '_arm']['held_object'] for side in ('left', 'right')):
            raise PlannerProviderError('SCENE_BUSY', 'Release the held object or reset before switching robots')
        publish('robot_preparing', force=True, status='PREPARING_SCENE', detail='Loading ' + robot_id)
        client.post('/api/genesis/register', json={'viewer_id': viewer_id, 'provider': planner.configured_provider}).raise_for_status()
        previous_scene = env.scene_profile
        env.close()
        try:
            env = create_backend('cubes', robot_id=robot_id, host_all_scenes=(host_all_scenes and robot_id == 'openarm_v2'))
        except Exception:
            import genesis as gs
            gs.destroy()
            env = create_backend(previous_scene, robot_id=current_id, host_all_scenes=(host_all_scenes and current_id == 'openarm_v2'))
            executor = make_executor(env)
            env.step_observer = observe_step
            publish(force=True)
            raise
        executor = make_executor(env)
        scene_has_tasks = False
        env.step_observer = observe_step
        env.planning_pulse=should_stop
        env.step(200)
        stream_frame(force=True)
        remember_selection(robot_id)
        last_publish = 0.
        publish('robot_ready', force=True, status='EXECUTING', detail=None)

    print(f'Ready: {planner.configured_provider}; arm motion {executor.controller.motion_speed:g}x; '
          f'target pacing {env.simulation_speed:g}x '
          f'(limited by computation). Open {args.backend_url}/simple', flush=True)
    stream_frame(force=True)
    with ThreadPoolExecutor(max_workers=1) as planning_pool:
        def language_call(fn, *arguments):
            # The provider works off an immutable snapshot in a worker. Every
            # Genesis observation, reset, controller and window stays here.
            future = planning_pool.submit(fn, *arguments)
            while not future.done() and not should_stop():
                env.refresh_viewer()
                publish(status='PLANNING')
                time.sleep(.04)
            if should_stop():
                future.cancel()
                raise InterruptedError('Stopped during language reasoning')
            return future.result()
        while True:
            env.refresh_viewer()
            publish()
            try:
                response = client.get('/api/genesis/next', params={'viewer_id': viewer_id})
                response.raise_for_status()
                command = response.json()
            except httpx.HTTPError:
                time.sleep(.1)
                continue
            if not command.get('action'):
                if getattr(env, '_active_wine', False):
                    now_idle = time.monotonic()
                    if now_idle - getattr(env, '_last_idle_wine_step', 0.0) >= .25:
                        env.step(1)
                        stream_frame()
                        env._last_idle_wine_step = now_idle
                    time.sleep(.05)
                else:
                    env.step(2)
                    stream_frame()
                    time.sleep(.016)
                continue
            active_id = command['task_id']
            stop_cache, last_control = False, 0.0
            body = {'viewer_id': viewer_id, 'task_id': active_id, 'instruction': command.get('instruction')}
            try:
                if should_stop():
                    body.update(success=False, status='STOPPED')
                elif command['action'] == 'reset':
                    publish('scene_preparing',force=True,status='PREPARING_SCENE',detail='Sampling reachable desk positions')
                    # A layout every arm must be able to reach at least one object in. Measured 2026-11-10: 6,971 of
                    # 7,312 rejected approach routes were IK failures, i.e. the object was out of reach for the arm
                    # that had to grasp it - so the layout is checked here, before a task is ever planned on it.
                    from backend.app.planning.capability_queries import layout_grasp_admission
                    seed = command.get('seed')
                    admission = None
                    attempts = 0
                    _admission_started = time.monotonic()
                    for attempts in range(1, 6):
                        env.reset(randomize=bool(command.get('randomize')), seed=seed if seed is None else seed + attempts - 1,
                                  shuffle_sides=command.get('shuffle_sides', True))
                        executor.reset_context()
                        scene_has_tasks = False
                        if not command.get('randomize'):
                            break
                        # Default off: the deep check costs ~90 s per reset (measured), which is right for building a
                        # corpus and wrong for interactive use. `OPENARM_ADMISSION=deep|ik|off`.
                        # `off` (default) | `ik` | `cheap` | `waypoints` (IK over the route waypoints, no
                        # clearance sweep) | `deep` (full screened routes, ~89 s per reset).
                        mode = os.environ.get('OPENARM_ADMISSION', 'off')
                        if mode == 'off':
                            break
                        try:
                            admission = layout_grasp_admission(env, getattr(executor, 'controller', None),
                                                               deep=(mode != 'ik'))
                        except Exception as error:  # an admission is advice, not a step: never fail the reset
                            admission = {'admitted': None, 'error': f'{type(error).__name__}: {error}'}
                            print(f'Layout admission unavailable: {admission["error"]}', flush=True)
                        body['admission_seconds'] = round(time.monotonic() - _admission_started, 1)
                        if admission.get('admitted') is not False:
                            break
                        publish('scene_preparing', force=True, status='PREPARING_SCENE',
                                detail=f'Resampling: an object was out of reach (attempt {attempts})')
                    env.step(200)
                    # `verification` is what the API record keeps, so the layout decision travels there.
                    body['verification'] = {**(body.get('verification') or {}), 'goal_type': 'scene_reset',
                                            'randomization': env.spawn_validation.get('randomization'),
                                            'admission': admission,
                                            'admission_attempts': attempts,
                                            'admission_seconds': round(time.monotonic() - _admission_started, 1)}
                    if seed is not None:
                        body['seed'] = seed + attempts - 1
                    body.update(success=True, verification={'success': True, 'goal_type': 'scene_reset',
                        'randomization':env.spawn_validation.get('randomization')}, final_world_state=build_world_state(env))
                elif command['action'] == 'diagnose_pinch':
                    # Run the same skills the task path runs, inside this process, and report the contact
                    # numbers instead of a verdict: q, the pinch verdict, the pad links and the candidate
                    # contacts. This is the measurement that separates world state from agent path.
                    arm = command.get('arm', 'left'); obj = command.get('object', 'red_cube')
                    saved_observer = env.step_observer
                    if command.get('observer') is False:
                        env.step_observer = None
                    rows = []
                    for skill in ('approach_object', 'grasp_object', 'lift_object'):
                        out = getattr(executor.skills, skill)(arm, obj)
                        evidence = env.pinch_evidence(obj, arm) if hasattr(env, 'pinch_evidence') else {}
                        rows.append({'skill': skill, 'success': out.get('success'), 'error': out.get('error'),
                                     'gripper_position': float(env.gripper_position(arm)),
                                     'pinch_established': bool(evidence.get('established')),
                                     'pads': sorted({c.get('robot_link') for c in
                                                     (evidence.get('candidate_contacts') or [])}),
                                     'object_position': [round(float(v), 5) for v in env.object_pose(obj)[0]],
                                     'raw_contacts': sorted(env.object_contacts(obj, arm))})
                        if not out.get('success'):
                            break
                    env.step_observer = saved_observer
                    body.update(success=all(row['success'] for row in rows), verification={'success': True,
                        'goal_type': 'pinch_diagnostic', 'observer': command.get('observer') is not False,
                        'rows': rows}, final_world_state=build_world_state(env))
                elif command['action'] == 'select_scene':
                    prepare_scene(command['scene'], user_selected=True)
                    explicit_scene = command['scene']
                    body.update(success=True, verification={'success': True, 'goal_type': 'scene_selection',
                                                            'scene': env.scene_profile},
                                final_world_state=build_world_state(env))
                elif command['action'] == 'select_robot':
                    prepare_robot(command['robot_id'])
                    body.update(success=True, verification={'success': True, 'goal_type': 'robot_selection', 'robot_id': command['robot_id']},
                                final_world_state=build_world_state(env))
                else:
                    if getattr(env, 'robot_id', 'openarm_v2') == 'openarm_v2':
                        from backend.app.simulation import scenes as scene_registry
                        wanted = scene_for_instruction(command['instruction'], env.scene_profile)
                        if wanted == env.scene_profile:
                            pass
                        elif explicit_scene and scene_registry.hosts(env.scene_profile, wanted):
                            # The chosen scene already has what this instruction needs: keep it.
                            publish('scene_kept', force=True,
                                    detail=f'{env.scene_profile} already hosts this instruction')
                        else:
                            prepare_scene(wanted)
                    if command.get('randomize'):
                        publish('scene_preparing',force=True,status='PREPARING_SCENE',detail='Sampling reachable desk positions')
                        env.reset(randomize=True,seed=command.get('seed'),shuffle_sides=command.get('shuffle_sides',True))
                        executor.reset_context()
                        scene_has_tasks = False
                        env.step(200)
                    publish('planning', force=True, status='PLANNING')
                    agent = TaskAgent(executor,planner,
                        plan_call=lambda *a: language_call(planner.plan,*a),
                        recovery_call=lambda *a: language_call(planner.assess_failure,*a))
                    scene_has_tasks = True
                    body.update(agent.run(command['instruction'],emit=emit,should_stop=should_stop,
                        force_failure=command.get('force_failure',False)))
                print(f"Task {body.get('status', 'SUCCEEDED' if body.get('success') else 'FAILED')}", flush=True)
            except PlannerProviderError as exc:
                body.update(success=False, detail=f'{exc.category}: {exc}', final_world_state=build_world_state(env))
            except SpawnSamplingError as exc:
                body.update(success=False,detail=f'RANDOMIZATION_UNREACHABLE: {exc}',final_world_state=build_world_state(env))
            except InterruptedError:
                body.update(success=False,status='STOPPED',detail='Stopped during observation or reasoning',final_world_state=build_world_state(env))
            except Exception as exc:
                # Never serialize provider HTTP exceptions or environment credentials, but do keep the message and
                # the traceback: a bare type name cost a whole diagnosis cycle (measured 2026-10-27, ValidationError).
                import traceback
                body.update(success=False, detail=f'Execution stopped: {type(exc).__name__}: {str(exc)[:300]}',
                            final_world_state=build_world_state(env))
                print(body['detail'], flush=True)
                print(traceback.format_exc()[-2000:], flush=True)
            client.post('/api/genesis/result', json=body, timeout=5).raise_for_status()
            active_id = None
            publish(force=True)
            if args.once:
                break


if __name__ == '__main__':
    main()
