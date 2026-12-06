from __future__ import annotations

import asyncio
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
import os

from fastapi import FastAPI, HTTPException, Request, Response, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from backend.app.memory.graph_memory import MemoryStore
from backend.app.models.schemas import TaskRequest, TaskResponse
from backend.app.robots.registry import available_robots, get_profile, import_robot, selected_robot
from pydantic import BaseModel
from fastapi import Query
from backend.app.simulation.randomization import resolve_seed
from backend.app.planning.agent_planner import AgentPlanner
from backend.app.simulation import ENGINE_DESCRIPTION

load_dotenv(Path(__file__).resolve().parents[2] / '.env')
genesis_command_queue: list[dict] = []
TERMINAL = {'SUCCEEDED', 'FAILED', 'STOPPED'}


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.memory = MemoryStore()
    app.state.engine = None
    app.state.executions = []
    app.state.world_state = None
    app.state.viewer = {}
    app.state.view_frame_seq = 0
    app.state.view_frame_closing = False
    app.state.view_frame_cond = asyncio.Condition()
    genesis_command_queue.clear()
    yield
    app.state.view_frame_closing = True
    cond = getattr(app.state, 'view_frame_cond', None)
    if cond is not None:
        async with cond:
            cond.notify_all()
    app.state.view_frame_cond = None
    app.state.memory.close()


app = FastAPI(title='Sim-Agent — Language tasks on Genesis', version='2.1.0', lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=['http://localhost:5173', 'http://127.0.0.1:5173'], allow_methods=['*'], allow_headers=['*'])
simple_page = Path(__file__).resolve().parent / 'static' / 'simple.html'


def _record(task_id: str) -> dict:
    for record in reversed(app.state.executions):
        if record['task_id'] == task_id:
            return record
    raise HTTPException(404, 'Task not found')


def _online() -> bool:
    return app.state.world_state is not None and time.monotonic() - app.state.viewer.get('last_seen', -100) < 10


def _owns_scene(viewer_id: str | None):
    if app.state.viewer and app.state.viewer.get('viewer_id') != viewer_id:
        raise HTTPException(409, 'This command belongs to the registered Genesis viewer')


@app.get('/simple', include_in_schema=False)
def simple_commands():
    return FileResponse(simple_page)


@app.get('/api/health')
def health():
    active = next((r for r in reversed(app.state.executions) if r['status'] not in TERMINAL), None)
    robot = (app.state.world_state or {}).get('robot', {})
    return {'status': 'ok', 'service': 'sim-agent', 'robot': robot.get('name', 'OpenArm v2'),
            'robot_id': robot.get('type', 'openarm_v2'), 'simulation': 'Genesis viewer process',
            'simulation_engine': 'genesis', 'simulation_description': ENGINE_DESCRIPTION if robot.get('type', 'openarm_v2') == 'openarm_v2'
            else 'Genesis World, imported URDF: ' + robot.get('name', 'robot'),
            'grasp_mode': (app.state.world_state or {}).get('grasp_mode', 'physical-friction-pinch'), 'provider': app.state.viewer.get('provider', AgentPlanner().configured_provider),
            'memory': 'Connected' if app.state.memory.available else 'Fallback',
            'agent': active['status'] if active else 'IDLE', 'viewer_online': _online(),
            'viewer_starting': app.state.world_state is None and time.monotonic() < app.state.viewer.get('starting_until', 0)}


@app.get('/api/system/status')
def system_status():
    return health()


@app.get('/api/scene')
def scene():
    if app.state.world_state is None:
        raise HTTPException(503, 'Waiting for the Genesis viewer to publish its measured scene')
    return app.state.world_state


def _enqueue(command: dict) -> dict:
    if len(genesis_command_queue) >= 32:
        raise HTTPException(429, 'Command queue is full')
    task_id = str(uuid.uuid4())
    command['task_id'] = task_id
    genesis_command_queue.append(command)
    record = {'task_id': task_id, 'instruction': command.get('instruction', 'Scene reset'),
              'status': 'QUEUED_FOR_GENESIS_VIEWER', 'events': [], 'created_at': time.time()}
    if command.get('randomize'):
        record['randomization_request']={k:command.get(k) for k in ('seed','shuffle_sides')}
    app.state.executions.append(record)
    return record


@app.post('/api/diagnostics/pinch')
def diagnose_pinch(object: str = 'red_cube', arm: str = 'left', observer: bool = True):
    """Ask the viewer process to grasp and lift one object and report the contact numbers.

    The viewer owns the Genesis world; the API process cannot reach it. A diagnostic that runs inside
    that process is the only way to tell "the app's world behaves differently" from "the agent path does",
    which is the question left open by measurements that agree everywhere else.
    """
    # ``observer=False`` detaches the per-step callback for the duration of the diagnostic, so the same
    # sequence can be run with and without it in the same process - the viewer's per-step callback is the
    # one thing an in-process probe cannot reproduce.
    return _enqueue({'action': 'diagnose_pinch', 'object': object, 'arm': arm,
                     'observer': bool(observer),
                     'instruction': f'pinch diagnostic: {object}'})


@app.get('/api/catalog')
def catalog_vocabulary():
    """What exists and what each thing is called - the page labels itself from here."""
    from backend.app.planning import catalog
    loaded = catalog.load()
    return {'source': loaded.source,
            'objects': [{'id': entry.id, 'kind': entry.kind, 'graspable': entry.graspable,
                         'label': entry.label, 'aliases': entry.aliases} for entry in loaded.objects],
            'zones': [{'id': entry.id, 'label': entry.label, 'aliases': entry.aliases}
                      for entry in loaded.zones]}


#: The most recent rendered frame, if the owner streams one. A live view is an observation, not a command.
app.state.view_frame = None


def _frame_condition() -> asyncio.Condition:
    cond = getattr(app.state, 'view_frame_cond', None)
    if cond is None:
        cond = asyncio.Condition()
        app.state.view_frame_cond = cond
    return cond


@app.get('/api/view.jpg')
def live_view():
    """The latest frame the owner rendered, or 204 until it has one.

    The native viewer window needs a GPU backend, and this host's Genesis resolves `gs.gpu` to `gs.cpu`
    (measured 2026-11-10), so the interactive window never appears. The scene can still be rendered offscreen
    in 0.19 s, so the browser is the view.
    """
    frame = app.state.view_frame
    if not frame:
        return Response(status_code=204)
    return Response(content=frame['jpeg'], media_type='image/jpeg',
                    headers={'Cache-Control': 'no-store', 'X-Frame-Time': f"{frame['time']:.3f}"})


@app.get('/api/stream.mjpg')
async def live_stream(request: Request, max_frames: int | None = Query(default=None, ge=1)):
    """Push rendered JPEG frames continuously as multipart MJPEG."""
    cond = _frame_condition()

    async def generate():
        last_seq = -1
        sent = 0
        while not getattr(app.state, 'view_frame_closing', False):
            if await request.is_disconnected():
                break
            async with cond:
                if getattr(app.state, 'view_frame_closing', False):
                    break
                frame = app.state.view_frame
                seq = getattr(app.state, 'view_frame_seq', 0)
                if frame is None or seq == last_seq:
                    try:
                        await asyncio.wait_for(cond.wait(), timeout=2.0)
                    except asyncio.TimeoutError:
                        continue
                    if getattr(app.state, 'view_frame_closing', False):
                        break
                    frame = app.state.view_frame
                    seq = getattr(app.state, 'view_frame_seq', 0)
                    if frame is None or seq == last_seq:
                        continue
                last_seq = seq
                jpeg = frame['jpeg']
            header = (
                b'--frame\r\n'
                b'Content-Type: image/jpeg\r\n'
                + f'Content-Length: {len(jpeg)}\r\n\r\n'.encode('ascii')
            )
            yield header + jpeg + b'\r\n'
            sent += 1
            if max_frames is not None and sent >= max_frames:
                break

    return StreamingResponse(
        generate(),
        media_type='multipart/x-mixed-replace; boundary=frame',
        headers={'Cache-Control': 'no-store'},
    )


MAX_FRAME_BYTES = 10 * 1024 * 1024


@app.post('/api/genesis/frame')
async def genesis_frame(request: Request):
    """Accept one rendered frame from the simulation owner."""
    payload = await request.body()
    if not payload:
        raise HTTPException(400, 'empty frame')
    if len(payload) > MAX_FRAME_BYTES:
        raise HTTPException(413, 'frame too large')
    app.state.view_frame = {'jpeg': bytes(payload), 'time': time.time()}
    app.state.view_frame_seq = getattr(app.state, 'view_frame_seq', 0) + 1
    cond = _frame_condition()
    async with cond:
        cond.notify_all()
    return {'status': 'ok', 'bytes': len(payload)}


@app.get('/api/scenes')
def scene_list():
    """Which scenes exist, and which one is running (from the owner's last published state)."""
    from backend.app.simulation import scenes as scene_registry
    active = (app.state.world_state or {}).get('scene_profile')
    return {'scenes': scene_registry.describe(active), 'active': active}


@app.post('/api/scenes/select')
def scene_select(scene: str, force: bool = False):
    """Ask the simulation owner to rebuild the scene.

    A scene that has never been built is refused: measured 2026-11-10, the `mixed` scene ran for over ten
    minutes without finishing, and offering that as a button is a trap. `force=true` overrides it for someone
    who wants to measure exactly that.
    """
    from backend.app.simulation import scenes as scene_registry
    try:
        scene_registry.check(scene)
    except ValueError as error:
        raise HTTPException(400, str(error)) from None
    if not scene_registry.is_selectable(scene, force=force):
        entry = scene_registry.SCENES[scene]
        raise HTTPException(409, f'scene {scene!r} is registered but has not been built yet: '
                                 f'{entry.get("note") or "no build recorded"}')
    record = _enqueue({'action': 'select_scene', 'scene': scene})
    return {'status': 'queued', 'scene': scene, 'task_id': record['task_id']}


@app.post('/api/scene/reset')
def reset_scene(randomize: bool = False,seed:int|None=Query(default=None,ge=0,le=2**32-1),shuffle_sides:bool=True):
    seed=resolve_seed(seed) if randomize else None
    record = _enqueue({'action': 'reset', 'randomize': randomize,'seed':seed,'shuffle_sides':shuffle_sides})
    return {'status': 'queued', 'randomized': randomize,'seed':seed,'shuffle_sides':shuffle_sides,'task_id': record['task_id']}


@app.post('/api/tasks', response_model=TaskResponse)
async def create_task(request: TaskRequest):
    body=request.model_dump()
    if request.randomize:body['seed']=resolve_seed(request.seed)
    viewer = getattr(app.state, 'viewer', None)
    selected_model = getattr(app.state, 'selected_ollama_model', None) or (
        viewer.get('model') if isinstance(viewer, dict) else None
    )
    if selected_model:
        body['ollama_model'] = selected_model
    record = _enqueue({'action': 'task', **body})
    return TaskResponse(task_id=record['task_id'], status='PLANNING', message='Task queued for Genesis viewer')


class RobotImport(BaseModel):
    folder: str


class RobotSelection(BaseModel):
    robot_id: str


@app.get('/api/robots')
def robots():
    robot_id = (app.state.world_state or {}).get('robot', {}).get('type') or selected_robot()
    return {'robots': available_robots(), 'selected': robot_id}


@app.post('/api/robots/import')
def import_urdf(request: RobotImport):
    try:
        return import_robot(request.folder)
    except (ValueError, OSError) as exc:
        raise HTTPException(400, str(exc)) from None


@app.post('/api/robots/select')
def select_robot(request: RobotSelection):
    if any(record['status'] not in TERMINAL for record in app.state.executions):
        raise HTTPException(409, 'Finish or stop the current task before switching robots')
    try:
        profile = get_profile(request.robot_id)
    except (ValueError, OSError) as exc:
        raise HTTPException(400, str(exc)) from None
    record = _enqueue({'action': 'select_robot', 'robot_id': profile['id'], 'instruction': 'Select robot: ' + profile['id']})
    return {'task_id': record['task_id'], 'status': 'queued'}


@app.get('/api/robots/{robot_id}/files/{filename}')
def robot_file(robot_id: str, filename: str):
    if filename not in {'gripper_analysis.json', 'profile.json', 'scene.json', 'ik_seeds.json', 'ik_validation.json', 'spawn_validation.json',
                        'runtime_validation.json', 'auto_grasp_validation.json', 'gripper_runtime.json', 'handover_skills.json', 'solve_ik.py', 'README.md', 'robot.urdf'}:
        raise HTTPException(404, 'Unknown generated file')
    try:
        profile = get_profile(robot_id)
        path = Path(profile['directory']) / filename
    except (ValueError, OSError, KeyError):
        raise HTTPException(404, 'Generated robot profile not found') from None
    if not path.is_file():
        raise HTTPException(404, 'Generated file not found')
    return FileResponse(path, filename=filename)


@app.post('/api/genesis/register', include_in_schema=False)
def register_viewer(body: dict):
    viewer_id = body.get('viewer_id')
    if not viewer_id:
        raise HTTPException(400, 'viewer_id is required')
    lease_live = _online() or time.monotonic() < app.state.viewer.get('starting_until', 0)
    if lease_live and app.state.viewer.get('viewer_id') != viewer_id:
        raise HTTPException(409, 'A Genesis viewer already owns this scene')
    app.state.viewer = {'viewer_id': viewer_id, 'last_seen': time.monotonic(), 'starting_until': time.monotonic() + 300,
                        'provider': body.get('provider', 'deterministic_fallback')}
    app.state.world_state = None
    return {'status': 'registered'}


@app.get('/api/genesis/next', include_in_schema=False)
def genesis_next_command(viewer_id: str | None = None):
    """Destructive queue read, reserved for the one registered simulation owner."""
    _owns_scene(viewer_id)
    while genesis_command_queue:
        command = genesis_command_queue.pop(0)
        record = _record(command['task_id'])
        if record['status'] == 'STOPPED':
            continue
        record['status'] = 'PLANNING'
        return command
    return {'action': None}


@app.get('/api/genesis/control/{task_id}', include_in_schema=False)
def control(task_id: str):
    return {'stop': _record(task_id)['status'] in {'STOP_REQUESTED', 'STOPPED'}}


@app.post('/api/genesis/state', include_in_schema=False)
def viewer_state(body: dict):
    if app.state.viewer.get('viewer_id') != body.get('viewer_id'):
        raise HTTPException(409, 'Viewer registration changed; this process must stop')
    app.state.viewer['last_seen'] = time.monotonic()
    app.state.viewer['starting_until'] = 0
    if body.get('world_state'):
        app.state.world_state = body['world_state']
    if body.get('provider'):
        app.state.viewer['provider'] = body['provider']
    task_id = body.get('task_id')
    if task_id:
        record = _record(task_id)
        if record['status'] not in TERMINAL | {'STOP_REQUESTED'}:
            record['status'] = body.get('status', record['status'])
        for field in ('plan', 'step_index', 'step', 'result', 'detail', 'agent_trace'):
            if field in body:
                record[field] = body[field]
        if body.get('event'):
            record['events'] = (record['events'] + [{'kind': body['event'], 'time': time.time(), 'step_index': body.get('step_index')}])[-200:]
    return {'status': 'ok'}


@app.post('/api/genesis/result', include_in_schema=False)
def genesis_result(result: dict[str, Any]):
    _owns_scene(result.get('viewer_id'))
    record = _record(result.get('task_id', ''))
    for field in ('plan', 'skills', 'verification', 'detail', 'reachability', 'retry_count', 'total_duration', 'initial_world_state', 'final_world_state', 'agent_trace', 'agent_attempts', 'agent_recoveries', 'evidence_ledger', 'task_contract',
                  'post_task_homing', 'diagnosis'):
        if field in result:
            record[field] = result[field]
    stopped = record['status'] == 'STOP_REQUESTED' or result.get('status') == 'STOPPED'
    record['status'] = 'STOPPED' if stopped else 'SUCCEEDED' if result.get('success') else 'FAILED'
    record['success'] = bool(result.get('success')) and not stopped
    if result.get('final_world_state'):
        app.state.world_state = result['final_world_state']
    return {'status': 'ok'}


@app.get('/api/tasks/{task_id}')
def get_task(task_id: str):
    return _record(task_id)


@app.post('/api/tasks/{task_id}/stop')
def stop_task(task_id: str):
    record = _record(task_id)
    if record['status'] in TERMINAL:
        return {'status': record['status']}
    if record['status'] == 'QUEUED_FOR_GENESIS_VIEWER':
        genesis_command_queue[:] = [c for c in genesis_command_queue if c['task_id'] != task_id]
        record['status'] = 'STOPPED'
    else:
        record['status'] = 'STOP_REQUESTED'
    return {'status': record['status']}


@app.get('/api/executions')
def executions():
    return app.state.executions


@app.get('/api/memory')
def memory():
    store = app.state.memory
    return {'available': store.available, 'last_error': store.last_error, 'history': store.history()}


@app.post('/api/memory/reconnect')
def reconnect_memory():
    app.state.memory._connect()
    return {'available': app.state.memory.available, 'last_error': app.state.memory.last_error}


@app.get('/api/physics')
def physics_relations():
    """The physical relations the skills evaluate, with units and assumptions.

    The planner is told what exists and asks by name ("the release speed that gives this rise"), the way
    it asks IK for a joint solution; it never does the arithmetic itself.
    """
    from backend.app.physics import GRAVITY, describe
    return {'gravity_m_s2': GRAVITY, 'relations': describe()}


@app.post('/api/physics/evaluate')
def physics_evaluate(request: dict):
    """Evaluate one named relation. Unknown names are an error, never a silent zero."""
    from backend.app.physics import evaluate
    try:
        return evaluate(request.get('relation', ''), **(request.get('arguments') or {}))
    except KeyError as error:
        raise HTTPException(status_code=400, detail=str(error)) from None


PREFERRED_OLLAMA_MODELS = ('qwen3.5:4b', 'qwen3.5:9b')


@app.get('/api/config/models')
def list_models():
    """List available local models from Ollama and the currently active model."""
    import urllib.request, json
    viewer = getattr(app.state, 'viewer', None)
    viewer_model = getattr(app.state, 'selected_ollama_model', None) or (
        viewer.get('model') if isinstance(viewer, dict) else None
    )
    current = (viewer_model or os.getenv('OPENARM_OLLAMA_MODEL') or PREFERRED_OLLAMA_MODELS[0]).strip()
    installed = []
    ollama_online = False
    try:
        req = urllib.request.Request('http://127.0.0.1:11434/api/tags')
        with urllib.request.urlopen(req, timeout=2) as res:
            data = json.load(res)
            installed = [m['name'] for m in data.get('models', []) if m.get('name')]
            ollama_online = True
    except Exception:
        installed = []
    available: list[str] = []
    for name in (*PREFERRED_OLLAMA_MODELS, current, *installed):
        if name and name not in available:
            available.append(name)
    return {
        'current': current,
        'available': available,
        'installed': installed,
        'ollama_online': ollama_online,
    }


@app.post('/api/config/model')
def set_model(request: dict):
    model_name = request.get('model', '').strip()
    if not model_name:
        raise HTTPException(status_code=400, detail='Model name is required')
    os.environ['OPENARM_OLLAMA_MODEL'] = model_name
    app.state.selected_ollama_model = model_name
    if hasattr(app.state, 'viewer') and isinstance(app.state.viewer, dict):
        app.state.viewer['model'] = model_name
    return {'status': 'ok', 'selected_model': model_name}


@app.get('/api/config/status')
def config_status():
    # Report the planner's own switches. Without them an operator cannot tell a request that used the
    # model from one the grammar answered: both used to report the same provider.
    planner = AgentPlanner()
    return {'simulation_engine': 'genesis', 'ai_provider': health()['provider'],
            'ai_model': app.state.viewer.get('model'), 'viewer_online': _online(),
            'neo4j': 'Connected' if app.state.memory.available else 'Fallback',
            'planner': {'provider': planner.configured_provider, 'enabled': planner.enabled,
                        'model': planner.local_model if planner.local_enabled else planner.model,
                        'capability_mode': planner.capability_mode, 'shadow_mode': planner.shadow_mode,
                        'fast_language': planner.exact_grammar_fast_path},
            # Two systems, two jobs: deliberation is slow and writes the plan, judgement is fast and
            # typed. Keeping them separate means a monitor can be swapped without touching the planner.
            'roles': {'system2_planner': planner.local_model if planner.local_enabled else planner.model,
                      'system1_monitor': (os.getenv('OPENARM_DECISION_URL', '').strip() or None),
                      'physics': '/api/physics'}}


@app.websocket('/ws')
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    await websocket.send_json({'type': 'info', 'message': 'The native Genesis viewer owns the simulation. Poll /api/scene and /api/executions for measured state.'})
    await websocket.close()


frontend_dist = Path(__file__).resolve().parents[2] / 'frontend' / 'dist'
app.add_api_route('/', simple_commands, include_in_schema=False)
if frontend_dist.exists():
    app.mount('/', StaticFiles(directory=frontend_dist, html=True), name='frontend')
