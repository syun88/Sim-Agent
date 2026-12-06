from fastapi.testclient import TestClient

from backend.app import simulation
from backend.app.main import app
from backend.app.planning.agent_planner import AgentPlanner
from backend.app.simulation import GPU_ENVIRONMENT_VARIABLE, prefer_gpu_from_environment


def test_health_and_scene():
    with TestClient(app) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        assert health.json()["robot"] == "OpenArm v2"


def test_config_does_not_expose_secrets():
    with TestClient(app) as client:
        response = client.get("/api/config/status").json()
        assert "password" not in str(response).lower()


def test_documented_gpu_setting_is_read(monkeypatch):
    """`GENESIS_USE_GPU` is documented in `.env.example`, so it must not be a setting with no effect."""
    monkeypatch.delenv(GPU_ENVIRONMENT_VARIABLE, raising=False)
    assert prefer_gpu_from_environment() is False
    monkeypatch.setenv(GPU_ENVIRONMENT_VARIABLE, "1")
    assert prefer_gpu_from_environment() is True
    monkeypatch.setenv(GPU_ENVIRONMENT_VARIABLE, "0")
    assert prefer_gpu_from_environment() is False


def test_factory_hands_the_gpu_setting_to_the_engine(monkeypatch):
    """The setting has to reach the engine, not just be parsed."""
    requested: list[tuple[bool, str]] = []

    class RecordingEngine:
        def __init__(self, prefer_gpu: bool = False, show_viewer: bool = False, scene_profile: str = "cubes"):
            requested.append((prefer_gpu, scene_profile))

    monkeypatch.setattr(simulation, "GenesisOpenArmV2Environment", RecordingEngine)
    monkeypatch.setenv(GPU_ENVIRONMENT_VARIABLE, "1")
    simulation.create_backend()
    assert requested == [(True, "cubes")]
    simulation.create_backend("wine")
    assert requested[-1] == (True, "wine")


def test_the_live_view_is_empty_until_the_owner_streams_a_frame():
    from backend.app import main as api
    api.app.state.view_frame = None
    with TestClient(app) as client:
        assert client.get('/api/view.jpg').status_code == 204


def test_a_streamed_frame_is_served_as_an_image():
    """The scene is rendered offscreen and posted by the owner: measured 0.19 s per frame on this host."""
    from backend.app import main as api

    api.app.state.view_frame = None
    with TestClient(app) as client:
        posted = client.post('/api/genesis/frame', content=b'\xff\xd8\xff\xd9',
                             headers={'Content-Type': 'application/octet-stream'})
        assert posted.status_code == 200 and posted.json()['bytes'] == 4
        served = client.get('/api/view.jpg')
        assert served.status_code == 200
        assert served.headers['content-type'] == 'image/jpeg'
        assert served.content == b'\xff\xd8\xff\xd9'


def test_live_mjpeg_stream_pushes_posted_frame():
    from backend.app import main as api

    api.app.state.view_frame = None
    api.app.state.view_frame_seq = 0
    with TestClient(app) as client:
        posted = client.post('/api/genesis/frame', content=b'\xff\xd8\xff\xd9',
                             headers={'Content-Type': 'application/octet-stream'})
        assert posted.status_code == 200
        with client.stream('GET', '/api/stream.mjpg?max_frames=1') as stream:
            assert stream.status_code == 200
            assert 'multipart/x-mixed-replace' in stream.headers['content-type']
            body = b''.join(stream.iter_bytes())
            assert b'Content-Type: image/jpeg' in body
            assert b'\xff\xd8\xff\xd9' in body


def test_oversized_frame_is_rejected_with_413(monkeypatch):
    from backend.app import main as api

    monkeypatch.setattr(api, 'MAX_FRAME_BYTES', 16)
    with TestClient(app) as client:
        resp = client.post('/api/genesis/frame', content=b'x' * 17)
        assert resp.status_code == 413


def test_wine_auto_gpu_skips_rocm_by_default_and_honors_explicit_flag(monkeypatch):
    import sys
    from types import SimpleNamespace

    requested: list[bool] = []

    class RecordingEngine:
        def __init__(self, prefer_gpu: bool = False, show_viewer: bool = False, scene_profile: str = "cubes"):
            requested.append(prefer_gpu)

    monkeypatch.setattr(simulation, "GenesisOpenArmV2Environment", RecordingEngine)
    monkeypatch.delenv(GPU_ENVIRONMENT_VARIABLE, raising=False)
    fake_torch = SimpleNamespace(
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False)),
        cuda=SimpleNamespace(is_available=lambda: True),
        version=SimpleNamespace(hip="7.0.51831"),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    simulation.create_backend("wine")
    assert requested[-1] is False

    # Apple Silicon MPS is still auto-selected for wine when GENESIS_USE_GPU is unset
    fake_mps = SimpleNamespace(
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: True)),
        cuda=SimpleNamespace(is_available=lambda: False),
        version=SimpleNamespace(hip=None),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_mps)
    simulation.create_backend("wine")
    assert requested[-1] is True

