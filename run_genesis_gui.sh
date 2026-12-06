#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

export SIM_BACKEND=genesis

if [[ ! -f .env ]]; then
  echo "Note: .env not found; using the installed local planner or the labelled deterministic fallback." >&2
fi

# Detect installed Ollama models and enable the local planner automatically when available.
# Previously this checked only for 'qwen3-vl:4b', which left OPENARM_LOCAL_PLANNER unset for
# any other installed model (causing free-form Japanese instructions to fail without asking the model).
OLLAMA_INSTALLED=""
if command -v ollama >/dev/null 2>&1; then
  OLLAMA_INSTALLED="$(ollama list 2>/dev/null | awk 'NR > 1 && $1 != "" {print $1}' || true)"
fi

if [[ -z "${OPENARM_OLLAMA_MODEL:-}" ]]; then
  for candidate in qwen3.5:4b qwen3.5:9b qwen3:4b qwen3:8b qwen2.5:7b qwen2.5:3b lfm3 lfm3:latest gemma4:e4b qwen3-vl:4b; do
    if printf '%s\n' "$OLLAMA_INSTALLED" | grep -qx "$candidate"; then
      export OPENARM_OLLAMA_MODEL="$candidate"
      break
    fi
  done
  if [[ -z "${OPENARM_OLLAMA_MODEL:-}" && -n "$OLLAMA_INSTALLED" ]]; then
    export OPENARM_OLLAMA_MODEL="$(printf '%s\n' "$OLLAMA_INSTALLED" | head -n 1)"
  fi
fi
export OPENARM_OLLAMA_MODEL="${OPENARM_OLLAMA_MODEL:-qwen3.5:4b}"

if printf '%s\n' "$OLLAMA_INSTALLED" | grep -qx "${OPENARM_OLLAMA_MODEL}"; then
  if [[ -z "${OPENARM_LOCAL_PLANNER:-}" ]]; then
    export OPENARM_LOCAL_PLANNER=1
  fi
  # Every task goes through the model when one is installed: the deterministic grammar stays as the
  # labelled fallback for the cases the model's program is refused, not as the default answer. Set
  # OPENARM_CAPABILITY_MODE=0 to run the rules-first behaviour again.
  if [[ -z "${OPENARM_CAPABILITY_MODE:-}" ]]; then
    export OPENARM_CAPABILITY_MODE=1
  fi
  echo "Local planner: Ollama (${OPENARM_OLLAMA_MODEL})"
elif [[ ! -f .env ]]; then
  if [[ -z "$OLLAMA_INSTALLED" ]]; then
    echo "Note: Ollama is not running or has no models pulled; using the labelled deterministic fallback only." >&2
    echo "      Start Ollama and pull a model (e.g. 'ollama pull qwen3.5:4b') for free-form language instructions." >&2
  else
    echo "Note: Requested Ollama model '${OPENARM_OLLAMA_MODEL}' is not installed; using deterministic fallback." >&2
  fi
fi

uv sync

# Reuse this project's running owner instead of starting another Python window.
EXISTING_SERVICE=$(uv run python - <<'PY'
import httpx
try:
    response = httpx.get('http://127.0.0.1:8000/api/health', timeout=1)
    response.raise_for_status()
    data = response.json()
    if data.get('service') == 'sim-agent' or data.get('robot') == 'OpenArm v2':
        print('viewer' if data.get('viewer_online') or data.get('viewer_starting') else 'broker')
except (httpx.HTTPError, ValueError):
    pass
PY
)
if [[ "$EXISTING_SERVICE" == "viewer" ]]; then
  echo "OpenArm is already running: http://127.0.0.1:8000/simple"
  exit 0
fi

BACKEND_PID=""
if [[ "$EXISTING_SERVICE" != "broker" ]]; then
  GENESIS_SHOW_VIEWER= nohup uv run uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --no-access-log --log-level warning > /tmp/sim-agent-backend.log 2>&1 &
  BACKEND_PID=$!
fi
cleanup() {
  if [[ -n "$BACKEND_PID" ]]; then
    kill "$BACKEND_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT

# Wait briefly for the backend to become ready.
for _ in $(seq 1 40); do
  if curl -sS --max-time 1 http://127.0.0.1:8000/api/health > /dev/null 2>&1; then
    break
  fi
  sleep 0.25
done

echo "Web UI:  http://127.0.0.1:8000/simple"
echo "Starting Genesis native viewer..."

# Genesis viewer needs the main thread on macOS.
# Keep an explicit decision: a host whose native window never gets a GL context can run the same scene
# through the web UI by exporting GENESIS_SHOW_VIEWER=0 (measured 2026-10-26: the native path stalls while
# the viewer-off path is ready in 20 s).
GENESIS_SHOW_VIEWER="${GENESIS_SHOW_VIEWER:-1}" uv run python run_genesis_gui.py "$@"
