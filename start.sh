#!/usr/bin/env bash
set -euo pipefail

mkdir -p /opt/vast-tts /opt/workspace
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export MODEL_PORT="${MODEL_PORT:-8000}"
export MODEL_LOG_FILE="${MODEL_LOG_FILE:-/opt/workspace/model.log}"
export WORKER_PORT="${WORKER_PORT:-3000}"
export LLAMA_PORT="${LLAMA_PORT:-8081}"
export USE_SSL="${USE_SSL:-false}"
export REPORT_ADDR="${REPORT_ADDR:-https://run.vast.ai}"
export HF_HOME="${HF_HOME:-/opt/workspace/hf_cache}"
export ORPHEUS_GGUF_PATH="${ORPHEUS_GGUF_PATH:-/opt/models/Orpheus-3b-Italian_Spanish-FT-Q8_0.gguf}"
export PATH="/opt/venv/bin:${PATH}"

LLAMA_BIN="$(command -v llama-server || true)"
if [[ -z "${LLAMA_BIN}" ]]; then
    for cand in /app/llama-server /usr/local/bin/llama-server /usr/bin/llama-server; do
        if [[ -x "${cand}" ]]; then
            LLAMA_BIN="${cand}"
            break
        fi
    done
fi

if [[ -z "${LLAMA_BIN}" ]]; then
    echo "ERROR: llama-server binary not found" >&2
    exit 1
fi

LLAMA_DIR="$(dirname "${LLAMA_BIN}")"
export LD_LIBRARY_PATH="${LLAMA_DIR}:/app:/usr/local/lib:${LD_LIBRARY_PATH:-}"

"${LLAMA_BIN}" \
    -m "${ORPHEUS_GGUF_PATH}" \
    --host 127.0.0.1 \
    --port "${LLAMA_PORT}" \
    -ngl 99 \
    -c 8192 \
    --parallel 4 \
    --cont-batching \
    --cache-type-k q8_0 \
    --cache-type-v q8_0 \
    > /opt/workspace/llama.log 2>&1 &
LLAMA_PID=$!

READY=0
for _ in $(seq 1 120); do
    if ! kill -0 "${LLAMA_PID}" 2>/dev/null; then
        echo "ERROR: llama-server exited prematurely" >&2
        tail -n 60 /opt/workspace/llama.log >&2 || true
        exit 1
    fi
    if curl -fsS "http://127.0.0.1:${LLAMA_PORT}/health" >/dev/null 2>&1; then
        READY=1
        break
    fi
    sleep 1
done

if [[ "${READY}" != "1" ]]; then
    echo "ERROR: llama-server did not become healthy within 120s" >&2
    tail -n 60 /opt/workspace/llama.log >&2 || true
    exit 1
fi

if [[ "${SERVERLESS:-false}" == "true" || "${VAST_SERVERLESS:-0}" == "1" || -n "${PYWORKER_PORT:-}" ]]; then
    /opt/venv/bin/python "${SCRIPT_DIR}/tts_server.py" > "${MODEL_LOG_FILE}" 2>&1 &
    exec /opt/venv/bin/python "${SCRIPT_DIR}/worker.py"
else
    exec /opt/venv/bin/python "${SCRIPT_DIR}/tts_server.py"
fi
