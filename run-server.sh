#!/usr/bin/env bash
# Launch llama-server with the tuned config for Qwen3.6-35B-A3B on a 16 GB GPU.
# See README.md for the reasoning behind each flag.

set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
SERVER="$ROOT/llama.cpp/build/bin/llama-server"
HOST="${HOST:-127.0.0.1}"         # Localhost only by default. Set HOST=0.0.0.0 to expose
                                  # the OpenAI-compatible endpoint on the LAN (no auth —
                                  # only do this on a trusted network).
PORT="${PORT:-8033}"
FIT_TARGET="${FIT_TARGET:-1536}"  # MiB VRAM headroom. 1536 leaves room for Plasma/browser/IDE.
                                  # FIT_TARGET=512 → dedicated/max throughput (+2 MoE layers on GPU).
                                  # FIT_TARGET=256 → squeezes +1 further but is OOM-prone.
THREADS="${THREADS:-10}"          # Leave 2 logical threads (1 physical core) for the desktop.
                                  # Bump to nproc for dedicated use; drop further if UI still hitches.

if [[ ! -x "$SERVER" ]]; then
    echo "llama-server not found at $SERVER — build llama.cpp first" >&2
    exit 1
fi

# Model selection: honour $MODEL if set, otherwise pick the single .gguf in models/
if [[ -z "${MODEL:-}" ]]; then
    shopt -s nullglob
    candidates=("$ROOT"/models/*.gguf)
    shopt -u nullglob
    if (( ${#candidates[@]} == 0 )); then
        echo "no .gguf in $ROOT/models/ — set MODEL=/path/to/file.gguf or download one" >&2
        exit 1
    elif (( ${#candidates[@]} > 1 )); then
        echo "multiple .gguf files in $ROOT/models/ — set MODEL to pick one:" >&2
        printf '  %s\n' "${candidates[@]}" >&2
        exit 1
    fi
    MODEL="${candidates[0]}"
fi
if [[ ! -f "$MODEL" ]]; then
    echo "model not found: $MODEL" >&2
    exit 1
fi

exec "$SERVER" \
    -m "$MODEL" \
    --fit on \
    --fit-ctx 128000 \
    --fit-target "$FIT_TARGET" \
    -np 1 \
    -fa on \
    --no-mmap \
    --mlock \
    -b 2048 \
    -ub 2048 \
    -t "$THREADS" \
    -tb "$THREADS" \
    -ctk q8_0 \
    -ctv q8_0 \
    --temp 0.6 \
    --top-p 0.95 \
    --top-k 20 \
    --min-p 0.0 \
    --presence-penalty 0.0 \
    --repeat-penalty 1.0 \
    --reasoning-budget -1 \
    --chat-template-kwargs '{"preserve_thinking": true}' \
    --host "$HOST" \
    --port "$PORT"
