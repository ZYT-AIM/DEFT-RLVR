#!/usr/bin/env bash
# Serve the rubric judge with a longer context window.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
export MAX_MODEL_LEN="${MAX_MODEL_LEN:-65536}"
export SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-default}"
export PORT="${PORT:-8920}"
export GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.9}"
exec bash "${HERE}/../cot_annotation/start_qwen35_397b_int4_vllm.sh"
