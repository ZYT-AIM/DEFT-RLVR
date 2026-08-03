#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../env/local_serving.sh"

MODEL_PATH="${MODEL_PATH:-${PUBLIC_DATA_ROOT}/Qwen3.5-397B-A17B-GPTQ-Int4}"
TP="${TP:-4}"
DP="${DP:-4}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.85}"
PORT="${PORT:-8920}"

vllm serve "${MODEL_PATH}" \
    -tp "${TP}" \
    -dp "${DP}" \
    --no-async-scheduling \
    --no-disable-nccl-for-dp-synchronization \
    --max-model-len "${MAX_MODEL_LEN}" \
    "${SERVE_ARGS[@]}" \
    --quantization moe_wna16 \
    --reasoning-parser qwen3 \
    --tool-call-parser qwen3_coder \
    --enable-auto-tool-choice \
    --compilation_config.pass_config.fuse_allreduce_rms true \
    --mm-encoder-tp-mode data \
    --mm-processor-cache-type shm \
    --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}" \
    --trust-remote-code \
    --enforce-eager \
    --limit-mm-per-prompt '{"image":32,"video":3}' \
    --served-model-name "${SERVED_MODEL_NAME:-qwen35-397b-int4-teacher}" \
    --port "${PORT}"
