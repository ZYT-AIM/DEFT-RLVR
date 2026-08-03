#!/usr/bin/env bash
# Launch a local teacher for two-turn annotation. Set TEACHER_QUANT=int4 for GPTQ.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
cd "${ROOT_DIR}"

MODEL_PATH="${MODEL_PATH:-${MODEL_ROOT:-/data/models}/Qwen3.5-397B-A17B}"
TEACHER_QUANT="${TEACHER_QUANT:-full}"   # full | int4
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-qwen35-397b-mcq-teacher}"
source "${ROOT_DIR}/scripts/env/local_serving.sh"
PORT="${PORT:-8035}"
export VLLM_API_KEY="${API_KEY:-${VLLM_API_KEY:-EMPTY}}"
GPUS="${GPUS:-0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15}"
IFS=',' read -r -a GPU_ARRAY <<< "${GPUS}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-40960}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-32}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-8192}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.90}"
LOG_DIR="${LOG_DIR:-${ROOT_DIR}/outputs/vllm_teacher_397b_logs}"
ENV_OUTPUT="${ENV_OUTPUT:-${LOG_DIR}/teacher_endpoint.env}"
PID_OUTPUT="${PID_OUTPUT:-${LOG_DIR}/teacher.pid}"
WAIT_SECONDS="${WAIT_SECONDS:-1800}"

if [[ ! -d "${MODEL_PATH}" ]]; then
  echo "MODEL_PATH does not exist: ${MODEL_PATH}" >&2; exit 1
fi
mkdir -p "${LOG_DIR}"
LOG_FILE="${LOG_FILE:-${LOG_DIR}/${SERVED_MODEL_NAME}_$(date '+%Y%m%d_%H%M%S').log}"

export CUDA_VISIBLE_DEVICES="${GPUS}"
export VLLM_WORKER_MULTIPROC_METHOD="${VLLM_WORKER_MULTIPROC_METHOD:-spawn}"
export PYTHONUNBUFFERED=1

cmd=(vllm serve "${MODEL_PATH}"
  "${SERVE_ARGS[@]}" --port "${PORT}"
  --served-model-name "${SERVED_MODEL_NAME}"
  --distributed-executor-backend mp
  --chat-template-content-format openai
  --limit-mm-per-prompt '{"image":32,"video":3}'
  --generation-config vllm
  --max-model-len "${MAX_MODEL_LEN}"
  --max-num-seqs "${MAX_NUM_SEQS}"
  --max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS}"
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}"
  --trust-remote-code)

if [[ "${TEACHER_QUANT}" == "int4" ]]; then
  # Int4 回退: TP=4/DP=4(4 副本吞吐 4x), moe_wna16, enforce-eager, reasoning-parser qwen3
  TP="${TP:-4}"; DP="${DP:-4}"
  cmd+=( -tp "${TP}" -dp "${DP}"
    --no-async-scheduling --no-disable-nccl-for-dp-synchronization
    --quantization moe_wna16 --reasoning-parser qwen3 --enable-auto-tool-choice
    --mm-encoder-tp-mode data --mm-processor-cache-type shm
    --compilation_config.pass_config.fuse_allreduce_rms true
    --enforce-eager )
else
  # full bf16: TP=16 单副本
  TP="${TP:-${#GPU_ARRAY[@]}}"
  cmd+=( --tensor-parallel-size "${TP}" )
fi

setsid "${cmd[@]}" >"${LOG_FILE}" 2>&1 &
pid=$!
echo "${pid}" > "${PID_OUTPUT}"

deadline=$((SECONDS + WAIT_SECONDS))
until teacher_ready; do
  if ! kill -0 "${pid}" >/dev/null 2>&1; then
    echo "vLLM teacher exited early. See ${LOG_FILE}" >&2; exit 1
  fi
  if [[ "${SECONDS}" -gt "${deadline}" ]]; then
    echo "Timed out waiting for vLLM teacher. PID=${pid}, log=${LOG_FILE}" >&2; exit 1
  fi
  sleep 5
done

write_teacher_endpoint
