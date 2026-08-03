#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
cd "${ROOT_DIR}"

MODEL_PATH="${MODEL_PATH:-${MODEL_ROOT}/qwen3-vl-8b-instruct}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-qwen3-vl-8b-cot-teacher}"
source "${ROOT_DIR}/scripts/env/local_serving.sh"
PORT="${PORT:-8018}"
export VLLM_API_KEY="${API_KEY:-${VLLM_API_KEY:-EMPTY}}"
GPUS="${GPUS:-0,1,2,3,4,5,6,7}"
IFS=',' read -r -a GPU_ARRAY <<< "${GPUS}"
TP_SIZE="${TP_SIZE:-${#GPU_ARRAY[@]}}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-64}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-8192}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.85}"
LOG_DIR="${LOG_DIR:-${ROOT_DIR}/outputs/vllm_teacher_logs}"
ENV_OUTPUT="${ENV_OUTPUT:-${LOG_DIR}/teacher_endpoint.env}"
PID_OUTPUT="${PID_OUTPUT:-${LOG_DIR}/teacher.pid}"
WAIT_SECONDS="${WAIT_SECONDS:-900}"

if [[ ! -d "${MODEL_PATH}" ]]; then
  echo "MODEL_PATH does not exist: ${MODEL_PATH}" >&2
  exit 1
fi

mkdir -p "${LOG_DIR}"
LOG_FILE="${LOG_FILE:-${LOG_DIR}/${SERVED_MODEL_NAME}_$(date '+%Y%m%d_%H%M%S').log}"

set +u
source "${ROOT_DIR}/scripts/env/activate_autovla_py312.sh"
set -u

export CUDA_VISIBLE_DEVICES="${GPUS}"
export VLLM_WORKER_MULTIPROC_METHOD="${VLLM_WORKER_MULTIPROC_METHOD:-spawn}"
export PYTHONUNBUFFERED=1

cmd=(
  vllm serve "${MODEL_PATH}"
  "${SERVE_ARGS[@]}"
  --port "${PORT}"
  --served-model-name "${SERVED_MODEL_NAME}"
  --tensor-parallel-size "${TP_SIZE}"
  --distributed-executor-backend mp
  --chat-template-content-format openai
  --limit-mm-per-prompt '{"image":32,"video":3}'
  --generation-config vllm
  --max-model-len "${MAX_MODEL_LEN}"
  --max-num-seqs "${MAX_NUM_SEQS}"
  --max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS}"
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}"
  --trust-remote-code
)

setsid "${cmd[@]}" >"${LOG_FILE}" 2>&1 &
pid=$!
echo "${pid}" > "${PID_OUTPUT}"

deadline=$((SECONDS + WAIT_SECONDS))
until teacher_ready; do
  if ! kill -0 "${pid}" >/dev/null 2>&1; then
    echo "vLLM teacher exited early. See ${LOG_FILE}" >&2
    exit 1
  fi
  if [[ "${SECONDS}" -gt "${deadline}" ]]; then
    echo "Timed out waiting for vLLM teacher. PID=${pid}, log=${LOG_FILE}" >&2
    exit 1
  fi
  sleep 5
done

write_teacher_endpoint
