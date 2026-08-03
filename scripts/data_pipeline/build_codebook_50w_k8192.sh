#!/usr/bin/env bash
# Build the trajectory codebook from one or two NumPy arrays.
set -eu

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

vectors=("${WAYMO_VEC:?set WAYMO_VEC to the input trajectory array}")
if [[ -n "${EXTRA_VEC:-}" ]]; then
  vectors+=("${EXTRA_VEC}")
fi
N_CLUSTERS="${N_CLUSTERS:-8192}"
SEED="${SEED:-42}"
SAVE_DIR="${SAVE_DIR:-${ARTIFACT_ROOT}/traj_token_runs/codebook_50w_k8192}"
# OpenBLAS 多线程在大 N KMeans 会 segfault, 限线程(沿用 repr capability 经验)
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-32}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-32}"

set +u
source "${ROOT_DIR}/scripts/env/activate_autovla_py312.sh"
set -u

cd "${ROOT_DIR}"
python3 tools/traj_codebook/traj_codebook.py \
  --input-format npy \
  --data "${vectors[@]}" \
  --n-clusters "${N_CLUSTERS}" \
  --n-samples 0 \
  --seed "${SEED}" \
  --save-dir "${SAVE_DIR}"

echo "[build_codebook_50w_k8192] done -> ${SAVE_DIR}/traj_codebook_K${N_CLUSTERS}.npy"
