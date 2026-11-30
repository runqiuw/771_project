#!/usr/bin/env bash
# Parallel physx_cpu + shared-GPU-render Step 4 evaluation runner with automatic shard merge.
# Usage:
#   CKPT=/path/to/ckpt_final.pt OUT_JSON=/path/to/eval_lod.json \
#   INIT_MANIFEST=/path/to/heldout_PegInsertionSide2mm_100.h5 \
#   NUM_SHARDS=4 bash run_step4_sharded.sh
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-/content/ms3_gpu/bin/python}"
CODE_DIR="${CODE_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
DP3_REPO="${DP3_REPO:-/content/3D-Diffusion-Policy}"
CKPT="${CKPT:?Set CKPT=/path/to/ckpt_final.pt}"
OUT_JSON="${OUT_JSON:?Set OUT_JSON=/path/to/eval_merged.json}"
INIT_MANIFEST="${INIT_MANIFEST:-}"
NUM_EPISODES="${NUM_EPISODES:-100}"
START_SEED="${START_SEED:-100000}"
MAX_STEPS="${MAX_STEPS:-300}"
NUM_SHARDS="${NUM_SHARDS:-4}"
SIM_BACKEND="${SIM_BACKEND:-physx_cpu}"
SHARD_DIR="${SHARD_DIR:-/content/eval_shards_$(date +%s)_$$}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

mkdir -p "${SHARD_DIR}" "$(dirname "${OUT_JSON}")"

echo "=== Step 4 Sharded Eval (${NUM_SHARDS} shards x ${SIM_BACKEND} + GPU render) ==="
echo "CKPT=${CKPT}"
echo "OUT_JSON=${OUT_JSON}"
echo "INIT_MANIFEST=${INIT_MANIFEST:-NONE}"

PIDS=()
SHARD_JSONS=()
for ((i = 0; i < NUM_SHARDS; i++)); do
  SJ="${SHARD_DIR}/shard_${i}_of_${NUM_SHARDS}.json"
  SLOG="${SHARD_DIR}/shard_${i}.log"
  SHARD_JSONS+=("${SJ}")

  CMD=(
    "${PYTHON_BIN}" "${CODE_DIR}/step4_eval_dp3_g2b.py"
    --dp3-repo "${DP3_REPO}"
    --ckpt "${CKPT}"
    --sim-backend "${SIM_BACKEND}"
    --num-envs 1
    --num-episodes "${NUM_EPISODES}"
    --start-seed "${START_SEED}"
    --max-steps "${MAX_STEPS}"
    --shard-idx "${i}"
    --num-shards "${NUM_SHARDS}"
    --out-json "${SJ}"
  )
  if [ -n "${INIT_MANIFEST}" ]; then
    CMD+=(--init-manifest "${INIT_MANIFEST}")
  fi
  if [ -n "${EXTRA_ARGS}" ]; then
    # shellcheck disable=SC2206
    CMD+=(${EXTRA_ARGS})
  fi

  echo "Launching shard ${i}/${NUM_SHARDS} -> ${SLOG}"
  "${CMD[@]}" > "${SLOG}" 2>&1 &
  PIDS+=($!)
done

FAIL=0
for idx in "${!PIDS[@]}"; do
  if ! wait "${PIDS[$idx]}"; then
    echo "ERROR: Shard ${idx} (pid ${PIDS[$idx]}) failed! Tail of log:" >&2
    tail -n 60 "${SHARD_DIR}/shard_${idx}.log" >&2 || true
    FAIL=1
    for p in "${PIDS[@]}"; do
      kill "${p}" 2>/dev/null || true
    done
    break
  fi
done

if [ "${FAIL}" -ne 0 ]; then
  exit 1
fi

echo "=== Merging ${NUM_SHARDS} shards -> ${OUT_JSON} ==="
"${PYTHON_BIN}" "${CODE_DIR}/step4_eval_dp3_g2b.py" \
  --merge-shards "${SHARD_JSONS[@]}" \
  --out-json "${OUT_JSON}"
