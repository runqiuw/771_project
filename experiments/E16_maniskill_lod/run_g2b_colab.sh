#!/usr/bin/env bash
# Gate G2-b (500-ep) Production Pipeline Runner for Colab G4 (RTX PRO 6000 / sm_120).
# Frozen parameters (confirmed 2026-11-30):
#   - Workspace crop: z_min = +0.003 m (0.0% tabletop, 2.5x smaller cloud, 0 critical loss)
#   - Main eval backend: physx_cpu + GPU rendering (matches Step 1/2 physics 100%; sharded 4x)
#   - Mandatory 1-min sm_120 CUDA/Vulkan/DP3 preflight gate BEFORE launching Step 2 / 3 / 4.
#
# Usage examples on Colab G4:
#   # 1. 1-min sm_120 preflight only:
#   STAGE=preflight bash /content/drive/MyDrive/771_plan23/code/E16_maniskill_lod/run_g2b_colab.sh
#   # 2. Full Gate G2-b (preflight -> Step 2 fps,lod -> Step 3 60k train -> Step 4 4-shard eval -> paired compare):
#   STAGE=all bash /content/drive/MyDrive/771_plan23/code/E16_maniskill_lod/run_g2b_colab.sh
set -euo pipefail

DRIVE_ROOT="${DRIVE_ROOT:-/content/drive/MyDrive/771_plan23}"
CODE_SRC="${DRIVE_ROOT}/code/E16_maniskill_lod"
CODE_LOCAL="/content/E16_maniskill_lod"
VENV="/content/ms3_gpu"
DP3_REPO="/content/3D-Diffusion-Policy"
DP3_COMMIT="47385d9d6f5bde3f2ebdf2400ecb8261cc9e6b97"

STAGE="${STAGE:-all}"                # preflight | step2 | train | eval | all
REQUIRE_SM120="${REQUIRE_SM120:-0}"  # set 1 on G4 to assert exact sm_120
ENV_ID="${ENV_ID:-PegInsertionSide2mm-v1}"
Z_MIN="${Z_MIN:-0.003}"
METHODS="${METHODS:-fps,lod}"
MIN_EPISODES="${MIN_EPISODES:-450}"
G2B_DRIVE="${G2B_DRIVE:-${DRIVE_ROOT}/g2b}"
TRAJ_H5_DRIVE="${TRAJ_H5_DRIVE:-${G2B_DRIVE}/peg2mm_pd_ee_delta_pose.h5}"
INIT_MANIFEST_DRIVE="${INIT_MANIFEST_DRIVE:-${DRIVE_ROOT}/g2a/g4_smoke_report/heldout_PegInsertionSide2mm_100.h5}"

ZARR_LOCAL="/content/zarr_g2b"
STEP2_LOCAL="/content/g2b_step2"
TRAIN_LOCAL="/content/g2b_train"
TRAIN_SEED="${TRAIN_SEED:-42}"
MAX_STEPS="${MAX_STEPS:-60000}"
SAVE_EVERY="${SAVE_EVERY:-20000}"
VAL_EVERY="${VAL_EVERY:-2000}"
BATCH_SIZE="${BATCH_SIZE:-128}"
ENCODER_OUTPUT_DIM="${ENCODER_OUTPUT_DIM:-64}"
PC_FRAME="${PC_FRAME:-world}"
PC_EXTRACTOR="${PC_EXTRACTOR:-pointnet}"
RUN_TAG="${RUN_TAG:-}"
TRAIN_NUM_WORKERS="${TRAIN_NUM_WORKERS:-2}"
TRAIN_MAX_PARALLEL="${TRAIN_MAX_PARALLEL:-2}"
EVAL_NUM_EPISODES="${EVAL_NUM_EPISODES:-100}"
EVAL_NUM_SHARDS="${EVAL_NUM_SHARDS:-4}"
EVAL_CKPT_NAME="${EVAL_CKPT_NAME:-ckpt_final.pt}"
EVAL_EXEC_STEPS="${EVAL_EXEC_STEPS:-}"
RUN_PREFIX="dp3_2mm${RUN_TAG:+_${RUN_TAG}}"
EVAL_PREFIX="eval_2mm${RUN_TAG:+_${RUN_TAG}}"

nvidia-smi

echo "=== Syncing code from ${CODE_SRC} -> ${CODE_LOCAL} ==="
rm -rf "${CODE_LOCAL}"
cp -r "${CODE_SRC}" "${CODE_LOCAL}"

echo "=== Configuring Vulkan ICD / EGL for headless SAPIEN rendering ==="
if [ ! -f /usr/share/vulkan/icd.d/nvidia_icd.json ] || ! command -v vulkaninfo >/dev/null 2>&1; then
  mkdir -p /usr/share/vulkan/icd.d /usr/share/glvnd/egl_vendor.d
  wget -q https://raw.githubusercontent.com/haosulab/ManiSkill/main/docker/nvidia_icd.json -O /usr/share/vulkan/icd.d/nvidia_icd.json
  wget -q https://raw.githubusercontent.com/haosulab/ManiSkill/main/docker/10_nvidia.json -O /usr/share/glvnd/egl_vendor.d/10_nvidia.json
  apt-get update -qq && apt-get install -y -qq --no-install-recommends libvulkan-dev vulkan-tools > /dev/null
fi

echo "=== Setting up uv + Python 3.11 cu128 env (${VENV}) ==="
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
if [ ! -x "${VENV}/bin/python" ]; then
  uv venv "${VENV}" --python 3.11
fi
uv pip install --python "${VENV}/bin/python" --index-url https://download.pytorch.org/whl/cu128 torch torchvision
uv pip install --python "${VENV}/bin/python" \
  "numpy==1.26.4" "mani-skill==3.0.1" "sapien==3.0.3" "h5py==3.12.1" "zarr==2.18.7" "fpsample==0.3.3" \
  "diffusers==0.31.0" "omegaconf==2.3.0" "einops==0.8.0" \
  matplotlib termcolor hydra-core dill numba scikit-image

echo "=== Checking out unmodified official 3D-Diffusion-Policy @ ${DP3_COMMIT} ==="
if [ ! -d "${DP3_REPO}/.git" ]; then
  rm -rf "${DP3_REPO}"
  git init "${DP3_REPO}"
  git -C "${DP3_REPO}" remote add origin https://github.com/YanjieZe/3D-Diffusion-Policy.git
  git -C "${DP3_REPO}" fetch --depth 1 origin "${DP3_COMMIT}"
  git -C "${DP3_REPO}" checkout --detach "${DP3_COMMIT}"
fi

mkdir -p "${G2B_DRIVE}" "${STEP2_LOCAL}" "${ZARR_LOCAL}" "${TRAIN_LOCAL}"

echo "=== [Gate 0] Running 1-Minute sm_120 CUDA + Vulkan + DP3 Preflight ==="
PREFLIGHT_ARGS=(
  --env-id "${ENV_ID}"
  --z-min "${Z_MIN}"
  --dp3-repo "${DP3_REPO}"
  --out-json "${G2B_DRIVE}/g4_sm120_preflight.json"
)
if [ "${REQUIRE_SM120}" = "1" ]; then
  PREFLIGHT_ARGS+=(--require-sm120)
fi
"${VENV}/bin/python" "${CODE_LOCAL}/g4_sm120_preflight.py" "${PREFLIGHT_ARGS[@]}"

if [ "${STAGE}" = "preflight" ]; then
  echo "=== Preflight-only stage complete ==="
  exit 0
fi

if [ "${STAGE}" = "step2" ] || [ "${STAGE}" = "all" ]; then
  echo "=== [Step 2] Production Zarr Build (methods=${METHODS}, z_min=${Z_MIN}, min_episodes=${MIN_EPISODES}, skip_audit=1) ==="
  cp -v "${TRAJ_H5_DRIVE}" "${STEP2_LOCAL}/peg2mm_pd_ee_delta_pose.h5"
  "${VENV}/bin/python" "${CODE_LOCAL}/step2_render_and_audit_g2a.py" \
    --mode production \
    --traj-path "${STEP2_LOCAL}/peg2mm_pd_ee_delta_pose.h5" \
    --out-dir "${STEP2_LOCAL}" \
    --zarr-dir "${ZARR_LOCAL}" \
    --methods "${METHODS}" \
    --z-min "${Z_MIN}" \
    --min-episodes "${MIN_EPISODES}" \
    --width 512 --height 512 --n-points 1024 --lod-frac 0.5 \
    --skip-audit --overwrite

  mkdir -p "${G2B_DRIVE}/zarr_archive"
  cp -v "${STEP2_LOCAL}/g2a_step2_report.json" "${G2B_DRIVE}/g2b_step2_report.json"
  cp -v "${ZARR_LOCAL}/${ENV_ID}_shared_normalizer.npz" "${G2B_DRIVE}/zarr_archive/"
  cp -v "${ZARR_LOCAL}/${ENV_ID}_dataset_manifest.json" "${G2B_DRIVE}/zarr_archive/"
  for z in "${ZARR_LOCAL}"/*.zarr; do
    [ -d "${z}" ] || continue
    bn="$(basename "${z}")"
    tar -cf "${STEP2_LOCAL}/${bn}.tar" -C "${ZARR_LOCAL}" "${bn}"
    cp -v "${STEP2_LOCAL}/${bn}.tar" "${G2B_DRIVE}/zarr_archive/"
  done
  (cd "${G2B_DRIVE}/zarr_archive" && sha256sum *.tar *_shared_normalizer.npz *_dataset_manifest.json > SHA256SUMS.txt)
fi

if [ "${STAGE}" = "train" ] || [ "${STAGE}" = "all" ]; then
  echo "=== [Step 3] DP3 Training (methods=${METHODS}, max_steps=${MAX_STEPS}, seed=${TRAIN_SEED}, parallel=${TRAIN_MAX_PARALLEL}) ==="
  IFS=',' read -ra METHOD_ARR <<< "${METHODS}"

  # Restore normalizer/manifest/Zarr stores from Drive archive if missing locally
  if [ ! -f "${ZARR_LOCAL}/${ENV_ID}_shared_normalizer.npz" ]; then
    cp -v "${G2B_DRIVE}/zarr_archive/${ENV_ID}_shared_normalizer.npz" "${ZARR_LOCAL}/"
    cp -v "${G2B_DRIVE}/zarr_archive/${ENV_ID}_dataset_manifest.json" "${ZARR_LOCAL}/"
  fi
  for m in "${METHOD_ARR[@]}"; do
    ZNAME="${ENV_ID}_${m}_n1024.zarr"
    if [ ! -d "${ZARR_LOCAL}/${ZNAME}" ]; then
      tar -xf "${G2B_DRIVE}/zarr_archive/${ZNAME}.tar" -C "${ZARR_LOCAL}"
    fi
  done

  # Launch training in parallel waves (default 2-at-a-time: fps + lod together on 96GB G4),
  # writing fast to local SSD (--out-dir) and atomically syncing checkpoints/logs to Drive (--sync-dir).
  TOTAL_M="${#METHOD_ARR[@]}"
  for ((w = 0; w < TOTAL_M; w += TRAIN_MAX_PARALLEL)); do
    WAVE_PIDS=()
    WAVE_METHODS=()
    WAVE_LOGS=()
    WAVE_SYNCS=()

    for ((j = w; j < w + TRAIN_MAX_PARALLEL && j < TOTAL_M; j++)); do
      m="${METHOD_ARR[$j]}"
      OUT_RUN="${TRAIN_LOCAL}/${RUN_PREFIX}_${m}_s${TRAIN_SEED}"
      SYNC_RUN="${G2B_DRIVE}/runs/${RUN_PREFIX}_${m}_s${TRAIN_SEED}"
      LOG_FILE="${OUT_RUN}/stdout.log"
      mkdir -p "${OUT_RUN}" "${SYNC_RUN}"

      if [ -f "${SYNC_RUN}/ckpt_final.pt" ]; then
        echo "[Step 3] ${m}: ${SYNC_RUN}/ckpt_final.pt already exists -> skipping."
        continue
      fi

      # Stage latest resume checkpoint from Drive -> local SSD after a disconnect
      if [ ! -f "${OUT_RUN}/resume_latest.pt" ] && [ -f "${SYNC_RUN}/resume_latest.pt" ]; then
        cp -v "${SYNC_RUN}/resume_latest.pt" "${OUT_RUN}/resume_latest.pt"
        if [ -f "${SYNC_RUN}/train_log.jsonl" ]; then
          cp -v "${SYNC_RUN}/train_log.jsonl" "${OUT_RUN}/train_log.jsonl"
        fi
      fi

      RESUME_FLAG=()
      if [ -f "${OUT_RUN}/resume_latest.pt" ]; then
        RESUME_FLAG=(--resume "${OUT_RUN}/resume_latest.pt")
      fi

      echo "[Step 3] Launching ${m} (frame=${PC_FRAME}, ext=${PC_EXTRACTOR}, dim=${ENCODER_OUTPUT_DIM}, out=${OUT_RUN}, resume=${RESUME_FLAG[*]:-NONE}) -> ${LOG_FILE}"
      "${VENV}/bin/python" "${CODE_LOCAL}/step3_train_dp3_g2b.py" \
        --dp3-repo "${DP3_REPO}" \
        --zarr-path "${ZARR_LOCAL}/${ENV_ID}_${m}_n1024.zarr" \
        --shared-norm "${ZARR_LOCAL}/${ENV_ID}_shared_normalizer.npz" \
        --sampler "${m}" \
        --expected-z-min "${Z_MIN}" \
        --seed "${TRAIN_SEED}" \
        --batch-size "${BATCH_SIZE}" \
        --num-workers "${TRAIN_NUM_WORKERS}" \
        --encoder-output-dim "${ENCODER_OUTPUT_DIM}" \
        --pc-frame "${PC_FRAME}" \
        --pc-extractor "${PC_EXTRACTOR}" \
        --max-steps "${MAX_STEPS}" \
        --save-every-steps "${SAVE_EVERY}" \
        --val-every-steps "${VAL_EVERY}" \
        --out-dir "${OUT_RUN}" \
        --sync-dir "${SYNC_RUN}" \
        "${RESUME_FLAG[@]}" > "${LOG_FILE}" 2>&1 &

      WAVE_PIDS+=($!)
      WAVE_METHODS+=("${m}")
      WAVE_LOGS+=("${LOG_FILE}")
      WAVE_SYNCS+=("${SYNC_RUN}")
    done

    WAVE_FAIL=0
    for idx in "${!WAVE_PIDS[@]}"; do
      pid="${WAVE_PIDS[$idx]}"
      wm="${WAVE_METHODS[$idx]}"
      wlog="${WAVE_LOGS[$idx]}"
      wsync="${WAVE_SYNCS[$idx]}"
      if ! wait "${pid}"; then
        echo "ERROR: Step 3 training failed for ${wm} (pid ${pid})! Tail of ${wlog}:" >&2
        tail -n 80 "${wlog}" >&2 || true
        cp "${wlog}" "${wsync}/stdout.log" 2>/dev/null || true
        WAVE_FAIL=1
        for opid in "${WAVE_PIDS[@]}"; do
          kill "${opid}" 2>/dev/null || true
        done
        break
      else
        echo "[Step 3] Finished ${wm} cleanly:"
        tail -n 5 "${wlog}" || true
        cp "${wlog}" "${wsync}/stdout.log" 2>/dev/null || true
      fi
    done

    if [ "${WAVE_FAIL}" -ne 0 ]; then
      exit 1
    fi
  done
fi

if [ "${STAGE}" = "eval" ] || [ "${STAGE}" = "all" ]; then
  echo "=== [Step 4] Sharded physx_cpu + GPU-Render Paired Eval (${EVAL_NUM_EPISODES} eps, ${EVAL_NUM_SHARDS} shards) ==="
  LOCAL_MANIFEST="/content/heldout_manifest.h5"
  cp -v "${INIT_MANIFEST_DRIVE}" "${LOCAL_MANIFEST}"
  mkdir -p "${G2B_DRIVE}/eval"

  IFS=',' read -ra METHOD_ARR <<< "${METHODS}"
  EVAL_EXTRA=""
  if [ -n "${EVAL_EXEC_STEPS}" ]; then
    EVAL_EXTRA="--exec-steps ${EVAL_EXEC_STEPS}"
  fi
  for m in "${METHOD_ARR[@]}"; do
    CKPT_LOCAL="${TRAIN_LOCAL}/${RUN_PREFIX}_${m}_s${TRAIN_SEED}/${EVAL_CKPT_NAME}"
    CKPT_DRIVE="${G2B_DRIVE}/runs/${RUN_PREFIX}_${m}_s${TRAIN_SEED}/${EVAL_CKPT_NAME}"
    if [ -f "${CKPT_LOCAL}" ]; then
      CKPT_PATH="${CKPT_LOCAL}"
    else
      CKPT_PATH="${CKPT_DRIVE}"
    fi
    OUT_EVAL="${G2B_DRIVE}/eval/${EVAL_PREFIX}_${m}_s${TRAIN_SEED}.json"
    PYTHON_BIN="${VENV}/bin/python" \
    CODE_DIR="${CODE_LOCAL}" \
    DP3_REPO="${DP3_REPO}" \
    CKPT="${CKPT_PATH}" \
    OUT_JSON="${OUT_EVAL}" \
    INIT_MANIFEST="${LOCAL_MANIFEST}" \
    NUM_EPISODES="${EVAL_NUM_EPISODES}" \
    NUM_SHARDS="${EVAL_NUM_SHARDS}" \
    SIM_BACKEND="physx_cpu" \
    EXTRA_ARGS="${EVAL_EXTRA}" \
      bash "${CODE_LOCAL}/run_step4_sharded.sh"
  done

  if [ -f "${G2B_DRIVE}/eval/${EVAL_PREFIX}_lod_s${TRAIN_SEED}.json" ] && [ -f "${G2B_DRIVE}/eval/${EVAL_PREFIX}_fps_s${TRAIN_SEED}.json" ]; then
    "${VENV}/bin/python" "${CODE_LOCAL}/step4_eval_dp3_g2b.py" \
      --compare-a "${G2B_DRIVE}/eval/${EVAL_PREFIX}_lod_s${TRAIN_SEED}.json" \
      --compare-b "${G2B_DRIVE}/eval/${EVAL_PREFIX}_fps_s${TRAIN_SEED}.json" \
      --out-json "${G2B_DRIVE}/eval/paired_compare${RUN_TAG:+_${RUN_TAG}}_lod_vs_fps_s${TRAIN_SEED}.json"
  fi
fi

echo "=== Gate G2-b Pipeline Complete (stage=${STAGE}) ==="
