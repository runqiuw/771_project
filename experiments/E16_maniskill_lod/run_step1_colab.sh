#!/usr/bin/env bash
# Gate G2-a / G2-b Step 1 (Colab CPU High-RAM runtime, ~0 GPU compute units):
# Uses uv + standalone Python 3.11 with strictly pinned dependencies (P1-9).
set -euo pipefail

DRIVE_ROOT="${DRIVE_ROOT:-/content/drive/MyDrive/771_plan23}"
CODE_SRC="${DRIVE_ROOT}/code/E16_maniskill_lod"
CODE_LOCAL="/content/E16_maniskill_lod"
VENV="/content/ms3_cpu"
OUT_LOCAL="/content/g2a_step1"
OUT_DRIVE="${OUT_DRIVE:-${DRIVE_ROOT}/g2a}"
MODE="${MODE:-pilot}"
NUM_TRAJ="${NUM_TRAJ:-50}"
ENV_ID="${ENV_ID:-PegInsertionSide2mm-v1}"
OUT_NAME="${OUT_NAME:-peg2mm_pd_ee_delta_pose.h5}"
START_SEED="${START_SEED:-0}"

echo "=== Syncing code from ${CODE_SRC} -> ${CODE_LOCAL} ==="
rm -rf "${CODE_LOCAL}"
cp -r "${CODE_SRC}" "${CODE_LOCAL}"

echo "=== Installing Mesa software Vulkan ICD (required by SAPIEN RenderMaterial on CPU VM) ==="
if [ ! -f /usr/share/vulkan/icd.d/lvp_icd.x86_64.json ]; then
  apt-get update -qq && apt-get install -y -qq --no-install-recommends mesa-vulkan-drivers libvulkan1 > /dev/null
fi

echo "=== Setting up uv + Python 3.11 CPU env (${VENV}) ==="
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"

if [ ! -x "${VENV}/bin/python" ]; then
  uv venv "${VENV}" --python 3.11
fi

uv pip install --python "${VENV}/bin/python" --index-url https://download.pytorch.org/whl/cpu torch
uv pip install --python "${VENV}/bin/python" \
  "numpy==1.26.4" "mani-skill==3.0.1" "sapien==3.0.3" "h5py==3.12.1" transforms3d "zarr==2.18.7"

"${VENV}/bin/python" -c "import torch, sapien, mani_skill, mplib, h5py; print('CPU env ready:', torch.__version__, 'sapien=', sapien.__version__, 'ms=', mani_skill.__version__)"

NUM_PROCS="${NUM_PROCS:-$("${VENV}/bin/python" -c "import os; print(min(4, max(1, (os.cpu_count() or 2) - 1)))")}"
echo "=== Running Step 1: mode=${MODE}, env=${ENV_ID}, num_traj=${NUM_TRAJ}, num_procs=${NUM_PROCS} ==="
mkdir -p "${OUT_LOCAL}" "${OUT_DRIVE}"

"${VENV}/bin/python" "${CODE_LOCAL}/step1_generate_and_convert.py" \
  --mode "${MODE}" \
  --env-id "${ENV_ID}" \
  --num-traj "${NUM_TRAJ}" \
  --num-procs "${NUM_PROCS}" \
  --start-seed "${START_SEED}" \
  --out-dir "${OUT_LOCAL}" \
  --out-name "${OUT_NAME}"

cp -v "${OUT_LOCAL}/${OUT_NAME}" "${OUT_DRIVE}/"
cp -v "${OUT_LOCAL}/g2a_step1_report.json" "${OUT_DRIVE}/"
(cd "${OUT_DRIVE}" && sha256sum "${OUT_NAME}" "g2a_step1_report.json" > "${OUT_NAME}.sha256")
echo "=== Step 1 Complete (copied to ${OUT_DRIVE}) ==="
