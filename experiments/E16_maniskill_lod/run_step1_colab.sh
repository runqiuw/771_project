#!/usr/bin/env bash
# Gate G2-a Step 1 (Colab CPU High-RAM runtime, ~0 GPU compute units):
# Uses uv + standalone Python 3.11 so mani-skill==3.0.1 + mplib==0.1.1 install
# cleanly regardless of Colab's default Python version (e.g. 3.13).
set -euo pipefail

DRIVE_ROOT="${DRIVE_ROOT:-/content/drive/MyDrive/771_plan23}"
CODE_SRC="${DRIVE_ROOT}/code/E16_maniskill_lod"
CODE_LOCAL="/content/E16_maniskill_lod"
VENV="/content/ms3_cpu"
OUT_LOCAL="/content/g2a_step1"
OUT_DRIVE="${DRIVE_ROOT}/g2a"
NUM_TRAJ="${NUM_TRAJ:-50}"
ENV_ID="${ENV_ID:-PegInsertionSide2mm-v1}"
OUT_NAME="${OUT_NAME:-peg2mm_pd_ee_delta_pose.h5}"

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

# Install CPU-only PyTorch first (fast, small, avoids downloading 2GB CUDA libs on CPU VM),
# then mani-skill (which pins mplib==0.1.1 + sapien>=3.0.0) + h5py + transforms3d.
uv pip install --python "${VENV}/bin/python" --index-url https://download.pytorch.org/whl/cpu torch
uv pip install --python "${VENV}/bin/python" "numpy<2.0" mani-skill h5py transforms3d "zarr<3"

"${VENV}/bin/python" -c "import torch, sapien, mani_skill, mplib, h5py; print('CPU env ready:', torch.__version__, sapien.__version__, mani_skill.__version__)"

NUM_PROCS="${NUM_PROCS:-$("${VENV}/bin/python" -c "import os; print(min(4, max(1, (os.cpu_count() or 2) - 1)))")}"
echo "=== Running Gate G2-a Step 1: env=${ENV_ID}, num_traj=${NUM_TRAJ}, num_procs=${NUM_PROCS} ==="
mkdir -p "${OUT_LOCAL}" "${OUT_DRIVE}"

"${VENV}/bin/python" "${CODE_LOCAL}/step1_generate_and_convert.py" \
  --env-id "${ENV_ID}" \
  --num-traj "${NUM_TRAJ}" \
  --num-procs "${NUM_PROCS}" \
  --out-dir "${OUT_LOCAL}" \
  --out-name "${OUT_NAME}"

cp -v "${OUT_LOCAL}/${OUT_NAME}" "${OUT_DRIVE}/"
cp -v "${OUT_LOCAL}/g2a_step1_report.json" "${OUT_DRIVE}/"
echo "=== Gate G2-a Step 1 Complete (copied to ${OUT_DRIVE}) ==="
