#!/usr/bin/env bash
# Gate G2-a / G2-b Step 2 (Colab G4 / RTX PRO 6000 96GB runtime):
# Strictly pins Vulkan ICD + uv Python 3.11 + cu128 PyTorch + mani-skill==3.0.1
# + sapien==3.0.3 + zarr==2.18.7 + fpsample==0.3.3 (P1-9), runs verified streaming
# Zarr construction with train-only normalizer, and archives Zarr + manifest + SHA256
# checksums to Google Drive so changing runtimes never loses data.
set -euo pipefail

DRIVE_ROOT="${DRIVE_ROOT:-/content/drive/MyDrive/771_plan23}"
CODE_SRC="${DRIVE_ROOT}/code/E16_maniskill_lod"
CODE_LOCAL="/content/E16_maniskill_lod"
VENV="/content/ms3_gpu"
OUT_LOCAL="/content/g2a_step2"
ZARR_LOCAL="/content/zarr_g2a"
OUT_DRIVE="${OUT_DRIVE:-${DRIVE_ROOT}/g2a}"
TRAJ_NAME="${TRAJ_NAME:-peg2mm_pd_ee_delta_pose.h5}"
MODE="${MODE:-pilot}"
METHODS="${METHODS:-fps,uniform,lod,lod_ctrl}"
Z_MIN="${Z_MIN:--0.005}"
SKIP_AUDIT="${SKIP_AUDIT:-0}"
OVERWRITE="${OVERWRITE:-0}"
ARCHIVE_ZARR_TO_DRIVE="${ARCHIVE_ZARR_TO_DRIVE:-1}"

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

echo "=== Setting up uv + Python 3.11 GPU env (${VENV}, cu128 for RTX PRO 6000 sm_120) ==="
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

"${VENV}/bin/python" - <<'PY'
import torch, sapien, mani_skill, fpsample, zarr, diffusers
print("GPU:", torch.cuda.get_device_name(0), "cap:", torch.cuda.get_device_capability(0))
x = torch.randn(16, 16, device="cuda")
print("CUDA smoke matmul:", (x @ x).sum().item())
print("Versions:", torch.__version__, "sapien=", sapien.__version__, "ms=", mani_skill.__version__, "zarr=", zarr.__version__, "diffusers=", diffusers.__version__)
PY

echo "=== Staging ${TRAJ_NAME} from Drive -> local SSD ==="
mkdir -p "${OUT_LOCAL}" "${ZARR_LOCAL}" "${OUT_DRIVE}"
cp -v "${OUT_DRIVE}/${TRAJ_NAME}" "${OUT_LOCAL}/${TRAJ_NAME}"

EXTRA_ARGS=()
if [ "${SKIP_AUDIT}" = "1" ]; then
  EXTRA_ARGS+=(--skip-audit)
fi
if [ "${OVERWRITE}" = "1" ]; then
  EXTRA_ARGS+=(--overwrite)
fi

echo "=== Running Step 2: mode=${MODE}, methods=${METHODS}, z_min=${Z_MIN} ==="
"${VENV}/bin/python" "${CODE_LOCAL}/step2_render_and_audit_g2a.py" \
  --mode "${MODE}" \
  --traj-path "${OUT_LOCAL}/${TRAJ_NAME}" \
  --out-dir "${OUT_LOCAL}" \
  --zarr-dir "${ZARR_LOCAL}" \
  --methods "${METHODS}" \
  --z-min "${Z_MIN}" \
  --width 512 --height 512 --n-points 1024 --lod-frac 0.5 \
  "${EXTRA_ARGS[@]}"

cp -v "${OUT_LOCAL}/g2a_step2_report.json" "${OUT_DRIVE}/"
cp -v "${OUT_LOCAL}"/*_shared_normalizer.npz "${OUT_DRIVE}/" || true
cp -v "${OUT_LOCAL}"/*_dataset_manifest.json "${OUT_DRIVE}/" || true
cp -v "${OUT_LOCAL}"/g2a_diag_*.png "${OUT_DRIVE}/" || true

if [ "${ARCHIVE_ZARR_TO_DRIVE}" = "1" ]; then
  echo "=== Archiving Zarr stores + manifest + SHA256 to Drive (P1-9) ==="
  ARCHIVE_DIR="${OUT_DRIVE}/zarr_archive"
  mkdir -p "${ARCHIVE_DIR}"
  for z in "${ZARR_LOCAL}"/*.zarr; do
    [ -d "${z}" ] || continue
    bn="$(basename "${z}")"
    tar -cf "${OUT_LOCAL}/${bn}.tar" -C "${ZARR_LOCAL}" "${bn}"
    cp -v "${OUT_LOCAL}/${bn}.tar" "${ARCHIVE_DIR}/"
  done
  cp -v "${ZARR_LOCAL}"/*_shared_normalizer.npz "${ARCHIVE_DIR}/" || true
  cp -v "${ZARR_LOCAL}"/*_dataset_manifest.json "${ARCHIVE_DIR}/" || true
  (cd "${ARCHIVE_DIR}" && sha256sum *.tar *_shared_normalizer.npz *_dataset_manifest.json > SHA256SUMS.txt)
  cat "${ARCHIVE_DIR}/SHA256SUMS.txt"
fi
echo "=== Step 2 Complete (copied to ${OUT_DRIVE}) ==="
