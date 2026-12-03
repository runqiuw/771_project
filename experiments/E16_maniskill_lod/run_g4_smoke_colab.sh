#!/usr/bin/env bash
# Joint 15-min Colab G4 (RTX PRO 6000) Smoke & Diagnostic Runner (Section 五 of G2A_AUDIT_FIX_LIST.md):
# Pins all dependencies (P1-9), checks out unmodified official 3D-Diffusion-Policy @ 47385d9,
# and executes step2b_g4_smoke_and_diag.py to verify P0-1, P0-2, P0-4, P0-5, P0-7, P1-1, P1-2,
# P1-4, P1-7, P1-9, and P1-10 in one run.
set -euo pipefail

DRIVE_ROOT="${DRIVE_ROOT:-/content/drive/MyDrive/771_plan23}"
CODE_SRC="${DRIVE_ROOT}/code/E16_maniskill_lod"
CODE_LOCAL="/content/E16_maniskill_lod"
VENV="/content/ms3_gpu"
DP3_REPO="/content/3D-Diffusion-Policy"
DP3_COMMIT="47385d9d6f5bde3f2ebdf2400ecb8261cc9e6b97"
WORK_LOCAL="/content/g4_smoke"
OUT_LOCAL="/content/g4_smoke_out"
TRAJ_DRIVE="${DRIVE_ROOT}/g2a/peg2mm_pd_ee_delta_pose.h5"
OUT_DRIVE="${DRIVE_ROOT}/g2a/g4_smoke_report"
CHECKS="${CHECKS:-p04_gpu_replay,p12_p11_diag,p02_init_manifest,p01_dp3_roundtrip}"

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

echo "=== Checking out unmodified official 3D-Diffusion-Policy @ ${DP3_COMMIT} (0 edits) ==="
if [ ! -d "${DP3_REPO}/.git" ]; then
  rm -rf "${DP3_REPO}"
  git init "${DP3_REPO}"
  git -C "${DP3_REPO}" remote add origin https://github.com/YanjieZe/3D-Diffusion-Policy.git
  git -C "${DP3_REPO}" fetch --depth 1 origin "${DP3_COMMIT}"
  git -C "${DP3_REPO}" checkout --detach "${DP3_COMMIT}"
fi
DP3_HEAD="$(git -C "${DP3_REPO}" rev-parse HEAD)"
echo "DP3 HEAD: ${DP3_HEAD}"
if [ "${DP3_HEAD}" != "${DP3_COMMIT}" ]; then
  echo "ERROR: DP3 HEAD mismatch (expected ${DP3_COMMIT})" >&2
  exit 1
fi
if [ -n "$(git -C "${DP3_REPO}" status --porcelain)" ]; then
  echo "ERROR: DP3 repo has uncommitted modifications!" >&2
  exit 1
fi

echo "=== Staging verified Step-1 H5 from Drive -> local SSD ==="
mkdir -p "${WORK_LOCAL}" "${OUT_LOCAL}" "${OUT_DRIVE}"
cp -v "${TRAJ_DRIVE}" "${WORK_LOCAL}/peg2mm_pd_ee_delta_pose.h5"

echo "=== Running Joint G4 Smoke & Diagnostic Suite (${CHECKS}) ==="
SMOKE_RC=0
"${VENV}/bin/python" "${CODE_LOCAL}/step2b_g4_smoke_and_diag.py" \
  --traj-path "${WORK_LOCAL}/peg2mm_pd_ee_delta_pose.h5" \
  --dp3-repo "${DP3_REPO}" \
  --work-dir "${WORK_LOCAL}" \
  --out-dir "${OUT_LOCAL}" \
  --checks "${CHECKS}" || SMOKE_RC=$?

cp -v "${OUT_LOCAL}/g4_joint_smoke_report.json" "${OUT_DRIVE}/" || true
cp -v "${OUT_LOCAL}"/heldout_*.h5 "${OUT_DRIVE}/" || true
(cd "${OUT_DRIVE}" && sha256sum g4_joint_smoke_report.json heldout_*.h5 > SHA256SUMS.txt) || true
echo "=== Joint G4 Smoke Complete (rc=${SMOKE_RC}, copied to ${OUT_DRIVE}) ==="
exit "${SMOKE_RC}"
