#!/usr/bin/env bash
# Configure environment variables and install PyRep + lightweight RLBench deps inside an
# existing Python 3.10 + PyTorch 2.4.1+cu118 + DGL 1.1.3 conda environment (e.g. ~/e16/env).
#
# Prerequisites (not auto-installed by this script):
#   1. CoppeliaSim 4.1 Edu (set COPPELIASIM_ROOT before running)
#   2. third_party/{3d_diffuser_actor@4faf00b, PyRep, RLBench} placed under repo root
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
: "${COPPELIASIM_ROOT:?Please export COPPELIASIM_ROOT=/path/to/CoppeliaSim_Edu_V4_1_0_Ubuntu20_04 before running}"
ENV_PREFIX="${E16_ENV_PREFIX:-$HOME/e16/env}"

mkdir -p "$HOME/e16"
cat > "$HOME/e16/env.sh" << EOF
export COPPELIASIM_ROOT="$COPPELIASIM_ROOT"
export LD_LIBRARY_PATH="\$COPPELIASIM_ROOT:${ENV_PREFIX}/lib:\${LD_LIBRARY_PATH:-}"
export QT_QPA_PLATFORM_PLUGIN_PATH="\$COPPELIASIM_ROOT"
export PATH="${ENV_PREFIX}/bin:\$PATH"
export PIP_NO_CACHE_DIR=1
export PYTHONPATH="${REPO_ROOT}/third_party/3d_diffuser_actor:${REPO_ROOT}/third_party/PyRep:${REPO_ROOT}/third_party/RLBench:\${PYTHONPATH:-}"
EOF

# shellcheck disable=SC1090
source "$HOME/e16/env.sh"

echo "=== Installing PyRep (cffi build against CoppeliaSim 4.1) ==="
cd "${REPO_ROOT}/third_party/PyRep"
pip install --no-build-isolation -e .

echo "=== Installing lightweight pure-Python RLBench deps ==="
pip install pyyaml natsort pyquaternion

echo "=== Verifying imports ==="
python -c '
import torch, dgl, dgl.geometry, diffusers, clip, open3d, pyrep, rlbench
from diffuser_actor.trajectory_optimization.diffuser_actor import DiffuserActor
print("torch:", torch.__version__, "cuda:", torch.cuda.is_available(), torch.cuda.get_device_name(0))
print("dgl:", dgl.__version__)
print("pyrep:", pyrep.__file__)
print("rlbench:", rlbench.__file__)
'
