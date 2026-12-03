#!/usr/bin/env bash
set -euo pipefail

mkdir -p "$HOME/e16"
cat > "$HOME/e16/env.sh" << 'EOF'
export COPPELIASIM_ROOT=$HOME/e15/CoppeliaSim_Edu_V4_1_0_Ubuntu20_04
export LD_LIBRARY_PATH=$COPPELIASIM_ROOT:$HOME/e15/extralib:$HOME/e16/env/lib
export QT_QPA_PLATFORM_PLUGIN_PATH=$COPPELIASIM_ROOT
export PATH=$HOME/e16/env/bin:$PATH
export PIP_NO_CACHE_DIR=1
export PYTHONPATH="/mnt/d/scripts/771-plan1/third_party/3d_diffuser_actor:/mnt/d/scripts/771-plan1/third_party/PyRep:/mnt/d/scripts/771-plan1/third_party/RLBench"
EOF

source "$HOME/e16/env.sh"

echo "=== Installing PyRep (cffi build against CoppeliaSim 4.1) ==="
cd /mnt/d/scripts/771-plan1/third_party/PyRep
pip install --no-build-isolation -e .

echo "=== RLBench (peract) is pure Python on PYTHONPATH; install missing deps only ==="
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
