#!/bin/bash
source "/mnt/d/scripts/771 project/envs/wsl_env.sh"
set -x
cd "$PROJ/third_party"
[ -d LIBERO ] || git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git
[ -d mimicgen ] || git clone https://github.com/NVlabs/mimicgen.git
cd Adapt3R
cp adapt3r/envs/libero/pyproject.toml ../LIBERO/
cp adapt3r/envs/mimicgen/pyproject.toml ../mimicgen/
time uv sync
time uv pip install dgl -f https://data.dgl.ai/wheels/torch-2.4/cu124/repo.html
time uv pip install -e ../LIBERO
time uv pip install -e ../mimicgen
uv run python -c "import torch;print(torch.__version__, torch.cuda.is_available())"
echo SETUP_DONE
