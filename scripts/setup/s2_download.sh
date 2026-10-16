#!/bin/bash
source "/mnt/d/scripts/771 project/envs/wsl_env.sh"
set -x
mkdir -p "$PROJ/envs/hfcli"
[ -x "$PROJ/envs/hfcli/bin/hf" ] || { uv venv --python 3.12 "$PROJ/envs/hfcli" && VIRTUAL_ENV="$PROJ/envs/hfcli" uv pip install "huggingface_hub[cli]>=0.34"; }
time "$PROJ/envs/hfcli/bin/hf" download amandlek/mimicgen_datasets core/threading_d1.hdf5 --repo-type dataset --local-dir "$PROJ/data/mimicgen"
ls -la "$PROJ/data/mimicgen/core"
echo DL_DONE
