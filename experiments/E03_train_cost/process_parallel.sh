#!/bin/bash
# Usage: process_parallel.sh <task> <n_demos> <n_shards> <lp_threads> <tag>
# Runs Adapt3R's unmodified scripts/process_mimicgen.py on disjoint demo shards in parallel (llvmpipe rendering).
source "/mnt/d/scripts/771 project/envs/wsl_env.sh"
TASK=$1; N=$2; S=$3; LPT=$4; TAG=$5
PY="$PROJ/third_party/Adapt3R/.venv/bin/python"
W="$PROJ/data/mimicgen/shards_${TAG}"
mkdir -p "$W/in" "$W/out" "$PROJ/runs/E03_train_cost/logs/process_${TAG}"
cd "$PROJ/third_party/Adapt3R"
"$PY" "$PROJ/experiments/E03_train_cost/make_shards.py" --src "$PROJ/data/mimicgen/core/${TASK}.hdf5" --out_dir "$W/in" --n_demos $N --n_shards $S
export MUJOCO_GL=glx LP_NUM_THREADS=$LPT
T0=$(date +%s)
for f in "$W"/in/shard_*.hdf5; do
  b=$(basename "$f")
  "$PY" scripts/process_mimicgen.py --hdf5_path "$f" --output_dir "$W/out/$b" --depth > "$PROJ/runs/E03_train_cost/logs/process_${TAG}/${b%.hdf5}.log" 2>&1 &
done
wait
T1=$(date +%s)
echo "PROCESS_WALL_SEC $((T1-T0))"
NF=0; for l in "$PROJ/runs/E03_train_cost/logs/process_${TAG}"/*.log; do grep -q "Wrote" "$l" || { echo "FAILED_SHARD $l"; NF=$((NF+1)); }; done; echo "N_FAILED $NF"
echo PROCESS_DONE
