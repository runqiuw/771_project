#!/bin/bash
# P3: time N rollouts of a checkpoint with Adapt3R's scripts/evaluate.py.
source "/mnt/d/scripts/771 project/envs/wsl_env.sh"
CKPT=$1; N=$2; TAG=$3
MON="$PROJ/runs/E03_train_cost/logs/p3_eval_${TAG}"; mkdir -p "$MON"
cd "$PROJ/third_party/Adapt3R"
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv,noheader -l 2 > "$MON/gpu.csv" &
GPID=$!
export MUJOCO_GL=glx
T0=$(date +%s)
"$PROJ/third_party/Adapt3R/.venv/bin/python" "$PROJ/experiments/E03_train_cost/launch.py" scripts/evaluate.py \
  task=mimicgen task.task_name=threading_d1 checkpoint_path="$CKPT" output_prefix="$PROJ/runs/E03_train_cost/ckpt_runs" \
  data_prefix="$PROJ/data" exp_name=p3_cost variant_name="eval_${TAG}" rollout.rollouts_per_env=$N 2>&1 | tee "$MON/eval.log"
T1=$(date +%s)
kill $GPID
echo "EVAL_WALL_SEC $((T1-T0))" | tee -a "$MON/eval.log"
