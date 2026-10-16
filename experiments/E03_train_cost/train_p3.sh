#!/bin/bash
# P3: Adapt3R default (adapt3r encoder + diffusion_policy head) on processed Threading, with GPU/CPU monitoring.
# Usage: train_p3.sh <variant_name> <n_epochs_arg> <extra hydra overrides...>
source "/mnt/d/scripts/771 project/envs/wsl_env.sh"
VAR=$1; NE=$2; shift 2
OUT="$PROJ/runs/E03_train_cost/ckpt_runs"
MON="$PROJ/runs/E03_train_cost/logs/p3_${VAR}"
mkdir -p "$OUT" "$MON"
cd "$PROJ/third_party/Adapt3R"
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv,noheader -l 2 > "$MON/gpu.csv" &
GPID=$!
vmstat -n 5 > "$MON/vmstat.txt" &
VPID=$!
export MUJOCO_GL=glx
T0=$(date +%s)
"$PROJ/third_party/Adapt3R/.venv/bin/python" "$PROJ/experiments/E03_train_cost/launch.py" scripts/train.py --config-name=train.yaml \
  task=mimicgen task.task_name=threading_d1 algo=diffusion_policy algo/encoder=adapt3r \
  data_prefix="$PROJ/data" output_prefix="$OUT" exp_name=p3_cost variant_name="$VAR" \
  training.n_epochs=$NE training.use_tqdm=true logging.mode=disabled rollout.enabled=false "$@" 2>&1 | tee "$MON/train.log"
T1=$(date +%s)
kill $GPID $VPID
echo "TRAIN_WALL_SEC $((T1-T0))" | tee -a "$MON/train.log"
