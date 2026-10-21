#!/bin/bash
# E11: N rollouts of a checkpoint with per-step state logging (eval_states.py).
# Usage: eval.sh <variant> <n_rollouts>
source "/mnt/d/scripts/771 project/envs/wsl_env.sh"
VAR=$1; N=$2
CKPT="$PROJ/runs/E11_baseline_training/ckpt_runs/mimicgen/threading_d1/e11/${VAR}/multitask_model_latest.pth"
OUT="$PROJ/runs/E11_baseline_training/eval_${VAR}"
mkdir -p "$OUT"
cd "$PROJ/third_party/Adapt3R"
export MUJOCO_GL=glx
T0=$(date +%s)
"$PROJ/third_party/Adapt3R/.venv/bin/python" "$PROJ/experiments/E03_train_cost/launch.py" "$PROJ/experiments/E11_baseline_training/eval_states.py" \
  task=mimicgen task.task_name=threading_d1 checkpoint_path="$CKPT" data_prefix="$PROJ/data" \
  output_prefix="$PROJ/runs/E11_baseline_training/ckpt_runs" exp_name=e11 variant_name="eval_${VAR}" \
  rollout.rollouts_per_env=$N +e11_out="$OUT" hydra.run.dir="$OUT/hydra" >> "$OUT/eval.log" 2>&1
RC=$?
T1=$(date +%s)
echo "EVAL_WALL_SEC $((T1-T0)) RC $RC" >> "$OUT/eval.log"
