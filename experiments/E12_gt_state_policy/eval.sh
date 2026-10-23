#!/bin/bash
# E12: N rollouts of the GT-state checkpoint with E11's protocol and per-step state log, no cameras.
# Usage: eval.sh <variant> <n_rollouts>
source "/mnt/d/scripts/771 project/envs/wsl_env.sh"
VAR=$1; N=$2
CKPT="$PROJ/runs/E12_gt_state_policy/ckpt_runs/mimicgen/threading_d1/e12/${VAR}/multitask_model_latest.pth"
OUT="$PROJ/runs/E12_gt_state_policy/eval_${VAR}"
mkdir -p "$OUT"
cd "$PROJ/third_party/Adapt3R"
export PYTHONPATH="$PROJ/experiments/E12_gt_state_policy:$PYTHONPATH"
export MUJOCO_GL=glx
T0=$(date +%s)
"$PROJ/third_party/Adapt3R/.venv/bin/python" "$PROJ/experiments/E03_train_cost/launch.py" "$PROJ/experiments/E12_gt_state_policy/eval_states.py" \
  task=mimicgen task.task_name=threading_d1 checkpoint_path="$CKPT" data_prefix="$PROJ/data" \
  output_prefix="$PROJ/runs/E12_gt_state_policy/ckpt_runs" exp_name=e12 variant_name="eval_${VAR}" \
  rollout.rollouts_per_env=$N +e12_out="$OUT" hydra.run.dir="$OUT/hydra" >> "$OUT/eval.log" 2>&1
RC=$?
T1=$(date +%s)
echo "EVAL_WALL_SEC $((T1-T0)) RC $RC" >> "$OUT/eval.log"
