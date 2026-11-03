#!/bin/bash
# E14 Step 0, after the 2026-11-02 22:22 machine freeze: run the remaining jobs one at a time.
# 1 mm training restarted from scratch; the no-agg diagnostic resumes (eval_policy.py skips finished rollouts).
source "/mnt/d/scripts/771 project/envs/wsl_env.sh"
E="$PROJ/experiments/E14_relpose_sensitivity"
R="$PROJ/runs/E14_relpose_sensitivity"
L="$R/logs"
PY="$PROJ/third_party/Adapt3R/.venv/bin/python"
export MUJOCO_GL=glx PYTHONPATH="$PROJ/experiments/E12_gt_state_policy"
echo "$(date) train demo_c1 (restart)" >> "$L/pipeline.log"
bash "$E/train.sh" demo_c1 253
tail -1 "$L/train_demo_c1/train.log" >> "$L/pipeline.log"
cd "$E"
echo "$(date) eval pol_c1" >> "$L/pipeline.log"
"$PY" eval_policy.py --ckpt "$R/ckpt_runs/mimicgen/threading_d1/e14/demo_c1/multitask_model_latest.pth" \
  --tag pol_c1 --shrink 0.002 --n 100 --horizon 200 > "$L/eval_pol_c1.log" 2>&1
tail -1 "$L/eval_pol_c1.log" >> "$L/pipeline.log"
echo "$(date) eval pol_c3_noagg1 (resume)" >> "$L/pipeline.log"
"$PY" eval_policy.py --ckpt "$R/ckpt_runs/mimicgen/threading_d1/e14/demo_c3/multitask_model_latest.pth" \
  --tag pol_c3_noagg1 --no-agg 1 --n 100 --horizon 200 >> "$L/eval_pol_c3_noagg1.log" 2>&1
tail -1 "$L/eval_pol_c3_noagg1.log" >> "$L/pipeline.log"
echo "$(date) PIPELINE_DONE" >> "$L/pipeline.log"
