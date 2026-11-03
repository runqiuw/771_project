#!/bin/bash
# E14 Step 0 driver: train + evaluate the GT-state policy at 3 mm and 1 mm clearance, one seed each.
# 254 epochs x 137 batches ~= 34.8 k gradient steps, as E12 (101 x 345).
source "/mnt/d/scripts/771 project/envs/wsl_env.sh"
E="$PROJ/experiments/E14_relpose_sensitivity"
R="$PROJ/runs/E14_relpose_sensitivity"
L="$R/logs"; mkdir -p "$L"
for C in c3 c1; do
  SH=$([ $C = c1 ] && echo 0.002 || echo 0)
  echo "$(date) train demo_$C" >> "$L/pipeline.log"
  bash "$E/train.sh" demo_$C 253
  tail -1 "$L/train_demo_$C/train.log" >> "$L/pipeline.log"
  echo "$(date) eval pol_$C" >> "$L/pipeline.log"
  (cd "$E"; MUJOCO_GL=glx PYTHONPATH="$PROJ/experiments/E12_gt_state_policy" "$PROJ/third_party/Adapt3R/.venv/bin/python" eval_policy.py \
     --ckpt "$R/ckpt_runs/mimicgen/threading_d1/e14/demo_$C/multitask_model_latest.pth" \
     --tag pol_$C --shrink $SH --n 100 --horizon 200 > "$L/eval_pol_$C.log" 2>&1)
  tail -1 "$L/eval_pol_$C.log" >> "$L/pipeline.log"
done
echo "$(date) PIPELINE_DONE" >> "$L/pipeline.log"
