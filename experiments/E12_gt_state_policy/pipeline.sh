#!/bin/bash
# E12 driver: wait for the gt_state training to finish, then run the 100-rollout evaluation.
source "/mnt/d/scripts/771 project/envs/wsl_env.sh"
L="$PROJ/runs/E12_gt_state_policy/logs"
until grep -q TRAIN_WALL_SEC "$L/train_gt_state/train.log" 2>/dev/null; do sleep 30; done
echo "$(date) train done; start eval" >> "$L/pipeline.log"
bash "$PROJ/experiments/E12_gt_state_policy/eval.sh" gt_state 100
echo "$(date) PIPELINE_DONE" >> "$L/pipeline.log"
