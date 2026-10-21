#!/bin/bash
# E11 driver: after dp3_ln training ends, evaluate it while adapt3r_xyz trains, then evaluate adapt3r_xyz.
source "/mnt/d/scripts/771 project/envs/wsl_env.sh"
E="$PROJ/experiments/E11_baseline_training"; L="$PROJ/runs/E11_baseline_training/logs"
NR=${1:-100}
until grep -q TRAIN_WALL_SEC "$L/train_dp3_ln/train.log" 2>/dev/null; do sleep 60; done
echo "$(date) dp3 train done; start eval dp3 + train adapt3r" >> "$L/pipeline.log"
bash "$E/eval.sh" dp3_ln $NR &
EP=$!
bash "$E/train.sh" adapt3r_xyz 100
echo "$(date) adapt3r train done" >> "$L/pipeline.log"
wait $EP
echo "$(date) dp3 eval done" >> "$L/pipeline.log"
bash "$E/eval.sh" adapt3r_xyz $NR
echo "$(date) PIPELINE_DONE" >> "$L/pipeline.log"
