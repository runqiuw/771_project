#!/bin/bash
# Phase 2 (after queue_peg.sh): sort shape, stack cups, and a third insert-peg repeat with
# pillar / gripper-tip poses logged. Sequential. From Git Bash:
#   MSYS_NO_PATHCONV=1 wsl.exe -e bash experiments/E15_sam2act_local_coarsening/queue_phase2.sh
R="/mnt/d/scripts/771 project/experiments/E15_sam2act_local_coarsening/run.sh"
CONDS=none,coarse2,coarse5,coarse10,coarse20,ctrl5,ctrl10,ctrl20,ctrlbig10,drop
for spec in "shape place_shape_in_shape_sorter" "cups stack_cups"; do
  set -- $spec; p=$1; T=$2
  bash "$R" ${p}_closed_none_r0 --task $T --mode closed --conds none --episodes 0-24 --rep 0
  bash "$R" ${p}_tf --task $T --mode tf --episodes 0-24 --conds $CONDS
  for c in coarse10 ctrl10 coarse20 coarse5; do
    bash "$R" ${p}_closed_${c}_r0 --task $T --mode closed --conds $c --episodes 0-24 --rep 0
  done
done
T=insert_onto_square_peg
for c in none coarse10 ctrl10 coarse20; do
  bash "$R" peg_closed_${c}_r2 --task $T --mode closed --conds $c --episodes 0-24 --rep 2
done
