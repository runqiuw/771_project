#!/bin/bash
# Full insert-peg suite, sequential (the 8 GB GPU fits one job). From Git Bash:
#   MSYS_NO_PATHCONV=1 wsl.exe -e bash experiments/E15_sam2act_local_coarsening/queue_peg.sh
R="/mnt/d/scripts/771 project/experiments/E15_sam2act_local_coarsening/run.sh"
T=insert_onto_square_peg
bash "$R" peg_tf --task $T --mode tf --episodes 0-24 \
  --conds none,coarse2,coarse5,coarse10,coarse20,ctrl5,ctrl10,ctrl20,ctrlbig10,drop
for c in coarse10 ctrl10 coarse5 coarse2 drop coarse20 ctrl5 ctrlbig10; do
  bash "$R" peg_closed_${c}_r0 --task $T --mode closed --conds $c --episodes 0-24 --rep 0
done
for c in none coarse10 ctrl10 coarse5 coarse2 coarse20; do
  bash "$R" peg_closed_${c}_r1 --task $T --mode closed --conds $c --episodes 0-24 --rep 1
done
