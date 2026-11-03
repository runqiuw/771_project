#!/bin/bash
# Phase 3 (after queue_phase2.sh): insert peg, which critical part matters (0 = ring, 1 = pillar top).
R="/mnt/d/scripts/771 project/experiments/E15_sam2act_local_coarsening/run.sh"
T=insert_onto_square_peg
bash "$R" peg_tf_parts --task $T --mode tf --episodes 0-24 \
  --conds none,coarse10,coarse20,coarsepart0_10,coarsepart0_20,coarsepart1_10,coarsepart1_20
for c in coarsepart0_20 coarsepart1_20; do
  bash "$R" peg_closed_${c}_r0 --task $T --mode closed --conds $c --episodes 0-24 --rep 0
done
