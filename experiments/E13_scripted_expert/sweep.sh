#!/bin/bash
# E13 driver: base expert on all 300 init states, lateral-offset sweep and hole-shrink sweep on
# init states 0-99. Offsets / shrink in metres; tags are in mm.
E="/mnt/d/scripts/771 project/experiments/E13_scripted_expert"
W=${W:-12}
bash "$E/run.sh" --tag base --n 300 --workers $W
for mm in 1 2 2.5 3 3.5 4 5 6 8 12; do
  m=$(python3 -c "print($mm/1000)")
  bash "$E/run.sh" --tag off_u+$mm --n 100 --du $m --workers $W
  bash "$E/run.sh" --tag off_u-$mm --n 100 --du -$m --workers $W
  bash "$E/run.sh" --tag off_v+$mm --n 100 --dv $m --workers $W
  bash "$E/run.sh" --tag off_v-$mm --n 100 --dv -$m --workers $W
done
for mm in 1 1.5 2 2.5 2.75 2.9; do
  m=$(python3 -c "print($mm/1000)")
  bash "$E/run.sh" --tag shrink$mm --n 100 --shrink $m --workers $W
done
echo SWEEP_DONE >> "/mnt/d/scripts/771 project/runs/E13_scripted_expert/logs/run.log"
