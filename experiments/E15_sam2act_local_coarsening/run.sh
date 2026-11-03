#!/bin/bash
# usage (from Git Bash): MSYS_NO_PATHCONV=1 wsl.exe -e bash experiments/E15_sam2act_local_coarsening/run.sh <tag> <run_e15.py args...>
# Runs one E15 job in WSL, logging to runs/E15_sam2act_local_coarsening/logs/<tag>.log (episodes.jsonl is appended).
source ~/e15/env.sh
cd "/mnt/d/scripts/771 project"
tag=$1; shift
mkdir -p runs/E15_sam2act_local_coarsening/logs
python experiments/E15_sam2act_local_coarsening/run_e15.py --tag "$tag" "$@" \
  > "runs/E15_sam2act_local_coarsening/logs/$tag.log" 2>&1
echo "exit $? $tag"
grep -c "success=True" "runs/E15_sam2act_local_coarsening/logs/$tag.log"
grep -E "Traceback|Error" "runs/E15_sam2act_local_coarsening/logs/$tag.log" | tail -3
