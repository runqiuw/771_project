#!/bin/bash
# E13: run.py inside WSL with the Adapt3R venv. Usage: run.sh <run.py args...>
source "/mnt/d/scripts/771 project/envs/wsl_env.sh"
cd "$PROJ"
export MUJOCO_GL=glx OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$PROJ/runs/E13_scripted_expert/logs"
"$PROJ/third_party/Adapt3R/.venv/bin/python" "$PROJ/experiments/E13_scripted_expert/run.py" "$@" 2>&1 \
  | grep -v -e "robosuite WARNING" -e "task zoo" -e "robosuite_task_zoo" | tee -a "$PROJ/runs/E13_scripted_expert/logs/run.log"
