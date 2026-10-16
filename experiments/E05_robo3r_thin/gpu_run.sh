#!/bin/bash
# Run a GPU job under the r3/r4 lock protocol (see side-session note r3_robo3r_gpu.md):
# wait until tmp/GPU_LOCK_r4 is absent and GPU memory used < 3 GB, then hold tmp/GPU_LOCK_r3.
# Usage: gpu_run.sh <logfile> <python args...>
PROJ="/d/scripts/771 project"
LOG="$1"; shift
while [ -e "$PROJ/tmp/GPU_LOCK_r4" ] || [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')" -ge 3000 ]; do
  sleep 20
done
echo "r3 $(date) $*" > "$PROJ/tmp/GPU_LOCK_r3"
trap 'rm -f "$PROJ/tmp/GPU_LOCK_r3"' EXIT
cd "$PROJ/experiments/E05_robo3r_thin"
export TEMP="D:\\scripts\\771 project\\tmp" TMP="D:\\scripts\\771 project\\tmp" PYTHONWARNINGS=ignore
echo "start $(date)" > "$LOG"
"$PROJ/envs/robo3r/Scripts/python.exe" -u "$@" >> "$LOG" 2>&1
echo "exit $? $(date)" >> "$LOG"
