#!/usr/bin/env bash
# Run one r4 GPU job without colliding with the parallel r3 session (see shared GPU note):
# wait until tmp/GPU_LOCK_r3 is absent and the card has < 3 GB in use, hold tmp/GPU_LOCK_r4.
# Usage: bash gpu_job.sh <logfile> <python args...>
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/win_env.sh"
LOCK="$PROJ/tmp/GPU_LOCK_r4"; OTHER="$PROJ/tmp/GPU_LOCK_r3"
LOG="$1"; shift
while true; do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
  if [ ! -e "$OTHER" ] && [ "$used" -lt 3000 ]; then break; fi
  echo "$(date +%T) waiting (used=${used}MiB, r3 lock=$([ -e "$OTHER" ] && echo yes || echo no))" >> "$LOG"
  sleep 30
done
echo "r4 $(date +%T) $*" > "$LOCK"
trap 'rm -f "$LOCK"' EXIT
cd "$HERE"; "$PROJ/envs/r4_torch/Scripts/python" "$@" >> "$LOG" 2>&1; rc=$?
echo "$(date +%T) exit $rc" >> "$LOG"
