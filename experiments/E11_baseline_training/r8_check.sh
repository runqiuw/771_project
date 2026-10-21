#!/bin/bash
# R8: sizes of WSL real-home caches and Windows caches (run from Git Bash on Windows).
OUT=$1
{ date; echo WSL:; wsl.exe -e bash -lc 'du -sb /home/cooper/.cache /home/cooper/.local 2>/dev/null'; echo WIN:
  du -sb "$LOCALAPPDATA/pip" "$USERPROFILE/.cache" 2>/dev/null; } > "$OUT"
cat "$OUT"
