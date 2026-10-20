# E07_temporal_anchor

- **Question:** Would a temporal anchor (the demo's end-effector position k steps ahead, or cached points from earlier frames) steer point sampling onto task-critical geometry better than the current end-effector anchor? Offline, no training, before any policy work.
- **Phase / status:** prelim · done (see docs/experiments/README.md)
- **Env:** export in `third_party/Adapt3R/.venv` (WSL, `MUJOCO_GL=glx`); evaluation in `envs/win-p1` (Windows, CPU).
- **How to run:** (from the project root)
  ```bash
  # 1. export every frame from E02's reach timestep to closest approach, 5 demos per task (~1 min per task)
  wsl -e bash -lc 'cd "/mnt/d/scripts/771 project" && for T in threading square; do MUJOCO_GL=glx bash experiments/E02_mimicgen_audit/run.sh "/mnt/d/scripts/771 project/experiments/E07_temporal_anchor/export.py" --task $T --demos 0 1 2 3 4 --stride 1; done'
  # 2. evaluate (Git Bash, ~15 min on 10 processes) and build tables.md
  source envs/win-p1/env.sh
  "$PY" experiments/E07_temporal_anchor/evaluate.py --clouds runs/E07_temporal_anchor/clouds --out experiments/E07_temporal_anchor
  "$PY" experiments/E07_temporal_anchor/summarize.py experiments/E07_temporal_anchor
  ```
- **Code:** `export.py` (reuses E02 `audit.py`: rendering, back-projection, part labels incl. `clean_edge_labels`, Adapt3R-input emulation); `evaluate.py`; `summarize.py`. New library code: `src/lodsampling/samplers.py:anchor_balls`, `src/lodsampling/temporal.py` (`carry`, `decayed_memory`), tests in `tests/test_temporal.py`.
- **Outputs:** `samplers.csv`, `anchor_dist.csv`, `memory.csv`, `tables.md` here; clouds (~0.26 MB/frame, ~1200 frames) in `runs/E07_temporal_anchor/clouds/` (gitignored).
- **Conclusion:** [REPORT.md](REPORT.md)
