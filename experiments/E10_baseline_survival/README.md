# E10_baseline_survival

- **Question:** How much of the critical geometry (needle tip, ring rim; nut rim, square peg) survives the baselines' default preprocessing (Adapt3R `encoder=dp3`: world-box crop + xyz-FPS to 512/1024; iDP3: 5 mm voxel + uniform to 4096), and which allocation of a fixed 512/1024 budget keeps it, under ideal and under SGM-degraded depth? Does the kNN thin term add anything beyond the object mask at the same quota? Offline, no training.
- **Phase / status:** prelim · done (docs/experiments/README.md to be updated by the main session)
- **Env:** `third_party/Adapt3R/.venv` (WSL, `MUJOCO_GL=glx`) for `render_degrade.py`; `envs/win-p1` (Windows, CPU) for `survival.py`, `summarize.py`, `width_stats.py`.
- **How to run:** see [REPORT.md §8](REPORT.md). Needs E07's clouds (`runs/E07_temporal_anchor/clouds/`) and E08's gripper arrays (`runs/E08_tool_tip_anchor/gripper_*.npy`).
- **Code:** `render_degrade.py` (sensor-pitch segmentation → local width → S-curve survival per 128 px pixel; depth behind the objects), `survival.py` (all samplers × depth conditions), `summarize.py` (→ `tables.md`), `width_stats.py` (→ `width_stats.md`). New library helpers: `src/lodsampling/baselines.py` (DP3/Adapt3R and iDP3 emulation), `src/lodsampling/degrade.py` (S-curve, local thickness, degradation); tests in `tests/test_baselines_degrade.py`.
- **Outputs:** `tables.md`, `width_stats.md`, `r8_*.txt` here; `survival.csv` (13 MB), `degrade/` (165 MB), logs in `runs/E10_baseline_survival/` (gitignored, 177 MB).
- **Conclusion:** [REPORT.md](REPORT.md)
