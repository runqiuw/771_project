# E13_scripted_expert

- **Question:** How precise must pre-contact alignment be for MimicGen Threading D1 to succeed, i.e. is Threading a fine-geometry task? A privileged-state scripted expert is run unperturbed, with a lateral offset injected at the pre-contact pose, and with a shrunk ring opening. No learning, CPU only.
- **Phase / status:** prelim · done 2026-10-22 (see docs/experiments/README.md).
- **Env:** WSL, `third_party/Adapt3R/.venv` (robosuite + mimicgen, `mujoco==2.3.7`), no rendering; 12 worker processes.
- **How to run** (from Git Bash: `MSYS_NO_PATHCONV=1 wsl.exe -e bash ...`):
  - everything: `bash experiments/E13_scripted_expert/sweep.sh` (base on 300 init states, offsets ±u/±v × 10 magnitudes and 6 hole shrinks on init states 0–99; ≈ 1.5 h wall)
  - one setting: `bash experiments/E13_scripted_expert/run.sh --tag off_u+3 --n 100 --du 0.003` (`--dv`, `--shrink`, `--standoff`, `--horizon`, `--workers`)
  - analysis: `python experiments/E13_scripted_expert/analyze.py`
- **Code:** `expert.py` (state-machine expert on OSC_POSE delta actions, per-step true needle pose; `RingShrink`), `run.py` (rollouts, strict criterion, per-step log), `run.sh`, `sweep.sh`, `analyze.py`, `probe.py` (one-off env/geometry probe).
- **Outputs:** `tables.md`, `figs/offset_sweep.png`, `figs/clearance_sweep.png` here; per-rollout npz + `summary.json` per setting in `runs/E13_scripted_expert/<tag>/`.
- **Conclusion:** [REPORT.md](REPORT.md)
