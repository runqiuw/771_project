# E12_gt_state_policy

- **Question:** Is E11's floor (DP3 1/100, Adapt3R-xyz 0/100) a perception problem or a data/schedule problem? Same DP head, same 100 Threading D1 demos, same schedule, but ground-truth low-dim observations (robot proprio + MimicGen `object` 28-d: needle and tripod pose, both also relative to the EE) instead of point clouds.
- **Phase / status:** prelim · done 2026-10-22 (see docs/experiments/README.md).
- **Env:** WSL, `third_party/Adapt3R/.venv`, RTX 4060 laptop. Eval needs no rendering.
- **How to run** (from Git Bash: `MSYS_NO_PATHCONV=1 wsl.exe -e bash ...`):
  - train: `bash experiments/E12_gt_state_policy/train.sh gt_state 100`
  - evaluate (100 rollouts, E11 protocol, per-step state log): `bash experiments/E12_gt_state_policy/eval.sh gt_state 100`
  - analysis (also re-reads E11's rollouts): `python experiments/E12_gt_state_policy/analyze.py gt_state`
- **Code:** `lowdim_encoder.py` (low-dim-only encoder for Adapt3R's DiffusionPolicy, used via a hydra `_target_` override; nothing in `third_party/` is edited), `train.sh`, `eval_states.py` (E11's eval with a camera-free env wrapper; E11's `Recorder` is loaded by file path), `eval.sh`, `analyze.py` (E11's event definitions).
- **Outputs:** `tables.md`, `figs/loss.png`, `figs/entry_offsets.png` here; checkpoint, logs, rollouts and events csv in `runs/E12_gt_state_policy/`.
- **Conclusion:** [REPORT.md](REPORT.md)
