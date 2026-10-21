# E11_baseline_training

- **Question:** Where do two xyz-only 3D baselines (DP3 encoder + LayerNorm; Adapt3R encoder with image and hand crop off) end up on MimicGen Threading D1 when trained on 100 demos with a DP head at N = 1024, and how do their entry-plane and first-contact statistics compare with the demos (E09)?
- **Phase / status:** done 2026-10-21. Both runs are at the floor (DP3 1/100, Adapt3R-xyz 0/100). The main session writes REPORT.md.
- **Env:** WSL, `third_party/Adapt3R/.venv`, `MUJOCO_GL=glx`, RTX 4060 laptop.
- **How to run:** (from Git Bash use `MSYS_NO_PATHCONV=1 wsl.exe -e bash ...`)
  - train: `bash experiments/E11_baseline_training/train.sh {dp3_ln|adapt3r_xyz} 100`
  - evaluate with a per-step state log: `bash experiments/E11_baseline_training/eval.sh {variant} 100`
  - all of it in order: `bash experiments/E11_baseline_training/pipeline.sh 100`
  - analysis: `python experiments/E11_baseline_training/analyze.py dp3_ln adapt3r_xyz` and `grasp_diag.py dp3_ln adapt3r_xyz`
- **Outputs:** `tables.md`, `figs/loss.png`, `figs/entry_offsets.png`, R8 files here. Checkpoints, logs, per-rollout npz files and events csv are in `runs/E11_baseline_training/`.
- **Conclusion:** see REPORT.md (main session).
