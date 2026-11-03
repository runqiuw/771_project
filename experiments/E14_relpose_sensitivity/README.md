# E14_relpose_sensitivity

- **Question:** Which relative-pose errors (needle tip → ring opening) is a learned Threading alignment–insertion policy sensitive to, can fixed-budget point sets (FPS, object quota, part quota) deliver estimates good enough for it, and do better estimates improve closed-loop insertion? Full design: [PLAN.md](PLAN.md).
- **Phase / status:** prelim · stopped after Step 0 (2026-11-03); 3 mm only, 1 mm training aborted at epoch 31.
- **Env:** WSL, `third_party/Adapt3R/.venv` (robosuite + mimicgen, as E12/E13); GPU for policy training.
- **How to run** (Step 0; from Git Bash prefix `MSYS_NO_PATHCONV=1 wsl.exe -e bash ...`):
  - data (CPU, ≈ 10 min): `bash experiments/E14_relpose_sensitivity/gen_all.sh`. It builds the post-grasp states (`make_states.py`), the expert demos at 3 mm and 1 mm clearance as training hdf5 (`gen_demos.py --hdf5`), and the expert runs on the test inits.
  - train + evaluate both clearances (GPU, ≈ 2.5 h): `bash experiments/E14_relpose_sensitivity/pipeline.sh`. It runs `train.sh <data_tag> 253` and `eval_policy.py`.
  - tables / figure: `python experiments/E14_relpose_sensitivity/analyze.py` → `tables.md`, `figs/step0_entry_offsets.png`.
- **Code:**
  - `postgrasp.py`: post-grasp state, episode reset, per-step log, training-format obs.
  - `make_states.py`, `gen_demos.py`, `gen_all.sh`.
  - `train.sh`: E12's overrides, plus the E14 data path.
  - `eval_policy.py`: E12-style EMA loading, strict stop.
  - `pipeline.sh`, `analyze.py`; `resume_c1.sh` (sequential re-run after the 2026-11-02 freeze); `eval_policy.py --no-agg H` (diagnostic: no temporal ensembling).
  - `viz/`: rollout gallery builder.
  - Nothing in `third_party/` is edited. The E13 expert and the E12 encoder are imported from their folders.
- **Outputs:** small tables/figures here; large outputs in `runs/E14_relpose_sensitivity/` (gitignored)
- **Conclusion:** [REPORT.md](REPORT.md). Step 0 gate failed at 3 mm (22/100 strict held-out, 0.90 on training inits). E14 superseded (PLAN.md Notes 2026-11-03). Rollout gallery: [viz/index.html](viz/index.html).
