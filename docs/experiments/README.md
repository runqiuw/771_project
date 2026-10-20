# Experiment index

One row per experiment. Phase / status live here, not in the directory tree. Code + REPORT + figures + small tables are in `experiments/<ID>/`; big outputs (logs, checkpoints, npz) are in `runs/<ID>/` (gitignored).

| ID | Question | Phase | Status | Conclusion (see REPORT) | Env | Old name |
|---|---|---|---|---|---|---|
| E01_synthetic_sampling | How many points does uniform FPS give thin structures, and what do weighted samplers change? | prelim | done | 1–10 mm cylinders get ~3 pts at N=128; sensing sets the ceiling for ≤2 mm | `envs/win-p1` (CPU) | p1 |
| E02_mimicgen_audit | Does the Adapt3R/DP3 pipeline keep the critical geometry before sampling? | prelim | done | Threading needle/ring ≈ 0 pts after grid + hand crop; bottleneck is before sampling | `third_party/Adapt3R/.venv` (WSL) | p2 |
| E03_train_cost | What does a P4 policy-training run cost on this laptop? | prelim | done | ~8.7 h reduced P4; full ~67 GPU-h | `third_party/Adapt3R/.venv` (WSL) | p3 |
| E04_stereo_depth_probe | Can realistic stereo depth run locally; how much thin structure is lost? | prelim | done | SAPIEN 3 stereo runs on the 4060; survival is an S-curve in px width (≤4.5 px lost, ~6 px half); lost pixels get background depth | `envs/sapien` | depth_probe |
| E05_robo3r_thin | How well does Robo3R recover thin structures? | prelim | done | Test sets have almost no <2 mm structures (1.5 mm claim untestable); object error ~17 mm; no cliff but cm-level errors | `envs/robo3r` | r3 |
| E06_depth_restore | Can depth-restoration models recover thin cylinders? | prelim | done | No model rescues <6 px under active stereo; background-filling gets worse; only passive stereo + FoundationStereo works | `envs/r4_torch`, `envs/sapien` | r4 |

New experiment: copy `experiments/_template/`, take the next ID, add a row.
