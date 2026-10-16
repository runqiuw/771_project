# Experiment index

One row per experiment. Phase / status live here, not in the directory tree. Code + REPORT + figures + small tables are in `experiments/<ID>/`; big outputs (logs, checkpoints, npz) are in `runs/<ID>/` (gitignored).

| ID | Question | Phase | Status | Conclusion (see REPORT) | Env | Old name |
|---|---|---|---|---|---|---|
| E01_synthetic_sampling | How many points does uniform FPS give thin structures, and what do weighted samplers change? | prelim | done | 1–10 mm cylinders get ~3 pts at N=128; sensing sets the ceiling for ≤2 mm | `envs/win-p1` (CPU) | p1 |
| E02_mimicgen_audit | Does the Adapt3R/DP3 pipeline keep the critical geometry before sampling? | prelim | done | Threading needle/ring ≈ 0 pts after grid + hand crop; bottleneck is before sampling | `third_party/Adapt3R/.venv` (WSL) | p2 |
| E03_train_cost | What does a P4 policy-training run cost on this laptop? | prelim | done | ~8.7 h reduced P4; full ~67 GPU-h | `third_party/Adapt3R/.venv` (WSL) | p3 |
| E04_stereo_depth_probe | Can realistic stereo depth run locally; how much thin structure is lost? | prelim | done | see REPORT | `envs/sapien` | depth_probe |
| E05_robo3r_thin | How well does Robo3R recover thin structures? | prelim | done | see REPORT | `envs/robo3r` | r3 |
| E06_depth_restore | Can depth-restoration models recover thin cylinders? | prelim | done | see REPORT | `envs/r4_torch`, `envs/sapien` | r4 |

New experiment: copy `experiments/_template/`, take the next ID, add a row.
