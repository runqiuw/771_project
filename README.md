# Task- and Stage-Aware Level of Detail for Precision Manipulation

**UW–Madison · CS 771 Final Project**  
Yunhao Li · Runqiu Wang · Mingkai Wang

- **Final Presentation Slides:** [`slides/CS771_LoD_Final.pptx`](slides/CS771_LoD_Final.pptx)
- **Full Verified Results & Statistical Tests:** [`experiments/E16_3dda_token_budget/RESULTS.md`](experiments/E16_3dda_token_budget/RESULTS.md)

---

## Overview

3D visuomotor policies such as **3D Diffuser Actor (3DDA)** lift multi-view RGB-D observations into `4,096` 3D feature points across 4 calibrated views, and **84%** of downstream computation scales directly with this 3D point count. On tight-clearance precision manipulation (`insert_onto_square_peg`, `2.5 mm` per-side clearance, `±13.0°` yaw tolerance), the ring and target spoke occupy only **~0.7%** of scene points—so uniform 25% compression starves the contact interface and drops closed-loop success from **76.0% → 29.3–33.3%**.

We build a drop-in **Level-of-Detail (LoD) 3D Point Selector** (`4,096 → 1,024` points, zero edits to upstream `3d_diffuser_actor`):
1. **Step-0 VLM Grounding (2D):** Queries RGB views + language instruction once at Step 0 (`25 / 25` target spoke ID on unseen scenes).
2. **Calibrated Depth Lifting (3D):** Back-projects 2D detections into world 3D boxes (`2.1 mm` ring / `1.1 mm` target median error).
3. **Rigid Grasp Tracking:** Latches the ring's 3D box to observed gripper motion once grasped (`75 / 75` latched, `0` extra VLM calls).
4. **LoD Point Selection:** Keeps `100%` of 3D points inside the tracked ring and target boxes, fills the rest up to `1,024` points (`25%`) with random background points, and passes them into unmodified 3DDA (`VL-Attn → 5× FPS → 204 pts → 3D Diffusion`).

---

## Main Results (RLBench `insert_onto_square_peg`, `n = 75` Paired Trials)

All methods share identical `10,000`-step fine-tuning (`step_10000.pth`) and paired evaluation over `25` unseen test scenes × `3` repeats. Full details live in [`experiments/E16_3dda_token_budget/RESULTS.md`](experiments/E16_3dda_token_budget/RESULTS.md).

| Method | 3D Points (`Input → 5× FPS`) | Closed-Loop SR (`n=75`) | 95% Wilson CI | Step-4 Critical Pts | Grasp Yaw Err ↓ | Encoder Latency *(RTX 4060, B=1)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Full (100%)** | `4,096 → 819` | **76.0%** (`57/75`) | `[65.2%, 84.2%]` | `95.0` | `4.8°` | `160.7 ms` |
| *GT Boxes (25% upper bound)* | `1,024 → 204` | **58.7%** (`44/75`) | `[47.4%, 69.1%]` | `65.2` | `6.9°` | — |
| **Ours (25% LoD)** | `1,024 → 204` | **57.3%** (`43/75`) | `[46.0%, 67.9%]` | **`65.0`** | **`5.3°`** | **`60.0 ms`** (`2.68×`, `2.8 ms` select) |
| **Uniform Grid (25%)** | `1,024 → 204` | `33.3%` (`25/75`) | `[23.7%, 44.6%]` | `24.7` | `8.6°` | `57.6 ms` |
| **Random (25%)** | `1,024 → 204` | `29.3%` (`22/75`) | `[20.2%, 40.4%]` | `25.6` | `10.5°` | `58.5 ms` |

- **Statistical Significance (Exact 25-Scene Cluster Permutation, Holm-Adjusted):**
  - `Ours` vs. `Uniform Grid`: **`+24.0 pp`**, **`p = 0.037`**
  - `Ours` vs. `Random`: **`+28.0 pp`**, **`p = 0.011`**
  - `Ours` vs. `GT Boxes`: `−1.3 pp`, **`p = 1.00`**

---

## Repository Contents

```text
.
├── README.md
├── slides/
│   └── CS771_LoD_Final.pptx                 # Final presentation slides (13 slides)
└── experiments/
    └── E16_3dda_token_budget/
        ├── README.md                        # Experiment overview & commands
        ├── RESULTS.md                       # Verified results tables, CIs & failure analysis
        ├── token_budget.py                  # Non-invasive Hook H1 3D point selector
        ├── vlm_grounding.py                 # Step-0 VLM 2D grounding + calibrated 3D lifting
        ├── vlm_tracker.py                   # Causal grasp-anchored rigid 3D box tracker
        ├── vlm_grounding_cache.json         # Frozen Step-0 VLM detections (150 scenes)
        ├── regions.py                       # Simulator GT 3D box definitions (upper bound & metrics)
        ├── finetune_e16.py                  # Matched-protocol 10,000-step fine-tuning script
        ├── colab_h100_finetune.ipynb        # Colab fine-tuning notebook
        ├── build_train_dataset.py           # RLBench PerAct training dataset builder
        ├── fetch_train_seeds.py             # PerAct demo seed extractor
        ├── run_e16.py                       # Paired 75-rollout closed-loop evaluation runner
        ├── bench_h1_b1_l1.py                # Interleaved B=1, L=1 GPU latency & GFLOPs benchmark
        ├── analyze_v3_final.py              # Deterministic paired stats & exact cluster permutation tests
        ├── test_v2_preflight.py             # Preflight checks (VLM cache, tracker & autograd parity)
        ├── setup_wsl_env.sh                 # WSL / Linux environment setup script
        └── results/
            ├── insert_peg_v3_step10000.jsonl      # 150 paired rollouts (Ours & Uniform Grid)
            ├── insert_peg_ft_step10000.jsonl      # Matched comparators (Full, GT Boxes & Random)
            ├── v3_stats_summary.json              # Exact paired stats, CIs, retention & yaw metrics
            ├── h1_latency_flops_b1_l1.json        # RTX 4060 latency, GFLOPs & peak VRAM benchmark
            └── e16_3d_pointcloud_viewer.html      # Interactive 3D WebGL viewer of post-FPS points
```

---

## Quick Reproduction (WSL / Linux GPU)

1. Install CoppeliaSim 4.1, PyRep, RLBench, and unmodified upstream `3d_diffuser_actor` (`@4faf00b`) via [`experiments/E16_3dda_token_budget/setup_wsl_env.sh`](experiments/E16_3dda_token_budget/setup_wsl_env.sh), and place `diffuser_actor_peract.pth` + PerAct `insert_onto_square_peg` demos (`100` train / `25` test) under `third_party/` and `data/`.
2. Run fine-tuning, closed-loop evaluation, and latency benchmarking:

```bash
# Fine-tune Ours (25% VLM-LoD) for 10,000 steps
python experiments/E16_3dda_token_budget/finetune_e16.py \
  --cond vlm_lod_h1_1024 --steps 10000 --batch_size 32 --lr 5e-5 --bf16 --quaternion_format wxyz

# Paired 75-rollout closed-loop evaluation (25 unseen scenes x 3 repeats)
python experiments/E16_3dda_token_budget/run_e16.py \
  --mode closed --episodes 0-24 --reps 0-2 \
  --conds vlm_lod_h1_1024 --ckpt <path/to/step_10000.pth> --tag ft_v3_vlm_lod_h1_1024_step10k

# Interleaved B=1, L=1 GPU encoder latency & GFLOPs benchmark
python experiments/E16_3dda_token_budget/bench_h1_b1_l1.py
```

*(Large binary assets—checkpoints, datasets, CoppeliaSim, and conda environments—are gitignored; all compact evaluation logs and statistical summaries required to verify every reported figure are tracked in `experiments/E16_3dda_token_budget/results/`.)*
