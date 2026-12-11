# Task- and Stage-Aware Level of Detail for Precision Manipulation

**UW–Madison · CS 771 Final Project**  
Yunhao Li · Runqiu Wang · Mingkai Wang

- **Final Presentation Slides:** [`slides/CS771_LoD_Final.pptx`](slides/CS771_LoD_Final.pptx)
- **Full Verified Results & Statistical Tests:** [`experiments/E16_3dda_token_budget/RESULTS.md`](experiments/E16_3dda_token_budget/RESULTS.md)

---

## Overview

3D visuomotor policies such as **3D Diffuser Actor (3DDA)** lift multi-view RGB-D observations into `4,096` 3D feature points across 4 calibrated views, and **84%** of downstream computation scales directly with this 3D point count. On tight-clearance precision manipulation (`insert_onto_square_peg`, `2.5 mm` per-side clearance, `±13.0°` yaw tolerance), the task-critical geometry (ring + target spoke) occupies only **~0.6–0.7%** of Step-0 scene points—so uniform 25% compression starves the contact interface and drops closed-loop success from **76.0% → 29.3–33.3%**.

We implement a drop-in **Level-of-Detail (LoD) 3D Point Selector** (`4,096 → 1,024` points at Hook H1, zero edits to upstream `3d_diffuser_actor@4faf00b`):
1. **Step-0 VLM Grounding (2D):** Queries RGB views + language instruction once at Step 0 (`gemini-pro` blind multimodal grounding, frozen in `vlm_grounding_cache.json`; `25 / 25` target spoke ID on unseen scenes).
2. **Calibrated Depth Lifting (3D):** Back-projects 2D detections into world 3D boxes (`2.1 mm` ring / `1.1 mm` target median center error).
3. **Rigid Grasp Tracking:** Latches the ring's 3D box to observed gripper motion once grasped (`75 / 75` latched, `0` extra VLM calls).
4. **LoD Point Selection:** Keeps points inside the tracked ring and target boxes (up to `crit_cap = 0.5`, i.e. `≤ 512` points, retaining `100%` in practice on this task), fills the rest up to `1,024` points (`25%`) with random background points, and passes them into unmodified 3DDA (`VL-Attn → 5× FPS → 204 pts → 3D Diffusion`).

---

## Main Results (RLBench `insert_onto_square_peg`, `n = 75` Paired Trials)

All methods share matched `10,000`-step fine-tuning hyperparameters (`step_10000.pth`, single seed per arm) and paired evaluation over `25` unseen test scenes × `3` repeats. Full details live in [`experiments/E16_3dda_token_budget/RESULTS.md`](experiments/E16_3dda_token_budget/RESULTS.md).

| Method | 3D Points (`Input → 5× FPS`) | Closed-Loop SR (`n=75`) | 95% Wilson CI | Step-4 Critical Pts *(ring+target)* | Step-2 Grasp Yaw Err ↓ | Encoder Latency *(RTX 4060, B=1, cold)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Full (100%)** | `4,096 → 819` | **76.0%** (`57/75`) | `[65.2%, 84.2%]` | `95.0` | `4.8°` | `160.7 ms` |
| *GT Boxes (25% upper bound)* | `1,024 → 204` | **58.7%** (`44/75`) | `[47.4%, 69.1%]` | `65.2` | `6.9°` | — |
| **Ours (25% LoD)** | `1,024 → 204` | **57.3%** (`43/75`) | `[46.1%, 67.9%]` | **`65.0`** | **`5.3°`** | **`60.0 ms`** (`2.68×`, `2.8 ms` select) |
| **Uniform Grid (25%)** | `1,024 → 204` | `33.3%` (`25/75`) | `[23.7%, 44.6%]` | `24.7` | `8.6°` | `57.6 ms` |
| **Random (25%)** | `1,024 → 204` | `29.3%` (`22/75`) | `[20.2%, 40.4%]` | `25.6` | `10.5°` | `58.5 ms` |

- **Pre-Registered Primary Contrasts (Exact `2^nz` 25-Scene Cluster Permutation, Holm-Adjusted):**
  - `Ours` vs. `Random`: **`+28.0 pp`**, Holm **`p = 0.011`** (remains significant across all sensitivity checks at Holm `p ≤ 0.019`).
  - `Ours` vs. `Uniform Grid`: **`+24.0 pp`**, Holm **`p = 0.037`** (*sensitivity:* excluding Grid's 5 below-floor grasp errors yields `n = 70`, `p = 0.059`; see [`RESULTS.md`](experiments/E16_3dda_token_budget/RESULTS.md)).
- **Descriptive Comparator (Unadjusted):**
  - `Ours` vs. `GT Boxes`: `−1.3 pp`, `95%` cluster bootstrap CI `[−20.0, +16.0] pp`, exact cluster `p = 1.00` (no statistically detectable difference from simulator GT boxes).

---

## Repository Contents

```text
.
├── README.md
├── slides/
│   └── CS771_LoD_Final.pptx                       # Final presentation slides (13 slides)
└── experiments/
    └── E16_3dda_token_budget/
        ├── README.md                              # Experiment overview & exact CLI commands
        ├── RESULTS.md                             # Verified tables, CIs, latency & failure analysis
        ├── token_budget.py                        # Non-invasive Hook H1 3D point selector
        ├── vlm_grounding.py                       # Step-0 VLM prompt, 2D->3D lifting & eval utils
        ├── vlm_tracker.py                         # Causal grasp-anchored rigid 3D box tracker
        ├── vlm_grounding_cache.json               # Frozen Step-0 VLM detections (150 scenes)
        ├── regions.py                             # Simulator GT 3D box definitions (upper bound & metrics)
        ├── finetune_e16.py                        # Matched-protocol 10,000-step fine-tuning script
        ├── colab_h100_finetune.ipynb              # Colab fine-tuning launcher (25% H1 arms)
        ├── build_train_dataset.py                 # RLBench PerAct training dataset builder
        ├── fetch_train_seeds.py                   # PerAct demo seed extractor
        ├── run_e16.py                             # Paired 75-rollout closed-loop evaluation runner
        ├── bench_h1_b1_l1.py                      # Interleaved B=1, L=1 GPU latency & GFLOPs benchmark
        ├── analyze_v3_final.py                    # Deterministic paired stats (--from-results supported)
        ├── setup_wsl_env.sh                       # WSL env-var & PyRep/RLBench setup helper
        └── results/
            ├── insert_peg_v3_step10000.jsonl      # 150 paired rollouts (Ours & Uniform Grid)
            ├── insert_peg_ft_step10000.jsonl      # Matched comparators (Full, GT Boxes, Random, LoD-ctrl)
            ├── v3_stats_summary.json              # Full paired stats, CIs, retention & yaw metrics
            ├── h1_latency_cold_5cond.json         # Cold 5-condition RTX 4060 latency & GFLOPs (table above)
            ├── h1_latency_flops_b1_l1.json        # Warm 7-condition RTX 4060 latency & GFLOPs (identical FLOPs)
            └── e16_3d_pointcloud_viewer.html      # Interactive 3D WebGL point-cloud viewer (CN UI, 9 schemes)
```

---

## Quick Reproduction

### 1. Recompute Headline Stats from Archived Rollouts (CPU Only, No Simulator Needed)

```bash
python experiments/E16_3dda_token_budget/analyze_v3_final.py --from-results
```

This directly verifies all 5 headline closed-loop success rates, 95% Wilson CIs, exact `2^nz` 25-scene cluster permutation `p`-values, Holm adjustments, and the `n = 70` sensitivity check strictly from `results/*.jsonl` (requires only `numpy` and `scipy`).

### 2. Full Fine-Tuning, Closed-Loop Evaluation & Latency Benchmarking (WSL / Linux GPU)

**Prerequisites (not bundled in git):**
- **CoppeliaSim 4.1 Edu** (export `COPPELIASIM_ROOT=/path/to/CoppeliaSim_Edu_V4_1_0_Ubuntu20_04`).
- **Third-party repos** under `third_party/`:
  - `third_party/3d_diffuser_actor` pinned at commit `4faf00bdf89a3b3d07e266a59a28f9fbd02c7844` (`0` edits), with official `diffuser_actor_peract.pth` placed at `third_party/3d_diffuser_actor/train_logs/diffuser_actor_peract.pth`.
  - `third_party/PyRep` and `third_party/RLBench` (PerAct fork).
- **Datasets** under `data/`:
  - Training/val `.dat` dataset at `data/e16_insert_peg_256/{train,val}` (generated via `fetch_train_seeds.py` → `build_train_dataset.py`).
  - Held-out PerAct RLBench test demos (`25` episodes) at `data/rlbench_test/insert_onto_square_peg`.
- Inside an existing Python 3.10 + PyTorch 2.4.1+cu118 + DGL 1.1.3 environment, wire PyRep and `~/e16/env.sh` via:
  ```bash
  COPPELIASIM_ROOT=/path/to/CoppeliaSim_Edu_V4_1_0_Ubuntu20_04 bash experiments/E16_3dda_token_budget/setup_wsl_env.sh
  source ~/e16/env.sh
  ```

**Exact Commands:**

```bash
# 1. Fine-tune Ours (25% VLM-LoD) for 10,000 steps
python experiments/E16_3dda_token_budget/finetune_e16.py \
  --cond vlm_lod_h1_1024 \
  --data-dir data/e16_insert_peg_256 \
  --init-ckpt third_party/3d_diffuser_actor/train_logs/diffuser_actor_peract.pth \
  --out-dir runs/E16_3dda_token_budget/ft_ckpts/vlm_lod_h1_1024 \
  --vlm-cache experiments/E16_3dda_token_budget/vlm_grounding_cache.json \
  --train-iters 10000 --batch-size 32 --num-workers 2 --lr 5e-5 --wd 5e-4 \
  --grad-clip 1.0 --image-rescale 0.75,1.25 --quaternion-format wxyz \
  --fps-factor 5 --crit-cap 0.5 --val-freq 1000 --save-freq 2000 --seed 0 --bf16

# 2. Paired 75-rollout closed-loop evaluation (25 unseen test scenes x 3 repeats)
python experiments/E16_3dda_token_budget/run_e16.py \
  --mode closed --episodes 0-24 --reps 0-2 \
  --conds vlm_lod_h1_1024 \
  --data-dir data/rlbench_test \
  --checkpoint runs/E16_3dda_token_budget/ft_ckpts/vlm_lod_h1_1024/step_10000.pth \
  --vlm-cache experiments/E16_3dda_token_budget/vlm_grounding_cache.json \
  --tag ft_v3_vlm_lod_h1_1024_step10k

# 3. Interleaved B=1, L=1 GPU encoder latency & GFLOPs benchmark
python experiments/E16_3dda_token_budget/bench_h1_b1_l1.py
```

*(Large binary assets—checkpoints, datasets, CoppeliaSim, and conda environments—are gitignored; compact paired rollout logs and summary JSONs needed to verify headline success rates, CIs, exact cluster `p`-values, and latency/FLOPs benchmarks are tracked in `experiments/E16_3dda_token_budget/results/`.)*
