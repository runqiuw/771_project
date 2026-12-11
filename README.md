# Task- and Stage-Aware Level of Detail for Precision Manipulation

**UW–Madison CS 771 Final Project**  
Yunhao Li · Runqiu Wang · Mingkai Wang

---

## Overview

3D visuomotor policies such as **3D Diffuser Actor (3DDA)** lift multi-view RGB-D observations into thousands of 3D feature points (`4,096` across 4 views), and **84%** of downstream computation scales directly with this 3D point count. On tight-clearance precision manipulation tasks (RLBench `insert_onto_square_peg`, `2.5 mm` per-side clearance, `±13.0°` yaw tolerance), the task-critical geometry (ring + target spoke) occupies only **~0.7%** of scene points—so uniform 25% compression starves the contact region and drops closed-loop policy success from **76.0% → 29.3–33.3%**.

We implement **Zero-Oracle VLM-Guided Level of Detail (VLM-LoD)** as a drop-in Hook H1 point selector (`4,096 → 1,024` points, zero edits to upstream `3d_diffuser_actor`):
1. **Step-0 VLM 2D Grounding:** Queries RGB views + language instruction once at episode start (`25 / 25` target spoke ID on held-out test scenes).
2. **Calibrated Depth Lifting:** Back-projects 2D detections into 3D world boxes (`2.1 mm` ring / `1.1 mm` target median center error).
3. **Causal Rigid Grasp Tracking:** Latches the ring's 3D box rigidly to observed gripper motion once grasped (`75 / 75` latched & lifted, `0` extra VLM calls).
4. **Budgeted LoD Selection:** Retains `100%` of points inside the tracked ring and target boxes, fills the remaining 25% budget (`1,024` points) with background points, and feeds them directly into unmodified 3DDA (`VL-Attn → native 5× FPS → 204 pts → 3D Diffusion`).

---

## Key Results (RLBench `insert_onto_square_peg`, `n = 75` Paired Rollouts)

All arms share identical `10,000`-step fine-tuning (`step_10000.pth`, `seed=0`) and paired evaluation over `25` unseen test scenes × `3` repeats. Full statistical tables, sensitivity analyses, and 50%-tier ablations are archived in [`experiments/E16_3dda_token_budget/V3_FINAL_RESULTS.md`](experiments/E16_3dda_token_budget/V3_FINAL_RESULTS.md).

| Method (`Hook H1`, unmodified 3DDA) | Point Budget (`H1 → 5× FPS`) | Closed-Loop SR (`n=75`) | 95% Wilson CI | Step-4 Critical Pts | Step-2 Grasp Yaw Err ↓ | Encoder Latency *(RTX 4060, B=1)* | Post-CLIP GFLOPs |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Full (100%)** (`dense`) | `4,096 → 819` | **76.0%** (`57/75`) | `[65.2%, 84.2%]` | `95.0` | `4.8°` | `160.7 ms` | `423.7` |
| *GT Boxes (25% upper bound)* (`lod_1024`) | `1,024 → 204` | **58.7%** (`44/75`) | `[47.4%, 69.1%]` | `65.2` | `6.9°` | — | `57.7` |
| **Ours: VLM-LoD (25%)** (`vlm_lod_h1_1024`) | `1,024 → 204` | **57.3%** (`43/75`) | `[46.0%, 67.9%]` | **`65.0`** | **`5.3°`** | **`60.0 ms`** (`2.68×`) | **`57.7`** (`7.34×`) |
| **Uniform Grid (25%)** (`stride2_1024`) | `1,024 → 204` | `33.3%` (`25/75`) | `[23.7%, 44.6%]` | `24.7` | `8.6°` | `57.6 ms` | `57.7` |
| **Random (25%)** (`uniform_1024`) | `1,024 → 204` | `29.3%` (`22/75`) | `[20.2%, 40.4%]` | `25.6` | `10.5°` | `58.5 ms` | `57.7` |

- **Primary Contrasts (Exact 25-Scene Cluster Sign-Flip Permutation, Holm-Bonferroni Adjusted):**
  - `Ours` vs. `Uniform Grid`: **`+24.0 pp`**, Holm **`p = 0.0366`** (`25W / 7L`)
  - `Ours` vs. `Random`: **`+28.0 pp`**, Holm **`p = 0.0110`** (`29W / 8L`)
  - `Ours` vs. `GT Boxes`: `−1.3 pp`, `p = 1.00` (statistically indistinguishable from simulator-oracle boxes)
- **Efficiency:** Cuts encoder latency by **`2.68×`** (`160.7 → 60.0 ms`, with `2.8 ms` LoD selection overhead), total GFLOPs by **`72.4%`** (`505.3 → 139.4`), and post-CLIP GFLOPs by **`86.4%`**.

---

## Core Code & Archived Results

All final implementation, training notebooks, statistical scripts, and raw rollout logs live in [`experiments/E16_3dda_token_budget/`](experiments/E16_3dda_token_budget/README.md):

| Path | Description |
| :--- | :--- |
| [`experiments/E16_3dda_token_budget/token_budget.py`](experiments/E16_3dda_token_budget/token_budget.py) | Non-invasive Hook H1 / H2 point-selection wrapper (`vlm_lod_h1`, `stride2`, `uniform`, `lod`, `vlm_checker`, `checker`) |
| [`experiments/E16_3dda_token_budget/vlm_grounding.py`](experiments/E16_3dda_token_budget/vlm_grounding.py) | Step-0 VLM 2D box grounding + calibrated RGB-D 3D box lifting |
| [`experiments/E16_3dda_token_budget/vlm_tracker.py`](experiments/E16_3dda_token_budget/vlm_tracker.py) | Causal grasp-anchored rigid 3D box tracker (zero extra VLM calls) |
| [`experiments/E16_3dda_token_budget/vlm_grounding_cache.json`](experiments/E16_3dda_token_budget/vlm_grounding_cache.json) | Frozen Step-0 VLM detections across all 150 train/val/test scenes |
| [`experiments/E16_3dda_token_budget/finetune_e16.py`](experiments/E16_3dda_token_budget/finetune_e16.py) | Matched-protocol 10k-step fine-tuning launcher (Colab / GPU) |
| [`experiments/E16_3dda_token_budget/colab_h100_finetune.ipynb`](experiments/E16_3dda_token_budget/colab_h100_finetune.ipynb) | End-to-end Colab notebook used for fine-tuning runs |
| [`experiments/E16_3dda_token_budget/run_e16.py`](experiments/E16_3dda_token_budget/run_e16.py) | Paired RLBench closed-loop evaluation & offline coverage runner |
| [`experiments/E16_3dda_token_budget/bench_h1_b1_l1.py`](experiments/E16_3dda_token_budget/bench_h1_b1_l1.py) | Interleaved `B=1, L=1` GPU latency, GFLOPs, and peak VRAM benchmark |
| [`experiments/E16_3dda_token_budget/analyze_v3_final.py`](experiments/E16_3dda_token_budget/analyze_v3_final.py) | Deterministic paired statistics, Wilson CIs, and exact `2^nz` cluster permutation tests |
| [`experiments/E16_3dda_token_budget/V3_FINAL_RESULTS.md`](experiments/E16_3dda_token_budget/V3_FINAL_RESULTS.md) | Complete E16 v3 final report (25% / 50% / 100% frontier, audit tables, caveats) |
| [`experiments/E16_3dda_token_budget/results/`](experiments/E16_3dda_token_budget/results/) | Archived per-episode rollout logs (`.jsonl`), stats summaries (`.json`), and latency benchmarks (`.json`) |
| [`docs/experiments/e16_v3_dashboard.html`](docs/experiments/e16_v3_dashboard.html) | Standalone interactive HTML results dashboard (download & open locally in browser) |
| [`docs/experiments/e16_3d_pointcloud_viewer.html`](docs/experiments/e16_3d_pointcloud_viewer.html) | Interactive 3D WebGL viewer of real post-FPS point distributions across schemes |

---

## Quick Reproduction

### 1. Verify Exact Statistics from Archived Rollouts (CPU, No Simulator Required)
```bash
# Inspect archived summary tables & per-episode paired logs:
cat experiments/E16_3dda_token_budget/V3_FINAL_RESULTS.md
# Re-run unit tests for the core sampling library:
PYTHONPATH=src pytest tests
```

### 2. Full RLBench Environment Setup & Closed-Loop Evaluation (WSL / Linux GPU)
1. Install CoppeliaSim 4.1, PyRep, RLBench, and upstream `3d_diffuser_actor` (`@4faf00b`) using [`experiments/E16_3dda_token_budget/setup_wsl_env.sh`](experiments/E16_3dda_token_budget/setup_wsl_env.sh).
2. Download official 3DDA weights (`diffuser_actor_peract.pth`) and `insert_onto_square_peg` PerAct data (`100` train / `25` test demos).
3. Run fine-tuning, closed-loop evaluation, and systems benchmarking:
```bash
# Fine-tune Zero-Oracle VLM-LoD (25%) for 10,000 steps
python experiments/E16_3dda_token_budget/finetune_e16.py \
  --cond vlm_lod_h1_1024 --steps 10000 --batch_size 32 --lr 5e-5 --bf16 --quaternion_format wxyz

# Paired 75-rollout closed-loop evaluation (25 test scenes x 3 reps)
python experiments/E16_3dda_token_budget/run_e16.py \
  --mode closed --episodes 0-24 --reps 0-2 \
  --conds vlm_lod_h1_1024 --ckpt <path/to/step_10000.pth> --tag ft_v3_vlm_lod_h1_1024_step10k

# Interleaved B=1, L=1 GPU latency & FLOPs benchmark
python experiments/E16_3dda_token_budget/bench_h1_b1_l1.py
```

---

## Repository Structure

```text
experiments/
  E16_3dda_token_budget/   Final E16 v1/v2/v3 RLBench 3DDA LoD code, notebooks, & archived results
  E16_maniskill_lod/       ManiSkill3 DP3 negative-result / gate study (closed Option 5 NO-GO)
  E15_sam2act_local_coarsening/  Midterm diagnostic: SAM2Act sensitivity to local voxel coarsening
  E01_* .. E14_*           Earlier geometric survival, stereo depth, and MimicGen diagnostic studies
src/lodsampling/           Reusable point-cloud LoD sampling library (unit tests in tests/)
docs/
  experiments/             Master experiment index (README.md), chronological RESULTS.md, HTML viewers
  idea_exploration/        Research evolution, related work, and DECISIONS.md
  midterm_report/          Midterm report PDF & CVPR LaTeX sources
  presentations/           Proposal presentation materials
```

*(Large binary assets—checkpoints, datasets, CoppeliaSim, conda environments, and raw `runs/` outputs—are gitignored; all compact evaluation logs, statistical summaries, and VLM grounding caches needed to audit every reported number are tracked in `experiments/E16_3dda_token_budget/results/`.)*
