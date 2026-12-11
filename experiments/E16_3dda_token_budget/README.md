# E16_3dda_token_budget (RLBench · 3D Diffuser Actor · Zero-Oracle VLM-LoD)

**Status:** **Completed** across three iterations (**v1 Oracle H1**, **v2 Zero-Oracle H2**, and **v3 Zero-Oracle H1 25% / 50% / 100% Frontier**).  
**Primary Final Report:** [`V3_FINAL_RESULTS.md`](V3_FINAL_RESULTS.md) (also see [`PLAN1_FINAL_RESULTS.md`](PLAN1_FINAL_RESULTS.md) for v1 dual-task oracle bounds and [`V2_FINAL_RESULTS.md`](V2_FINAL_RESULTS.md) for v2 Hook H2).

---

## Summary of Main Final Results (E16 v3 · Hook H1, Unmodified 3DDA)

Evaluated on RLBench `insert_onto_square_peg` (`2.5 mm`/side clearance, `±13.0°` yaw) over `n = 75` paired held-out rollouts (`25` unseen scenes × `3` repeats) using identical `10,000`-step fine-tuning (`step_10000.pth`, `batch_size=32`, `lr=5e-5`, `bf16`, `quaternion_format=wxyz`, `0` edits to upstream `third_party/3d_diffuser_actor@4faf00b`):

| Condition | Tier (`H1 → 5× FPS`) | Succ / 75 | SR | 95% Wilson CI | Step-4 Post-FPS Crit | Step-2 Grasp Yaw ↓ | Total / Post-CLIP GFLOPs |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `dense` | `100%` (`4096 → 819`) | `57 / 75` | **76.0%** | `[65.2%, 84.2%]` | `95.0` | `4.80°` | `505.3 / 423.7` |
| `lod_1024` *(Oracle GT boxes)* | `25%` (`1024 → 204`) | `44 / 75` | **58.7%** | `[47.4%, 69.1%]` | `65.2` | `6.91°` | `139.4 / 57.7` |
| **`vlm_lod_h1_1024` (Ours)** | **`25%` (`1024 → 204`)** | **`43 / 75`** | **57.3%** | **`[46.0%, 67.9%]`** | **`65.0`** | **`5.28°`** | **`139.4 / 57.7`** |
| `checker_2048` | `50%` (`2048 → 409`) | `39 / 75` | `52.0%` | `[40.9%, 62.9%]` | `55.9` | `7.44°` | `229.0 / 147.4` |
| `vlm_checker_2048` | `50%` (`2048 → 409`) | `36 / 75` | `48.0%` | `[37.1%, 59.1%]` | `77.4` | `8.92°` | `229.0 / 147.4` |
| `stride2_1024` *(Uniform Grid)* | `25%` (`1024 → 204`) | `25 / 75` | `33.3%` | `[23.7%, 44.6%]` | `24.7` | `8.55°` | `139.4 / 57.7` |
| `uniform_1024` *(Random)* | `25%` (`1024 → 204`) | `22 / 75` | `29.3%` | `[20.2%, 40.4%]` | `25.6` | `10.48°` | `139.4 / 57.7` |

- **Primary Holm-adjusted exact 25-scene cluster permutation tests:**
  - `vlm_lod_h1_1024` vs. `stride2_1024`: **`+24.0 pp`**, Holm **`p = 0.03661`**
  - `vlm_lod_h1_1024` vs. `uniform_1024`: **`+28.0 pp`**, Holm **`p = 0.01101`**
  - `vlm_lod_h1_1024` vs. `lod_1024` (Oracle): `−1.3 pp`, `p = 1.000`

---

## Core Files

- **Method & Model Hooks:** [`token_budget.py`](token_budget.py), [`vlm_grounding.py`](vlm_grounding.py), [`vlm_tracker.py`](vlm_tracker.py), [`vlm_grounding_cache.json`](vlm_grounding_cache.json)
- **Training & Dataset Prep:** [`finetune_e16.py`](finetune_e16.py), [`colab_h100_finetune.ipynb`](colab_h100_finetune.ipynb), [`build_train_dataset.py`](build_train_dataset.py), [`fetch_train_seeds.py`](fetch_train_seeds.py)
- **Evaluation, Benchmarking & Preflight:** [`run_e16.py`](run_e16.py), [`bench_h1_b1_l1.py`](bench_h1_b1_l1.py), [`test_v2_preflight.py`](test_v2_preflight.py), [`setup_wsl_env.sh`](setup_wsl_env.sh)
- **Analysis & Interactive Visualizations:** [`analyze_v3_final.py`](analyze_v3_final.py), [`build_v3_dashboard.py`](build_v3_dashboard.py), [`build_3d_viewer.py`](build_3d_viewer.py)
- **Archived Raw Outputs (`results/`):**
  - [`results/insert_peg_v3_step10000.jsonl`](results/insert_peg_v3_step10000.jsonl) — 150 paired rollouts (`vlm_lod_h1_1024`, `stride2_1024`)
  - [`results/insert_peg_v3_2048_step10000.jsonl`](results/insert_peg_v3_2048_step10000.jsonl) — 150 paired rollouts (`vlm_checker_2048`, `checker_2048`)
  - [`results/insert_peg_ft_step10000.jsonl`](results/insert_peg_ft_step10000.jsonl) — v1 matched-protocol comparators (`dense`, `lod_1024`, `uniform_1024`, `lodctrl_1024`)
  - [`results/v3_stats_summary.json`](results/v3_stats_summary.json) — exact paired stats, CIs, failure breakdowns, and token survival
  - [`results/h1_latency_flops_b1_l1.json`](results/h1_latency_flops_b1_l1.json) — unified 7-condition RTX 4060 latency, GFLOPs, and VRAM benchmark

---

## How to Run (WSL / Linux GPU)

```bash
# 0. Activate isolated conda env (Python 3.10, PyTorch 2.4.1+cu118, DGL 1.1.3, PyRep, RLBench)
source ~/e16/env.sh

# 1. Preflight checks (VLM cache integrity, rigid tracker, Hook H1 autograd parity)
python experiments/E16_3dda_token_budget/test_v2_preflight.py

# 2. Fine-tune a condition (10,000 steps, matched protocol)
python experiments/E16_3dda_token_budget/finetune_e16.py \
  --cond vlm_lod_h1_1024 --steps 10000 --batch_size 32 --lr 5e-5 --bf16 --quaternion_format wxyz

# 3. Closed-loop paired evaluation (25 test scenes x 3 reps = 75 rollouts)
python experiments/E16_3dda_token_budget/run_e16.py \
  --mode closed --episodes 0-24 --reps 0-2 \
  --conds vlm_lod_h1_1024 --ckpt <path/to/step_10000.pth> --tag ft_v3_vlm_lod_h1_1024_step10k

# 4. Interleaved B=1, L=1 GPU latency / FLOPs / VRAM benchmark
python experiments/E16_3dda_token_budget/bench_h1_b1_l1.py

# 5. Recompute exact paired statistics from local runs/
python experiments/E16_3dda_token_budget/analyze_v3_final.py
```
