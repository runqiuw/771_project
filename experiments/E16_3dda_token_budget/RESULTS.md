# Experimental Results: Level-of-Detail 3D Point Selection on 3D Diffuser Actor

**Task:** RLBench `insert_onto_square_peg` (`2.5 mm` per-side clearance, `±13.0°` geometric yaw limit)  
**Base Policy:** Official `3d_diffuser_actor@4faf00b` (`diffuser_actor_peract.pth`, zero edits to upstream code)  
**Protocol:** Identical `10,000`-step fine-tuning (`step_10000.pth`, `batch_size=32`, `lr=5e-5`, `bf16`, `quaternion_format=wxyz`, single seed per arm) and `n = 75` paired held-out closed-loop rollouts (`25` unseen test scenes × `3` repeats).

Raw per-episode rollout logs and summaries are archived in:
- [`results/insert_peg_v3_step10000.jsonl`](results/insert_peg_v3_step10000.jsonl) (`Ours: vlm_lod_h1_1024`, `Uniform Grid: stride2_1024`)
- [`results/insert_peg_ft_step10000.jsonl`](results/insert_peg_ft_step10000.jsonl) (`Full: dense`, `GT Boxes: lod_1024`, `Random: uniform_1024`)
- [`results/v3_stats_summary.json`](results/v3_stats_summary.json) (paired statistics, Wilson CIs, retention, yaw & failure metrics)
- [`results/h1_latency_flops_b1_l1.json`](results/h1_latency_flops_b1_l1.json) (RTX 4060 `B=1, L=1` latency, GFLOPs & peak VRAM benchmark)
- [`results/e16_3d_pointcloud_viewer.html`](results/e16_3d_pointcloud_viewer.html) (interactive 3D WebGL viewer of real post-FPS point clouds)

---

## 1. Language-Guided 3D Localization & Rigid Tracking

- **Step-0 VLM 2D Grounding:** **`25 / 25 (100%)`** correct target spoke identification on unseen held-out test scenes (`vlm_grounding.py`, frozen cache in [`vlm_grounding_cache.json`](vlm_grounding_cache.json)).
- **Calibrated RGB-D 3D Lifting:** **`2.09 mm`** median 3D box center error on the ring and **`1.07 mm`** on the target spoke.
- **Causal Rigid Grasp Tracking:** **`75 / 75 (100%)`** test rollouts latched and lifted cleanly with **`0`** false latches and **`0`** additional VLM calls (`vlm_tracker.py`).

---

## 2. Closed-Loop Success Rate, Critical Point Retention & Grasp Precision (`n = 75`)

| Method (Code Name) | Point Budget (`Input → 5× FPS`) | Succ / 75 | **Success Rate** | 95% Wilson CI | Step-4 Critical Pts (mean) | Step-2 Grasp Yaw Err (med mod 90° ↓) | Lift Rate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Full (100%)** (`dense`) | `4,096 → 819` | `57 / 75` | **76.0%** | `[65.2%, 84.2%]` | `95.0` | `4.80°` | `100.0%` |
| *GT Boxes (25% upper bound)* (`lod_1024`) | `1,024 → 204` | `44 / 75` | **58.7%** | `[47.4%, 69.1%]` | `65.2` | `6.91°` | `100.0%` |
| **Ours (25% LoD)** (`vlm_lod_h1_1024`) | `1,024 → 204` | **`43 / 75`** | **57.3%** | **`[46.0%, 67.9%]`** | **`65.0`** | **`5.28°`** | **`100.0%`** |
| **Uniform Grid (25%)** (`stride2_1024`) | `1,024 → 204` | `25 / 75` | `33.3%` | `[23.7%, 44.6%]` | `24.7` | `8.55°` | `93.3%` |
| **Random (25%)** (`uniform_1024`) | `1,024 → 204` | `22 / 75` | `29.3%` | `[20.2%, 40.4%]` | `25.6` | `10.48°` | `98.7%` |

### Paired Hypothesis Tests (Exact `2^nz` Sign-Flip Permutation over 25 Scene Clusters)

| Comparison | Paired Delta | 25-Cluster Boot 95% CI | W / L | Exact Cluster `p` | **Holm-Adjusted `p`** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Ours vs. Uniform Grid** | **`+24.0 pp`** | `[+5.3, +44.0] pp` | `25W / 7L` | `0.03661` | **`0.03661`** |
| **Ours vs. Random** | **`+28.0 pp`** | `[+12.0, +44.0] pp` | `29W / 8L` | `0.00551` | **`0.01101`** |
| Ours vs. GT Boxes *(upper bound)* | `−1.3 pp` | `[−20.0, +16.0] pp` | `12W / 13L` | `1.00000` | — |

*(Sensitivity note: `Uniform Grid` incurred 5 genuine below-floor grasp predictions at Step 1 vs. 0 for `Ours`; excluding those 5 pairs (`n=70`) yields `p = 0.0588` vs. Uniform Grid and Holm `p = 0.0185` vs. Random.)*

---

## 3. Encoder Latency & Compute (`RTX 4060 Laptop GPU, B = 1, L = 1`, 50 Interleaved Rounds)

Measured via [`bench_h1_b1_l1.py`](bench_h1_b1_l1.py) using precomputed 3D boxes (excluding one-time offline Step-0 VLM API call):

| Method | Selection (ms) | 5× FPS (ms) | **Encoder Total (ms)** | Speedup vs. Full | Model E2E Step (ms) | Total / Post-CLIP GFLOPs | Peak VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Full (100%)** | `0.0` | `135.5` | **`160.7 ms`** | `1.00×` | `1911.4 ms` | `505.3 / 423.7` | `429.0 MB` |
| **Ours (25% LoD)** | **`2.8`** | **`35.6`** | **`60.0 ms`** | **`2.68×`** | **`1643.3 ms`** (`−14.0%`) | **`139.4 / 57.7`** (`−72.4% / −86.4%`) | `429.0 MB` |
| **Uniform Grid (25%)** | `0.8` | `35.8` | `57.6 ms` | `2.79×` | `1652.0 ms` | `139.4 / 57.7` | `429.0 MB` |
| **Random (25%)** | `2.0` | `36.6` | `58.5 ms` | `2.75×` | `1661.8 ms` | `139.4 / 57.7` | `429.0 MB` |

---

## 4. Failure Analysis (`n = 32` Failed Trials of Ours)

1. **Grasp & Lift Ring:** **`32 / 32 (100%)`** of failed trials grasp and lift the ring cleanly.
2. **Reach Target Spoke:** **`31 / 32`** reach directly over the instructed target spoke (median **`3.7 mm`** Step-4 XY error).
3. **Final Insertion Angle:** **`26 / 32 (81.2%)`** fail due to final placement yaw error **`> 12°`** (median **`22.3°`**, exceeding the `±13.0°` geometric limit), indicating that with only `204` total points remaining after `5×` subsampling, the policy loses surrounding context cues needed to correct slight grasp tilt during placement.
