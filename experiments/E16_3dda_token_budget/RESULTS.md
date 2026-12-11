# Experimental Results: Level-of-Detail 3D Point Selection on 3D Diffuser Actor

**Task:** RLBench `insert_onto_square_peg` (`2.5 mm` per-side clearance, `±13.0°` geometric yaw limit)  
**Base Policy:** Official `3d_diffuser_actor@4faf00b` (`diffuser_actor_peract.pth`, zero edits to upstream code)  
**Protocol:** Matched `10,000`-step fine-tuning hyperparameters (`step_10000.pth`, `batch_size=32`, `lr=5e-5`, `wd=5e-4`, `grad_clip=1.0`, `bf16`, `quaternion_format=wxyz`, `crit_cap=0.5`, single seed per arm) and `n = 75` paired held-out closed-loop rollouts (`25` unseen test scenes × `3` repeats).

Raw per-episode rollout logs and summaries are archived in:
- [`results/insert_peg_v3_step10000.jsonl`](results/insert_peg_v3_step10000.jsonl) (`Ours: vlm_lod_h1_1024`, `Uniform Grid: stride2_1024`)
- [`results/insert_peg_ft_step10000.jsonl`](results/insert_peg_ft_step10000.jsonl) (`Full: dense`, `GT Boxes: lod_1024`, `Random: uniform_1024`, plus exploratory `lodctrl_1024`)
- [`results/v3_stats_summary.json`](results/v3_stats_summary.json) (paired statistics, Wilson CIs, retention & Step-2 yaw metrics)
- [`results/h1_latency_cold_5cond.json`](results/h1_latency_cold_5cond.json) (cold 5-condition RTX 4060 `B=1, L=1` latency, GFLOPs & peak VRAM benchmark — primary latency table below)
- [`results/h1_latency_flops_b1_l1.json`](results/h1_latency_flops_b1_l1.json) (warm 7-condition RTX 4060 benchmark — identical FLOPs/VRAM, ~1.5× higher absolute ms due to thermal state)
- [`results/e16_3d_pointcloud_viewer.html`](results/e16_3d_pointcloud_viewer.html) (interactive 3D WebGL viewer of real post-FPS point clouds; Chinese UI covering 9 schemes)

To verify all headline closed-loop success rates, Wilson CIs, exact `2^nz` cluster permutation `p`-values, Holm adjustments, and the `n = 70` sensitivity check strictly from the tracked `results/*.jsonl` files (CPU only, no simulator needed), run:
```bash
python experiments/E16_3dda_token_budget/analyze_v3_final.py --from-results
```

---

## 1. Language-Guided 3D Localization & Rigid Tracking

- **Step-0 VLM 2D Grounding:** **`25 / 25 (100%)`** correct target spoke identification on unseen held-out test scenes using offline blind multimodal grounding (`gemini-pro`, prompt & 3D lifting utils in [`vlm_grounding.py`](vlm_grounding.py), frozen detections archived in [`vlm_grounding_cache.json`](vlm_grounding_cache.json)).
  - *Line-ending note:* Git stores `vlm_grounding_cache.json` with LF (`sha256 = e3d2ca69…`), whereas Windows-disk runs recorded CRLF (`sha256 = b7c7f0e9…`); the JSON content is byte-identical apart from line endings.
- **Calibrated RGB-D 3D Lifting:** **`2.09 mm`** median 3D box center error on the ring and **`1.07 mm`** on the target spoke (measured offline against simulator GT centers during cache generation).
- **Causal Rigid Grasp Tracking:** **`75 / 75 (100%)`** test rollouts latched and lifted cleanly with **`0`** false latches and **`0`** additional VLM calls (`vlm_tracker.py`).

---

## 2. Closed-Loop Success Rate, Critical Point Retention & Grasp Precision (`n = 75`)

*Critical 3D points* denotes points falling inside the task-critical regions (square ring + top of target spoke) after 3DDA's native `5×` FPS.

| Method (Code Name) | Point Budget (`Input → 5× FPS`) | Succ / 75 | **Success Rate** | 95% Wilson CI | Step-4 Critical Pts (mean) | Step-2 Grasp Yaw Err (med mod 90° ↓) | Lift Rate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Full (100%)** (`dense`) | `4,096 → 819` | `57 / 75` | **76.0%** | `[65.2%, 84.2%]` | `95.0` | `4.80°` | `100.0%` |
| *GT Boxes (25% upper bound)* (`lod_1024`) | `1,024 → 204` | `44 / 75` | **58.7%** | `[47.4%, 69.1%]` | `65.2` | `6.91°` | `100.0%` |
| **Ours (25% LoD)** (`vlm_lod_h1_1024`) | `1,024 → 204` | **`43 / 75`** | **57.3%** | **`[46.1%, 67.9%]`** | **`65.0`** | **`5.28°`** | **`100.0%`** |
| **Uniform Grid (25%)** (`stride2_1024`) | `1,024 → 204` | `25 / 75` | `33.3%` | `[23.7%, 44.6%]` | `24.7` | `8.55°` | `93.3%` |
| **Random (25%)** (`uniform_1024`) | `1,024 → 204` | `22 / 75` | `29.3%` | `[20.2%, 40.4%]` | `25.6` | `10.48°` | `98.7%` |

### Paired Hypothesis Tests (Exact `2^nz` Sign-Flip Permutation over 25 Scene Clusters)

Pre-registered Holm-Bonferroni correction covers **only the two primary contrasts** (`Ours vs. Uniform Grid` and `Ours vs. Random`); `Ours vs. GT Boxes` is a descriptive comparator.

| Comparison | Role | Paired Delta | 25-Cluster Boot 95% CI | W / L | Exact Cluster `p` | **Holm-Adjusted `p`** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Ours vs. Uniform Grid** | Primary | **`+24.0 pp`** | `[+5.3, +44.0] pp` | `25W / 7L` | `0.03661` | **`0.03661`** |
| **Ours vs. Random** | Primary | **`+28.0 pp`** | `[+12.0, +44.0] pp` | `29W / 8L` | `0.00551` | **`0.01101`** |
| Ours vs. GT Boxes | Descriptive | `−1.3 pp` | `[−20.0, +16.0] pp` | `12W / 13L` | `1.00000` | — |

- **Sensitivity Disclosure (`Uniform Grid`'s 5 Step-1 below-floor grasp errors):** `Uniform Grid` produced 5 genuine below-floor Step-1 grasp predictions (`InvalidActionError`) vs. `0` for `Ours`. `Ours vs. Random` remains statistically significant across all sensitivity checks (`n = 70` excluding those 5 pairs: Holm `p = 0.0185`), whereas `Ours vs. Uniform Grid` is borderline once those 5 genuine grasp failures are excluded (`n = 70`: `p = 0.0588`; leave-out `ep0`: `p = 0.0667`; adversarially crediting all 5 crashes as successes: `p = 0.1125`).

---

## 3. Encoder Latency & Compute (`RTX 4060 Laptop GPU, B = 1, L = 1`, 50 Interleaved Rounds)

Measured via [`bench_h1_b1_l1.py`](bench_h1_b1_l1.py) on pretrained `diffuser_actor_peract.pth` (identical compute graph, tensor shapes, FLOPs, and peak VRAM to `step_10000.pth`) using precomputed 3D boxes (online Step-0 VLM API latency was not timed live; a multi-second API call would offset episode-level wall-clock savings on short 5-step tasks).

**Primary Cold 5-Condition Run ([`results/h1_latency_cold_5cond.json`](results/h1_latency_cold_5cond.json)):**

| Method | Selection (ms) | 5× FPS (ms) | **Encoder Total (ms)** | Speedup vs. Full | Model E2E Step (ms) | Total / Post-CLIP GFLOPs | Peak VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Full (100%)** | `0.0` | `135.5` | **`160.7 ms`** | `1.00×` | `1911.4 ms` | `505.3 / 423.7` | `429.0 MB` |
| **Ours (25% LoD)** | **`2.8`** | **`35.6`** | **`60.0 ms`** | **`2.68×`** | **`1643.3 ms`** (`−14.0%`) | **`139.4 / 57.7`** (`−72.4% / −86.4%`) | `429.0 MB` |
| **Uniform Grid (25%)** | `0.8` | `35.8` | `57.6 ms` | `2.79×` | `1661.6 ms` | `139.4 / 57.7` | `429.0 MB` |
| **Random (25%)** | `2.0` | `36.6` | `58.5 ms` | `2.75×` | `1660.3 ms` | `139.4 / 57.7` | `429.0 MB` |

*(Thermal note: [`results/h1_latency_flops_b1_l1.json`](results/h1_latency_flops_b1_l1.json) archives a later warm 7-condition session run immediately after 150 CoppeliaSim rollouts on the same laptop GPU; absolute latencies scale ~1.5× warmer (`Full 262.1 ms → Ours 119.8 ms`, `2.19×`; E2E `−12.4%`) while counted GFLOPs (`505.34 → 139.35`) and peak VRAM (`429.0 MB`) are bit-identical.)*

---

## 4. Failure Analysis (`n = 32` Failed Trials of Ours)

Computed from full local `runs/` 6-DoF trajectories (compact archived `.jsonl` files store per-step token counts and outcome flags rather than full 3D poses):
1. **Grasp & Lift Ring:** **`32 / 32 (100%)`** of failed trials grasp and lift the ring cleanly.
2. **Reach Target Spoke:** **`31 / 32`** reach directly over the instructed target spoke (median **`3.7 mm`** Step-4 XY error).
3. **Final Insertion Angle:** **`26 / 32 (81.2%)`** fail with final placement yaw error **`> 12°`** (median **`22.3°`**, exceeding the `±13.0°` geometric insertion limit), indicating that with only `204` total points remaining after `5×` subsampling, the policy loses surrounding context cues needed to correct slight grasp tilt during placement.

---

## 5. Additional Exploratory Arms in Archived `results/` Files

For full transparency, the archived `results/` JSON/JSONL files also contain exploratory arms outside the main 25%-tier presentation claims:
- **`lodctrl_1024` (Non-Critical Equal-Quota Control, in `insert_peg_ft_step10000.jsonl`):** `14 / 75 = 18.7%` (`40.0 pp` below `GT Boxes`, confirming gains come from targeting the critical regions rather than non-uniform clustering).
- **50%-Tier Deterministic Checkerboard (`checker_2048` / `vlm_checker_2048`, in `v3_stats_summary.json` & `h1_latency_flops_b1_l1.json`):** `39 / 75 (52.0%)` vs. `36 / 75 (48.0%)` (`−4.0 pp`, `p = 0.795`, null), showing that once uninformed compression retains 50% of points (`55.9` critical points surviving FPS), critical-region starvation disappears—and 25% `Ours` (`57.3%`, `139.4` GFLOPs) Pareto-dominates both 50% checkerboard arms (`229.0` GFLOPs).
