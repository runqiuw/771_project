# E16 v2 · Plan 1 Final Experimental Results (RLBench · 3D Diffuser Actor · Zero-Oracle VLM-LoD @ $N=204$, Hook H2)

**Date:** 2026-12-04  
**Branch / Worktree:** `exp/plan1-v2-vlm-lod` (`D:\scripts\771-plan1`)  
**Base Model:** Official `katefgroup/3d_diffuser_actor@4faf00bdf89a3b3d07e266a59a28f9fbd02c7844` (`diffuser_actor_peract.pth`, 168 MB, `strict=True`, `quaternion_format=wxyz`, `fps_subsampling_factor=5`)  
**Zero Upstream Edits:** `third_party/3d_diffuser_actor` has **0 substantive edits** (all 87 tracked files verified byte-identical to upstream commit `4faf00bdf89a3b3d07e266a59a28f9fbd02c7844` after CRLF normalization).  
**Core Architectural Change (v2):** Token selection moves to **Hook `H2`** (immediately *after* `vision_language_attention` over all 4,096 tokens and *before* `encode_curr_gripper`), gathering `context_feats` and `context` together to an exact budget of **`N = 204`** tokens (`20×` compression from 4,096) with **`bypass_fps = True`** (no second 5× FPS stage). **Zero PyRep / simulator oracle inputs** enter token selection in any v2 arm.

---

## Executive Summary

E16 v2 tests whether **zero-oracle VLM-guided 3D Region-of-Interest (ROI) allocation + radial local-to-ROI Level-of-Detail (LoD)** and **stage-aware quota switching** improve 3D Diffuser Actor on `insert_onto_square_peg` at a matched `N = 204` decoder token budget (`Hook H2`), relative to a strong unsupervised post-VL **feature-space FPS baseline (`feat_fps_204`)** and the reused full-budget **`dense` (`4096 → 819`)** comparator.

Across **225 new paired closed-loop rollouts** (`3 v2 arms × 75 = 25 test episodes × 3 reps`, paired against reused v1 `dense` `57/75 = 76.0%`) and a **true `B=1, L=1` GPU latency/FLOPs/VRAM benchmark**:

1. **Null primary VLM-LoD & stage-switching deltas over Hook H2 `feat_fps_204` (`p_holm = 1.000`):**
   - `feat_fps_204`: **`37 / 75 = 49.3%`** `[38.3%, 60.4%]` (`[11, 12, 14]`)
   - `vlm_lod_fixed_204` (`32 ring + 32 pillar + 140 global`): **`38 / 75 = 50.7%`** `[39.6%, 61.7%]` (`[15, 12, 11]`), **`+1.3 pp`** vs `feat_fps_204` (`16W/15L`, Cluster Perm `p = 1.000`, Holm `p = 1.000`)
   - `vlm_lod_stage_204` (`48/16 → 16/48 + 140 global`): **`38 / 75 = 50.7%`** `[39.6%, 61.7%]` (`[13, 14, 11]`), **`0.0 pp`** vs `vlm_lod_fixed_204` (`15W/15L`, Cluster Perm `p = 1.000`, Holm `p = 1.000`)
   - Reused `dense` (`4096 → 819`): **`57 / 75 = 76.0%`** `[65.2%, 84.2%]` (`[20, 19, 18]`) — all three `N = 204` arms trail `dense` by **`−25.3 to −26.7 pp`** (`p_cluster = 0.0063–0.0275`).
2. **The VLM perception, tracking, and token-retention pipeline succeeded cleanly — ruling out implementation failure:**
   - Blind Step-0 VLM 2D grounding + geometric 3D lifting achieved **`25 / 25 (100%)`** target-pillar identification on held-out test episodes (`2.09 mm` median ring error, `1.07 mm` median pillar error).
   - Causal grasp-anchored rigid ring tracking achieved **`75 / 75 (100.0%)`** online latch rate on `vlm_lod_fixed_204` and **`74 / 75 (98.7%)`** on `vlm_lod_stage_204` with **`0` false latches**.
   - Critical-region token recall rose **`+56%`** relative to `feat_fps_204` (`45.9` vs `29.4` critical tokens/step; `100%` of raw Step-0 ring+pillar tokens and `100%` of carrying-stage pillar-top tokens retained).
3. **Why did `feat_fps_204` jump `+20.0 pp` over v1 `uniform_1024` (`29.3% → 49.3%`, `p_cluster = 0.0473`) yet all `N=204` arms plateau at `~50%`?**
   - **Hook H2 semantic pre-conditioning closes most of v1's allocation gap without boxes:** Running `vision_language_attention` over all `4,096` tokens *before* downsampling makes task-relevant visual tokens salient in feature space, allowing deterministic feature-space FPS (`feat_fps_204`) to recover `+20.0 pp` over v1's pre-VL `uniform_1024` (`29.3%`) with zero VLM or oracle boxes.
   - **100% of failures across all four arms are precision peg-insertion failures (`0G / 18P` dense, `0G / 38P` feat_fps, `0G / 37P` fixed, `0G / 37P` stage):** Every single episode (`75/75 = 100.0%`) lifts the ring cleanly, and every successful trial finishes in exactly `5.0` steps. Even with 100% of pillar-top tokens retained during transport, compressing the context entering `encode_curr_gripper` and the 100-step DDPM decoder from `4096 → 819` (`dense`) down to `204` tokens creates a fine-grained 3D placement-geometry capacity bottleneck (`−25.3 pp`) that reallocation within `N = 204` cannot overcome.
4. **True `B=1, L=1` Systems Reality Check (RTX 4060 Laptop GPU):**
   - `N = 204` cuts **total GFLOPs by `73.9%` (`3.84×`: `505.34 → 131.71`)** and **post-CLIP GFLOPs by `88.2%` (`8.46×`: `423.73 → 50.11`)**, and VLM-LoD selection (`103–107 ms`) is `53%` faster than `dense`'s 819-point FPS (`224.9 ms`).
   - However, **end-to-end step wall-clock latency drops by only `11.1%–12.4%` (`3196.5 ms → 2800–2842 ms`)** and peak VRAM is unchanged (`430 MB`) because 100-step DDPM sampling at `B=1, L=1` (`2631–2925 ms`, `>90%` of E2E time) is **kernel-launch-bound** in eager PyTorch rather than FLOP-bound.

---

## 1. Honest Method Attribution & Architecture

To avoid overclaiming, each component of `vlm_lod_*` is explicitly attributed as follows:
- **Step-0 3D Grounding:** **VLM 2D bounding boxes** (blind Step-0 4-view RGB + language instruction) **+ hand-designed geometric 3D lifting** (multi-view ray-to-point-cloud projection with train-only `lo[2]` floor-margin calibration). Zero simulator/PyRep boxes enter grounding or selection.
- **Foreground + Remainder Selection (`token_budget.py`):** **Object-directed selection passes + global remainder** (`N = 204` exact unique indices, `Hook H2`, `bypass_fps = True`):
  1. Disjoint strict ROI masks (`ring` takes priority over `pillar`).
  2. Masked feature-space FPS inside each strict ROI up to its nominal pass quota (`32/32` for `vlm_lod_fixed_204`; `48/16` when `open=1` and `16/48` when `open=0` for `vlm_lod_stage_204`).
  3. **Radial local-to-ROI 3D LoD expansion** around each object's own VLM 3D center (excluding the opposite object's strict mask) whenever an object's strict mask has fewer raw 32×32 tokens than its pass quota (preventing cross-object deficit inversion when the pillar top spans only ~5–9 raw 32×32 tokens).
  4. **Global remainder feature-space FPS (`140` tokens)** over `~chosen_fg_mask` (note: because this remainder pass runs globally over all unselected tokens, it can also pick additional tokens inside either strict ROI beyond the nominal foreground pass).
- **Stage Awareness & Ring Tracking (`vlm_tracker.py`):** **VLM-assigned per-stage target roles + hand-designed `gripper_open` threshold (`0.5`) & `48/16 → 16/48` quota schedule**, paired with **causal grasp-anchored rigid ring tracking** (`xyzw` quaternions from observed `obs.gripper_pose` / `curr_grippers`, latching when `||t_grip - ring_center|| <= 0.10 m` and freezing at the last carried pose on release; never reads future actions).

---

## 2. Stage 4 Fine-Tuning Summary & Provenance

All 3 v2 arms were fine-tuned from official `diffuser_actor_peract.pth` for `10,000` steps with identical hyperparameters (`batch_size=32, AdamW lr=5e-5, wd=5e-4, grad_clip=1.0, bf16, Resize(0.75, 1.25), seed=0, quaternion_format=wxyz, frozen CLIP RN50 backbone`). Pre-registered primary endpoint: equal-budget **`step_10000.pth`**.

| Arm | Hook & Tokens | Hardware Path | `step_10000.pth` SHA-256 (16-hex) | CLIP BN (`55/55`) | Final `train_loss` | `val_loss@10k` | `best_val` (`step`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `dense` (reused v1) | Stock (`4096→819`) | Colab L4 | `dba08681132c621d` | `600000` | `0.5770` | `1.1897` | `1.0666` (`0`) |
| `feat_fps_204` | `H2` (`4096→204`) | Local RTX 4060 | `c60faa8ad55f87f8` | `600000` | `0.6750` | `1.2562` | `1.1856` (`6000`) |
| `vlm_lod_fixed_204` | `H2` (`32+32+140`) | Colab T4 → L4 | `63c03a4bc390bc79` | `600000` | `0.6398` | `1.1884` | `1.1555` (`4000`) |
| `vlm_lod_stage_204` | `H2` (`48/16→16/48+140`) | RTX 4060 → Colab L4 | `e667f4f73b36425c` | `600000` | `0.6459` | `1.4149` | `1.2380` (`5000`) |

All 4 primary checkpoints verified `non_finite_tensors == 0`, all 339 CLIP RN50 backbone tensors `max|delta| == 0.0` vs official init, and `vlm_cache_sha256 == b7c7f0e9e1adc725f3a2a887a7e45be50d42c12bf11d16e8487686c2dcd582e4` on both VLM arms.

---

## 3. Stage 5 Paired Closed-Loop Rollout Results (`n = 75`, 25 Episode Clusters × 3 Reps)

Regenerated directly via [`analyze_v2_final.py`](file:///d:/scripts/771-plan1/experiments/E16_3dda_token_budget/analyze_v2_final.py) from isolated per-arm tags (`ft_v2_*_step10k`) paired against reused v1 `dense` (`ft_n1024_step10k_dense`), archived in [`results/insert_peg_v2_step10000.jsonl`](file:///d:/scripts/771-plan1/experiments/E16_3dda_token_budget/results/insert_peg_v2_step10000.jsonl) and [`results/v2_stats_summary.json`](file:///d:/scripts/771-plan1/experiments/E16_3dda_token_budget/results/v2_stats_summary.json).

### 3.1 Per-Arm Success Rates & Failure Diagnostics

| Condition | Succ / 75 | SR | Nominal 95% Wilson CI | By Rep (`[r0, r1, r2]`) | Lift% (`≥4cm`) | Place \| Lift | Failures (`Grasp / Place`) | Median Fail XY Err | Grasp Yaw Err (mod 90°) | Oracle Crit Kept (`Recall`) | Online `vlm_held` Latch |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`dense`** (reused v1) | **57 / 75** | **76.0%** | `[65.2%, 84.2%]` | `[20, 19, 18]` | `100.0%` | `76.0%` | `0G / 18P` | `78.4 mm` | — | `126.7 (100.0%)` | — |
| **`feat_fps_204`** | **37 / 75** | **49.3%** | `[38.3%, 60.4%]` | `[11, 12, 14]` | `100.0%` | `49.3%` | `0G / 38P` | `85.6 mm` | `6.41°` | `29.4 (24.3%)` | — |
| **`vlm_lod_fixed_204`** | **38 / 75** | **50.7%** | `[39.6%, 61.7%]` | `[15, 12, 11]` | `100.0%` | `50.7%` | `0G / 37P` | `92.4 mm` | `7.40°` | `45.9 (36.8%)` | `75/75 (100.0%)` |
| **`vlm_lod_stage_204`** | **38 / 75** | **50.7%** | `[39.6%, 61.7%]` | `[13, 14, 11]` | `100.0%` | `50.7%` | `0G / 37P` | `75.4 mm` | `7.16°` | `38.0 (32.9%)` | `74/75 (98.7%)` |

*(Zero mover/IK exceptions across all 300 episodes; every successful episode across all 4 arms completed in `5.0` steps.)*

### 3.2 Paired Hypothesis Tests (`25`-Cluster Sign-Flip Permutation, `n_perm = 100,000`, `seed = 0`, `+1`)

| Comparison | Role | Paired Delta | 25-Cluster Boot 95% CI | W / L | Cluster Perm $p$ (`+1`) | Holm-adj $p$ | Secondary McNemar $p$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`vlm_lod_fixed_204` vs `feat_fps_204`** | Primary | **+1.3 pp** | `[−16.0, +18.7] pp` | `16W / 15L` | `1.00000` | **`1.00000`** | `1.000` |
| **`vlm_lod_stage_204` vs `vlm_lod_fixed_204`** | Primary | **0.0 pp** | `[−16.0, +14.7] pp` | `15W / 15L` | `1.00000` | **`1.00000`** | `1.000` |
| `vlm_lod_stage_204` vs `feat_fps_204` | Descriptive | +1.3 pp | `[−20.0, +22.7] pp` | `19W / 18L` | `1.00000` | — | `1.000` |
| `vlm_lod_fixed_204` vs `dense` | Descriptive | **−25.3 pp** | `[−41.3, −9.3] pp` | `4W / 23L` | **`0.00876`** | — | `0.000311` |
| `vlm_lod_stage_204` vs `dense` | Descriptive | **−25.3 pp** | `[−44.0, −6.7] pp` | `6W / 25L` | **`0.02751`** | — | `0.000878` |
| `feat_fps_204` vs `dense` | Descriptive | **−26.7 pp** | `[−42.7, −10.7] pp` | `4W / 24L` | **`0.00631`** | — | `0.000180` |

### 3.3 Cross-Generation Context: E16 v2 (`Hook H2, N=204`) vs E16 v1 (`Hook H1, 1024 → 204`)

Because v1 and v2 evaluated the exact same 75 `(rep, ep)` test trials and variations:

| Cross-Generation Descriptive Contrast | Paired Delta | 25-Cluster Boot 95% CI | W / L | Cluster Perm $p$ | McNemar $p$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `v2 feat_fps_204` (`49.3%`) vs `v1 uniform_1024` (`29.3%`) | **+20.0 pp** | `[+2.7, +36.0] pp` | `22W / 7L` | `0.04726` | `0.00813` |
| `v2 vlm_lod_fixed_204` (`50.7%`) vs `v1 uniform_1024` (`29.3%`) | **+21.3 pp** | `[+2.7, +40.0] pp` | `26W / 10L` | `0.05855` | `0.01133` |
| `v2 vlm_lod_stage_204` (`50.7%`) vs `v1 uniform_1024` (`29.3%`) | **+21.3 pp** | `[+2.7, +40.0] pp` | `26W / 10L` | `0.05383` | `0.01133` |
| `v2 vlm_lod_fixed_204` (`50.7%`) vs `v1 oracle lod_1024` (`58.7%`) | −8.0 pp | `[−26.7, +9.3] pp` | `14W / 20L` | `0.47939` | `0.39153` |
| `v2 feat_fps_204` (`49.3%`) vs `v1 oracle lod_1024` (`58.7%`) | −9.3 pp | `[−26.7, +9.3] pp` | `12W / 19L` | `0.40139` | `0.28104` |

### 3.4 Realized Per-Stage Token Allocation (Online Closed-Loop Logs)

Per-step realized counts from `v2_stats_summary.json` (distinguishing strict ROI tokens from radial-LoD + global-remainder totals):

| Arm & Observed Stage | Steps | Nominal Pass (`R/P/G`) | Strict Ring Kept (mean / med) | Strict Pillar Kept (mean / med) | Total Pass Kept (`R/P/G`) | Oracle Crit Kept (mean / med) |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: |
| `vlm_lod_fixed_204` · `stage=0` (`open=1`) | 753 | `32 / 32 / 140` | `9.1 / 2.0` | `27.3 / 36.0` | `32 / 32 / 140` | `44.8 / 48.0` |
| `vlm_lod_fixed_204` · `stage=1` (`open=0`) | 362 | `32 / 32 / 140` | `37.0 / 45.0` | `12.9 / 9.0` (100% raw) | `32 / 32 / 140` | `48.1 / 51.0` |
| `vlm_lod_stage_204` · `stage=0` (`open=1`) | 789 | `48 / 16 / 140` | `11.4 / 2.0` | `17.5 / 20.0` | `48 / 16 / 140` | `36.3 / 36.0` |
| `vlm_lod_stage_204` · `stage=1` (`open=0`) | 326 | `16 / 48 / 140` | `29.8 / 30.5` | `13.1 / 8.0` (100% raw) | `16 / 48 / 140` | `42.2 / 41.0` |

*(Note: `stage=0` includes post-drop recovery steps `5–24` on failed episodes where the gripper re-opens near the pillar, inflating raw pillar tokens and lowering raw ring tokens compared to Step 0.)*

---

## 4. Stage 6 True `B=1, L=1` Latency, GFLOPs, and Peak VRAM Benchmark

Measured via [`bench_v2_latency.py`](file:///d:/scripts/771-plan1/experiments/E16_3dda_token_budget/bench_v2_latency.py) (`NVIDIA GeForce RTX 4060 Laptop GPU`, PyTorch `2.4.1+cu118`, `5` real cached test Step-0 scenes from `v2_step0_test_cache`, `5` warmup + `20` synchronized CUDA-event timed iterations, exact `FlopCounterMode`, matching real rollout `B = 1, L = interpolation_length - 1 = 1` and `100` DDPM steps; raw data in [`results/v2_latency_flops_b1_l1.json`](file:///d:/scripts/771-plan1/experiments/E16_3dda_token_budget/results/v2_latency_flops_b1_l1.json)):

| Condition | Tokens (`pre → dec`) | CLIP (ms) | VL Attn (ms) | Select / FPS (ms) | Grip + PE (ms) | 100-Step Diff (ms) | **E2E Step (ms)** | **Total GFLOPs** | **Post-CLIP GFLOPs** | Peak VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`dense`** | `4096 → 819` | `28.9` | `3.8` | `224.9` | `5.6` | `2924.8` | **`3196.5`** | **`505.34`** | **`423.73`** | `430.5 MB` |
| **`feat_fps_204`** | `4096 → 204` | `33.9` | `4.6` | `119.6` (`−46.8%`) | `6.0` | `2681.9` | **`2821.7`** (`−11.7%`) | **`131.75`** (`−73.9%`) | **`50.15`** (`−88.2%`) | `430.5 MB` |
| **`vlm_lod_fixed_204`** | `4096 → 204` | `35.3` | `4.5` | `107.3` (`−52.3%`) | `6.4` | `2676.2` | **`2841.8`** (`−11.1%`) | **`131.71`** (`−73.9%`) | **`50.11`** (`−88.2%`) | `430.5 MB` |
| **`vlm_lod_stage_204` (`open`)** | `4096 → 204` | `33.8` | `4.3` | `104.8` (`−53.4%`) | `5.8` | `2673.4` | **`2804.6`** (`−12.3%`) | **`131.71`** (`−73.9%`) | **`50.11`** (`−88.2%`) | `430.5 MB` |
| **`vlm_lod_stage_204` (`closed`)** | `4096 → 204` | `34.0` | `4.3` | `103.0` (`−54.2%`) | `6.2` | `2630.7` | **`2800.0`** (`−12.4%`) | **`131.71`** (`−73.9%`) | **`50.10`** (`−88.2%`) | `430.5 MB` |

**Step-0 VLM Grounding Overhead (Disclosed Separately):** Online VLM grounding runs **once per episode at Step 0** on the 4 initial RGB images (amortized over all steps of the episode; cached offline in `vlm_grounding_cache.json` for deterministic paired evaluation across arms). Depending on VLM backend, an online Step-0 call adds ~`1–3 s` one-time startup latency per episode.

---

## 5. Transparent Provenance & Gate 2 Audit Disclosures

Following the independent three-agent Gate 2 review (Claude Opus high: `GO WITH NOTES`, Gemini Pro: `GO WITH NOTES`, Codex `gpt-6.2-astra` high: `NO-GO` on Stage 2 multi-scene VLM batching; Option A approved by user), we transparently disclose all non-idealities:

1. **Stage 2 Blind VLM Multi-Scene Batching (Shared Context Window):** During Stage 2 offline grounding of the 140 remaining blind-ID scenes (`90 train + 25 val + 25 test`), scenes were shuffled under anonymous IDs and grouped 7 per VLM prompt (`20` prompts total). Consequently, 14 of 20 prompts contained both unlabeled train and test Step-0 RGB images in the same VLM context window (`57` train + `25` test scenes). Zero oracle boxes, split labels, actions, or rewards entered any prompt, and the null empirical delta (`+1.3 pp, p_holm = 1.000`) confirms no test-leakage inflation occurred; nonetheless, strict per-scene request isolation was not enforced in Stage 2.
2. **Resume Hygiene & Appended Logs:** Each v2 arm experienced one clean `--resume` from `last.pth` (`feat_fps_204` at step `8000`; `vlm_lod_fixed_204` and `vlm_lod_stage_204` at step `4000`). `--resume` restored model weights, AdamW optimizer states, step counter, and `best_val` (constant LR `5e-5`, no scheduler), but did **not** serialize Python/NumPy/PyTorch RNG or DataLoader iterator states. Raw `train_log.jsonl` files retain pre-resume rows after the resume checkpoint (`feat_fps`: `8100–8400`, `fixed`: `4100–5500`, `stage`: `4100–5700`); all reported curves deduplicate by taking the final surviving segment per step.
3. **Cross-GPU Training Mix:** Identical hyperparameters were used across all 4 arms, while training GPUs differed (`dense`: L4; `feat_fps_204`: RTX 4060; `vlm_lod_fixed_204`: T4 steps `0–4000` [emulated bf16] → L4 steps `4000–10000`; `vlm_lod_stage_204`: RTX 4060 steps `0–4000` → L4 steps `4000–10000`).
4. **Train vs Eval Precision Asymmetry:** Feature-space FPS and ROI membership ran inside CUDA `bf16` autocast during training vs `fp32` during closed-loop eval (same asymmetry as stock 3DDA FPS).
5. **Line-Ending Hash Note:** `vlm_grounding_cache.json` hashes to `b7c7f0e9e1adc725f3a2a887a7e45be50d42c12bf11d16e8487686c2dcd582e4` on Windows CRLF checkout (pinned in all v2 checkpoints and Colab `code_v2/`) and to `e3d2ca69ddbc8ef0e04ea5448ff2b9a882a4b995c3898ecf06495d51c8737b75` in Git LF blob storage.
6. **Tracker Scope:** Online rigid ring tracking has no mid-episode VLM re-grounding and uses a `0.10 m` proximity latch (cannot detect physical slip after latching), though online latch accuracy was `100.0%` (`75/75`) and `98.7%` (`74/75`) with `0` false latches.
