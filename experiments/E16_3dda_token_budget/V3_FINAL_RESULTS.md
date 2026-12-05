# E16 v3 · Plan A Final Experimental Results (RLBench · 3D Diffuser Actor · Zero-Oracle VLM-LoD vs Stride-2 @ Hook H1 `1024 → 204`)

**Date:** 2026-12-05  
**Branch / Worktree:** `exp/plan1-v2-vlm-lod` (`D:\scripts\771-plan1`, training commit `6727691`)  
**Base Model:** Official `katefgroup/3d_diffuser_actor@4faf00bdf89a3b3d07e266a59a28f9fbd02c7844` (`diffuser_actor_peract.pth`, 168 MB, `strict=True`, `quaternion_format=wxyz`, `fps_subsampling_factor=5`)  
**Zero Upstream Edits:** `third_party/3d_diffuser_actor` has **0 modifications** (clean `git status` at commit `4faf00bdf89a3b3d07e266a59a28f9fbd02c7844`).  
**Core Architectural Design (v3):** Treats 3D Diffuser Actor as a **zero-edit black-box policy** by applying `4×` visual token compression (`4096 → 1024`) strictly at **Hook `H1`** (immediately after `encode_images` / FPN and before `vision_language_attention`), preserving 3DDA's native `5×` feature-space FPS (`1024 → 204`, `bypass_fps = False`). **Zero PyRep / simulator oracle inputs** enter token selection in either new v3 arm (`vlm_lod_h1_1024`, `stride2_1024`).

---

## Executive Summary

E16 v3 tests whether replacing v1's simulator-oracle boxes with **zero-oracle Step-0 VLM 2D grounding + geometric 3D lifting + causal grasp-anchored rigid ring tracking (`vlm_lod_h1_1024`)** at **Hook `H1` (`1024 → 204`)** outperforms both **deterministic `16×16` uniform spatial downsampling (`stride2_1024`)** and **random uniform compression (`uniform_1024`)** under an identical `10,000`-step fine-tuning and paired closed-loop evaluation protocol (`n = 75 = 25` held-out test scenes × `3` reps, `max_steps = 25`, pre-registered primary endpoint `step_10000.pth`, single training seed per arm). Both primary contrasts, 25-scene clustering, and Holm-Bonferroni correction were locked in the pre-launch review before training began.

Across **150 new paired closed-loop rollouts** (`2` new v3 arms × `75`, paired with `3` reused matched-protocol v1 Hook H1 comparators = **375 paired rollouts**) and an **interleaved, model-only `B=1, L=1` GPU latency/FLOPs/VRAM benchmark** (`50` iters/condition on 5 held-out VAL scenes):

1. **Both Pre-Registered Primary Hypotheses PASS Exact Holm-Bonferroni Significance ($p_{\text{holm}} < 0.05$) with Zero Simulator Oracles:**
   - **`vlm_lod_h1_1024` (Zero-Oracle VLM-LoD, `1024 → 204`):** **`43 / 75 = 57.3%`** `[46.0%, 67.9%]` (`[15, 14, 14]`, `0` mover errors, `100.0%` lift rate)
   - **`stride2_1024` (Deterministic `16×16` Spatial Grid, `1024 → 204`):** **`25 / 75 = 33.3%`** `[23.7%, 44.6%]` (`[8, 8, 9]`, `5` step-1 workspace-floor mover errors = its `5` grasp failures)
   - **`uniform_1024` (Reused v1 Random Baseline, `1024 → 204`):** **`22 / 75 = 29.3%`** `[20.2%, 40.4%]` (`[5, 8, 9]`)
   - **Primary H1 (`vlm_lod_h1_1024` vs `stride2_1024`):** **`+24.0 pp`** (`25`-cluster boot 95% CI `[+5.3, +44.0] pp`, `25W / 7L`, exact $2^{18}$ cluster permutation $p = 0.03661$, **Holm $p = \mathbf{0.03661}$**). *Sensitivity disclosure (Section 2.3):* all `5` `stride2_1024` mover errors are genuine policy below-floor grasp predictions (`pred_z = 0.7507–0.7519 m < 0.7525 m`, `3` on `ep=0`); excluding those `5` trials (`n=70`) or leaving out `ep=0` pushes exact cluster $p$ to `0.0588` / `0.0667`, so H1 cluster significance depends on counting those genuine grasp failures as failures.
   - **Primary H2 (`vlm_lod_h1_1024` vs `uniform_1024`):** **`+28.0 pp`** (`25`-cluster boot 95% CI `[+12.0, +44.0] pp`, `29W / 8L`, exact $2^{21}$ cluster permutation $p = 0.00551$, **Holm $p = \mathbf{0.01101}$**; remains significant even on the `n=70` subset at Holm $p = 0.0185$).
2. **Descriptive Reference Comparators (Oracle Upper Bound & Full `dense`):**
   - Reused v1 **`lod_1024`** (simulator GT boxes, `1024 → 204`): **`44 / 75 = 58.7%`** `[47.4%, 69.1%]` (`[16, 13, 15]`). Point estimate for `vlm_lod_h1_1024` vs `lod_1024` is **`−1.3 pp`** (`12W / 13L`, exact cluster $p = 1.00000$, 95% CI `[−20.0, +16.0] pp`) — no statistically detectable difference from the simulator-oracle arm (formal statistical equivalence is not established given the wide CI).
   - Reused v1 **`dense`** (`4096 → 819`): **`57 / 75 = 76.0%`** `[65.2%, 84.2%]` (`[20, 19, 18]`) — `vlm_lod_h1_1024` trails `dense` by `−18.7 pp` (`95%` CI `[−36.0, −1.3] pp`, exact cluster $p = 0.07550$), recovering `60.0%` of the `dense → uniform_1024` drop (`+28.0 / +46.7 pp`) and `56.3%` of the `dense → stride2_1024` drop (`+24.0 / +42.7 pp`) at `4×` fewer input tokens.
3. **Mechanistic Diagnostics (Measured Quantities):**
   - **Post-FPS Critical-Token Survival (`Step 0 → Step 4`):** On each policy's own closed-loop trajectory, `vlm_lod_h1_1024` retains **`24.45 → 64.95`** post-FPS critical tokens (vs `25.84 → 65.15` for oracle `lod_1024` — a Step-4 count ratio of `99.7%`, with Steps 0–4 raw-to-kept retention ranging `93.8%–99.7%` — and **`2.5×–3.8×`** more post-FPS critical tokens than `stride2_1024` `6.45 → 24.68` and `uniform_1024` `6.72 → 25.57`).
   - **Tracking & Grasp Orientation:** Online rigid ring tracking latched and lifted the ring on **`75 / 75 (100.0%)`** trials (`0` latched-without-lift episodes; ground-truth grasp state at the exact latch step was not separately audited). At Step 2 (grasp execution, comparable across all 5 arms), median mod-90° tip-to-ring yaw error was **`5.28°`** for `vlm_lod_h1_1024` vs `4.80°` (`dense`), `6.91°` (`lod_1024`), `8.55°` (`stride2_1024`), and `10.48°` (`uniform_1024`).
4. **Interleaved Model-Only `B=1, L=1` Systems Benchmark (RTX 4060 Laptop GPU, 50 Iters/Cond, 5 VAL Scenes):**
   - `vlm_lod_h1_1024` cuts **counted total GFLOPs by `72.4%` (`3.63×`: `505.34 → 139.35`)**, **post-CLIP GFLOPs by `86.4%` (`7.34×`: `423.73 → 57.74`)**, **model encoder latency by `2.68×` (`160.7 → 60.0 ms`, `h1_select = 2.8 ms` with precomputed boxes)**, and **model-only E2E step latency by `14.0%` (`1911.4 → 1643.3 ms`)** with identical `429.0 MB` peak allocated VRAM. All three fast `1024` arms (`uniform_1024`, `stride2_1024`, `vlm_lod_h1_1024`) tie on E2E model latency (`1643–1662 ms`, IQR `92–123 ms`).
   - Unsupervised pre-VL feature FPS (`pre_vl_fps_1024`) takes **`364.0 ms`** for H1 selection alone (`424.9 ms` encoder, `2049.5 ms` E2E — `+7.2%` slower than `dense`), validating `stride2_1024` (`0.8 ms` selection) as the fast deterministic Hook H1 baseline.
   - **Episode-Level Wall-Clock Caveat:** Online Step-0 VLM API grounding latency was **not** directly measured (cached offline for paired eval); because `5` successful policy steps save `~1.34 s` of model forward time (`5 × 0.268 s`), a multi-second online VLM API startup would offset or reverse episode-level wall-clock savings on short 5-step tasks.

---

## 1. Fine-Tuning Provenance & Tensor-Level Audit

Both new v3 arms were fine-tuned serially on **Google Colab Pro+ NVIDIA L4 (24 GB)** (`168.0 min` total, `111` clean monotonic log rows each, no evidence of interruption; Driver `580.82.07`, CUDA `13.0`, Python `3.13`) — matching the **exact GPU class (`Colab L4 24 GB`) and documented hyperparameters** of the reused v1 Hook H1 checkpoints (`batch_size=32, AdamW lr=5e-5, wd=5e-4, grad_clip=1.0, bf16, Resize(0.75, 1.25), fps_factor=5, bypass_fps=False, crit_cap=0.5, quaternion_format=wxyz, seed=0, num_workers=2, 10,000 steps`, pre-registered primary endpoint `step_10000.pth`, `1` training run per arm).

| Arm | Source & Hardware | `step_10000.pth` SHA-256 (16-hex) | FPN Updated | CLIP Frozen (`339` tensors / `55` BN) | Final `train_loss` | `val@0` | `val@2k` | `val@10k` | `best_val` (`step`) | Median `it/s` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`dense`** | Reused v1 · Colab L4 | `dba08681132c621d` | `8 / 20` | `max\|Δ\|=0`, `600000` | `0.5770` | `1.0666` | `1.1529` | `1.1897` | `1.0666` (`0`) | `0.65` |
| **`uniform_1024`** | Reused v1 · Colab L4 | `818b1b1be6e35fad` | `8 / 20` | `max\|Δ\|=0`, `600000` | `0.9444` | `1.8785` | `1.6968` | `1.5726` | `1.3979` (`5000`) | `1.36` |
| **`stride2_1024`** | **New v3 · Colab L4** | `08fb8d07176e0f6e` | **`8 / 20`** | **`max\|Δ\|=0`, `600000`** | `0.7776` | `1.3464` | `1.2966` | `1.3649` | `1.2307` (`5000`) | `2.11` |
| **`vlm_lod_h1_1024`** | **New v3 · Colab L4** | `d8f2575dd74bdeea` | **`8 / 20`** | **`max\|Δ\|=0`, `600000`** | `0.7503` | `1.3417` | `1.2864` | `1.2810` | `1.2277` (`5000`) | `1.97` |
| **`lod_1024`** *(Oracle ref)* | Reused v1 · Colab L4 | `25dc854619a29b2c` | `8 / 20` | `max\|Δ\|=0`, `600000` | `0.7285` | `1.3885` | `1.3402` | `1.1867` | `1.1867` (`10000`) | `1.07` *(`1.95` solo `≥8k`)* |

**Verified Integrity Assertions (Both New v3 Checkpoints):**
- Exact local full SHA-256 digests (matching the 16-hex prefixes printed by Colab Cell 7 Drive verification):
  - `vlm_lod_h1_1024`: `d8f2575dd74bdeea9685bb8c841231dfd36a9c03a56bcc2782e932226cfe954a` (`vlm_cache_sha256 = b7c7f0e9e1adc725f3a2a887a7e45be50d42c12bf11d16e8487686c2dcd582e4`, identical byte-for-byte to local eval cache)
  - `stride2_1024`: `08fb8d07176e0f6e9c84ace5c137346b491f58419b743c886a669785b4b92708` (`vlm_cache_sha256 = None`)
- `non_finite_tensors == 0`, all `339/339` CLIP RN50 backbone tensors `max|Δ| == 0.0`, all `55/55` CLIP BN `num_batches_tracked == 600000`.
- Exact `8/20` FPN tensors updated (`inner_blocks.{2,3,4}.0.{weight,bias}` and `layer_blocks.2.0.{weight,bias}`), confirming `select_v3_h1_tokens` preserved full `GatherBackward0` autograd parity with v1.
- Both arms cleared the pre-registered `step=2000 val_loss <= 2.0` stop-loss gate (`1.2864` and `1.2966`). Both reached minimum validation loss at `step=5000` (`1.2277` / `1.2307`); evaluation strictly used the pre-registered `step_10000.pth` endpoint.

---

## 2. Paired Closed-Loop Evaluation (`n = 75`, 25 Episode Clusters × 3 Reps)

Regenerated deterministically via [`analyze_v3_final.py`](file:///D:/scripts/771-plan1/experiments/E16_3dda_token_budget/analyze_v3_final.py) from isolated per-arm local WSL RTX 4060 evaluation runs (`ft_v3_vlm_lod_h1_1024_step10k`, `ft_v3_stride2_1024_step10k`) paired against matched-protocol reused v1 runs (`ft_n1024_step10k_{dense,uniform_1024,lod_1024}`). Archived in [`results/insert_peg_v3_step10000.jsonl`](file:///D:/scripts/771-plan1/experiments/E16_3dda_token_budget/results/insert_peg_v3_step10000.jsonl) (150 new rollouts) and [`results/v3_stats_summary.json`](file:///D:/scripts/771-plan1/experiments/E16_3dda_token_budget/results/v3_stats_summary.json).

### 2.1 Per-Arm Success Rates, Failure Breakdown & Token Survival

| Condition (`Hook H1, bypass_fps=False`) | Tokens (`H1 → FPS`) | Succ / 75 | **SR** | Nominal 95% Wilson CI | By Rep (`[r0, r1, r2]`) | Lift% (`≥4cm`) | Place \| Lift | Failures (`G / P`) | Mover Errs *(subset of `G`)* | Step-2 Yaw Err (mod 90°) | Crit Kept → Post-FPS (`Step0 / Step4`) | Latched & Lifted |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`dense`** *(reused v1)* | `4096 → 819` | **57 / 75** | **76.0%** | `[65.2%, 84.2%]` | `[20, 19, 18]` | `100.0%` | `76.0%` | `0G / 18P` | `0` | `4.80°` | `126.7 → 84.3` (`25.8 / 95.0`) | — |
| **`uniform_1024`** *(reused v1)* | `1024 → 204` | **22 / 75** | **29.3%** | `[20.2%, 40.4%]` | `[5, 8, 9]` | `98.7%` | `29.7%` | `1G / 52P` | `0` | `10.48°` | `29.3 → 21.4` (`6.7 / 25.6`) | — |
| **`stride2_1024`** *(new v3)* | `1024 → 204` | **25 / 75** | **33.3%** | `[23.7%, 44.6%]` | `[8, 8, 9]` | `93.3%` | `35.7%` | `5G / 45P` | `5` *(same `5` eps)* | `8.55°` | `26.4 → 20.7` (`6.5 / 24.7`) | — |
| **`vlm_lod_h1_1024`** *(new v3, main)* | `1024 → 204` | **43 / 75** | **57.3%** | `[46.0%, 67.9%]` | `[15, 14, 14]` | **`100.0%`** | **`57.3%`** | **`0G / 32P`** | **`0`** | **`5.28°`** | **`95.7 → 44.9` (`24.5 / 65.0`)** | **`75/75` (`0` unlifted)** |
| *`lod_1024`* *(reused v1, Oracle ref)* | `1024 → 204` | **44 / 75** | **58.7%** | `[47.4%, 69.1%]` | `[16, 13, 15]` | `100.0%` | `58.7%` | `0G / 31P` | `0` | `6.91°` | `116.8 → 56.2` (`25.8 / 65.2`) | — |

*(Notes: Every successful episode across `dense`, `stride2_1024`, `vlm_lod_h1_1024`, and `lod_1024` completed in `5.0` steps; `uniform_1024` averaged `5.32`. First-closed-gripper yaw — available only for v3 arms because v1 logs omitted `raw_gripper_open` — equals Step-2 yaw at `5.28°` for `vlm_lod_h1_1024` and `8.55°` for `stride2_1024` (`5.6°` vs `9.5°` after excluding the 5 error trials). End-of-episode failed-trial XY distances — `59.6 mm` VLM, `78.4 mm` dense, `81.1 mm` uniform, `103.9 mm` stride2, `110.2 mm` oracle `lod_1024` — are recorded in `v3_stats_summary.json` but are not interpretable as placement precision because each arm fails on different episode subsets and undergoes 20 post-failure recovery steps.)*

### 2.2 Paired Hypothesis Tests (Exact $2^{nz}$ Sign-Flip Permutation over 25 Scene Clusters)

Pre-registered Holm-Bonferroni correction covers **only the 2 primary contrasts** (`vlm_lod_h1_1024` vs `stride2_1024` and `vlm_lod_h1_1024` vs `uniform_1024`); all other contrasts are descriptive references. Unclustered McNemar $p$-values are reported solely as secondary diagnostics and **ignore** the 25-scene × 3-rep clustering (hence smaller than the primary cluster $p$-values).

| Comparison | Role | Paired Delta | 25-Cluster Boot 95% CI | W / L | Exact Cluster $p$ ($2^{nz}$) | **Holm-adj $p$ (Exact)** | Unclustered McNemar $p$ *(ignores clustering)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`vlm_lod_h1_1024` vs `stride2_1024`** | **Primary** | **+24.0 pp** | **`[+5.3, +44.0] pp`** | **`25W / 7L`** | **`0.03661`** (`nz=18`) | **`0.03661`** | `0.00210` |
| **`vlm_lod_h1_1024` vs `uniform_1024`** | **Primary** | **+28.0 pp** | **`[+12.0, +44.0] pp`** | **`29W / 8L`** | **`0.00551`** (`nz=21`) | **`0.01101`** | `0.000753` |
| `vlm_lod_h1_1024` vs `lod_1024` *(Oracle ref)* | Descriptive | −1.3 pp | `[−20.0, +16.0] pp` | `12W / 13L` | `1.00000` | — | `1.000` |
| `vlm_lod_h1_1024` vs `dense` *(`4×` budget)* | Descriptive | −18.7 pp | `[−36.0, −1.3] pp` | `7W / 21L` | `0.07550` | — | `0.0125` |
| `stride2_1024` vs `uniform_1024` | Descriptive | +4.0 pp | `[−16.0, +24.0] pp` | `18W / 15L` | `0.80267` | — | `0.728` |
| `stride2_1024` vs `dense` | Descriptive | −42.7 pp | `[−64.0, −20.0] pp` | `5W / 37L` | `0.00220` | — | `4.43e-7` |
| `stride2_1024` vs `lod_1024` | Descriptive | −25.3 pp | `[−44.0, −5.3] pp` | `7W / 26L` | `0.02766` | — | `0.00132` |

*(100,000-draw Monte Carlo `+1` cluster p-values agree within `<0.0004`: `0.03626` for H1 and `0.00541` for H2, giving Holm `0.03626` and `0.01082`.)*

### 2.3 Forensic Analysis & Sensitivity of `stride2_1024`'s 5 Workspace-Floor Errors

All `5` `InvalidActionError` exceptions in `stride2_1024` (identical to its `5` unlifted grasp failures) occurred at Step 1 (grasp descent) because `stride2_1024` predicted target heights **`pred_z = 0.75067–0.75193 m`** (`3.1–4.3 mm` below the ring center and below RLBench's `~0.7525 m` workspace floor) on `(r0,ep0)`, `(r1,ep0)`, `(r2,ep0)` [var 15], `(r0,ep3)` [var 18], and `(r0,ep23)` [var 5]. Across all `300` rollouts of the other 4 arms, no Step-1 prediction dropped below `0.75254 m` (`0` errors; `vlm_lod_h1_1024` predicted `~0.754 m` and succeeded `3/3` on `ep=0`). While these are genuine policy failures under the untouched upstream evaluator, the sensitivity table below quantifies how Primary H1 depends on them:

| Sensitivity Variant (`vlm_lod_h1_1024` vs `stride2_1024`) | Pairs (`scenes / nz`) | W / L | Equal-Scene Δ *(Pooled Δ)* | Exact Cluster $p$ | Holm $p$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **As run (pre-registered; genuine policy failures retained)** | `75 (25 / 18)` | `25W / 7L` | **`+24.00 pp`** (`+24.00 pp`) | **`0.03661`** | **`0.03661`** |
| (a) Exclude the `5` mover-error pairs (`n=70`) | `70 (24 / 17)` | `22W / 7L` | `+22.22 pp` (`+21.43 pp`) | `0.05884` | `0.05884` |
| (b) Leave out scene `ep=0` only (`3` of the `5` errors) | `72 (24 / 17)` | `22W / 7L` | `+20.83 pp` (`+20.83 pp`) | `0.06670` | — |
| (c) Adversarial: credit all `5` errors as `stride2` successes | `75 (25 / 18)` | `22W / 9L` | `+17.33 pp` (`+17.33 pp`) | `0.11250` | `0.11250` |
| *Reference: Primary H2 (`vlm` vs `uniform`) on same `n=70` subset* | `70 (24 / 20)` | `27W / 8L` | `+27.78 pp` (`+27.14 pp`) | `0.00927` | **`0.01854`** |

The directional advantage over `stride2_1024` (`+17.3` to `+24.0 pp`) persists across every check, though cluster-level $p < 0.05$ for H1 relies on retaining those `5` genuine below-floor grasp failures (whereas H2 vs `uniform_1024` remains significant even on `n=70`).

---

## 3. Interleaved Model-Only `B=1, L=1` Latency, GFLOPs & Peak VRAM Benchmark

Measured via [`bench_h1_b1_l1.py`](file:///D:/scripts/771-plan1/experiments/E16_3dda_token_budget/bench_h1_b1_l1.py) (`NVIDIA GeForce RTX 4060 Laptop GPU`, PyTorch `2.4.1+cu118`, pretrained `diffuser_actor_peract.pth` — identical compute graph, tensor shapes, FLOPs, and VRAM to `step_10000.pth` — on `5` held-out **VAL** Step-0 scenes, `5` warmup rounds + **`50` interleaved cyclic-shift rounds per condition**, synchronized CUDA events, isolated Peak VRAM pass, exact `FlopCounterMode` over matmuls/convolutions with 1-step denoiser extrapolated ×100; raw data in [`results/h1_latency_flops_b1_l1.json`](file:///D:/scripts/771-plan1/experiments/E16_3dda_token_budget/results/h1_latency_flops_b1_l1.json)):

| Condition | Tokens (`H1 → FPS`) | CLIP (ms) *(see note)* | H1 Select (ms) *(precomp. boxes)* | VL+Grip+PE (ms) | Stock 5× FPS (ms) | **Encoder Total (ms, Med [IQR])** | 100-Step Diff (ms) | **Model E2E (ms, Med [IQR])** | **Total GFLOPs** | **Post-CLIP GFLOPs** | Peak VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`dense`** | `4096 → 819` | `20.6` | `0.0` | `5.7` | `135.5` | **`160.7`** `[14.6]` | `1753.8` | **`1911.4`** `[116.3]` | **`505.34`** | **`423.73`** | `429.0 MB` |
| **`uniform_1024`** | `1024 → 204` | `14.2` | `2.0` | `5.4` | `36.6` | **`58.5`** `[8.1]` (`−63.6%`) | `1626.0` | **`1660.3`** `[122.7]` (`−13.1%`) | **`139.35`** (`−72.4%`) | **`57.74`** (`−86.4%`) | `429.0 MB` |
| **`stride2_1024`** | `1024 → 204` | `14.1` | `0.8` | `5.3` | `35.8` | **`57.6`** `[11.0]` (`−64.2%`) | `1602.3` | **`1661.6`** `[97.2]` (`−13.1%`) | **`139.35`** (`−72.4%`) | **`57.74`** (`−86.4%`) | `429.0 MB` |
| **`vlm_lod_h1_1024`** | `1024 → 204` | `18.7` | `2.8` | `5.5` | `35.6` | **`60.0`** `[10.2]` (**`−62.7%` / `2.68×`**) | `1615.2` | **`1643.3`** `[92.5]` (**`−14.0%`**) | **`139.35`** (**`−72.4%`**) | **`57.74`** (**`−86.4%` / `7.34×`**) | `429.0 MB` |
| **`pre_vl_fps_1024`** | `1024 → 204` | `19.8` | **`364.0`** | `5.3` | `32.3` | **`424.9`** `[29.3]` (**`+164.5%` slower**) | `1639.2` | **`2049.5`** `[94.5]` (**`+7.2%` slower**) | `140.35` (`−72.2%`) | `58.75` (`−86.1%`) | `429.0 MB` |

**Benchmark Scope & Measurement Caveats (Disclosed Transparently):**
- **Model-Only Timing & Unmeasured VLM API Startup:** This benchmark measures **policy forward passes only** using precomputed boxes (`h1_select = 2.8 ms` excludes online rigid-tracker Python bookkeeping, initial 3D depth lifting, and the one-time Step-0 VLM 2D grounding API call, which was cached offline and never timed live). Because `5` successful steps save `~1.34 s` of model forward time (`5 × 268 ms`), an online Step-0 VLM API call lasting multiple seconds would offset episode-level wall-clock savings on short 5-step tasks (compute/FLOP savings are unaffected).
- **CLIP Timing Carry-Over Artifact (`14.1–20.6 ms`):** Every arm runs the identical `81.6032 GF` CLIP RN50 backbone prior to selection. Because `bench_h1_b1_l1.py` uses a fixed cyclic shift (`dense → uniform → stride2 → vlm → pre_vl_fps → dense`) advancing in lockstep with `round % 5`, 4/5 of directed predecessor edges stay fixed. Isolated `nvidia-smi` clock checks on the RTX 4060 confirmed laptop DVFS boost hysteresis: heavy `dense` boosts SM clocks to `~2535 MHz` (`14.1–14.3 ms` CLIP for immediate successors `uniform`/`stride2`), whereas launch-bound `204`-token rounds let clocks decay to `1245–1740 MHz` (`18.7–20.6 ms` for `vlm`/`pre_vl_fps`/`dense`). Thus all three fast `1024` arms tie on model E2E latency (`1643–1662 ms`, IQR `92–123 ms`), and this artifact slightly penalized `vlm_lod_h1_1024` rather than inflating its speedup.
- **Peak VRAM & E2E Scaling:** Peak allocated VRAM is identical (`429.0 MB`, no VRAM reduction) because model weights and CLIP RN50 activations dominate. The `14.0%` model-only E2E wall-clock reduction is smaller than the `72.4%` counted FLOP reduction because the 100-step eager-PyTorch DDPM loop (`~1.61–1.75 s`) is dominated by small-batch `B=1` overhead.

---

## 4. Descriptive Cross-Generation Synthesis (E16 v1 → v2 → v3) & Limitations

| Generation | Hook & FPS | Perception | Best Compressed Arm (`1024→204` or `204`) | Strongest Matched Baseline | Primary Paired Delta & Holm $p$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **E16 v1** | `H1` (`1024→204`, stock 5× FPS) | Simulator Oracle GT boxes | `lod_1024`: **`58.7%`** (`44/75`) | `uniform_1024`: `29.3%` (`22/75`) | `+29.3 pp` ($p_{\text{holm}} = 0.00988$) |
| **E16 v2** | `H2` (`4096→204`, `bypass_fps=True`) | **Zero-Oracle VLM** | `vlm_lod_fixed_204`: `50.7%` (`38/75`) | `feat_fps_204`: `49.3%` (`37/75`) | `+1.3 pp` ($p_{\text{holm}} = 1.000$, null) |
| **E16 v3** | **`H1` (`1024→204`, stock 5× FPS)** | **Zero-Oracle VLM** | **`vlm_lod_h1_1024`: `57.3%` (`43/75`)** | **`stride2_1024`: `33.3%` (`25/75`)** / **`uniform_1024`: `29.3%` (`22/75`)** | **`+24.0 pp` ($p_{\text{holm}} = 0.03661$)** / **`+28.0 pp` ($p_{\text{holm}} = 0.01101$)** |

**Descriptive Cross-Generation Note (Confounded, Non-Significant):** Numerically, v3 Hook H1 `vlm_lod_h1_1024` (`57.3%`) finished `+6.7 pp` above v2 Hook H2 `vlm_lod_fixed_204` (`50.7%`) while avoiding v2's `step=0` validation shock (`1.34` vs `6.19–9.82`), but the paired 25-cluster difference is **not statistically significant** (`19W / 14L`, 95% CI `[−9.3, +24.0] pp`, exact cluster $p = 0.54059$) and varies hook placement, token budget (`1024→204` vs `4096→204`), FPS bypass, and selection rules simultaneously. Treat v2 vs v3 strictly as descriptive context; the causal claim rests solely on the single-variable Hook H1 comparisons within Section 2.

**Transparent Limitations & Provenance Disclosures:**
1. **Single Training Seed & 25 Held-Out Scenes:** Each arm reflects one `10,000`-step training run (`seed=0`) evaluated over `3` repeats of `25` held-out test scenes; training-run variance is not quantified, and H1 cluster significance (`p=0.0366`) is sensitive to `stride2_1024`'s `5` below-floor grasp errors (Section 2.3).
2. **Inherited Stage 2 VLM Cache Disclosure:** `vlm_lod_h1_1024` reuses the exact frozen `vlm_grounding_cache.json` (`b7c7f0e9e1adc725f3a2a887a7e45be50d42c12bf11d16e8487686c2dcd582e4`) generated in v2 Stage 2. As disclosed in [`V2_FINAL_RESULTS.md`](file:///D:/scripts/771-plan1/experiments/E16_3dda_token_budget/V2_FINAL_RESULTS.md#L136), Stage 2 grouped anonymous blind-ID scenes 7 per VLM prompt (`14` of `20` prompts contained both unlabeled train and test Step-0 RGB images in the same VLM context window; zero oracle boxes, split labels, actions, or rewards ever entered any prompt).
3. **Hardware & Runtime Stack Parity:** Both new v3 arms and all 3 reused v1 Hook H1 comparators (`dense`, `uniform_1024`, `lod_1024`) were trained on **Colab NVIDIA L4 (24 GB)** with matched documented hyperparameters and evaluated on the same local **RTX 4060 Laptop GPU** WSL environment. Colab upgraded its runtime stack to CUDA `13.0` / Python `3.13` between v1 and v3; pre-launch local WSL parity checks confirmed `dense` and `uniform_1024` `step=0 val_loss` reproduced v1 within `<1%` (`0.13%` and `0.98%`).
4. **Train vs Eval Precision Asymmetry:** Same as stock 3DDA and v1/v2 (`bf16` autocast during training vs `fp32` during closed-loop RLBench evaluation).
5. **Tracker Scope:** Online rigid ring tracking (`0.10 m` proximity latch) has no mid-episode VLM re-grounding; all `75 / 75` held-out test episodes latched and achieved ring lift (`≥4 cm`), though ground-truth grasp contact at the exact latch frame was not separately audited.
