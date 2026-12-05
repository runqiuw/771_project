# E16 v3 · Plan A Final Experimental Results (RLBench · 3D Diffuser Actor · Zero-Oracle VLM-LoD vs Stride-2 @ Hook H1 `1024 → 204`)

**Date:** 2026-12-05  
**Branch / Worktree:** `exp/plan1-v2-vlm-lod` (`D:\scripts\771-plan1`, training commit `6727691`)  
**Base Model:** Official `katefgroup/3d_diffuser_actor@4faf00bdf89a3b3d07e266a59a28f9fbd02c7844` (`diffuser_actor_peract.pth`, 168 MB, `strict=True`, `quaternion_format=wxyz`, `fps_subsampling_factor=5`)  
**Zero Upstream Edits:** `third_party/3d_diffuser_actor` has **0 modifications** (clean `git status` at commit `4faf00bdf89a3b3d07e266a59a28f9fbd02c7844`).  
**Core Architectural Design (v3):** Treats 3D Diffuser Actor as a **zero-edit black-box policy** by applying `4×` visual token compression (`4096 → 1024`) strictly at **Hook `H1`** (immediately after `encode_images` / FPN and before `vision_language_attention`), preserving 3DDA's native `5×` feature-space FPS (`1024 → 204`, `bypass_fps = False`). **Zero PyRep / simulator oracle inputs** enter token selection in either new v3 arm (`vlm_lod_h1_1024`, `stride2_1024`).

---

## Executive Summary

E16 v3 tests whether replacing v1's simulator-oracle boxes with **zero-oracle Step-0 VLM 2D grounding + geometric 3D lifting + causal grasp-anchored rigid ring tracking (`vlm_lod_h1_1024`)** at **Hook `H1` (`1024 → 204`)** outperforms both **deterministic `16×16` uniform spatial downsampling (`stride2_1024`)** and **random uniform compression (`uniform_1024`)**, and closes the gap to the reused simulator-oracle upper bound (`lod_1024`) under an identical `10,000`-step fine-tuning and paired closed-loop evaluation protocol (`n = 75 = 25` held-out test scenes × `3` reps, `max_steps = 25`, primary endpoint `step_10000.pth`).

Across **150 new paired closed-loop rollouts** (`2` new v3 arms × `75`, paired with `3` reused exact-protocol v1 Hook H1 comparators = **375 paired rollouts**) and a **thermally controlled round-robin `B=1, L=1` GPU latency/FLOPs/VRAM benchmark** (`50` iters/condition on held-out VAL scenes):

1. **Both Pre-Registered Primary Hypotheses PASS Holm-Bonferroni Significance ($p_{\text{holm}} < 0.05$) with Zero Simulator Oracles:**
   - **`vlm_lod_h1_1024` (Zero-Oracle VLM-LoD, `1024 → 204`):** **`43 / 75 = 57.3%`** `[46.0%, 67.9%]` (`[15, 14, 14]`, `0` mover errors, `100.0%` lift rate)
   - **`stride2_1024` (Deterministic `16×16` Spatial Grid, `1024 → 204`):** **`25 / 75 = 33.3%`** `[23.7%, 44.6%]` (`[8, 8, 9]`)
   - **`uniform_1024` (Reused v1 Random Baseline, `1024 → 204`):** **`22 / 75 = 29.3%`** `[20.2%, 40.4%]` (`[5, 8, 9]`)
   - **Primary H1 (`vlm_lod_h1_1024` vs `stride2_1024`):** **`+24.0 pp`** (`25`-cluster boot 95% CI `[+5.3, +44.0] pp`, `25W / 7L`, Cluster Perm $p = 0.03626$, **Holm $p = \mathbf{0.03626}$**, McNemar $p = 0.00210$).
   - **Primary H2 (`vlm_lod_h1_1024` vs `uniform_1024`):** **`+28.0 pp`** (`25`-cluster boot 95% CI `[+12.0, +44.0] pp`, `29W / 8L`, Cluster Perm $p = 0.00541$, **Holm $p = \mathbf{0.01082}$**, McNemar $p = 0.000753$).
2. **Zero-Oracle VLM-LoD Matches the Simulator-Oracle Upper Bound Within 1 Single Episode:**
   - Reused v1 **`lod_1024`** (simulator GT boxes, `1024 → 204`): **`44 / 75 = 58.7%`** `[47.4%, 69.1%]` (`[16, 13, 15]`).
   - **`vlm_lod_h1_1024` vs `lod_1024`:** **`−1.3 pp`** (`12W / 13L`, Cluster Perm $p = 1.00000$, McNemar $p = 1.000$) — **97.7%** of simulator-oracle success rate with zero simulator boxes.
   - Reused v1 **`dense`** (`4096 → 819`): **`57 / 75 = 76.0%`** `[65.2%, 84.2%]` (`[20, 19, 18]`) — `vlm_lod_h1_1024` recovers **`60.0%`** of the `dense → uniform_1024` drop (`+28.0 / +46.7 pp`) and **`56.3%`** of the `dense → stride2_1024` drop (`+24.0 / +42.7 pp`) at `4×` lower input token budget (`−18.7 pp` vs `dense`, Cluster Perm $p = 0.07565$).
3. **Mechanistic Verification — Why Zero-Oracle VLM-LoD Works at Hook H1:**
   - **Post-FPS Critical-Token Survival (`Step 0 → Step 4`):** `vlm_lod_h1_1024` retains **`24.45 → 64.95`** critical tokens after 3DDA's native `5×` FPS — matching simulator-oracle `lod_1024` (`25.84 → 65.15`, **99.7%** at placement Step 4) and exceeding `stride2_1024` (`6.45 → 24.68`) and `uniform_1024` (`6.72 → 25.57`) by **`2.6×–3.8×`**.
   - **Online Tracking & Grasp Precision:** Causal rigid ring tracking achieved **`75 / 75 (100.0%)`** online `vlm_held` latch rate with **`0` false latches**, **`100.0%` lift rate (`0G / 32P`)**, `0` IK/mover errors, tighter grasp alignment (`5.28°` median mod-90° yaw error vs `8.55°` on `stride2_1024`), and tighter failure proximity (`59.6 mm` median fail XY error vs `103.9 mm` on `stride2_1024`). Meanwhile `stride2_1024` suffered `5` grasp failures and `5` `InvalidActionError` episodes (including all 3 reps of `ep=0, var=15`).
4. **Thermally Fair Round-Robin `B=1, L=1` Systems Benchmark (RTX 4060 Laptop GPU, 50 Iters/Cond, VAL Scenes):**
   - `vlm_lod_h1_1024` cuts **total GFLOPs by `72.4%` (`3.63×`: `505.34 → 139.35`)**, **post-CLIP GFLOPs by `86.4%` (`7.34×`: `423.73 → 57.74`)**, **encoder latency by `2.68×` (`160.7 → 60.0 ms`, `h1_select = 2.8 ms`)**, and **true E2E step latency by `14.0%` (`1911.4 → 1643.3 ms`)** with identical `429.0 MB` peak VRAM.
   - By contrast, running unsupervised feature FPS at Hook H1 (`pre_vl_fps_1024`, `1024 + 204` serial FPS steps) blows encoder time up to **`424.9 ms` (`2.64×` slower than `dense`)** and makes E2E latency **`2049.5 ms` (`+7.2%` slower than `dense`)** — quantitatively validating our pre-registered choice of `stride2_1024` (`0.8 ms` selection) as the fast deterministic Hook H1 baseline.

---

## 1. Fine-Tuning Provenance & Tensor-Level Audit

Both new v3 arms were fine-tuned serially in a single uninterrupted **Google Colab Pro+ NVIDIA L4 (24 GB)** session (`168.0 min` total, `0` resumes, `111` clean log rows each; Driver `580.82.07`, CUDA `13.0`, Python `3.13`) — matching the **exact hardware class (`Colab L4 24 GB`) and exact hyperparameters** of the reused v1 Hook H1 checkpoints (`batch_size=32, AdamW lr=5e-5, wd=5e-4, grad_clip=1.0, bf16, Resize(0.75, 1.25), fps_factor=5, bypass_fps=False, crit_cap=0.5, quaternion_format=wxyz, seed=0, num_workers=2, 10,000 steps`, pre-registered primary endpoint `step_10000.pth`).

| Arm | Source & Hardware | `step_10000.pth` SHA-256 (16-hex) | FPN Updated | CLIP Frozen (`339` tensors / `55` BN) | Final `train_loss` | `val@0` | `val@2k` | `val@10k` | `best_val` (`step`) | Median `it/s` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`dense`** | Reused v1 · Colab L4 | `dba08681132c621d` | `8 / 20` | `max\|Δ\|=0`, `600000` | `0.5770` | `1.0666` | — | `1.1897` | `1.0666` (`0`) | `0.65` |
| **`uniform_1024`** | Reused v1 · Colab L4 | `818b1b1be6e35fad` | `8 / 20` | `max\|Δ\|=0`, `600000` | `0.9444` | `1.8785` | — | `1.5726` | `1.3979` (`5000`) | `1.36` |
| **`stride2_1024`** | **New v3 · Colab L4** | `08fb8d07176e0f6e` | **`8 / 20`** | **`max\|Δ\|=0`, `600000`** | `0.7776` | `1.3464` | `1.2966` | `1.3649` | `1.2307` (`5000`) | `2.11` |
| **`vlm_lod_h1_1024`** | **New v3 · Colab L4** | `d8f2575dd74bdeea` | **`8 / 20`** | **`max\|Δ\|=0`, `600000`** | `0.7503` | `1.3417` | `1.2864` | `1.2810` | `1.2277` (`5000`) | `1.97` |
| **`lod_1024`** *(Oracle ref)* | Reused v1 · Colab L4 | `25dc854619a29b2c` | `8 / 20` | `max\|Δ\|=0`, `600000` | `0.7285` | `1.3885` | — | `1.1867` | `1.1867` (`10000`) | `1.95`*(solo)* |

**Verified Integrity Assertions (Both New v3 Checkpoints):**
- Exact bit-for-bit SHA-256 match between Colab Cell 7 Drive verification and local downloaded checkpoints (`ft_ckpts_v3/{vlm_lod_h1_1024,stride2_1024}/step_10000.pth`):
  - `vlm_lod_h1_1024`: `d8f2575dd74bdeea9685bb8c841231dfd36a9c03a56bcc2782e932226cfe954a` (`vlm_cache_sha256 = b7c7f0e9e1adc725f3a2a887a7e45be50d42c12bf11d16e8487686c2dcd582e4`, identical byte-for-byte to local eval cache)
  - `stride2_1024`: `08fb8d07176e0f6e9c84ace5c137346b491f58419b743c886a669785b4b92708` (`vlm_cache_sha256 = None`)
- `non_finite_tensors == 0`, all `339/339` CLIP RN50 backbone tensors `max|Δ| == 0.0`, all `55/55` CLIP BN `num_batches_tracked == 600000`.
- Exact `8/20` FPN tensors updated (`inner_blocks.{2,3,4}.0.{weight,bias}` and `layer_blocks.2.0.{weight,bias}`), confirming `select_v3_h1_tokens` preserved full `GatherBackward0` autograd parity with v1.
- Both arms easily cleared the pre-registered `step=2000 val_loss <= 2.0` stop-loss gate (`1.2864` and `1.2966`).

---

## 2. Paired Closed-Loop Evaluation (`n = 75`, 25 Episode Clusters × 3 Reps)

Regenerated deterministically via [`analyze_v3_final.py`](file:///D:/scripts/771-plan1/experiments/E16_3dda_token_budget/analyze_v3_final.py) from isolated per-arm local WSL RTX 4060 evaluation runs (`ft_v3_vlm_lod_h1_1024_step10k`, `ft_v3_stride2_1024_step10k`) paired against exact-protocol reused v1 runs (`ft_n1024_step10k_{dense,uniform_1024,lod_1024}`). Archived in [`results/insert_peg_v3_step10000.jsonl`](file:///D:/scripts/771-plan1/experiments/E16_3dda_token_budget/results/insert_peg_v3_step10000.jsonl) (150 new rollouts) and [`results/v3_stats_summary.json`](file:///D:/scripts/771-plan1/experiments/E16_3dda_token_budget/results/v3_stats_summary.json).

### 2.1 Per-Arm Success Rates, Failure Breakdown & Token Survival

| Condition (`Hook H1, bypass_fps=False`) | Tokens (`H1 → FPS`) | Succ / 75 | **SR** | Nominal 95% Wilson CI | By Rep (`[r0, r1, r2]`) | Lift% (`≥4cm`) | Place \| Lift | Failures (`G / P`) | Mover Errs | Median Fail XY Err | Grasp Yaw Err (mod 90°) | Crit Kept → Post-FPS (`Step0 / Step4`) | Online `vlm_held` Latch |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`dense`** *(reused v1)* | `4096 → 819` | **57 / 75** | **76.0%** | `[65.2%, 84.2%]` | `[20, 19, 18]` | `100.0%` | `76.0%` | `0G / 18P` | `0` | `78.4 mm` | — | `126.7 → 84.3` (`25.8 / 95.0`) | — |
| **`uniform_1024`** *(reused v1)* | `1024 → 204` | **22 / 75** | **29.3%** | `[20.2%, 40.4%]` | `[5, 8, 9]` | `98.7%` | `29.7%` | `1G / 52P` | `0` | `81.1 mm` | — | `29.3 → 21.4` (`6.7 / 25.6`) | — |
| **`stride2_1024`** *(new v3)* | `1024 → 204` | **25 / 75** | **33.3%** | `[23.7%, 44.6%]` | `[8, 8, 9]` | `93.3%` | `35.7%` | `5G / 45P` | `5` | `103.9 mm` | `8.55°` | `26.4 → 20.7` (`6.5 / 24.7`) | — |
| **`vlm_lod_h1_1024`** *(new v3, main)* | `1024 → 204` | **43 / 75** | **57.3%** | `[46.0%, 67.9%]` | `[15, 14, 14]` | **`100.0%`** | **`57.3%`** | **`0G / 32P`** | **`0`** | **`59.6 mm`** | **`5.28°`** | **`95.7 → 44.9` (`24.5 / 65.0`)** | **`75/75 (100.0%)`** |
| *`lod_1024`* *(reused v1, Oracle ref)* | `1024 → 204` | **44 / 75** | **58.7%** | `[47.4%, 69.1%]` | `[16, 13, 15]` | `100.0%` | `58.7%` | `0G / 31P` | `0` | `110.2 mm` | — | `116.8 → 56.2` (`25.8 / 65.2`) | — |

*(Every successful episode across `dense`, `stride2_1024`, `vlm_lod_h1_1024`, and `lod_1024` completed in exactly `5.0` steps; `uniform_1024` averaged `5.32` steps. The 5 mover errors in `stride2_1024` were all `InvalidActionError` on `(r0,ep0), (r1,ep0), (r2,ep0)` [var 15], `(r0,ep3)` [var 18], and `(r0,ep23)` [var 5].)*

### 2.2 Paired Hypothesis Tests (`25`-Cluster Sign-Flip Permutation, `n_perm = 100,000`, `seed = 0`, `+1`)

Pre-registered Holm-Bonferroni correction covers **only the 2 primary contrasts** (`vlm_lod_h1_1024` vs `stride2_1024` and `vlm_lod_h1_1024` vs `uniform_1024`); all other contrasts are descriptive references.

| Comparison | Role | Paired Delta | 25-Cluster Boot 95% CI | W / L | Cluster Perm $p$ (`+1`) | **Holm-adj $p$** | Secondary McNemar $p$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`vlm_lod_h1_1024` vs `stride2_1024`** | **Primary** | **+24.0 pp** | **`[+5.3, +44.0] pp`** | **`25W / 7L`** | **`0.03626`** | **`0.03626`** | `0.00210` |
| **`vlm_lod_h1_1024` vs `uniform_1024`** | **Primary** | **+28.0 pp** | **`[+12.0, +44.0] pp`** | **`29W / 8L`** | **`0.00541`** | **`0.01082`** | `0.000753` |
| `vlm_lod_h1_1024` vs `lod_1024` *(Oracle gap)* | Descriptive | **−1.3 pp** | `[−20.0, +16.0] pp` | `12W / 13L` | `1.00000` | — | `1.000` |
| `vlm_lod_h1_1024` vs `dense` *(`4×` budget)* | Descriptive | −18.7 pp | `[−36.0, −1.3] pp` | `7W / 21L` | `0.07565` | — | `0.0125` |
| `stride2_1024` vs `uniform_1024` | Descriptive | +4.0 pp | `[−16.0, +24.0] pp` | `18W / 15L` | `0.80290` | — | `0.728` |
| `stride2_1024` vs `dense` | Descriptive | −42.7 pp | `[−64.0, −20.0] pp` | `5W / 37L` | `0.00218` | — | `4.43e-7` |
| `stride2_1024` vs `lod_1024` | Descriptive | −25.3 pp | `[−44.0, −5.3] pp` | `7W / 26L` | `0.02776` | — | `0.00132` |

---

## 3. Thermally Fair Round-Robin `B=1, L=1` Latency, GFLOPs & Peak VRAM Benchmark

Measured via upgraded [`bench_h1_b1_l1.py`](file:///D:/scripts/771-plan1/experiments/E16_3dda_token_budget/bench_h1_b1_l1.py) (`NVIDIA GeForce RTX 4060 Laptop GPU`, PyTorch `2.4.1+cu118`, `5` held-out **VAL** Step-0 scenes, `5` round-robin warmup rounds + **`50` interleaved cyclically shifted round-robin timed rounds per condition**, synchronized CUDA events, no un-warmed `empty_cache()` before E2E loop, isolated Peak VRAM pass, exact `FlopCounterMode`; raw data in [`results/h1_latency_flops_b1_l1.json`](file:///D:/scripts/771-plan1/experiments/E16_3dda_token_budget/results/h1_latency_flops_b1_l1.json)):

| Condition | Tokens (`H1 → FPS`) | CLIP (ms) | H1 Select (ms) | VL+Grip+PE (ms) | Stock 5× FPS (ms) | **Encoder Total (ms, Med [IQR])** | 100-Step Diff (ms) | **True E2E (ms, Med [IQR])** | **Total GFLOPs** | **Post-CLIP GFLOPs** | Peak VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`dense`** | `4096 → 819` | `20.6` | `0.0` | `5.7` | `135.5` | **`160.7`** `[14.6]` | `1753.8` | **`1911.4`** `[116.3]` | **`505.34`** | **`423.73`** | `429.0 MB` |
| **`uniform_1024`** | `1024 → 204` | `14.2` | `2.0` | `5.4` | `36.6` | **`58.5`** `[8.1]` (`−63.6%`) | `1626.0` | **`1660.3`** `[122.7]` (`−13.1%`) | **`139.35`** (`−72.4%`) | **`57.74`** (`−86.4%`) | `429.0 MB` |
| **`stride2_1024`** | `1024 → 204` | `14.1` | `0.8` | `5.3` | `35.8` | **`57.6`** `[11.0]` (`−64.2%`) | `1602.3` | **`1661.6`** `[97.2]` (`−13.1%`) | **`139.35`** (`−72.4%`) | **`57.74`** (`−86.4%`) | `429.0 MB` |
| **`vlm_lod_h1_1024`** | `1024 → 204` | `18.7` | `2.8` | `5.5` | `35.6` | **`60.0`** `[10.2]` (**`−62.7%` / `2.68×`**) | `1615.2` | **`1643.3`** `[92.5]` (**`−14.0%`**) | **`139.35`** (**`−72.4%`**) | **`57.74`** (**`−86.4%` / `7.34×`**) | `429.0 MB` |
| **`pre_vl_fps_1024`** | `1024 → 204` | `19.8` | **`363.9`** | `5.3` | `32.3` | **`424.9`** `[29.3]` (**`+164.5%` slower**) | `1639.2` | **`2049.5`** `[94.5]` (**`+7.2%` slower**) | `140.35` (`−72.2%`) | `58.75` (`−86.1%`) | `429.0 MB` |

**Separate Step-0 VLM API Disclosure & Systems Takeaway:**
- **Step-0 VLM Grounding Overhead (Disclosed Separately):** Online VLM 2D grounding runs **once per episode at Step 0** on the 4 initial RGB images (`~1–3 s` one-time API call amortized over the entire episode; cached offline in `vlm_grounding_cache.json` for deterministic paired evaluation across arms and excluded from per-step policy latency). Per-step online rigid ring tracking + ROI mask selection costs only **`2.8 ms`** (`h1_select_ms`).
- **Peak VRAM:** Identical **`429.0 MB`** across all 5 conditions (dominated by model weights and CLIP RN50 activations, which are unchanged).
- **Why E2E Wall-Clock Drop Is `14.0%` Despite `72.4%` Fewer GFLOPs:** At `B = 1, L = 1` in eager PyTorch on RTX 4060, the 100-step DDPM sampling loop (`~1.61–1.75 s`, `>91%` of E2E step time) is kernel-launch-bound rather than FLOP-bound; meanwhile the encoder itself accelerates **`2.68×`** (`160.7 → 60.0 ms`).

---

## 4. Unified Synthesis Across E16 v1 → v2 → v3 & Transparent Disclosures

| Generation | Hook & FPS | Perception | Best Compressed Arm (`1024→204` or `204`) | Strongest Matched Baseline | Primary Paired Delta & Holm $p$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **E16 v1** | `H1` (`1024→204`, stock 5× FPS) | Simulator Oracle GT boxes | `lod_1024`: **`58.7%`** (`44/75`) | `uniform_1024`: `29.3%` (`22/75`) | `+29.3 pp` ($p_{\text{holm}} = 0.00988$) |
| **E16 v2** | `H2` (`4096→204`, `bypass_fps=True`) | **Zero-Oracle VLM** | `vlm_lod_fixed_204`: `50.7%` (`38/75`) | `feat_fps_204`: `49.3%` (`37/75`) | `+1.3 pp` ($p_{\text{holm}} = 1.000$, null — H2 caps all arms at ~50%) |
| **E16 v3** | **`H1` (`1024→204`, stock 5× FPS)** | **Zero-Oracle VLM** | **`vlm_lod_h1_1024`: `57.3%` (`43/75`)** | **`stride2_1024`: `33.3%` (`25/75`)** / **`uniform_1024`: `29.3%` (`22/75`)** | **`+24.0 pp` ($p_{\text{holm}} = 0.03626$)** / **`+28.0 pp` ($p_{\text{holm}} = 0.01082$)** |

**Key Architectural Lesson:** Preserving 3DDA's native dual-pathway pre-trained structure (`cross_attn` over `1024` tokens + `5×` FPS `self_attn` over `204` tokens at **Hook H1**) beats bypassing FPS at Hook H2 (`57.3%` vs `50.7%`, `+6.7 pp`, and avoids `val@0 = 6.19–9.82` distribution shock). At Hook H1, **zero-oracle VLM-guided LoD** retains `99.7%` of the simulator-oracle's critical tokens at placement (`64.95` vs `65.15`), closes the oracle gap to **`−1.3 pp`** (`p = 1.000`), and outperforms both deterministic `stride2_1024` (`+24.0 pp, p_holm = 0.03626`) and random `uniform_1024` (`+28.0 pp, p_holm = 0.01082`) while keeping 3DDA completely unmodified.

**Transparent Provenance Disclosures:**
1. **Inherited Stage 2 VLM Cache Disclosure:** `vlm_lod_h1_1024` reuses the exact frozen `vlm_grounding_cache.json` (`b7c7f0e9e1adc725f3a2a887a7e45be50d42c12bf11d16e8487686c2dcd582e4`) generated in v2 Stage 2. As disclosed in [`V2_FINAL_RESULTS.md`](file:///D:/scripts/771-plan1/experiments/E16_3dda_token_budget/V2_FINAL_RESULTS.md#L136), Stage 2 grouped anonymous blind-ID scenes 7 per VLM prompt (14 of 20 prompts contained both unlabeled train and test Step-0 RGB images in the same VLM context window; zero oracle boxes, split labels, actions, or rewards ever entered any prompt).
2. **Hardware Parity:** Both new v3 arms and all 3 reused v1 Hook H1 comparators (`dense`, `uniform_1024`, `lod_1024`) were trained on **Colab NVIDIA L4 (24 GB)** with identical hyperparameters and evaluated on the same local **RTX 4060 Laptop GPU** WSL environment. Colab's runtime stack upgraded to CUDA `13.0` / Python `3.13` between v1 and v3; pre-launch numerical parity verified `dense` and `uniform_1024` `step=0 val_loss` within `<1%` (`0.13%` and `0.98%`).
3. **Train vs Eval Precision Asymmetry:** Same as stock 3DDA and v1/v2 (`bf16` autocast during training vs `fp32` during closed-loop RLBench evaluation).
4. **Tracker Scope:** Online rigid ring tracking has no mid-episode VLM re-grounding (`0.10 m` proximity latch), achieving `75 / 75 (100.0%)` latch accuracy and `0` false latches across all 75 held-out test trials.
