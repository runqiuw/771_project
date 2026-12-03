# E16 · Plan 1 Final Experimental Results (RLBench · 3D Diffuser Actor · Two Precision Tasks)

**Date:** 2026-12-01  
**Branch / Worktree:** `exp/plan1-rlbench-3dda` (`D:\scripts\771-plan1`)  
**Base Model:** Official `katefgroup/3d_diffuser_actor@4faf00bdf89a3b3d07e266a59a28f9fbd02c7844` (`diffuser_actor_peract.pth`, 168 MB, `strict=True`, `quaternion_format=wxyz`, `fps_subsampling_factor=5`)  
**Minimal Diff:** Single `gather` hook in `token_budget.py` right after `context_feats = rearrange(rgb_feats_pyramid[0])` and `context = pcd_pyramid[0]`; `third_party/3d_diffuser_actor` unmodified (0 edits).  
**Oracle-ROI Boundary Disclosure:** Both `lod_*` and `lodctrl_*` use simulator ground-truth oriented bounding boxes (`regions.InsertPeg()` and `regions.ShapeSorter()`). Accordingly, these results measure the **fixed-budget token-allocation upper bound with known critical regions**, not a learned or perception-derived ROI detector.  
**Statistical Protocol (`analyze_plan1_final.py`, regenerated directly from committed `results/*.jsonl`):** Strict assertion of zero duplicate `(cond, rep, ep)` keys and identical episode/variation pairing across arms. Primary hypothesis test: two-sided **25-episode clustered sign-flip permutation test** (`n_perm = 100,000`, `seed = 0`, `+1` finite-sample correction), flipping all repetitions of an episode together, with **Holm-Bonferroni adjustment** across the two declared primary contrasts (`LoD vs Uniform`, `LoD vs LoD-ctrl`) per endpoint. Paired difference 95% CIs use 25-episode cluster bootstrap (`n_boot = 20,000`, `seed = 0`). Exact two-sided McNemar $p$ is reported as a secondary sensitivity check (treats repetitions as independent); arm-level 95% Wilson CIs are nominal.

---

## Part I — Task 1: `insert_onto_square_peg` (Fine-Tuned + Frozen, 900 Paired Rollouts)

**Fine-Tuning Protocol (Colab L4 24 GB, `SERIAL_HEAVY_PAIR=True`, identical hyperparameters across all 4 conditions):** 100 PerAct training demos (499 keyframes, 256² + exact `regions.InsertPeg()` world ROI boxes), 25 val demos (125 keyframes), `batch_size=32`, `lr=5e-5`, `bf16`, `10,000` optimizer steps, frozen CLIP ResNet-50 backbone (`encoder.backbone.bn1.num_batches_tracked == 600000` verified).  
**Evaluation Protocol (Local WSL `~/e16/env`, RTX 4060 Laptop GPU, 0 Colab credits):** 25 held-out test episodes × 3 paired repetitions = **75 paired rollouts per condition**. Primary endpoint is the locked equal-budget `step_10000.pth` (`results/insert_peg_ft_step10000.jsonl`); frozen official weights (`results/insert_peg_frozen.jsonl`) and lowest-val-loss `best.pth` (`results/insert_peg_ft_best.jsonl`) are reported alongside (**900 total rollouts**).

### 1.1 Primary Endpoint — Fine-Tuned `step_10000.pth` ($N^* = 1024$, `n = 75`, 25 clusters)

| Condition | Budget (`pre → post FPS`) | Final `val_loss` | Succ / 75 | SR | Nominal 95% Wilson CI | By Rep (`[r0, r1, r2]`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`dense`** (full visual field) | `4096 → 819` | `1.1897` | **57 / 75** | **76.0%** | `[65.2%, 84.2%]` | `[20, 19, 18]` |
| **`lod_1024`** (critical-region LoD) | `1024 → 204` | `1.1867` | **44 / 75** | **58.7%** | `[47.4%, 69.1%]` | `[16, 13, 15]` |
| **`uniform_1024`** (uniform truncation) | `1024 → 204` | `1.5726` | **22 / 75** | **29.3%** | `[20.2%, 40.4%]` | `[5, 8, 9]` |
| **`lodctrl_1024`** (P0-1 equal-quota non-critical) | `1024 → 204` | `1.6541` | **14 / 75** | **18.7%** | `[11.5%, 28.9%]` | `[3, 7, 4]` |

| Comparison | Role | Paired Delta | Cluster Boot 95% CI | W / L | Primary Cluster Perm $p$ (`+1`) | Holm-adj $p$ | Secondary McNemar $p$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`lod_1024` vs `uniform_1024`** | Primary | **+29.3 pp** | `[+10.7, +48.0] pp` | `31W / 9L` | **`0.00988`** | **`0.00988`** | `0.000680` |
| **`lod_1024` vs `lodctrl_1024`** | Primary | **+40.0 pp** | `[+24.0, +56.0] pp` | `33W / 3L` | **`0.00012`** | **`0.00024`** | `2.27e-07` |
| `lod_1024` vs `dense` (4× budget) | Descriptive | −17.3 pp | `[−38.7, +5.3] pp` | `11W / 24L` | `0.17910` | — | `0.0410` |
| `lodctrl_1024` vs `uniform_1024` | Descriptive | −10.7 pp | `[−22.7, +0.0] pp` | `5W / 13L` | `0.13468` | — | `0.0963` |

### 1.2 Full 4×75 Diagnostics — Frozen Official & Fine-Tuned `best.pth`

#### A. Frozen Official Weights (`diffuser_actor_peract.pth`, `results/insert_peg_frozen.jsonl`, `n = 75`)

| Condition | Succ / 75 | SR | Nominal 95% Wilson CI | By Rep |
| :--- | :---: | :---: | :---: | :---: |
| **`dense`** | **52 / 75** | **69.3%** | `[58.2%, 78.6%]` | `[17, 18, 17]` |
| **`lod_1024`** | **37 / 75** | **49.3%** | `[38.3%, 60.4%]` | `[14, 11, 12]` |
| **`uniform_1024`** | **14 / 75** | **18.7%** | `[11.5%, 28.9%]` | `[3, 4, 7]` |
| **`lodctrl_1024`** (P0-1 equal-quota) | **13 / 75** | **17.3%** | `[10.4%, 27.4%]` | `[6, 4, 3]` |

- **`lod_1024` vs `uniform_1024`** (Primary): **+30.7 pp** (`[+13.3, +46.7] pp`, `28W / 5L`, Cluster $p = \mathbf{0.00397}$, Holm $p = \mathbf{0.00397}$, McNemar $p = 6.62\times 10^{-5}$).
- **`lod_1024` vs `lodctrl_1024`** (Primary): **+32.0 pp** (`[+16.0, +49.3] pp`, `30W / 6L`, Cluster $p = \mathbf{0.00185}$, Holm $p = \mathbf{0.00370}$, McNemar $p = 6.96\times 10^{-5}$).
- `lod_1024` vs `dense` (Descriptive): −20.0 pp (`[−38.7, +0.0] pp`, `10W / 25L`, Cluster $p = 0.0751$, McNemar $p = 0.0167$).
- `lodctrl_1024` vs `uniform_1024` (Descriptive): −1.3 pp (`[−14.7, +12.0] pp`, `11W / 12L`, Cluster $p = 1.0$, McNemar $p = 1.0$).

#### B. Fine-Tuned Lowest Val-Loss Diagnostic (`best.pth`, `results/insert_peg_ft_best.jsonl`, `n = 75`)

| Condition | Succ / 75 | SR | Nominal 95% Wilson CI | By Rep |
| :--- | :---: | :---: | :---: | :---: |
| **`dense`** | **50 / 75** | **66.7%** | `[55.4%, 76.3%]` | `[17, 18, 15]` |
| **`lod_1024`** | **40 / 75** | **53.3%** | `[42.2%, 64.2%]` | `[13, 11, 16]` |
| **`uniform_1024`** | **24 / 75** | **32.0%** | `[22.5%, 43.2%]` | `[7, 8, 9]` |
| **`lodctrl_1024`** | **23 / 75** | **30.7%** | `[21.4%, 41.8%]` | `[8, 8, 7]` |

- **`lod_1024` vs `uniform_1024`** (Primary): **+21.3 pp** (`[+5.3, +37.3] pp`, `24W / 8L`, Cluster $p = \mathbf{0.02959}$, Holm $p = \mathbf{0.03210}$, McNemar $p = 0.00700$).
- **`lod_1024` vs `lodctrl_1024`** (Primary): **+22.7 pp** (`[+6.7, +37.3] pp`, `25W / 8L`, Cluster $p = \mathbf{0.01605}$, Holm $p = \mathbf{0.03210}$, McNemar $p = 0.00455$).
- `lod_1024` vs `dense` (Descriptive): −13.3 pp (`[−29.3, +2.7] pp`, `12W / 22L`, Cluster $p = 0.1652$, McNemar $p = 0.1214$).
- `lodctrl_1024` vs `uniform_1024` (Descriptive): −1.3 pp (`[−18.7, +14.7] pp`, `14W / 15L`, Cluster $p = 1.0$, McNemar $p = 1.0$).

#### C. Inference-Only Sequence-Length Ablation (`--fps-factor 1` without retraining)
- Evaluating `FT uniform_1024 (step_10000.pth)` with `--fps-factor 1` (changing decoder token count from `204` to `1024` at test time without retraining) collapsed SR from `29.3%` to `2.7%` (`2/75`), confirming 3DDA cross-attention requires matching train/test sequence-length regimes.

---

## Part II — Task 2: `place_shape_in_shape_sorter` (Zero-Shot Frozen Official Weights, Local WSL, 0 Colab CU)

**Protocol (`results/shape_sorter_frozen.jsonl`, 375 total rollouts):** Zero-shot evaluation of the unmodified frozen official checkpoint (`diffuser_actor_peract.pth`) on all 25 PerAct held-out test episodes (`var 0..4`: 9 cube, 7 cylinder, 1 triangular prism, 4 star, 4 moon). No fine-tuning was run.

### 2.1 Exploratory Rep-0 Budget Sweep (`4096 → 1024 → 256`, `n = 25`, Descriptive)
On `rep 0`, `N = 1024` showed **no meaningful token-budget bottleneck** (`dense = 9/25 = 36.0%`, `uniform_1024 = 8/25 = 32.0%`, `lodctrl_1024 = 9/25 = 36.0%`, `lod_1024 = 11/25 = 44.0%`; all intervals heavily overlap, `lod_1024` vs `uniform_1024` Cluster $p = 0.2485$). Compressing 16× to `N = 256` exposed a clear bottleneck (`uniform_256 = 5/25 = 20.0%`, `lodctrl_256 = 3/25 = 12.0%`, `lod_256 = 9/25 = 36.0%`). Because `N = 256` was selected for `reps 1–2` extension after inspecting `rep 0`, we report **`reps 1–2` (`n = 50`)** separately as the held-out confirmation alongside the **pooled `reps 0–2` (`n = 75`)** descriptive table (noting that `reps 1–2` replay the same 25 test scenes with fresh diffusion/subsampling randomness).

### 2.2 Held-Out Confirmation Subset (`N = 256`, `reps 1–2`, `n = 50`, 25 clusters)

| Condition | Budget (`pre → post FPS`) | Succ / 50 | SR | Nominal 95% Wilson CI | By Rep (`[r1, r2]`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`dense`** | `4096 → 819` | **24 / 50** | **48.0%** | `[34.8%, 61.5%]` | `[13, 11]` |
| **`lod_256`** | `256 → 51` | **13 / 50** | **26.0%** | `[15.9%, 39.6%]` | `[6, 7]` |
| **`uniform_256`** | `256 → 51` | **6 / 50** | **12.0%** | `[5.6%, 23.8%]` | `[3, 3]` |
| **`lodctrl_256`** | `256 → 51` | **2 / 50** | **4.0%** | `[1.1%, 13.5%]` | `[1, 1]` |

| Comparison | Role | Paired Delta | Cluster Boot 95% CI | W / L | Primary Cluster Perm $p$ (`+1`) | Holm-adj $p$ | Secondary McNemar $p$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`lod_256` vs `uniform_256`** | Primary | **+14.0 pp** | `[+0.0, +28.0] pp` | `11W / 4L` | `0.11980` | `0.11980` | `0.1185` |
| **`lod_256` vs `lodctrl_256`** | Primary | **+22.0 pp** | `[+8.0, +38.0] pp` | `13W / 2L` | **`0.01532`** | **`0.03064`** | `0.00739` |
| `lod_256` vs `dense` (16× budget) | Descriptive | −22.0 pp | `[−40.0, −4.0] pp` | `5W / 16L` | `0.05035` | — | `0.0266` |
| `lodctrl_256` vs `uniform_256` | Descriptive | −8.0 pp | `[−18.0, +0.0] pp` | `1W / 5L` | `0.21883` | — | `0.2188` |

### 2.3 Pooled Descriptive Table (`N = 256`, `reps 0–2`, `n = 75`, 25 clusters)

| Condition | Budget (`pre → post FPS`) | Succ / 75 | SR | Nominal 95% Wilson CI | By Rep (`[r0, r1, r2]`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`dense`** | `4096 → 819` | **33 / 75** | **44.0%** | `[33.3%, 55.3%]` | `[9, 13, 11]` |
| **`lod_256`** | `256 → 51` | **22 / 75** | **29.3%** | `[20.2%, 40.4%]` | `[9, 6, 7]` |
| **`uniform_256`** | `256 → 51` | **11 / 75** | **14.7%** | `[8.4%, 24.4%]` | `[5, 3, 3]` |
| **`lodctrl_256`** | `256 → 51` | **5 / 75** | **6.7%** | `[2.9%, 14.7%]` | `[3, 1, 1]` |

| Comparison | Role | Paired Delta | Cluster Boot 95% CI | W / L | Primary Cluster Perm $p$ (`+1`) | Holm-adj $p$ | Secondary McNemar $p$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`lod_256` vs `uniform_256`** | Primary | **+14.7 pp** | `[+4.0, +26.7] pp` | `17W / 6L` | **`0.03769`** | **`0.03769`** | `0.0347` |
| **`lod_256` vs `lodctrl_256`** | Primary | **+22.7 pp** | `[+12.0, +34.7] pp` | `21W / 4L` | **`0.00104`** | **`0.00208`** | `0.000911` |
| `lod_256` vs `dense` (16× budget) | Descriptive | −14.7 pp | `[−28.0, −1.3] pp` | `8W / 19L` | `0.08013` | — | `0.0522` |
| `lodctrl_256` vs `uniform_256` | Descriptive | −8.0 pp | `[−17.3, +1.3] pp` | `4W / 10L` | `0.18225` | — | `0.1796` |

### 2.4 Secondary Variation Stratification (`reps 0–2`, Descriptive)
The frozen official checkpoint operates near a floor on `var = 0` (`cube`, 1.6 mm clearance; 9/25 episodes = 36% of the test set), explaining why overall `dense` SR is `44.0%`:
- **Cube (`var = 0`, `n = 27`, 9 clusters):** `dense = 2/27 (7.4%)`, `lod_256 = 3/27 (11.1%)`, `uniform_256 = 2/27 (7.4%)`, `lodctrl_256 = 0/27 (0.0%)`.
- **Non-cube (`var = 1..4`, `n = 48`, 16 clusters):** `dense = 31/48 (64.6%)` > `lod_256 = 19/48 (39.6%)` >> `uniform_256 = 9/48 (18.8%)` (**+20.8 pp**, Cluster $p = 0.01898$) >> `lodctrl_256 = 5/48 (10.4%)` (**+29.2 pp**, Cluster $p = 0.00388$).

### 2.5 Trajectory-Independent GT Keyframe Token Survival (`results/shape_sorter_offline_cov.jsonl`, 25 test demos)

| Condition | Kept | FG Quota Kept (med / mean) | Crit Kept (med / mean) | Ctrl Box Kept (med / mean) | Post-FPS | FG Post-FPS (med / mean) | Crit Post-FPS (med / mean) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `dense` | 4096 | `0.0 / 0.0` | `86.0 / 117.7` | `19.0 / 33.5` | 819 | `0.0 / 0.0` | `36.0 / 47.4` |
| `lod_1024` | 1024 | `86.0 / 117.7` | `86.0 / 117.7` | `4.0 / 8.5` | 204 | `27.0 / 32.3` | `27.0 / 32.3` |
| `uniform_1024` | 1024 | `0.0 / 0.0` | `20.0 / 29.5` | `5.0 / 8.4` | 204 | `0.0 / 0.0` | `11.0 / 13.4` |
| `lodctrl_1024` | 1024 | `86.0 / 117.7` | `17.0 / 24.6` | `19.0 / 27.4` | 204 | `36.0 / 45.9` | `10.0 / 10.4` |
| **`lod_256`** | **256** | **`86.0 / 74.6`** | **`86.0 / 74.6`** | `1.0 / 2.2` | **51** | **`16.0 / 16.9`** | **`16.0 / 16.9`** |
| **`uniform_256`** | **256** | `0.0 / 0.0` | **`4.0 / 7.4`** | `1.0 / 2.3` | **51** | `0.0 / 0.0` | **`3.0 / 3.5`** |
| **`lodctrl_256`** | **256** | **`86.0 / 74.6`** | **`3.0 / 4.4`** | `18.0 / 25.2` | **51** | **`20.0 / 19.2`** | **`2.0 / 2.3`** |

This GT-keyframe audit directly explains the task-dependent budget shift: at `N = 1024`, `uniform_1024` still retains `11.0 / 13.4` post-FPS critical tokens (avoiding collapse); at `N = 256`, `uniform_256` collapses to `3.0 / 3.5` and `lodctrl_256` to `2.0 / 2.3` despite matching `lod_256`'s foreground quota (`86.0 / 74.6`) identically, while `lod_256` preserves `16.0 / 16.9` critical tokens post-FPS.

---

## Part III — Key Takeaways & Cross-Project Scope Boundary

1. **Consistent fixed-budget allocation benefit across two RLBench precision tasks:**
   - On `insert_onto_square_peg` (`N^* = 1024`, fine-tuned `step_10000.pth`, `n = 75`), `lod_1024` reaches **58.7%** vs `uniform_1024` **29.3%** (**+29.3 pp**, Holm cluster $p = 0.0099$) and `lodctrl_1024` **18.7%** (**+40.0 pp**, Holm cluster $p = 0.00024$), recovering **63%** of the `dense − uniform_1024` gap (while still trailing 4×-budget `dense` by `−17.3 pp`, cluster $p = 0.179$, despite similar `val_loss`).
   - On `place_shape_in_shape_sorter` (`N^* = 256`, frozen official weights, 16× token compression, pooled `n = 75`), `lod_256` reaches **29.3%** vs `uniform_256` **14.7%** (**+14.7 pp**, Holm cluster $p = 0.0377$) and `lodctrl_256` **6.7%** (**+22.7 pp**, Holm cluster $p = 0.0021$), with matching effect sizes on the held-out confirmation reps (`reps 1–2`: `+14.0 pp` vs uniform, $p = 0.120$; `+22.0 pp` vs `lodctrl_256`, Holm $p = 0.0306$).
2. **Equal-quota non-critical control (`lodctrl`) controls for foreground-quota confounds:** Matching the exact foreground token quota to non-critical geometry (`132.0` median tokens on Task 1; `86.0 / 74.6` on Task 2) consistently performs at or below uniform sampling, consistent with the gain arising from concentrating scarce tokens on task-critical geometry rather than non-uniform sampling density alone.
3. **Cross-project scope boundary (Plans 2 & 3 disposition):** Plan 1 provides oracle-ROI fixed-budget attention-token allocation evidence on two RLBench precision tasks. Plans 2 & 3 on ManiSkill3 (`PegInsertionSide2mm-v1` + DP3 / Lift3D) were closed as **Option 5 HARD NO-GO** after visual DP3 (`0–1%`) and a 34D Oracle-State DP3 upper-bound probe (`4/30 = 13.3%`, interim binomial $p = 0.00151$ vs 40% gate) failed to establish a viable closed-loop testbed; see `D:\scripts\771-plan23\experiments\E16_maniskill_lod\PLAN2_FINAL_REPORT.md` (branch `exp/plan23-maniskill-lod`).
