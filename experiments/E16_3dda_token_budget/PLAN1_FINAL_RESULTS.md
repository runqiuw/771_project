# E16 · Plan 1 Final Experimental Results (RLBench · 3D Diffuser Actor · `insert_onto_square_peg`)

**Date:** 2026-11-30  
**Branch / Worktree:** `exp/plan1-rlbench-3dda` (`D:\scripts\771-plan1`)  
**Base Model:** Official `katefgroup/3d_diffuser_actor@4faf00bdf89a3b3d07e266a59a28f9fbd02c7844` (`diffuser_actor_peract.pth`, 168 MB, `strict=True`, `quaternion_format=wxyz`, `fps_subsampling_factor=5`)  
**Minimal Diff:** Single `gather` hook in `token_budget.py` right after `context_feats = rearrange(rgb_feats_pyramid[0])` and `context = pcd_pyramid[0]`; `third_party/3d_diffuser_actor` unmodified (0 edits).  
**Fine-Tuning Protocol (Colab L4 24 GB, `SERIAL_HEAVY_PAIR=True`, identical hyperparameters across all 4 conditions):** 100 PerAct training demos (499 keyframes, 256² + exact `regions.InsertPeg()` world ROI boxes), 25 val demos (125 keyframes), `batch_size=32`, `lr=5e-5`, `bf16`, `10,000` optimizer steps, frozen CLIP ResNet-50 backbone (`encoder.backbone.bn1.num_batches_tracked == 600000` verified).  
**Evaluation Protocol (Local WSL `~/e16/env`, RTX 4060 Laptop GPU, 0 Colab credits):** 25 held-out test episodes × 3 paired repetitions = **75 paired rollouts per condition**. Primary table evaluates the locked equal-budget endpoint **`step_10000.pth`**; frozen pretrained weights and lowest-val-loss **`best.pth`** are reported alongside as full 4×75 diagnostics (total **900 closed-loop rollouts**).

---

## 1. Primary Table — Fine-Tuned Equal-Budget Endpoint (`step_10000.pth`, $N^* = 1024$)

| Condition | Budget (`pre → post FPS`) | Final `val_loss` | Succ / 75 | SR | 95% Wilson CI | By Rep (`[r0, r1, r2]`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`dense`** (full visual field) | `4096 → 819` | `1.1897` | **57 / 75** | **76.0%** | `[65.2%, 84.2%]` | `[20, 19, 18]` |
| **`lod_1024`** (critical-region LoD) | `1024 → 204` | **`1.1867`** | **44 / 75** | **58.7%** | `[47.4%, 69.1%]` | `[16, 13, 15]` |
| **`uniform_1024`** (uniform truncation) | `1024 → 204` | `1.5726` | **22 / 75** | **29.3%** | `[20.2%, 40.4%]` | `[5, 8, 9]` |
| **`lodctrl_1024`** (P0-1 equal-quota non-critical) | `1024 → 204` | `1.6541` | **14 / 75** | **18.7%** | `[11.5%, 28.9%]` | `[3, 7, 4]` |

### Paired Statistical Tests (`step_10000.pth`, $N = 75$ paired rollouts across 25 episode clusters)

| Comparison | Paired Delta | Wins / Losses | Exact McNemar $p$ | 25-ep Cluster Perm $p$ |
| :--- | :---: | :---: | :---: | :---: |
| **`lod_1024` vs `uniform_1024`** | **+29.3 pp** | `31W / 9L` | **`0.00068`** | **`0.0107`** |
| **`lod_1024` vs `lodctrl_1024`** (equal foreground quota) | **+40.0 pp** | `33W / 3L` | **`2.27e-07`** | **`0.00020`** |
| `lod_1024` vs `dense` (4× larger token budget) | −17.3 pp | `11W / 24L` | `0.0410` | `0.1808` |
| `lodctrl_1024` vs `uniform_1024` | −10.7 pp | `5W / 13L` | `0.0963` | `0.1372` |

---

## 2. Full 4×75 Diagnostics — Frozen Pretrained & `best.pth`

### A. Frozen Official Weights (`diffuser_actor_peract.pth`, zero-shot token allocation)

| Condition | Succ / 75 | SR | 95% Wilson CI | By Rep |
| :--- | :---: | :---: | :---: | :---: |
| **`dense`** | **52 / 75** | **69.3%** | `[58.2%, 78.6%]` | `[17, 18, 17]` |
| **`lod_1024`** | **37 / 75** | **49.3%** | `[38.3%, 60.4%]` | `[14, 11, 12]` |
| **`uniform_1024`** | **14 / 75** | **18.7%** | `[11.5%, 28.9%]` | `[3, 4, 7]` |
| **`lodctrl_1024`** (P0-1 equal-quota) | **13 / 75** | **17.3%** | `[10.4%, 27.4%]` | `[6, 4, 3]` |

- `lod_1024` vs `uniform_1024`: **+30.7 pp** (`28W / 5L`, McNemar $p = 6.62\times 10^{-5}$, Cluster $p = 0.0052$).
- `lod_1024` vs `lodctrl_1024`: **+32.0 pp** (`30W / 6L`, McNemar $p = 6.96\times 10^{-5}$, Cluster $p = 0.0023$).
- `lodctrl_1024` vs `uniform_1024`: **−1.3 pp** (`11W / 12L`, McNemar $p = 1.0$, Cluster $p = 1.0$).

### B. Fine-Tuned Lowest Val-Loss Diagnostic (`best.pth`)

| Condition | Succ / 75 | SR | 95% Wilson CI | By Rep |
| :--- | :---: | :---: | :---: | :---: |
| **`dense`** | **50 / 75** | **66.7%** | `[55.4%, 76.3%]` | `[17, 18, 15]` |
| **`lod_1024`** | **40 / 75** | **53.3%** | `[42.2%, 64.2%]` | `[13, 11, 16]` |
| **`uniform_1024`** | **24 / 75** | **32.0%** | `[22.5%, 43.2%]` | `[7, 8, 9]` |
| **`lodctrl_1024`** | **23 / 75** | **30.7%** | `[21.4%, 41.8%]` | `[8, 8, 7]` |

- `lod_1024` vs `uniform_1024`: **+21.3 pp** (`24W / 8L`, McNemar $p = 0.0070$, Cluster $p = 0.0310$).
- `lod_1024` vs `lodctrl_1024`: **+22.7 pp** (`25W / 8L`, McNemar $p = 0.0046$, Cluster $p = 0.0161$).
- `lodctrl_1024` vs `uniform_1024`: **−1.3 pp** (`14W / 15L`, McNemar $p = 1.0$, Cluster $p = 1.0$).

### C. Inference-Only Sequence-Length Ablation (`--fps-factor 1` without retraining)
- Evaluating `FT uniform_1024 (step_10000.pth)` with `--fps-factor 1` (changing decoder token count from `204` to `1024` at test time without retraining) collapsed SR from `29.3%` to `2.7%` (`2/75`), confirming 3DDA cross-attention requires matching train/test sequence-length regimes.

---

## 3. Key Takeaways & Scope Boundary
1. **Severe token-budget bottleneck:** Truncating 3DDA from `4096 → 1024` tokens uniformly drops closed-loop insertion SR from `69.3% → 18.7%` (frozen) and `76.0% → 29.3%` (fine-tuned).
2. **Task-critical LoD recovers most of the gap at 1/4 token budget:** `lod_1024` achieves **58.7%** (`+29.3 pp` over `uniform_1024`, $p = 0.00068$) and matches `dense` validation loss (`1.1867` vs `1.1897`), recovering **63%** of the `dense - uniform_1024` gap.
3. **Equal-quota non-critical control eliminates density/quota confounds:** `lodctrl_1024` allocates the exact same foreground quota (`132.0` median tokens) to non-critical distractor regions and scores **18.7%** (`−40.0 pp` below `lod_1024`, $p = 2.27\times 10^{-7}$; `−10.7 pp` below `uniform_1024`), proving the gain comes strictly from allocating scarce attention tokens to task-critical peg/ring geometry.
4. **Conclusion boundary (per project contract):** Plan 1 serves as clean evidence for **fixed-budget attention-token allocation** on RLBench (`insert_onto_square_peg`); sub-millimeter real-physics contact manipulation evidence is provided by Plans 2 & 3 on ManiSkill3.
