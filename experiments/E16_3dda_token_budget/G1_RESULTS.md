# E16 · Gate G1 Verification Report (3D Diffuser Actor · `insert_onto_square_peg`)

**Date:** 2026-11-29  
**Branch / Worktree:** `exp/plan1-rlbench-3dda` (`D:\scripts\771-plan1`)  
**Model:** Official `katefgroup/3d_diffuser_actor` (`diffuser_actor_peract.pth`, 168 MB, `strict=True`, `quaternion_format=wxyz`, `fps_subsampling_factor=5`)  
**Environment:** Isolated WSL conda env `~/e16/env` (Python 3.10, PyTorch 2.4.1+cu118, RTX 4060 Laptop GPU, 0 Colab credits) reusing `~/e15/CoppeliaSim_Edu_V4_1_0_Ubuntu20_04` read-only.

## 1. Engineering Pre-Checks (All Passed)
- **Bit-for-bit FPS equivalence:** `token_budget.gpu_farthest_point_sampler` matches `dgl.geometry.farthest_point_sampler(..., start_idx=0)` 100% exactly (`exact_match=True`) at both `(B=1, N=4096 → 819, C=120)` and `(B=8, N=1024 → 204, C=120)`.
- **ROI coordinate alignment:** `max |unnormalize_pos(context) - bilinear(pcd_world)| = 2.38e-7 m` (0.0002 mm) across all 125 keyframes (25 test episodes × 5 keyframes).
- **Local training smoke test:** All 4 fine-tuning conditions (`dense`, `uniform_1024`, `lod_1024`, `lodctrl_1024`, 3.58M trainable params with frozen CLIP RN50) passed forward/backward/checkpoint save & `strict=True` reload locally with zero errors. Re-verified post-audit on updated equal-quota `lodctrl_1024` (`--batch-size 4 --num-workers 2 --bf16`): `step=0` `val_loss` logged, atomic saves OK, `--resume` cond-mismatch guard verified, and `encoder.backbone.bn1.num_batches_tracked == 600000` (CLIP BN strictly frozen).

## 2. Gate G1 Closed-Loop Results (`insert_onto_square_peg`, paired seeds)

| Condition | Budget (`pre → post FPS`) | Succ / N | SR | 95% Wilson CI | Paired Delta vs `dense` | McNemar $p$ | 25-ep Cluster $p$ | Mean Wall (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`dense` (official 20% FPS, `wxyz`)** | `4096 → 819` | **52 / 75** | **69.3%** | `[58.2%, 78.6%]` | — | — | — | 27.2 |
| **`uniform_1024`** *(rep 0 paired = 3/25, 12.0%)* | `1024 → 204` | **14 / 75** | **18.7%** | `[11.5%, 28.9%]` | **−50.7 pp** (41L / 3W) | `< 1e-8` | `< 1e-4` | 45.5 |
| `lod_1024` *(frozen diagnostic, rep 0)* | `1024 → 204` | **14 / 25** | **56.0%** | `[37.1%, 73.3%]` | −12.0 pp (8L / 5W) | 0.5811 | 0.5864 | 30.7 |
| `lodctrl_1024` *(P0-1 equal-quota nearest non-crit, frozen rep 0)* | `1024 → 204` | **6 / 25** | **24.0%** | `[11.5%, 43.4%]` | **−44.0 pp** (12L / 1W) | 0.0034 | 0.0028 | 45.7 |

*Note: On the exact same rep-0 25-episode split (`dense` = 17/25, `uniform_1024` = 3/25), frozen `lod_1024` (14/25 = 56.0%) already outperforms the updated equal-quota `lodctrl_1024` (6/25 = 24.0%) by **+32.0 pp** (10W / 2L, McNemar $p = 0.0386$, 25-ep cluster $p = 0.0400$).*

## 3. Offline Token Coverage (25 test episodes × 5 GT keyframes = 125 keyframes, post-P0-1)

| Condition | Kept | FG Kept (med / mean) | Crit Kept (med / mean) | Ctrl Box (med / mean) | Post-FPS | FG Post-FPS (med / mean) | Crit Post-FPS (med / mean) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `dense` | 4096 | 0.0 / 0.0 | 132.0 / 135.6 | 7.0 / 8.6 | 819 | 0.0 / 0.0 | 65.0 / 70.7 |
| `uniform_1024` | 1024 | 0.0 / 0.0 | 32.0 / 34.7 | 2.0 / 2.0 | 204 | 0.0 / 0.0 | 19.0 / 20.4 |
| **`lod_1024`** | 1024 | **132.0 / 135.6** | **132.0 / 135.6** | 1.0 / 1.8 | 204 | **40.0 / 46.1** | **40.0 / 46.1** |
| **`lodctrl_1024`** *(P0-1 equal-quota)* | 1024 | **132.0 / 135.6** | 27.0 / 28.9 | 7.0 / 8.6 | 204 | **72.0 / 70.5** | 14.0 / 14.2 |
| `fps_1024` (3D XYZ FPS) | 1024 | 0.0 / 0.0 | 3.0 / 2.8 | 1.0 / 1.5 | 204 | 0.0 / 0.0 | 3.0 / 2.8 |
| `uniform_256` | 256 | 0.0 / 0.0 | 8.0 / 8.8 | 0.0 / 0.6 | 51 | 0.0 / 0.0 | 5.0 / 5.5 |
| **`lod_256`** | 256 | **128.0 / 101.4** | **128.0 / 101.4** | 0.0 / 0.3 | 51 | **23.0 / 23.3** | **23.0 / 23.3** |
| **`lodctrl_256`** *(P0-1 equal-quota)* | 256 | **128.0 / 101.4** | 4.0 / 4.7 | 7.0 / 8.6 | 51 | **31.0 / 29.6** | 2.0 / 2.5 |
| `fps_256` (3D XYZ FPS) | 256 | 0.0 / 0.0 | 1.0 / 0.8 | 1.0 / 0.8 | 51 | 0.0 / 0.0 | 1.0 / 0.8 |

## 4. Gate G1 Verdict: **PASS (Locked Budget $N^* = 1024$)**
1. **Criterion ① (≥ 55% on 75 eps):** `dense` = **69.3%** (52/75; paper 65.6%) → **PASS**.
2. **Criterion ② (Drop ≥ 15 pp, $p < 0.05$, SR ≥ 10% on 75 eps):** `uniform_1024` = **18.7%** (−50.7 pp, $p < 10^{-4}$) → **PASS**.
3. **Criterion ③ (Offline coverage):** `lod_1024` keeps **4.1×** more critical tokens pre-FPS (**132.0 vs 32.0**) and **2.1×** more post-FPS (**40.0 vs 19.0**) than `uniform_1024`, while equal-quota `lodctrl_1024` matches `lod_1024`'s foreground allocation 100% (`132.0 / 135.6`, post-FPS `72.0 / 70.5`) on non-critical distractor neighborhoods → **PASS**.
4. **Bonus zero-shot signal:** Even without fine-tuning (rep 0, 25 paired eps), `lod_1024` jumps to **56.0%** (14/25) vs equal-quota `lodctrl_1024` **24.0%** (6/25, $p = 0.0386$) and paired rep-0 `uniform_1024` **12.0%** (3/25; 75-ep `14/75 = 18.7%`).

**Next Decision:** Proceed to Colab H100 single-task fine-tuning (`dense`, `uniform_1024`, `lod_1024`, `lodctrl_1024`, all `wxyz`, `batch_size=32`, `10,000` steps) on the 100 PerAct training demos (`256²` + exact `regions.InsertPeg()` ROI boxes), then evaluate all 4 equal-budget `step_10000.pth` checkpoints (with `best.pth` supplementary) on the exact same 75 paired test episodes in local WSL (using a dedicated `--tag` per checkpoint).
