# E16 · Gate G1 Verification Report (3D Diffuser Actor · `insert_onto_square_peg`)

**Date:** 2026-11-29  
**Branch / Worktree:** `exp/plan1-rlbench-3dda` (`D:\scripts\771-plan1`)  
**Model:** Official `katefgroup/3d_diffuser_actor` (`diffuser_actor_peract.pth`, 168 MB, `strict=True`, `quaternion_format=wxyz`, `fps_subsampling_factor=5`)  
**Environment:** Isolated WSL conda env `~/e16/env` (Python 3.10, PyTorch 2.4.1+cu118, RTX 4060 Laptop GPU, 0 Colab credits) reusing `~/e15/CoppeliaSim_Edu_V4_1_0_Ubuntu20_04` read-only.

## 1. Engineering Pre-Checks (All Passed)
- **Bit-for-bit FPS equivalence:** `token_budget.gpu_farthest_point_sampler` matches `dgl.geometry.farthest_point_sampler(..., start_idx=0)` 100% exactly (`exact_match=True`) at both `(B=1, N=4096 → 819, C=120)` and `(B=8, N=1024 → 204, C=120)`.
- **ROI coordinate alignment:** `max |unnormalize_pos(context) - bilinear(pcd_world)| = 2.38e-7 m` (0.0002 mm) across all 125 keyframes (25 test episodes × 5 keyframes).
- **Local training smoke test:** All 4 fine-tuning conditions (`dense`, `uniform_1024`, `lod_1024`, `lodctrl_1024`, 3.58M trainable params with frozen CLIP RN50) passed forward/backward/checkpoint save & `strict=True` reload locally with zero errors.

## 2. Gate G1 Closed-Loop Results (`insert_onto_square_peg`, paired seeds)

| Condition | Budget (`pre → post FPS`) | Succ / N | SR | 95% Wilson CI | Paired Delta vs `dense` | McNemar $p$ | 25-ep Cluster $p$ | Mean Wall (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`dense` (official 20% FPS, `wxyz`)** | `4096 → 819` | **52 / 75** | **69.3%** | `[58.2%, 78.6%]` | — | — | — | 27.2 |
| **`uniform_1024`** | `1024 → 204` | **14 / 75** | **18.7%** | `[11.5%, 28.9%]` | **−50.7 pp** (41L / 3W) | `< 1e-8` | `< 1e-4` | 45.5 |
| `lod_1024` *(frozen diagnostic, rep 0)* | `1024 → 204` | **14 / 25** | **56.0%** | `[37.1%, 73.3%]` | −12.0 pp (8L / 5W) | 0.5811 | 0.5864 | 30.7 |
| `lodctrl_1024` *(frozen diagnostic, rep 0)* | `1024 → 204` | **4 / 25** | **16.0%** | `[6.4%, 34.7%]` | **−52.0 pp** (13L / 0W) | 0.0002 | 0.0001 | 49.1 |

## 3. Offline Token Coverage (25 test episodes × 5 GT keyframes = 125 keyframes)

| Condition | Kept | Crit Kept (med / mean) | Ctrl Kept (med / mean) | Post-FPS | Crit Post-FPS (med / mean) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `dense` | 4096 | 133.0 / 135.6 | 7.0 / 8.6 | 819 | 64.0 / 71.1 |
| `uniform_1024` | 1024 | 32.0 / 34.8 | 2.0 / 2.0 | 204 | 19.0 / 20.5 |
| **`lod_1024`** | 1024 | **133.0 / 135.6** | 1.0 / 1.9 | 204 | **40.0 / 46.0** |
| `lodctrl_1024` | 1024 | 31.0 / 33.6 | 7.0 / 8.6 | 204 | 17.0 / 19.5 |
| `fps_1024` (3D XYZ FPS) | 1024 | 3.0 / 2.7 | 1.0 / 1.6 | 204 | 3.0 / 2.7 |
| `uniform_256` | 256 | 8.0 / 8.9 | 0.0 / 0.6 | 51 | 5.0 / 5.4 |
| **`lod_256`** | 256 | **128.0 / 101.4** | 0.0 / 0.3 | 51 | **23.0 / 23.2** |
| `lodctrl_256` | 256 | 8.0 / 8.3 | 7.0 / 8.6 | 51 | 4.0 / 4.9 |
| `fps_256` (3D XYZ FPS) | 256 | 1.0 / 0.8 | 1.0 / 0.8 | 51 | 1.0 / 0.8 |

## 4. Gate G1 Verdict: **PASS (Locked Budget $N^* = 1024$)**
1. **Criterion ① (≥ 55% on 75 eps):** `dense` = **69.3%** (52/75; paper 65.6%) → **PASS**.
2. **Criterion ② (Drop ≥ 15 pp, $p < 0.05$, SR ≥ 10% on 75 eps):** `uniform_1024` = **18.7%** (−50.7 pp, $p < 10^{-4}$) → **PASS**.
3. **Criterion ③ (Offline coverage):** `lod_1024` keeps **4.2×** more critical tokens pre-FPS (**133.0 vs 32.0**) and **2.1×** more post-FPS (**40.0 vs 19.0**) than `uniform_1024` / `lodctrl_1024` → **PASS**.
4. **Bonus zero-shot signal:** Even without fine-tuning, `lod_1024` jumps to **56.0%** (14/25) vs `lodctrl_1024` **16.0%** (4/25) and `uniform_1024` **18.7%** (14/75).

**Next Decision:** Proceed to Colab H100 single-task fine-tuning (`dense`, `uniform_1024`, `lod_1024`, `lodctrl_1024`, all `wxyz`) on the 100 PerAct training demos (`256²` + exact `regions.InsertPeg()` ROI boxes), then evaluate all 4 fine-tuned checkpoints on the exact same 75 paired test episodes in local WSL.
