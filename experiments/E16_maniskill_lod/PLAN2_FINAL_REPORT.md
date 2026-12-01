# E16 · Plan 2 & Plan 3 Final Experimental Report (ManiSkill3 · DP3 · `PegInsertionSide2mm-v1`)

**Date:** 2026-12-01  
**Branch / Worktree:** `exp/plan23-maniskill-lod` (`D:\scripts\771-plan23`)  
**Final Disposition:** **Option 5 — HARD NO-GO on Plan 2 (Gate G2-b failed) and Plan 3 (`Lift3D` gated off, not executed).**  
**Independent Audits:** Three rounds of independent 3-model milestone review (**Gemini Pro**, **Claude Opus high**, **Codex `gpt-6.2-astra` high**); unanimous approval of Option 5 HARD NO-GO in Round 3.

---

## 1. Executive Verdict

We built and validated a leak-free, float32-accurate, 100%-replay-verified ManiSkill3 3D point-cloud benchmark (`PegInsertionSide2mm-v1`, 2.0 mm clearance) and ran unmodified official **DP3** (`@47385d9`) plus a hand-frame Adapt3R `AttentionExtractor` upgrade and a 34D simulator-ground-truth (**Oracle-State**) upper-bound probe.

- **Gate G2-a (Infrastructure & Geometry Fidelity) — PASS:** Float32 unprojection achieved `p50/p95 = 1e-5 / 3e-5 mm` surface error (vs `0.44 / 1.03 mm` for upstream uint16 depth). On `z_min = +0.003 m`, table contamination dropped to `0.0%`, `FPS` remained clearly unsaturated (`24.0` critical pts, `16.4%` coverage@2mm) vs `LoD` (`493.0` critical pts, `100.0%` coverage@2mm), and `physx_cpu` replay achieved **500/500 (100.0%)** exact trajectory reproduction (`h5_sha256 = 04f1e8ce...`).
- **Gate G2-b (Policy Viability on `PegInsertionSide2mm-v1`, pre-registered bar: baseline or LoD $\ge 30\%$ final insertion) — FAIL (HARD NO-GO):**
  - **World-Frame DP3 (`PointNetEncoderXYZ`, 60k steps, `exec_steps=8`, `n=100` frozen paired starts):** `FPS = 0/100 (0.0%)`, `LoD = 1/100 (1.0%)` (McNemar exact $p = 1.0$).
  - **Hand-Frame + Adapt3R `AttentionExtractor` DP3 (`dim=128`, 20k steps, `ckpt_best_val.pt`, `n=100` frozen paired starts, `exec_steps=2`):** `FPS = 0/100 (0.0%)`, `LoD = 1/100 (1.0%)`; `exec_steps=8` checks (`n=20` each at `best@9k` and `20k`) also yielded `0/20` and `0/20`.
  - **34D Oracle-State DP3 (`probe_oracle_state_dp.py`, exact simulator GT geometry, 0 point-cloud error, 8k steps, `best@7k`, `exec_steps=8`, stopped at `n=30/50`):** `grasp = 25/30 (83.3%)`, `ever = 5/30 (16.7%)`, **`final = 4/30 (13.3%)`** (interim nominal 95% Wilson CI `[5.3%, 29.7%]`; interim exact one-sided binomial $p = 0.00151$ against the pre-registered `40%` pass bar, $p = 0.0302$ against `30%`).
- **Scientific Interpretation (Strictly Calibrated):** Removing all perception error **does** lift insertion success from `~0–1%` to `~13.3%` (one-sided Fisher exact $p = 0.0101$ vs `1/100` world-DP3; $p = 0.177$ vs `1/30` on the same seeds `100000..100029`), showing perception matters. However, even with exact 34D ground-truth poses and radii, this DP3 diffusion-BC setup (`500` open-loop motion-planner demos + `pd_ee_delta_pose` + 255M `ConditionalUnet1D` + `DDIM`) reaches only `13.3%` final insertion—leaving insufficient headroom to measure a LoD-vs-FPS allocation delta or justify clearance scaling (`1 mm`, `0.5 mm`) or `PlugCharger-v1`.
- **Plan 3 (`Lift3D`) — NOT EXECUTED (Gated Off):** Per `final_experimental_plan.md`, Gate G3 requires Gate G2-b to pass first. Additionally, our Round-2 source audit of upstream `PKU-HMI-Lab/LIFT3D` (`lift3d_clip.py`, `networks.py`, `actor.py`) found that native Lift3D slices `pts[:, :, :3]` (XYZ-only, discarding RGB), randomly initializes `Point_PN_scan`, collapses to a single CLS token, and uses a single-step `bnmlp` head—providing no architectural basis to rescue a `13.3%` oracle-state diffusion ceiling. No Lift3D training or evaluation was run.

---

## 2. Complete Evidence Table (All Artifacts Archived in `g2b_results/`)

### 2.1 Data Collection & Preprocessing Provenance (`PegInsertionSide2mm-v1`)
- **Step 1 (`g2b_results/g2b_step1_report.json`):** Scripted state-oracle motion planner (`solvePegInsertionSide`) solved `570 / 1,797` random seeds (`31.72%`); `pd_ee_delta_pose` conversion + strict pure-action `physx_cpu` replay succeeded on `500 / 570` (`87.72%`, overall `500 / 1,797 = 27.82%`), producing **`500 / 500` (100.0%)** verified trajectories (`77,691` frames, median length `151`, max `231`, `h5_sha256 = 04f1e8ce4206ba851961c31b219bc76888e3f4397c071c72b8fe4fcb4016ba31`).
- **Step 2 (`g2b_results/g2b_step2_report.json`, `g2b_results/dataset_manifest.json`):** `475` train / `25` val deterministic episode split (held-out eval seeds `>= 100000`, verified disjoint). Pre-sampling train-only `LinearNormalizer(mode='limits')` (`normalizer_sha256 = ce8adb073b626b3c696b44340d9ac1510b29e9acc88cefcdae98940a79e50cbe`). Dual-camera (`base_camera + hand_camera`, `512×512`, `z_min = +0.003 m`, `N = 1024`, `lod_frac = 0.5`).

### 2.2 Closed-Loop Policy Evaluations (`PegInsertionSide2mm-v1`, `max_steps = 300`, `physx_cpu`)

| Experiment | Observation / Encoder | Training & Checkpoint | `exec_steps` | `N` | Grasp | Near Hole | Strict Align | Ever Succ | **Final Succ (95% Wilson CI)** | Same Seeds `100000..100029` | Artifact |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| World-DP3 `FPS` | 1024 World-XYZ, `PointNetEncoderXYZ` | 60k (`best_val=0.004366@12k`, `last=0.008213`) | 8 | 100 | 75.0% | 65.0% | 16.0% | 0/100 | **0/100 (0.0%)** `[0.0%, 3.7%]` | `0/30` (`grasp 23/30`) | `eval_2mm_fps_s42.json` |
| World-DP3 `LoD` | 1024 World-XYZ, `PointNetEncoderXYZ` | 60k (`best_val=0.004255@12k`, `last=0.008402`) | 8 | 100 | 71.0% | 64.0% | 13.0% | 1/100 | **1/100 (1.0%)** `[0.2%, 5.4%]` | `0/30` (`grasp 23/30`) | `eval_2mm_lod_s42.json` |
| Diag: `LoD 20k e8` | World-DP3 `LoD` | 20k ckpt | 8 | 20 | 75.0% | 65.0% | 0.0% | 0/20 | **0/20 (0.0%)** `[0.0%, 16.1%]` | `0/20` (`grasp 15/20`) | `diag_lod_20k_exec8_n20.json` |
| Diag: `LoD 60k e2` | World-DP3 `LoD` | 60k ckpt | 2 | 20 | 65.0% | 35.0% | 5.0% | 0/20 | **0/20 (0.0%)** `[0.0%, 16.1%]` | `0/20` (`grasp 13/20`) | `diag_lod_60k_exec2_n20.json` |
| Diag: `LoD 20k e2` | World-DP3 `LoD` | 20k ckpt | 2 | 20 | 80.0% | 40.0% | 5.0% | 0/20 | **0/20 (0.0%)** `[0.0%, 16.1%]` | `0/20` (`grasp 16/20`) | `diag_lod_20k_exec2_n20.json` |
| Diag: `FPS 20k e2` | World-DP3 `FPS` | 20k ckpt | 2 | 20 | 60.0% | 45.0% | 10.0% | 0/20 | **0/20 (0.0%)** `[0.0%, 16.1%]` | `0/20` (`grasp 12/20`) | `diag_fps_20k_exec2_n20.json` |
| Hand-Attn `FPS` | 1024 Hand-XYZ, `AttentionExtractor (128)` | 20k (`ckpt_best_val@11k`, `val=0.003742`) | 2 | 100 | 69.0% | 32.0% | 5.0% | 2/100* | **0/100 (0.0%)** `[0.0%, 3.7%]` | `0/30` (`grasp 24/30`) | `eval_2mm_hand_attn_fps_s42.json` |
| Hand-Attn `LoD` | 1024 Hand-XYZ, `AttentionExtractor (128)` | 20k (`ckpt_best_val@9k`, `val=0.003830`) | 2 | 100 | 55.0% | 27.0% | 8.0% | 1/100 | **1/100 (1.0%)** `[0.2%, 5.4%]` | `1/30` (`grasp 19/30`) | `eval_2mm_hand_attn_lod_s42.json` |
| Diag: `Hand-Attn LoD best e8` | 1024 Hand-XYZ, `AttentionExtractor (128)` | `ckpt_best_val@9k` | 8 | 20 | 65.0% | 60.0% | 20.0% | 0/20 | **0/20 (0.0%)** `[0.0%, 16.1%]` | `0/20` (`grasp 13/20`) | `diag_hand_attn_lod_best_exec8_n20.json` |
| Diag: `Hand-Attn LoD 20k e8` | 1024 Hand-XYZ, `AttentionExtractor (128)` | `ckpt_final@20k` | 8 | 20 | 70.0% | 60.0% | 25.0% | 0/20 | **0/20 (0.0%)** `[0.0%, 16.1%]` | `0/20` (`grasp 14/20`) | `diag_hand_attn_lod_20k_exec8_n20.json` |
| **34D Oracle-State DP3** | **Exact 34D GT State (0 perception err)** | **8k (`best@7k`, `val=0.00338`)** | **8** | **30** | **83.3% (25/30)** | — | — | **5/30** | **4/30 (13.3%)** `[5.3%, 29.7%]`† | `4/30` (`grasp 25/30`) | `oracle_state_dp3_t4_stdout.txt` |

*\*Note on Hand-Attn `FPS` `ever=2/100`: both episodes were transient physics fling glitches (`depth=617 mm`, `ang=89 deg`), not insertions (`final=0/100`).*  
*†Interim statistics after early futility stop at `n=30/50`; see Section 4.*

### 2.3 D0 Peg-Radius Stratification (`g2b_results/d0_peg_radius_stratification.json`, World-DP3, `n=100`)

| Peg Radius Bin | `n` | `FPS` Grasp | `FPS` Strict | `FPS` Final | `LoD` Grasp | `LoD` Strict | `LoD` Final |
|---|---:|---:|---:|---:|---:|---:|---:|
| `[15.0, 17.5) mm` (densest in train) | 27 | 85.2% | 29.6% | **0/27** | 81.5% | 18.5% | **0/27** |
| `[17.5, 20.0) mm` | 22 | 81.8% | 9.1% | **0/22** | 72.7% | 9.1% | **1/22** |
| `[20.0, 22.5) mm` | 17 | 70.6% | 5.9% | **0/17** | 58.8% | 11.8% | **0/17** |
| `[22.5, 26.0) mm` | 34 | 64.7% | 14.7% | **0/34** | 67.6% | 11.8% | **0/34** |
| `<= 21.0 mm` (train p95) | 58 | 79.3% | 19.0% | **0/58** | 70.7% | 12.1% | **1/58** |
| `> 21.0 mm` | 42 | 69.0% | 11.9% | **0/42** | 71.4% | 14.3% | **0/42** |

Even on the easiest, most densely demonstrated `[15.0, 17.5) mm` bin (`81.5–85.2%` grasp), final insertion was `0/27` for both FPS and LoD—ruling out Step 1 radius-filter skew as the primary cause of the `0–1%` floor.

### 2.4 Paired & Exact Statistical Summary
- **World-DP3 `LoD` vs `FPS` (`g2b_results/paired_compare_lod_vs_fps_s42.json`, `n=100`):** `diff = +1.0 pp`, paired bootstrap 95% CI `[0.0%, 3.0%]`, contingency `(both_pass=0, lod_only=1, fps_only=0, both_fail=99)`, exact two-sided McNemar $p = 1.0$.
- **Hand-Attn DP3 `LoD` vs `FPS` (`n=100`, `exec=2`):** `1/100` vs `0/100`, exact two-sided McNemar $p = 1.0$.
- **34D Oracle-State DP3 (`4/30`, interim):**
  - Nominal 95% Wilson CI: `[5.3%, 29.7%]`.
  - Interim exact one-sided binomial test vs pre-registered `40%` pass bar: $P(X \le 4 \mid n=30, p=0.40) = \mathbf{0.00151}$ (passes conservative 3-look Bonferroni $\alpha = 0.05/3 = 0.0167$).
  - Interim exact one-sided binomial test vs `30%`: $P(X \le 4 \mid n=30, p=0.30) = \mathbf{0.03015}$.
  - One-sided Fisher exact test of Oracle (`4/30`) vs World-DP3 `LoD` (`1/100`): $p = \mathbf{0.01007}$; vs Hand-Attn `LoD` on the same 30 seeds (`1/30`): $p = 0.1766$.
- **Chunking (`exec_steps=2` vs `exec_steps=8`):** Across both world-frame (`near_hole` `65% -> 35–40%`) and hand-frame (`near_hole` `60% -> 27–32%`), replanning every 2 steps with stochastic 10-step DDIM degraded approach stability and produced transient physics flings (`617 mm`), confirming `exec_steps=8` (matching training `n_action_steps=8`) is preferable.

---

## 3. Literature Context

Our `0–1%` scratch XYZ-only DP3 result on 2 mm `PegInsertionSide2mm-v1` is consistent with external observations that scratch point-cloud diffusion BC performs near zero on ManiSkill's *easier 3 mm* default `PegInsertionSide-v1` benchmark (`max_episode_steps=100`), where contact-rich peg-in-hole insertion typically requires either specialized policy/representation design, force/tactile feedback, dense recovery trajectories, or RL fine-tuning rather than pure open-loop motion-planner BC. (Note: published benchmark baselines evaluate the default 3 mm task under different demo counts and horizons, so they are cited only as corroborating context rather than direct head-to-head comparisons.)

---

## 4. Mandatory Methodological Caveats & Honest Disclosures

1. **Interim Early Futility Stop (`n=30` vs `n=50`) and Missing Per-Episode JSON:** On Colab Tesla T4 (no TF32; pure FP32 `8.1 TFLOPS`), the oracle probe ran far slower than the original "<25 min" A100 estimate: 4-worker CPU replay took `319.7 s`, 8k-step training took `5,065.9 s` (`84.4 min`), and `30` episodes of `2mm exec=8` took `5,499.8 s` (`91.7 min`, `~183 s/ep`). We inspected stdout at `10`, `20`, and `30` episodes (`1/10`, `3/20`, `4/30`) and stopped at `30/50` to avoid ~9+ hours of T4 runtime (passing `20/50` would have required `16/20 = 80%` on the remaining 20 starts). Because `probe_oracle_state_dp.py` writes `out_json` only after all three eval blocks complete and does not `torch.save` weights, **no per-episode JSON or saved checkpoint exists for the oracle probe**—only `g2b_results/oracle_state_dp3_t4_stdout.txt`. Consequently, `near_hole`, `align_strict`, `tight_2mm_3deg`, `r <= 21 mm` stratification, `2mm exec=2`, and `3mm exec=8` oracle metrics were **not measured**.
2. **Unfiltered Seeds & Unverified Start-State Parity in Oracle Probe:** The visual policies were evaluated on the frozen `heldout_PegInsertionSide2mm_100.h5` manifest (`seeds 100000..100099`) with exact state-match assertions. `probe_oracle_state_dp.py` regenerated starts from consecutive unfiltered seeds `100000..100029` via `env.reset(seed, reconfigure=True)` without loading the frozen H5 manifest and without screening for motion-planner solvability (where the scripted state-oracle planner solved only `31.7%` of random seeds in Step 1). That said, the oracle policy grasped cleanly on `25/30 (83.3%)` starts yet failed insertion on `21/25` grasped pegs, localizing the failure to post-grasp alignment/insertion rather than ungraspable pegs.
3. **Single-Run Scope of the Oracle Probe (Not a Universal State Ceiling):** The oracle probe tested one seed, `8,000` optimizer steps (`best@7k`, `val_loss = 0.00338`, rising to `0.00358` at `8k`; vs `20k–60k` steps for visual models), and fed absolute world-frame 34D coordinates through DP3's `state_mlp` (`64` out dims alongside a constant-zero `[1, 3]` dummy point cloud) with `exec_steps=8`. Validation diffusion MSE is not directly comparable across different observation modalities (`34D state` vs `1024×3 PC`) and is an imperfect proxy for closed-loop success. This probe falsifies the specific *DP3 + 500 MP demos + `pd_ee_delta_pose` perception-only* hypothesis; it does **not** claim 2 mm peg insertion is unsolvable from 34D state under other controllers, relative peg-to-hole encodings, recovery data, or RL.
4. **Latent `--resume` Best-Val Tracking Note:** In `step3_train_dp3_g2b.py`, resuming a run resets `best_val_loss = inf` in memory. This did not affect our `hand_attn` runs (single uninterrupted 20k-step sessions) or world-DP3 (`ckpt_final.pt`), but is documented for completeness.
5. **Plan 3 (`Lift3D`) Unexecuted:** Closed by Gate G2-b failure and static code inspection only; no measured Lift3D success rate exists.

---

## 5. Cross-Project Link

With Plans 2 & 3 cleanly closed as Option 5 HARD NO-GO (zero further Colab GPU spend), the project's positive empirical evidence for task-critical Level-of-Detail token allocation resides in **Plan 1 (`D:\scripts\771-plan1\experiments\E16_3dda_token_budget\PLAN1_FINAL_RESULTS.md`)**, spanning two RLBench precision manipulation tasks (`insert_onto_square_peg` and `place_shape_in_shape_sorter`).
