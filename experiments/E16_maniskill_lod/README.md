# E16_maniskill_lod

- **Question:** Under a fixed point budget ($N = 1024$) on real physical millimeter / sub-millimeter contact-rich insertion in ManiSkill3 (`PegInsertionSide` 2 / 1 / 0.5 mm and later `PlugCharger-v1` 0.5 mm), does allocating points to task-critical local geometry (`LoD`) outperform `FPS`, `Uniform`, and quota-matched equal-volume non-critical `LoD-ctrl` using unmodified official **DP3** (`@47385d9`, 0 network edits, shared train-only pre-sampling normalizer)?
- **Phase / status:** Plan 2 & Plan 3 (branch `exp/plan23-maniskill-lod`) · **CLOSED — Option 5 HARD NO-GO** (Gate G2-a PASS; Gate G2-b FAIL across World-DP3 `0–1%`, Hand-Frame Adapt3R Attention DP3 `0–1%`, and 34D Oracle-State DP3 `4/30 = 13.3%`; Plan 3 `Lift3D` gated off, not executed). See **[PLAN2_FINAL_REPORT.md](PLAN2_FINAL_REPORT.md)** and archived artifacts in **`g2b_results/`**.

---

## Verification Status (Strictly Separated)

1. **Verified on Colab CPU High-RAM & NVIDIA L4 (50-demo Gate G2-a + Joint Smoke Suite, `g2a_results/g2a_step{1,2}_report.json` & `g2a_results/g4_joint_smoke_report.json`):**
   - **Step 1 (CPU, 50 demos, `PegInsertionSide2mm-v1`, `max_episode_steps=300`):** `50/54 = 92.6%` conversion & e2e success (`50/50 = 100.0%` strict pure-action replay); EE len p50 = `142.5`, max = `220`; arm saturation mean `0.95%`; `4.11 s/traj` on 4 CPU workers.
   - **P0-4 (`physx_cpu` vs `physx_cuda` replay fidelity on all 50 verified demos):** `physx_cpu (B=1)` = **50/50 (100%)** (`98.1 s`); `physx_cuda (B=1)` = **4/50 (8%)** (`TCP drift p50/p95 = 6.52 / 85.48 mm`, `PegHead drift = 2.46 / 92.81 mm`; all 46 failures reached strict alignment then jammed at the 2 mm rim); `physx_cuda (B=8)` = `1/16`, with `agent_pos_shape_ok=True`, `per_scene_id_ok=True`, batched float32 surface residual `p50/p95 = 0.0 / 0.0001 mm`. **Decision:** lock evaluation physics to `physx_cpu` + GPU rendering (matching data collection 100%).
   - **P1-1 (Table crop ablation across 50 demos):**
     - `z_min = -0.005 m`: `raw_tot = 429k` (`table = 60.4%`, `FPS table = 74.8%`), `raw_crit = 493.0`, `FPS crit = 7.0` (`cov@2mm = 4.44%`), `LoD = 493.0` (`100%`).
     - **`z_min = +0.003 m` (recommended formal default):** `raw_tot = 171k` (**`table = 0.0%`**, 2.5× smaller cloud), **`raw_crit = 493.0` (0 critical points lost, `both_zero = 5.59%` unchanged)**, **`FPS crit = 24.0` (`cov@2mm = 16.36%`)** vs `LoD = 493.0` (`cov@2mm = 100.0%`).
   - **P1-2 (`seed 6 / step 72` per-camera occlusion audit):** Confirmed 100% physical occlusion + FoV (0 code/crop bug): in `base_camera`, both `peg_tip_center` and `hole_mouth_center` project behind `panda_hand` (`id=10`); in `hand_camera`, both project outside image FoV (`v = -285, -587`). Across all 2,570 alignment frames: `peg_tip_zero = 14.55%`, `hole_rim_zero = 12.96%`, `both_zero = 6.73%`; `ctrl_shortfall = 0.0%` (`raw_peg_tail p50 = 5,633.5`, `raw_box_ctrl p50 = 0.0`).
   - **P0-2 (Frozen 100-ep held-out manifest `heldout_PegInsertionSide2mm_100.h5`, `seeds 100000..100099`):** Restored across `gpu_B1`, `gpu_B2`, `gpu_B16_ordered`, `gpu_B16_shuffled` with `all_pass=True`, `max_fingerprint_diff <= 5e-7`.
   - **P0-1 / P0-7 / P1-4 / P1-7 / P1-10 (Real unmodified official DP3 `@47385d9` on L4 `torch=2.11.0+cu128`):** `Step 2 (10-ep zarr)` PASS (`129.9 s`) -> `Step 3 part1 (0->4)` PASS (`22.7 s`, `ema_step=4`) -> `Step 3 part2 (--resume 4->8)` PASS (`30.5 s`, `ema_step=8`) -> `Step 4` fresh-process reload × 2 PASS (`18.3 s` each, `determinism_ok=True`, `renders=24/96 = 0.25`, exact 4× savings) + `P0-7` mismatch rejection PASS in both `S3` and `S4`.
   - **Local CPU unit tests:** `pytest -v tests/ experiments/E16_maniskill_lod/test_e16_samplers.py` = **73/73 passed** (including AST cross-module symbol/kwarg/CLI audit).
2. **Remaining Hardware Check (when G4 capacity is available):**
   - `P1-9` G4 (`RTX PRO 6000 96 GB, sm_120`) CUDA smoke & multi-process training throughput benchmark (Colab G4 & A100 returned `AssignFailure [4]` out-of-capacity during the 2026-11-30 smoke window, so the suite ran on L4).
3. **Subsequent Full-Scale Experiments (Ready to Launch Once Parameters Frozen):**
   - Gate **G2-b** (`PegInsertionSide2mm-v1`, 500–1000 demos, `z_min=+0.003`, `60,000` optimizer steps, 100 frozen paired held-out episodes on `physx_cpu` + GPU render) -> clearance scaling (`1 mm`, `0.5 mm`) -> `PlugCharger-v1` (0.5 mm).

---

## Fairness, Provenance & Oracle Boundary Contract

1. **Zero edits to official DP3 (`@47385d9`):** Only the input point-cloud sampler (`fps / uniform / lod / lod_ctrl` at $N=1024$) changes; `shape_meta` is passed as an `OmegaConf.DictConfig` (`P0-1`).
2. **Oracle information boundary (`P0-7`):** `LoD` and `LoD-ctrl` explicitly use simulator ground-truth segmentation (`per_scene_id`) and object poses/extents (**oracle geometry-guided point-budget allocation**) to isolate the point-allocation bottleneck under a fixed $N=1024$ budget. `LoD-ctrl` targets an equal-volume non-critical patch (`peg_tail | box_ctrl`, `MASK_VERSION = v2_equal_vol_oracle_gt`, no half-box fallback) with quota matched to `LoD` and falls back identically to full-cloud `FPS` whenever `crit == 0` (`P0-5`).
3. **Leak-free shared normalizer (`P1-3`):** Pre-sampling min/max statistics are accumulated per episode and fitted **strictly on the train split only** (`shared_normalizer.npz`, SHA256-verified in `dataset_manifest.json`, Zarr `meta.attrs`, and checkpoints).
4. **Provenance lock (`P0-7`):** Step 3 refuses mismatched Zarr / normalizer / manifest; Step 4 restores `env_id`, `sampler`, `lod_frac`, `z_min`, `crop_bounds`, and resolution from checkpoint config (cross-setting eval requires `--allow-cross-eval`).
5. **Primary evaluation endpoint (`P0-3`, `P2-3`):** **Strict final insertion success at fixed `max_steps=300`** (`k_final / n` + Wilson 95% CI), evaluated on a frozen held-out initial-state manifest (`seeds >= 100000`, verified disjoint from `train ∪ val`). Main comparison tables report **paired `LoD - FPS` difference + paired bootstrap 95% CI + exact two-sided McNemar p-value**. Secondary metrics: `success_ever`, `first_success_step`, `sustained_success_steps`, `grasp_rate`, `near_hole_rate`, and `align_strict_rate` (`ang <= 15 deg, lat <= 15 mm`). Early stopping (`--early-stop-zero`) is restricted to `--pilot-mode`.

---

## Reproducible Commands

- **Local unit tests (CPU, no ManiSkill required):**
  ```bash
  PYTHONPATH=src:experiments/E16_maniskill_lod pytest -v tests/ experiments/E16_maniskill_lod/test_e16_samplers.py
  ```
- **Joint 15-min Colab G4 Smoke & Diagnostic Suite:**
  ```bash
  bash /content/drive/MyDrive/771_plan23/code/E16_maniskill_lod/run_g4_smoke_colab.sh
  ```
- **1-Minute G4 (`sm_120`) CUDA/Vulkan/DP3 Preflight Gate (run FIRST on real G4 before G2-b):**
  ```bash
  STAGE=preflight REQUIRE_SM120=1 bash /content/drive/MyDrive/771_plan23/code/E16_maniskill_lod/run_g2b_colab.sh
  ```
- **Step 1 (Colab CPU High-RAM, 0 GPU CU):**
  ```bash
  # Pilot (50 eps) or Production (500 eps):
  python experiments/E16_maniskill_lod/step1_generate_and_convert.py \
      --mode production --env-id PegInsertionSide2mm-v1 --num-traj 500 --num-procs 4 \
      --out-dir /content/g2b_step1 --out-name peg2mm_500_pd_ee_delta_pose.h5
  ```
- **Step 2 (Colab G4 GPU, verified streaming Zarr + train-only normalizer + manifest, frozen `z_min=+0.003`):**
  ```bash
  python experiments/E16_maniskill_lod/step2_render_and_audit_g2a.py \
      --mode production --traj-path /content/g2b_step1/peg2mm_500_pd_ee_delta_pose.h5 \
      --out-dir /content/g2b_step2 --zarr-dir /content/zarr_g2b \
      --methods fps,lod --z-min 0.003 --skip-audit --width 512 --height 512 --n-points 1024 --lod-frac 0.5
  ```
- **Step 3 (Colab G4 GPU, unmodified official DP3 `@47385d9`, fixed 60k step budget + resumable):**
  ```bash
  python experiments/E16_maniskill_lod/step3_train_dp3_g2b.py \
      --dp3-repo /content/3D-Diffusion-Policy \
      --zarr-path /content/zarr_g2b/PegInsertionSide2mm-v1_lod_n1024.zarr \
      --shared-norm /content/zarr_g2b/PegInsertionSide2mm-v1_shared_normalizer.npz \
      --sampler lod --expected-z-min 0.003 --seed 42 --max-steps 60000 --save-every-steps 20000 --batch-size 128 \
      --out-dir /content/runs/dp3_2mm_lod_s42 \
      --sync-dir /content/drive/MyDrive/771_plan23/g2b/dp3_2mm_lod_s42
  ```
- **Step 4a (Freeze 100-ep held-out initial-state manifest once per task; already frozen for 2mm on Drive):**
  ```bash
  python experiments/E16_maniskill_lod/step4_eval_dp3_g2b.py \
      --freeze-init-manifest /content/drive/MyDrive/771_plan23/g2b/heldout_2mm_100.h5 \
      --env-id PegInsertionSide2mm-v1 --start-seed 100000 --num-episodes 100 --sim-backend physx_cpu
  ```
- **Step 4b (Paired closed-loop evaluation on frozen manifest, default `physx_cpu` + GPU render, 4-way sharded + merge):**
  ```bash
  CKPT=/content/runs/dp3_2mm_lod_s42/ckpt_final.pt \
  OUT_JSON=/content/drive/MyDrive/771_plan23/g2b/eval_2mm_lod_s42.json \
  INIT_MANIFEST=/content/drive/MyDrive/771_plan23/g2a/g4_smoke_report/heldout_PegInsertionSide2mm_100.h5 \
  NUM_SHARDS=4 bash experiments/E16_maniskill_lod/run_step4_sharded.sh
  ```
- **Step 4c (Paired statistical comparison: diff, bootstrap 95% CI, exact McNemar p):**
  ```bash
  python experiments/E16_maniskill_lod/step4_eval_dp3_g2b.py \
      --compare-a /content/drive/MyDrive/771_plan23/g2b/eval_2mm_lod_s42.json \
      --compare-b /content/drive/MyDrive/771_plan23/g2b/eval_2mm_fps_s42.json
  ```
