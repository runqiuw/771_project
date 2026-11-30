# E16_maniskill_lod

- **Question:** Under a fixed point budget ($N = 1024$) on real physical millimeter / sub-millimeter contact-rich insertion in ManiSkill3 (`PegInsertionSide` 2 / 1 / 0.5 mm and later `PlugCharger-v1` 0.5 mm), does allocating points to task-critical local geometry (`LoD`) outperform `FPS`, `Uniform`, and quota-matched equal-volume non-critical `LoD-ctrl` using unmodified official **DP3** (`@47385d9`, 0 network edits, shared train-only pre-sampling normalizer)?
- **Phase / status:** Plan 2 (mainline, branch `exp/plan23-maniskill-lod`) · **Audit-hardened code ready for 15-min Joint G4 Smoke Test** before launching full-scale 500–1000 ep Gate **G2-b**.

---

## Verification Status (Strictly Separated)

1. **Verified on Colab CPU High-RAM & NVIDIA L4 (50-demo Gate G2-a, `g2a_results/g2a_step{1,2}_report.json`):**
   - **Step 1 (CPU, 50 demos, `PegInsertionSide2mm-v1`, `max_episode_steps=300`):** `50/54 = 92.6%` conversion & e2e success (`50/50 = 100.0%` strict pure-action replay); EE len p50 = `142.5`, max = `220`; arm saturation mean `0.95%`; `4.11 s/traj` on 4 CPU workers.
   - **Step 2 (L4 GPU render + CPU physics, 512² `default` shader, 2,570 alignment frames):** float32 surface error p50 = `0.00001 mm`, dual-camera top-face z residual `0.00001 mm`, `50/50` GPU-rendered replay consistency; raw critical pts p50 = `505.5` (`peg_tip = 71.0`, `hole_rim = 407.0`); at `N=1024`, `FPS` retains only `7.0` critical pts (`cov@2mm = 4.3%`, `cov@5mm = 19.7%`) vs `LoD` `505.5` pts (`cov@2mm = 100.0%`). All 4 zarr stores = `305.9 MB` (`2.99 GB / 500 eps`, `5.97 GB / 1000 eps`).
   - **Local CPU unit tests:** All G2-a audit fixes (`P0-1`, `P0-3`, `P0-5`, `P0-6`, `P0-7`, `P1-2` analytic masks, `P1-3`, `P1-4`, `P1-5`, `P1-7`, `P1-8`, `P2-1`, `P2-2`, `P2-3`, `P2-4`) covered in `test_e16_samplers.py`.
2. **Pending 15-min Joint G4 (RTX PRO 6000 96 GB, `sm_120`) Smoke Test (`run_g4_smoke_colab.sh`):**
   - `P0-4`: Replay all 50 verified CPU demos on `physx_gpu` (`B=1` & `B=8`) to verify GPU IK fidelity, TCP/peg-head drift, `per_scene_id`, and batched float32 residual.
   - `P1-2`: Per-camera occlusion audit of `seed 6 / step 70..74` and tip/rim/both zero-visibility rates across all 50 demos.
   - `P1-1`: Table actor fraction & `z_min ∈ {-0.005, +0.003, +0.005}` crop ablation to freeze formal workspace crop.
   - `P0-2`: Freeze 100-ep held-out manifest (`seeds 100000..100099`) and verify exact fingerprint restoration on `physx_gpu` across `B=1, 2, 16` and shuffled order.
   - `P0-1 / P0-7 / P1-4 / P1-7 / P1-9 / P1-10`: Real unmodified official DP3 (`@47385d9`) 4-step train + interrupt + 4-step `--resume`, fresh-process Step 4 reload + 2-run determinism + `~4x` render reduction + provenance mismatch rejection on `cu128` G4 hardware.
3. **Subsequent Full-Scale Experiments (after Joint G4 Smoke PASS):**
   - Gate **G2-b** (`PegInsertionSide2mm-v1`, 500–1000 demos, `60,000` optimizer steps, 100 frozen paired held-out episodes) -> clearance scaling (`1 mm`, `0.5 mm`) -> `PlugCharger-v1` (0.5 mm).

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
- **Step 1 (Colab CPU High-RAM, 0 GPU CU):**
  ```bash
  # Pilot (50 eps) or Production (500 eps):
  python experiments/E16_maniskill_lod/step1_generate_and_convert.py \
      --mode production --env-id PegInsertionSide2mm-v1 --num-traj 500 --num-procs 4 \
      --out-dir /content/g2b_step1 --out-name peg2mm_500_pd_ee_delta_pose.h5
  ```
- **Step 2 (Colab G4 GPU, verified streaming Zarr + train-only normalizer + manifest):**
  ```bash
  python experiments/E16_maniskill_lod/step2_render_and_audit_g2a.py \
      --mode production --traj-path /content/g2b_step1/peg2mm_500_pd_ee_delta_pose.h5 \
      --out-dir /content/g2b_step2 --zarr-dir /content/zarr_g2b \
      --methods fps,lod --z-min -0.005 --skip-audit --width 512 --height 512 --n-points 1024 --lod-frac 0.5
  ```
- **Step 3 (Colab G4 GPU, unmodified official DP3 `@47385d9`, fixed 60k step budget + resumable):**
  ```bash
  python experiments/E16_maniskill_lod/step3_train_dp3_g2b.py \
      --dp3-repo /content/3D-Diffusion-Policy \
      --zarr-path /content/zarr_g2b/PegInsertionSide2mm-v1_lod_n1024.zarr \
      --shared-norm /content/zarr_g2b/PegInsertionSide2mm-v1_shared_normalizer.npz \
      --sampler lod --seed 42 --max-steps 60000 --save-every-steps 20000 --batch-size 128 \
      --out-dir /content/runs/dp3_2mm_lod_s42 \
      --sync-dir /content/drive/MyDrive/771_plan23/g2b/dp3_2mm_lod_s42
  ```
- **Step 4a (Freeze 100-ep held-out initial-state manifest once per task):**
  ```bash
  python experiments/E16_maniskill_lod/step4_eval_dp3_g2b.py \
      --freeze-init-manifest /content/drive/MyDrive/771_plan23/g2b/heldout_2mm_100.h5 \
      --env-id PegInsertionSide2mm-v1 --start-seed 100000 --num-episodes 100 --sim-backend physx_cpu
  ```
- **Step 4b (Paired closed-loop evaluation on frozen manifest, strict final @ step 300):**
  ```bash
  python experiments/E16_maniskill_lod/step4_eval_dp3_g2b.py \
      --dp3-repo /content/3D-Diffusion-Policy \
      --ckpt /content/runs/dp3_2mm_lod_s42/ckpt_final.pt \
      --init-manifest /content/drive/MyDrive/771_plan23/g2b/heldout_2mm_100.h5 \
      --num-episodes 100 --num-envs 16 --max-steps 300 \
      --out-json /content/drive/MyDrive/771_plan23/g2b/eval_2mm_lod_s42.json
  ```
- **Step 4c (Paired statistical comparison: diff, bootstrap 95% CI, exact McNemar p):**
  ```bash
  python experiments/E16_maniskill_lod/step4_eval_dp3_g2b.py \
      --compare-a /content/drive/MyDrive/771_plan23/g2b/eval_2mm_lod_s42.json \
      --compare-b /content/drive/MyDrive/771_plan23/g2b/eval_2mm_fps_s42.json
  ```
