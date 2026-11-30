# E16_maniskill_lod

- **Question:** Under a fixed point budget ($N = 1024$) on real physical sub-millimeter / millimeter contact-rich insertion in ManiSkill3 (`PegInsertionSide` 2 / 1 / 0.5 mm and `PlugCharger-v1` 0.5 mm), does allocating points to task-critical local geometry (`LoD`) outperform `FPS`, `Uniform`, and equal-volume non-critical `LoD-ctrl` using unmodified official **DP3** (0 network edits, shared pre-sampling normalizer)?
- **Phase / status:** Plan 2 (mainline) · **Gate G2-a PASS (2026-11-29)** · Ready for Gate **G2-b** (branch `exp/plan23-maniskill-lod`).
- **Env:**
  - Step 1 (CPU motion planning + `pd_joint_pos -> pd_ee_delta_pose` conversion): Colab CPU runtime (0 GPU compute units).
  - Step 2+ (512² `default`-shader float32 rendering, streaming zarr, parallel DP3 training & GPU-vectorized eval): Colab **G4** (NVIDIA RTX PRO 6000 96 GB, `cu128`, Vulkan ICD).
- **Fairness & minimal-diff contract:**
  1. Official `3D-Diffusion-Policy` (`DP3`) network has **0 lines modified**; only the input point-cloud sampler (`fps / uniform / lod / lod_ctrl` at $N=1024$) changes.
  2. Workspace crop, validity mask, and the DP3 `LinearNormalizer` statistics are computed **before sampling** and shared identically across all sampler groups.
  3. All `PegInsertionSide` variants register `max_episode_steps=300` (fixing the 100-step default truncation bug).
  4. Point clouds are extracted from SAPIEN `default` shader raw float32 `Position[..., :3]` transformed by `cam2world_gl` (avoiding ManiSkill's `int16` 1 mm quantization).
- **Go / No-Go Gates:**
  - **G2-a (Replay Fidelity & Visibility Gate, 30–50 demos):**
    1. Pure action-only closed-loop replay of converted `pd_ee_delta_pose` trajectories on 2 mm `PegInsertionSide` (`max_episode_steps=300`) achieves **≥ 90%** strict success.
    2. During alignment phase, 512² dual-camera (`base_camera` + `hand_camera`) raw critical points (peg tip + hole rim) median **≥ 50 pts**, and `FPS@1024` critical points median **≤ 25 pts** (or coverage **≤ 40%**).
    3. Extrapolated full-scale (500–1000 demos) zarr size and training time fit within Colab budget.
  - **G2-b (2 mm Off-the-Floor Gate, 500–1000 demos):**
    - Parallel-trained `DP3-FPS` / `DP3-LoD` on the same 2 mm zarr + shared normalizer evaluated on **≥ 50 (target 100) paired held-out initial states**: at least one group achieves **≥ 30%** strict insertion success.
- **How to run:**
  - Local unit tests (no ManiSkill needed): `PYTHONPATH=src:experiments/E16_maniskill_lod pytest tests experiments/E16_maniskill_lod/test_e16_samplers.py`
  - Colab Step 1 (CPU): `python experiments/E16_maniskill_lod/step1_generate_and_convert.py --num-traj 50 --out-dir /content/drive/MyDrive/771_plan23/g2a`
  - Colab Step 2 (G4 GPU): `python experiments/E16_maniskill_lod/step2_render_and_audit_g2a.py --traj-path /content/drive/MyDrive/771_plan23/g2a/peg2mm_pd_ee_delta_pose.h5 --out-dir /content/drive/MyDrive/771_plan23/g2a`
  - Colab Step 3 (G4 GPU, after G2-a PASS): `python experiments/E16_maniskill_lod/step3_train_dp3_g2b.py --zarr-path ... --shared-norm ... --sampler lod --out-dir ...`
  - Colab Step 4 (G4 GPU): `python experiments/E16_maniskill_lod/step4_eval_dp3_g2b.py --ckpt ... --env-id PegInsertionSide2mm-v1 --sampler lod --num-episodes 100 --num-envs 32`
- **Outputs:** Small reports/figures in `experiments/E16_maniskill_lod/`; large `.h5`, `.zarr`, checkpoints in Google Drive `MyDrive/771_plan23/` or `runs/E16_maniskill_lod/` (gitignored).
- **Conclusion (Gate G2-a PASS, see `g2a_results/g2a_step{1,2}_report.json`):**
  1. **Replay fidelity (CPU, 50 demos, `max_episode_steps=300`):** `50/54 = 92.6%` conversion & e2e success (`50/50 = 100.0%` strict pure-action replay; `50/50` GPU-rendered replay consistency); EE episode len p50 = `142.5`, max = `220`; arm saturation mean `0.95%`; `4.11 s/traj` on 4 CPU workers (~68 min for 1000 demos).
  2. **Float32 precision & alignment visibility (`512²` dual-camera `default` shader, 2,570 alignment frames):** float32 surface error p50 = `0.00001 mm` (vs ManiSkill `int16` p50 `0.304 mm`), dual-camera registration residual `0.00001 mm`; raw critical pts p50 = `505.5` (peg tip `71.0`, hole rim `407.0`). At `N=1024`: `FPS` retains only `7.0` critical pts (`cov@2mm = 4.3%`, `cov@5mm = 19.7%`), `Uniform` `1.0` pt (`0.9%`), `LoD-ctrl` `5.0` pts (`3.0%`), while **`LoD` retains `505.5` pts (`cov@2mm = 100.0%`, `cov@5mm = 100.0%`)**.
  3. **Storage & throughput:** all 4 zarr stores = `305.9 MB` for 50 eps → **`2.99 GB` (500 eps) / `5.97 GB` (1000 eps)**; `19.3 s/ep` with audit (`7.64 fr/s` on L4 + 10 CPU workers). **Gate G2-a PASS -> unlocked Gate G2-b.**
