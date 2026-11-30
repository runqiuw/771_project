# E16_maniskill_lod

- **Question:** Under a fixed point budget ($N = 1024$) on real physical sub-millimeter / millimeter contact-rich insertion in ManiSkill3 (`PegInsertionSide` 2 / 1 / 0.5 mm and `PlugCharger-v1` 0.5 mm), does allocating points to task-critical local geometry (`LoD`) outperform `FPS`, `Uniform`, and equal-volume non-critical `LoD-ctrl` using unmodified official **DP3** (0 network edits, shared pre-sampling normalizer)?
- **Phase / status:** Plan 2 (mainline) · Gate **G2-a** implementation & verification (branch `exp/plan23-maniskill-lod`).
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
- **Conclusion:** Pending G2-a verification.
