# E16_3dda_token_budget (Plan 1: RLBench · 3D Diffuser Actor)

- **Question:** Under a fixed visual-token budget $N$ on `insert_onto_square_peg` (2.5 mm/side, ±13° yaw), does 3D Diffuser Actor exhibit a clear token-budget bottleneck under Uniform truncation (Gate G1), and does fine-tuning with critical-region LoD allocation on Colab H100 recover performance over Uniform and equal-quota non-critical `LoD-ctrl`?
- **Phase / status:** Gate G1 PASSED ($N^* = 1024$); pre-H100 audit fixes (`PLAN1_AUDIT_FIX_LIST.md`: P0-1 equal-quota `lodctrl` + P1-1..P1-5) applied on branch `exp/plan1-rlbench-3dda` (worktree `D:\scripts\771-plan1`).
- **Locked Fine-Tuning Evaluation Protocol (P1-1, P1-5):**
  - Primary 75-episode paired closed-loop table evaluates the **equal-budget endpoint checkpoint `step_10000.pth`** across all 4 conditions (`dense`, `uniform_1024`, `lod_1024`, `lodctrl_1024`, `quaternion_format=wxyz`, `batch_size=32`, `lr=5e-5`), avoiding diffusion-noise val-loss vs closed-loop selection bias.
  - `best.pth` (lowest validation loss across steps `[0, 1000, ..., 10000]`) is retained as a supplementary diagnostic.
  - Closed-loop evaluations must use a distinct `--tag` per checkpoint (e.g., `ft_n1024_step10k_<cond>`); `run_e16.py` enforces checkpoint identity per `episodes.jsonl`.
- **Equal-Quota Non-Critical Control (`lodctrl`, P0-1):** Selects strictly `k_crit` non-critical (`~crit`) tokens nearest in world Euclidean distance to the distractor `ctrl_boxes` centers, matching `lod`'s exact foreground quota (`n_fg_kept == k_crit`) while keeping critical-region sampling uniform over the remaining background.
- **Env:** Isolated WSL conda env `~/e16/env` (Python 3.10, PyTorch 2.4.1+cu118, DGL 1.1.3, diffusers, CLIP, Open3D, PyRep + PerAct RLBench), reusing `~/e15/CoppeliaSim_Edu_V4_1_0_Ubuntu20_04` and `~/e15/extralib` read-only. Never modifies `~/e15/env`.
- **Minimal Diff:** Single gather hook in `token_budget.py` right after `context_feats = einops.rearrange(rgb_feats_pyramid[0], ...)` and `context = pcd_pyramid[0]` in `DiffuserActor.encode_inputs`, indexing both tensors with the same sorted index set `idx` before vision-language attention, gripper-history encoding, and second-stage FPS. `third_party/3d_diffuser_actor` stays unmodified.
- **How to run (WSL):**
  ```bash
  source ~/e16/env.sh
  cd /mnt/d/scripts/771-plan1
  # 1. Smoke test (DGL vs GPU FPS bit-for-bit, ROI 256^2 vs 32^2 alignment, 1 episode)
  python experiments/E16_3dda_token_budget/run_e16.py --mode smoke --episodes 0 --conds dense,uniform_1024,uniform_256 --tag g1_smoke
  # 2. Offline coverage across all 25 test episodes
  python experiments/E16_3dda_token_budget/run_e16.py --mode offline_cov --episodes 0-24 --conds dense,uniform_1024,lod_1024,lodctrl_1024,uniform_256,lod_256,lodctrl_256 --tag g1_cov
  # 3. Closed-loop Gate G1 (25 episodes x 3 reps = 75 rollouts)
  python experiments/E16_3dda_token_budget/run_e16.py --mode closed --episodes 0-24 --reps 0-2 --conds dense,uniform_1024,uniform_256 --tag g1_closed
  # 4. Statistical verdict
  python experiments/E16_3dda_token_budget/analyze_g1.py --closed "runs/E16_3dda_token_budget/g1_closed/episodes.jsonl" --cov runs/E16_3dda_token_budget/g1_cov/offline_cov.jsonl
  ```
- **Outputs:** Large logs/JSONL in `runs/E16_3dda_token_budget/<tag>/` (gitignored); summary tables & report here.
