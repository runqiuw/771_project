# E16: Level-of-Detail 3D Point Selection for 3D Diffuser Actor

Self-contained implementation and archived results for **Task- and Stage-Aware Level of Detail for Precision Manipulation** on RLBench `insert_onto_square_peg` (`2.5 mm` per-side clearance, `±13.0°` yaw tolerance).

See [`RESULTS.md`](RESULTS.md) for the complete verified tables, latency breakdown, failure analysis, and statistical disclosures.

## Method Summary
- **Hook Point:** Immediately after `CLIP + FPN` outputs `4,096` 3D feature points and before `VL-Attn → 5× FPS → 3D Diffusion` (`0` edits to upstream `third_party/3d_diffuser_actor@4faf00b`).
- **Localization & Tracking:** Step-0 VLM 2D box grounding (`gemini-pro` blind multimodal grounding, frozen cache in `vlm_grounding_cache.json`, lifting utils in `vlm_grounding.py`) → calibrated RGB-D 3D lifting (`2.1 / 1.1 mm` median error) → causal grasp-anchored rigid tracking (`vlm_tracker.py`, `75/75` latched, `0` extra VLM calls).
- **Point Selection (`token_budget.py`, `crit_cap = 0.5`):**
  - `dense` (**Full 100%**): all `4,096 → 819` points
  - `lod_1024` (**GT Boxes 25% upper bound**): critical points inside simulator GT boxes (`regions.py`) + random background → `1,024 → 204` points
  - `vlm_lod_h1_1024` (**Ours 25% LoD**): critical points inside VLM-tracked 3D boxes + random background → `1,024 → 204` points
  - `stride2_1024` (**Uniform Grid 25%**): deterministic `16×16` per-view spatial stride → `1,024 → 204` points
  - `uniform_1024` (**Random 25%**): uniform random subset → `1,024 → 204` points

## Commands

```bash
# 0. Recompute headline SRs, 95% Wilson CIs & exact 2^nz cluster p-values from tracked results/ (CPU only)
python experiments/E16_3dda_token_budget/analyze_v3_final.py --from-results

# 1. Wire WSL env vars + PyRep/RLBench inside an existing Python 3.10 + PyTorch 2.4.1+cu118 + DGL 1.1.3 env
COPPELIASIM_ROOT=/path/to/CoppeliaSim_Edu_V4_1_0_Ubuntu20_04 bash experiments/E16_3dda_token_budget/setup_wsl_env.sh
source ~/e16/env.sh

# 2. Fine-tune a 25% H1 condition for 10,000 steps (drop --vlm-cache for non-VLM arms)
python experiments/E16_3dda_token_budget/finetune_e16.py \
  --cond vlm_lod_h1_1024 \
  --data-dir data/e16_insert_peg_256 \
  --init-ckpt third_party/3d_diffuser_actor/train_logs/diffuser_actor_peract.pth \
  --out-dir runs/E16_3dda_token_budget/ft_ckpts/vlm_lod_h1_1024 \
  --vlm-cache experiments/E16_3dda_token_budget/vlm_grounding_cache.json \
  --train-iters 10000 --batch-size 32 --num-workers 2 --lr 5e-5 --wd 5e-4 \
  --grad-clip 1.0 --image-rescale 0.75,1.25 --quaternion-format wxyz \
  --fps-factor 5 --crit-cap 0.5 --val-freq 1000 --save-freq 2000 --seed 0 --bf16

# 3. Closed-loop paired evaluation (25 unseen test scenes x 3 repeats = 75 rollouts)
python experiments/E16_3dda_token_budget/run_e16.py \
  --mode closed --episodes 0-24 --reps 0-2 \
  --conds vlm_lod_h1_1024 \
  --data-dir data/rlbench_test \
  --checkpoint runs/E16_3dda_token_budget/ft_ckpts/vlm_lod_h1_1024/step_10000.pth \
  --vlm-cache experiments/E16_3dda_token_budget/vlm_grounding_cache.json \
  --tag ft_v3_vlm_lod_h1_1024_step10k

# 4. Interleaved B=1, L=1 GPU latency & FLOPs benchmark
python experiments/E16_3dda_token_budget/bench_h1_b1_l1.py
```

## Archived Outputs (`results/`)
- [`results/insert_peg_v3_step10000.jsonl`](results/insert_peg_v3_step10000.jsonl) — `150` paired rollouts (`vlm_lod_h1_1024`, `stride2_1024`)
- [`results/insert_peg_ft_step10000.jsonl`](results/insert_peg_ft_step10000.jsonl) — matched comparators (`dense`, `lod_1024`, `uniform_1024`, plus exploratory `lodctrl_1024`)
- [`results/v3_stats_summary.json`](results/v3_stats_summary.json) — paired statistics, 95% Wilson CIs, retention & grasp yaw diagnostics
- [`results/h1_latency_cold_5cond.json`](results/h1_latency_cold_5cond.json) — cold 5-condition RTX 4060 `B=1, L=1` latency, GFLOPs & VRAM benchmark (reported in `RESULTS.md` & slides)
- [`results/h1_latency_flops_b1_l1.json`](results/h1_latency_flops_b1_l1.json) — warm 7-condition RTX 4060 benchmark (identical FLOPs/VRAM, ~1.5× higher absolute ms due to thermal state)
- [`results/e16_3d_pointcloud_viewer.html`](results/e16_3d_pointcloud_viewer.html) — standalone interactive 3D WebGL viewer of real post-FPS point clouds (Chinese UI, 9 schemes across 25%/50%/100%)
