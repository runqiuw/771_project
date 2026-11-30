"""Gate G2-b Step 4 (Colab G4 / RTX PRO 6000 GPU):
Closed-loop paired evaluation of trained official DP3 checkpoints on
PegInsertionSide{2mm,1mm,0p5mm}-v1 with GPU-vectorized environments (`num_envs`)
and identical online 512^2 default-shader float32 point-cloud sampling.

Evaluates on deterministic paired held-out seeds (default 10000..10099, n=100)
and reports strict insertion success rate + Wilson 95% CI + stage breakdown
(grasp rate, pre-insert alignment reach rate, min lateral error, max depth).

Usage:
  python experiments/E16_maniskill_lod/step4_eval_dp3_g2b.py \
      --dp3-repo /content/3D-Diffusion-Policy \
      --ckpt /content/runs/dp3_2mm_lod_s42/ckpt_final.pt \
      --env-id PegInsertionSide2mm-v1 \
      --sampler lod \
      --num-episodes 100 \
      --num-envs 16 \
      --out-json /content/drive/MyDrive/771_plan23/g2b/eval_2mm_lod_s42.json
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import sys
import time
from pathlib import Path
from typing import Deque, Dict, List, Optional

import gymnasium as gym
import numpy as np
import torch

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import envs_ms  # noqa: E402
import samplers_ms  # noqa: E402
from step3_train_dp3_g2b import (  # noqa: E402
    _ensure_dp3_importable,
    build_official_dp3_policy,
)


def wilson_ci_95(k: int, n: int) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    z = 1.959963984540054
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Gate G2-b Step 4: Paired closed-loop DP3 evaluation")
    p.add_argument("--dp3-repo", type=str, required=True)
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--env-id", type=str, default="PegInsertionSide2mm-v1")
    p.add_argument("--sampler", type=str, default=None, choices=["fps", "uniform", "lod", "lod_ctrl"])
    p.add_argument("--lod-frac", type=float, default=0.5)
    p.add_argument("--num-episodes", type=int, default=100)
    p.add_argument("--start-seed", type=int, default=10000, help="Held-out seed start (disjoint from training seeds)")
    p.add_argument("--num-envs", type=int, default=16, help="Vectorized GPU envs per batch")
    p.add_argument("--sim-backend", type=str, default="physx_gpu", choices=["physx_gpu", "physx_cpu"])
    p.add_argument("--max-steps", type=int, default=300)
    p.add_argument("--width", type=int, default=512)
    p.add_argument("--height", type=int, default=512)
    p.add_argument("--use-non-ema", action="store_true", help="Evaluate raw weights instead of EMA weights")
    p.add_argument("--early-stop-zero", type=int, default=0, help="If >0, stop early if first K episodes are 0/K")
    p.add_argument("--out-json", type=str, required=True)
    p.add_argument("--device", type=str, default="cuda:0")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    _ensure_dp3_importable(args.dp3_repo)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    sampler = args.sampler or cfg["sampler"]
    n_points = int(cfg["n_points"])
    n_obs_steps = int(cfg["n_obs_steps"])
    n_action_steps = int(cfg["n_action_steps"])

    policy = build_official_dp3_policy(
        n_points=n_points,
        state_dim=int(cfg["state_dim"]),
        action_dim=int(cfg["action_dim"]),
        horizon=int(cfg["horizon"]),
        n_obs_steps=n_obs_steps,
        n_action_steps=n_action_steps,
        encoder_output_dim=int(cfg["encoder_output_dim"]),
    )
    sd_key = "policy_state_dict" if args.use_non_ema else "ema_state_dict"
    policy.load_state_dict(ckpt[sd_key])
    policy.to(device)
    policy.eval()

    # For physx_cpu force num_envs=1; for physx_gpu use args.num_envs
    batch_envs = 1 if args.sim_backend == "physx_cpu" else min(args.num_envs, args.num_episodes)

    print(
        f"=== DP3 Closed-Loop Eval ===\n"
        f"ckpt={args.ckpt} ({sd_key})\n"
        f"env={args.env_id}, sampler={sampler}, N={n_points}, "
        f"episodes={args.num_episodes} (seeds {args.start_seed}..{args.start_seed+args.num_episodes-1}), "
        f"sim_backend={args.sim_backend}, num_envs={batch_envs}",
        flush=True,
    )

    env = gym.make(
        args.env_id,
        num_envs=batch_envs,
        obs_mode="none",
        control_mode="pd_ee_delta_pose",
        render_mode=None,
        sim_backend=args.sim_backend,
        render_backend="gpu",
        reconfiguration_freq=1,
        sensor_configs=envs_ms.make_peg_sensor_configs(
            width=args.width, height=args.height, shader_pack="default"
        ),
    )

    all_seeds = [args.start_seed + i for i in range(args.num_episodes)]
    ep_records: List[Dict[str, object]] = []
    t0 = time.perf_counter()

    for b_start in range(0, len(all_seeds), batch_envs):
        batch_seeds = all_seeds[b_start : b_start + batch_envs]
        valid_b = len(batch_seeds)
        # Pad final partial batch to batch_envs if needed
        if valid_b < batch_envs:
            padded_seeds = batch_seeds + [batch_seeds[-1]] * (batch_envs - valid_b)
        else:
            padded_seeds = batch_seeds

        # Note: ManiSkill3 accepts an int seed (which seeds all parallel envs deterministically)
        # or list/tensor of seeds on GPU. Use deterministic batch base seed if list unsupported.
        try:
            env.reset(seed=padded_seeds if batch_envs > 1 else padded_seeds[0])
        except Exception:
            env.reset(seed=padded_seeds[0])

        pc_hist: List[Deque[np.ndarray]] = [collections.deque(maxlen=n_obs_steps) for _ in range(batch_envs)]
        st_hist: List[Deque[np.ndarray]] = [collections.deque(maxlen=n_obs_steps) for _ in range(batch_envs)]

        ever_grasped = [False] * valid_b
        ever_aligned = [False] * valid_b
        ever_success = [False] * valid_b
        first_success_step = [-1] * valid_b
        min_lat_mm = [float("inf")] * valid_b
        max_depth_mm = [float("-inf")] * valid_b

        def _capture_obs(step_tag: int) -> None:
            pcs = envs_ms.extract_float_pointclouds_batched(
                env,
                camera_names=envs_ms.DEFAULT_CAMERAS,
                crop_bounds=envs_ms.DEFAULT_PEG_CROP_BOUNDS,
                need_rgb=False,
            )
            sts = envs_ms.extract_agent_pos(env)
            for i in range(batch_envs):
                xyz = pcs[i]["xyz"]
                seg = pcs[i]["seg"]
                masks = envs_ms.compute_peg_part_masks(env, xyz, seg, env_idx=i)
                idx = samplers_ms.sample_pointcloud_indices(
                    xyz,
                    sampler,
                    n_budget=n_points,
                    critical_mask=masks["critical"],
                    control_mask=masks["control"],
                    lod_frac=args.lod_frac,
                    seed=padded_seeds[i] * 1000 + step_tag,
                )
                pc_s = xyz[idx]
                st_s = sts[i]
                if len(pc_hist[i]) == 0:
                    for _ in range(n_obs_steps):
                        pc_hist[i].append(pc_s)
                        st_hist[i].append(st_s)
                else:
                    pc_hist[i].append(pc_s)
                    st_hist[i].append(st_s)

        _capture_obs(0)
        step = 0
        while step < args.max_steps:
            pc_batch = np.stack([np.stack(list(pc_hist[i]), axis=0) for i in range(batch_envs)], axis=0)
            st_batch = np.stack([np.stack(list(st_hist[i]), axis=0) for i in range(batch_envs)], axis=0)
            obs_dict = {
                "point_cloud": torch.from_numpy(pc_batch).to(device=device, dtype=torch.float32),
                "agent_pos": torch.from_numpy(st_batch).to(device=device, dtype=torch.float32),
            }
            with torch.no_grad():
                act_seq = policy.predict_action(obs_dict)["action"].detach().cpu().numpy()  # (B, n_action_steps, 7)

            for a_i in range(n_action_steps):
                if step >= args.max_steps:
                    break
                act_step = act_seq[:, a_i, :]
                if batch_envs == 1:
                    env.step(act_step[0])
                else:
                    env.step(torch.from_numpy(act_step).to(device=env.unwrapped.device, dtype=torch.float32))
                step += 1

                for i in range(valid_b):
                    m = envs_ms.compute_peg_stage_metrics(env, env_idx=i)
                    if m["is_grasped"]:
                        ever_grasped[i] = True
                    if m["is_alignment_phase"]:
                        ever_aligned[i] = True
                        min_lat_mm[i] = min(min_lat_mm[i], m["lateral_err_m"] * 1000.0)
                    max_depth_mm[i] = max(max_depth_mm[i], m["insertion_depth_m"] * 1000.0)
                    if m["success"] and not ever_success[i]:
                        ever_success[i] = True
                        first_success_step[i] = step

                if step < args.max_steps:
                    _capture_obs(step)

            if all(ever_success):
                break

        for i in range(valid_b):
            end_m = envs_ms.compute_peg_stage_metrics(env, env_idx=i)
            ep_records.append(
                {
                    "seed": int(batch_seeds[i]),
                    "success_final": bool(end_m["success"]),
                    "success_ever": bool(ever_success[i]),
                    "first_success_step": int(first_success_step[i]),
                    "ever_grasped": bool(ever_grasped[i]),
                    "ever_aligned": bool(ever_aligned[i]),
                    "min_align_lateral_err_mm": round(min_lat_mm[i], 3) if math.isfinite(min_lat_mm[i]) else None,
                    "max_insertion_depth_mm": round(max_depth_mm[i], 3) if math.isfinite(max_depth_mm[i]) else None,
                    "final_lateral_err_mm": round(end_m["lateral_err_m"] * 1000.0, 3),
                    "final_insertion_depth_mm": round(end_m["insertion_depth_m"] * 1000.0, 3),
                }
            )

        n_done = len(ep_records)
        k_ok = sum(1 for r in ep_records if r["success_ever"])
        k_grasp = sum(1 for r in ep_records if r["ever_grasped"])
        print(
            f"[Eval {sampler}] {n_done}/{args.num_episodes} | "
            f"success={k_ok}/{n_done} ({k_ok/n_done:.1%}) | "
            f"grasp={k_grasp}/{n_done} ({k_grasp/n_done:.1%}) | "
            f"elapsed={time.perf_counter()-t0:.1f}s",
            flush=True,
        )
        if args.early_stop_zero > 0 and n_done >= args.early_stop_zero and k_ok == 0:
            print(f"[Eval {sampler}] Early-stopping after 0/{n_done} successes.", flush=True)
            break

    env.close()

    n_eval = len(ep_records)
    k_ever = sum(1 for r in ep_records if r["success_ever"])
    k_final = sum(1 for r in ep_records if r["success_final"])
    k_grasp = sum(1 for r in ep_records if r["ever_grasped"])
    k_align = sum(1 for r in ep_records if r["ever_aligned"])
    ci_lo, ci_hi = wilson_ci_95(k_ever, n_eval)

    out_payload = {
        "ckpt": args.ckpt,
        "env_id": args.env_id,
        "sampler": sampler,
        "n_points": n_points,
        "sim_backend": args.sim_backend,
        "num_envs": batch_envs,
        "n_episodes": n_eval,
        "success_ever_count": k_ever,
        "success_ever_rate": round(k_ever / max(1, n_eval), 4),
        "success_ever_wilson95": [round(ci_lo, 4), round(ci_hi, 4)],
        "success_final_count": k_final,
        "success_final_rate": round(k_final / max(1, n_eval), 4),
        "grasp_rate": round(k_grasp / max(1, n_eval), 4),
        "align_reach_rate": round(k_align / max(1, n_eval), 4),
        "wall_sec": round(time.perf_counter() - t0, 2),
        "episodes": ep_records,
    }
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out_payload, f, indent=2)

    print("\n=== Eval Summary ===", flush=True)
    print(
        f"Env={args.env_id} | Sampler={sampler} | "
        f"Success(ever)={k_ever}/{n_eval} = {out_payload['success_ever_rate']:.1%} "
        f"(95% CI [{ci_lo:.1%}, {ci_hi:.1%}]) | "
        f"Grasp={out_payload['grasp_rate']:.1%} | Align={out_payload['align_reach_rate']:.1%}",
        flush=True,
    )
    print(f"Saved: {out_path}", flush=True)


if __name__ == "__main__":
    main()
