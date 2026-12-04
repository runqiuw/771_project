"""Stage 6 True B=1, L=1 Latency, FlopCounterMode GFLOPs, and Peak VRAM Benchmark for E16 v2.

Fixes v1 cache_and_bench_e16.py's L=2 mismatch by using exact closed-loop rollout shapes:
  - B = 1, L = interpolation_length - 1 = 1 (fake_traj: (1, 1, 8), traj_mask: (1, 1), cond_data: (1, 1, 9))
  - Uses real cached Step-0 test scenes from step0_cache_insert_peg/ and frozen VLM boxes
    from vlm_grounding_cache.json (zero oracle input in selection).
  - Benchmarks:
      1. dense              (4096 -> 819 stock 5x FPS, bypass_fps=False)
      2. feat_fps_204       (Hook H2, 4096 -> 204 feature FPS, bypass_fps=True)
      3. vlm_lod_fixed_204  (Hook H2, 32+32+140 radial LoD + feature FPS, bypass_fps=True)
      4. vlm_lod_stage_204  (Hook H2, 48+16+140 open & 16+48+140 closed, bypass_fps=True)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import einops
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
DDA_DIR = os.path.join(ROOT, "third_party", "3d_diffuser_actor")
E15_DIR = os.path.join(ROOT, "experiments", "E15_sam2act_local_coarsening")

sys.path.insert(0, HERE)
sys.path.insert(0, DDA_DIR)
sys.path.insert(0, E15_DIR)

import token_budget
import vlm_tracker
from run_e16 import (
    DEFAULT_BOUNDS,
    DEFAULT_INSTR,
    load_3dda_model,
    make_history_inputs,
)


def _ev_ms(fn):
    e0 = torch.cuda.Event(enable_timing=True)
    e1 = torch.cuda.Event(enable_timing=True)
    e0.record()
    out = fn()
    e1.record()
    torch.cuda.synchronize()
    return out, float(e0.elapsed_time(e1))


@torch.no_grad()
def _timed_breakdown_b1_l1(model, sc, cond: str, stage_flag: int, seed: int):
    rgb_01 = sc["rgb_01"]
    pcd_norm = sc["pcd_norm"]
    instr_in = sc["instr"]
    cg = sc["cg"]
    vlm_ring = [sc["vlm_ring"]]
    vlm_pil = [sc["vlm_pillar"]]
    is_v2 = token_budget.is_v2_cond(cond)

    # 1. CLIP RN50 + FPN backbone
    (rgb_feats_pyramid, pcd_pyramid), clip_ms = _ev_ms(
        lambda: model.encoder.encode_images(rgb_01, pcd_norm)
    )
    context_feats = einops.rearrange(rgb_feats_pyramid[0], "b ncam c h w -> b (ncam h w) c")
    context = pcd_pyramid[0]

    # 2. Instruction + Vision-Language Attention (Hook H2 runs VL attention on all 4096 tokens)
    def _vl():
        instr_feats, _ = model.encoder.encode_instruction(instr_in)
        cf = model.encoder.vision_language_attention(context_feats, instr_feats)
        return instr_feats, cf

    (instr_feats, context_feats), vl_ms = _ev_ms(_vl)

    # 3. Token Selection / FPS
    if is_v2:
        def _sel_v2():
            cw = model.unnormalize_pos(context)
            idx, info = token_budget.select_v2_token_indices(
                context_feats=context_feats,
                context_world=cw,
                cond=cond,
                vlm_ring_boxes=vlm_ring if "vlm_lod" in cond else [],
                vlm_pillar_boxes=vlm_pil if "vlm_lod" in cond else [],
                stage_flags=[stage_flag],
            )
            cf_g = torch.gather(context_feats, 1, idx.unsqueeze(-1).expand(-1, -1, context_feats.shape[-1]))
            cx_g = torch.gather(context, 1, idx.unsqueeze(-1).expand(-1, -1, 3))
            return cf_g, cx_g, info

        (context_feats, context, info), sel_fps_ms = _ev_ms(_sel_v2)

        def _grip_pe():
            ag, _ = model.encoder.encode_curr_gripper(cg, context_feats, context)
            fp_f = context_feats.transpose(0, 1)
            fp_p = model.encoder.relative_pe_layer(context)
            return ag, fp_f, fp_p

        (adaln_gripper_feats, fps_feats, fps_pos), grip_pe_ms = _ev_ms(_grip_pe)
        n_kept = int(info["n_kept"])
        n_post_fps = int(info["n_kept"])
    else:
        # Stock dense path: encode_curr_gripper on 4096, then 5x FPS (4096 -> 819)
        def _grip_dense():
            ag, _ = model.encoder.encode_curr_gripper(cg, context_feats, context)
            cp = model.encoder.relative_pe_layer(context)
            return ag, cp

        (adaln_gripper_feats, context_pos), grip_pe_ms = _ev_ms(_grip_dense)

        def _fps_dense():
            cf_t = context_feats.transpose(0, 1)
            npts, _, ch = cf_t.shape
            n_fps = max(npts // model.encoder.fps_subsampling_factor, 1)
            fps_inds = token_budget.gpu_farthest_point_sampler(
                context_feats.to(torch.float64), n_fps, start_idx=0
            )
            exp_f = fps_inds.unsqueeze(-1).expand(-1, -1, ch)
            fp_f = torch.gather(cf_t, 0, einops.rearrange(exp_f, "b npts c -> npts b c"))
            _, _, ch_p, npos = context_pos.shape
            exp_p = fps_inds.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, ch_p, npos)
            fp_p = torch.gather(context_pos, 1, exp_p)
            return fp_f, fp_p, n_fps

        (fps_feats, fps_pos, n_fps), sel_fps_ms = _ev_ms(_fps_dense)
        n_kept = 4096
        n_post_fps = int(n_fps)

    # 4. 100-step DDPM denoising loop at TRUE L=1
    fixed_inputs = (context_feats, context, instr_feats, adaln_gripper_feats, fps_feats, fps_pos)
    cond_data = torch.zeros((1, 1, cg.shape[-1]), device=rgb_01.device)
    cond_mask = torch.zeros_like(cond_data, dtype=torch.bool)
    _, denoise_ms = _ev_ms(lambda: model.conditional_sample(cond_data, cond_mask, fixed_inputs))

    return {
        "n_kept": n_kept,
        "n_post_fps": n_post_fps,
        "clip_ms": clip_ms,
        "vl_ms": vl_ms,
        "sel_fps_ms": sel_fps_ms,
        "grip_pe_ms": grip_pe_ms,
        "denoise_100_ms": denoise_ms,
        "sum_ms": clip_ms + vl_ms + sel_fps_ms + grip_pe_ms + denoise_ms,
    }


@torch.no_grad()
def _measure_flops_b1_l1(model, sc, cond: str, stage_flag: int):
    from torch.utils.flop_counter import FlopCounterMode

    rgb_01 = sc["rgb_01"]
    pcd_norm = sc["pcd_norm"]
    instr_in = sc["instr"]
    cg = sc["cg"]
    vlm_ring = [sc["vlm_ring"]]
    vlm_pil = [sc["vlm_pillar"]]
    is_v2 = token_budget.is_v2_cond(cond)

    with FlopCounterMode(display=False) as fc_clip:
        rgb_feats_pyramid, pcd_pyramid = model.encoder.encode_images(rgb_01, pcd_norm)
    clip_flops = fc_clip.get_total_flops()

    context_feats = einops.rearrange(rgb_feats_pyramid[0], "b ncam c h w -> b (ncam h w) c")
    context = pcd_pyramid[0]

    with FlopCounterMode(display=False) as fc_vl:
        instr_feats, _ = model.encoder.encode_instruction(instr_in)
        context_feats = model.encoder.vision_language_attention(context_feats, instr_feats)
    vl_flops = fc_vl.get_total_flops()

    if is_v2:
        with FlopCounterMode(display=False) as fc_sel:
            cw = model.unnormalize_pos(context)
            idx, _ = token_budget.select_v2_token_indices(
                context_feats=context_feats,
                context_world=cw,
                cond=cond,
                vlm_ring_boxes=vlm_ring if "vlm_lod" in cond else [],
                vlm_pillar_boxes=vlm_pil if "vlm_lod" in cond else [],
                stage_flags=[stage_flag],
            )
            context_feats = torch.gather(context_feats, 1, idx.unsqueeze(-1).expand(-1, -1, context_feats.shape[-1]))
            context = torch.gather(context, 1, idx.unsqueeze(-1).expand(-1, -1, 3))
        sel_flops = fc_sel.get_total_flops()

        with FlopCounterMode(display=False) as fc_gp:
            adaln_gripper_feats, _ = model.encoder.encode_curr_gripper(cg, context_feats, context)
            fps_feats = context_feats.transpose(0, 1)
            fps_pos = model.encoder.relative_pe_layer(context)
        gp_flops = fc_gp.get_total_flops()
    else:
        with FlopCounterMode(display=False) as fc_gp:
            adaln_gripper_feats, _ = model.encoder.encode_curr_gripper(cg, context_feats, context)
            context_pos = model.encoder.relative_pe_layer(context)
        gp_flops = fc_gp.get_total_flops()

        with FlopCounterMode(display=False) as fc_sel:
            cf_t = context_feats.transpose(0, 1)
            npts, _, ch = cf_t.shape
            n_fps = max(npts // model.encoder.fps_subsampling_factor, 1)
            fps_inds = token_budget.gpu_farthest_point_sampler(
                context_feats.to(torch.float64), n_fps, start_idx=0
            )
            exp_f = fps_inds.unsqueeze(-1).expand(-1, -1, ch)
            fps_feats = torch.gather(cf_t, 0, einops.rearrange(exp_f, "b npts c -> npts b c"))
            _, _, ch_p, npos = context_pos.shape
            exp_p = fps_inds.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, ch_p, npos)
            fps_pos = torch.gather(context_pos, 1, exp_p)
        sel_flops = fc_sel.get_total_flops()

    fixed_inputs = (context_feats, context, instr_feats, adaln_gripper_feats, fps_feats, fps_pos)
    cond_data = torch.zeros((1, 1, cg.shape[-1]), device=rgb_01.device)
    ts = torch.ones((1,), device=rgb_01.device, dtype=torch.long) * 50
    with FlopCounterMode(display=False) as fc_step:
        model.policy_forward_pass(cond_data, ts, fixed_inputs)
    denoise_1 = fc_step.get_total_flops()
    denoise_100 = denoise_1 * int(model.n_steps)
    post_clip = vl_flops + sel_flops + gp_flops + denoise_100
    total = clip_flops + post_clip

    return {
        "clip_gflops": round(clip_flops / 1e9, 4),
        "vl_gflops": round(vl_flops / 1e9, 4),
        "sel_fps_gflops": round(sel_flops / 1e9, 4),
        "grip_pe_gflops": round(gp_flops / 1e9, 4),
        "denoise_1step_gflops": round(denoise_1 / 1e9, 4),
        "denoise_100_gflops": round(denoise_100 / 1e9, 4),
        "post_clip_total_gflops": round(post_clip / 1e9, 4),
        "total_gflops": round(total / 1e9, 4),
    }


@torch.no_grad()
def main():
    from utils.common_utils import load_instructions

    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", default=os.path.join(ROOT, "runs", "E16_3dda_token_budget", "v2_step0_test_cache"))
    ap.add_argument("--vlm-cache", default=os.path.join(HERE, "vlm_grounding_cache.json"))
    ap.add_argument("--checkpoint", default=os.path.join(ROOT, "runs", "E16_3dda_token_budget", "ft_ckpts_v2", "vlm_lod_stage_204", "step_10000.pth"))
    ap.add_argument("--instructions", default=DEFAULT_INSTR)
    ap.add_argument("--bounds-file", default=DEFAULT_BOUNDS)
    ap.add_argument("--n-scenes", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--out-json", default=os.path.join(HERE, "results", "v2_latency_flops_b1_l1.json"))
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    import blosc, glob, pickle

    cache_dir = Path(args.cache_dir)
    dat_files = sorted(glob.glob(str(cache_dir / "ep*.dat")))
    assert dat_files, f"No ep*.dat found in {cache_dir}"
    vlm_cache, vlm_sha = vlm_tracker.load_vlm_cache(args.vlm_cache)
    device = args.device
    task_str = "insert_onto_square_peg"

    model = load_3dda_model(
        ckpt_path=args.checkpoint,
        bounds_file=args.bounds_file,
        fps_subsampling_factor=5,
        quaternion_format="wxyz",
        device=device,
    )
    instructions = load_instructions(Path(args.instructions))

    n_scenes = min(args.n_scenes, len(dat_files))
    scenes = []
    for i in range(n_scenes):
        with open(dat_files[i], "rb") as f:
            ep_d = pickle.loads(blosc.decompress(f.read()))
        ep = int(ep_d.get("episode", i))
        var = int(ep_d["variation"])
        # rgb in [0, 255] uint8 -> [0, 1] float32 (1, 4, 3, 256, 256)
        rgb_01 = torch.from_numpy(ep_d["rgbs"][0]).float().unsqueeze(0).to(device) / 255.0
        pcd_world = torch.from_numpy(ep_d["pcds"][0]).float().unsqueeze(0).to(device)
        curr0 = torch.from_numpy(ep_d["curr_grippers"][0]).float().to(device)  # (8,)
        grip_in = curr0.unsqueeze(0).unsqueeze(0).repeat(1, 3, 1)  # (1, 3, 8)
        pcd_norm = torch.permute(
            model.normalize_pos(torch.permute(pcd_world, [0, 1, 3, 4, 2])),
            [0, 1, 4, 2, 3],
        )
        cg = grip_in[..., :7].clone()
        cg[..., :3] = model.normalize_pos(cg[..., :3])
        cg = model.convert_rot(cg)

        instr_tensor = instructions[task_str][var][0].to(device)
        if instr_tensor.ndim == 2:
            instr_tensor = instr_tensor.unsqueeze(0)

        vlm_ring, vlm_pil, _ = vlm_tracker.get_vlm_scene_boxes(
            vlm_cache, split="test", ep_idx=ep, expected_variation=var
        )
        scenes.append({
            "ep": ep,
            "rgb_01": rgb_01,
            "pcd_world": pcd_world,
            "pcd_norm": pcd_norm,
            "grip_in": grip_in,
            "cg": cg,
            "instr": instr_tensor,
            "vlm_ring": vlm_ring,
            "vlm_pillar": vlm_pil,
        })

    specs = [
        ("dense", "dense", 0),
        ("feat_fps_204", "feat_fps_204", 0),
        ("vlm_lod_fixed_204", "vlm_lod_fixed_204", 0),
        ("vlm_lod_stage_204_open", "vlm_lod_stage_204", 0),
        ("vlm_lod_stage_204_closed", "vlm_lod_stage_204", 1),
    ]

    results = {
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else device,
        "torch_version": torch.__version__,
        "task": task_str,
        "batch_size": 1,
        "traj_len_L": 1,
        "interpolation_length": 2,
        "diffusion_timesteps": int(model.n_steps),
        "vlm_cache_sha256": vlm_sha,
        "warmup_iters": args.warmup,
        "timed_iters": args.iters,
        "n_scenes": n_scenes,
        "conditions": {},
    }

    def _stat(vals):
        a = np.asarray(vals, dtype=np.float64)
        return {
            "median": round(float(np.median(a)), 3),
            "mean": round(float(a.mean()), 3),
            "std": round(float(a.std()), 3),
            "p10": round(float(np.percentile(a, 10)), 3),
            "p90": round(float(np.percentile(a, 90)), 3),
        }

    # Exact rollout fake_traj / traj_mask at L = 1
    fake_traj = torch.zeros((1, 1, 8), device=device)
    traj_mask = torch.zeros((1, 1), device=device, dtype=torch.bool)

    for label, cond, stage_flag in specs:
        is_v2 = token_budget.is_v2_cond(cond)
        for w in range(args.warmup):
            _timed_breakdown_b1_l1(model, scenes[w % n_scenes], cond, stage_flag, w)

        samples = [
            _timed_breakdown_b1_l1(model, scenes[it % n_scenes], cond, stage_flag, it)
            for it in range(args.iters)
        ]

        # End-to-end model(..., run_inference=True) at B=1, L=1 + Peak VRAM
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        e2e_ms = []
        for it in range(args.iters):
            sc = scenes[it % n_scenes]
            token_budget.STATE.update(
                cond=cond,
                crit=[],
                ctrl=[],
                ctrlbig=[],
                vlm_ring=[sc["vlm_ring"]] if "vlm_lod" in cond else [],
                vlm_pillar=[sc["vlm_pillar"]] if "vlm_lod" in cond else [],
                stage_flags=[stage_flag] if is_v2 else None,
                crit_cap=0.5,
                bypass_fps=is_v2,
                seed=it,
            )
            _, ms = _ev_ms(
                lambda: model(
                    fake_traj,
                    traj_mask,
                    sc["rgb_01"],
                    sc["pcd_world"],
                    sc["instr"],
                    sc["grip_in"][..., :7],
                    run_inference=True,
                )
            )
            e2e_ms.append(ms)
        peak_alloc_mb = float(torch.cuda.max_memory_allocated() / (1024 ** 2))
        peak_res_mb = float(torch.cuda.max_memory_reserved() / (1024 ** 2))

        flops = _measure_flops_b1_l1(model, scenes[0], cond, stage_flag)

        entry = {
            "cond": cond,
            "stage_flag": stage_flag,
            "n_kept": samples[0]["n_kept"],
            "n_post_fps": samples[0]["n_post_fps"],
            "latency_ms": {
                "clip_backbone": _stat([s["clip_ms"] for s in samples]),
                "vl_attn": _stat([s["vl_ms"] for s in samples]),
                "sel_or_fps": _stat([s["sel_fps_ms"] for s in samples]),
                "grip_and_pe": _stat([s["grip_pe_ms"] for s in samples]),
                "denoise_100": _stat([s["denoise_100_ms"] for s in samples]),
                "total_sum": _stat([s["sum_ms"] for s in samples]),
                "total_e2e": _stat(e2e_ms),
            },
            "flops": flops,
            "peak_vram_alloc_mb": round(peak_alloc_mb, 1),
            "peak_vram_reserved_mb": round(peak_res_mb, 1),
        }
        results["conditions"][label] = entry
        print(
            f"[BENCH-B1L1] {label:25s} ({entry['n_kept']:4d}->{entry['n_post_fps']:3d}) | "
            f"CLIP={entry['latency_ms']['clip_backbone']['median']:5.1f}ms "
            f"VL={entry['latency_ms']['vl_attn']['median']:4.1f}ms "
            f"Sel/FPS={entry['latency_ms']['sel_or_fps']['median']:5.1f}ms "
            f"Grip+PE={entry['latency_ms']['grip_and_pe']['median']:4.1f}ms "
            f"Diff100={entry['latency_ms']['denoise_100']['median']:6.1f}ms | "
            f"E2E={entry['latency_ms']['total_e2e']['median']:6.1f}ms | "
            f"GFLOPs={flops['total_gflops']:6.2f} (post-CLIP {flops['post_clip_total_gflops']:6.2f}) | "
            f"VRAM={peak_alloc_mb:.0f}MB",
            flush=True,
        )

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\n[BENCH-B1L1] Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
