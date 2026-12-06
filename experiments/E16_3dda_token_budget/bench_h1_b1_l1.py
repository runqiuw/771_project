"""True B=1, L=1 H1 Latency, FlopCounterMode GFLOPs, and Peak VRAM Benchmark (5 real test scenes)."""
from __future__ import annotations

import glob, json, os, pickle, sys
from pathlib import Path
import blosc, einops, numpy as np, torch

E16_DIR = "/mnt/d/scripts/771-plan1/experiments/E16_3dda_token_budget"
ROOT = "/mnt/d/scripts/771-plan1"
DDA_DIR = f"{ROOT}/third_party/3d_diffuser_actor"
E15_DIR = f"{ROOT}/experiments/E15_sam2act_local_coarsening"
sys.path.insert(0, E16_DIR)
sys.path.insert(0, DDA_DIR)
sys.path.insert(0, E15_DIR)

import token_budget, vlm_tracker
from run_e16 import DEFAULT_BOUNDS, DEFAULT_CKPT, DEFAULT_INSTR, load_3dda_model
from utils.common_utils import load_instructions


def _ev_ms(fn):
    e0 = torch.cuda.Event(enable_timing=True)
    e1 = torch.cuda.Event(enable_timing=True)
    e0.record()
    out = fn()
    e1.record()
    torch.cuda.synchronize()
    return out, float(e0.elapsed_time(e1))


@torch.no_grad()
def _timed_h1_step(model, sc, cond: str, seed: int):
    rgb_01 = sc["rgb_01"]
    pcd_norm = sc["pcd_norm"]
    instr_in = sc["instr"]
    cg = sc["cg"]
    vlm_ring = [sc["vlm_ring"]]
    vlm_pil = [sc["vlm_pillar"]]

    # 1. CLIP RN50 + FPN
    (rgb_pyr, pcd_pyr), clip_ms = _ev_ms(lambda: model.encoder.encode_images(rgb_01, pcd_norm))
    cf = einops.rearrange(rgb_pyr[0], "b ncam c h w -> b (ncam h w) c")
    ctx = pcd_pyr[0]

    # 2. H1 pre-VL Selection
    if cond == "dense":
        sel_ms = 0.0
    elif token_budget.is_v3_h1_cond(cond):
        def _sel():
            cw = model.unnormalize_pos(ctx)
            out_cf, out_ctx, _, _, _, _, _ = token_budget.select_v3_h1_tokens(
                model=model, rgb_feat_map=rgb_pyr[0], visible_pcd=pcd_norm,
                context_feats=cf, context=ctx, context_world=cw, cond=cond,
                vlm_ring_boxes=vlm_ring if token_budget.needs_vlm_cond(cond) else [],
                vlm_pillar_boxes=vlm_pil if token_budget.needs_vlm_cond(cond) else [],
                crit_cap=0.5, seed=seed,
            )
            return out_cf, out_ctx
        (cf, ctx), sel_ms = _ev_ms(_sel)
    else:
        def _sel_v1():
            cw = model.unnormalize_pos(ctx)
            idx, _ = token_budget.select_token_indices(
                context_world=cw, cond=cond, crit_boxes=[], ctrl_boxes=[], crit_cap=0.5, seed=seed
            )
            if idx is None:
                return cf, ctx
            return (
                torch.gather(cf, 1, idx.unsqueeze(-1).expand(-1, -1, cf.shape[-1])),
                torch.gather(ctx, 1, idx.unsqueeze(-1).expand(-1, -1, 3)),
            )
        (cf, ctx), sel_ms = _ev_ms(_sel_v1)

    # 3. VL Attention + Gripper History + PE
    def _vl_grip():
        ins_f, _ = model.encoder.encode_instruction(instr_in)
        cf2 = model.encoder.vision_language_attention(cf, ins_f)
        ag, _ = model.encoder.encode_curr_gripper(cg, cf2, ctx)
        cp = model.encoder.relative_pe_layer(ctx)
        return ins_f, cf2, ag, cp
    (ins_f, cf, ag, cp), vl_grip_ms = _ev_ms(_vl_grip)

    # 4. Stock 5x Feature FPS
    def _fps():
        cf_t = cf.transpose(0, 1)
        npts, _, ch = cf_t.shape
        n_fps = max(npts // model.encoder.fps_subsampling_factor, 1)
        fi = token_budget.gpu_farthest_point_sampler(cf.to(torch.float64), n_fps, start_idx=0)
        ff = torch.gather(cf_t, 0, einops.rearrange(fi.unsqueeze(-1).expand(-1, -1, ch), "b n c -> n b c"))
        _, _, ch_p, npos = cp.shape
        fp = torch.gather(cp, 1, fi.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, ch_p, npos))
        return ff, fp, n_fps
    (ff, fp, n_fps), fps_ms = _ev_ms(_fps)

    # 5. 100-step DDPM at true L=1
    fixed_inputs = (cf, ctx, ins_f, ag, ff, fp)
    cond_data = torch.zeros((1, 1, cg.shape[-1]), device=rgb_01.device)
    cond_mask = torch.zeros_like(cond_data, dtype=torch.bool)
    _, diff_ms = _ev_ms(lambda: model.conditional_sample(cond_data, cond_mask, fixed_inputs))

    return {
        "n_kept": int(cf.shape[1]),
        "n_post_fps": int(n_fps),
        "clip_ms": clip_ms,
        "h1_select_ms": sel_ms,
        "vl_grip_pe_ms": vl_grip_ms,
        "stock_5x_fps_ms": fps_ms,
        "encoder_total_ms": clip_ms + sel_ms + vl_grip_ms + fps_ms,
        "denoise_100_ms": diff_ms,
        "e2e_sum_ms": clip_ms + sel_ms + vl_grip_ms + fps_ms + diff_ms,
    }


@torch.no_grad()
def _measure_h1_flops(model, sc, cond: str):
    from torch.utils.flop_counter import FlopCounterMode
    rgb_01, pcd_norm, instr_in, cg = sc["rgb_01"], sc["pcd_norm"], sc["instr"], sc["cg"]
    vlm_ring, vlm_pil = [sc["vlm_ring"]], [sc["vlm_pillar"]]

    with FlopCounterMode(display=False) as fc_clip:
        rgb_pyr, pcd_pyr = model.encoder.encode_images(rgb_01, pcd_norm)
    clip_fl = fc_clip.get_total_flops()
    cf = einops.rearrange(rgb_pyr[0], "b ncam c h w -> b (ncam h w) c")
    ctx = pcd_pyr[0]

    with FlopCounterMode(display=False) as fc_sel:
        if cond == "dense":
            pass
        elif token_budget.is_v3_h1_cond(cond):
            cw = model.unnormalize_pos(ctx)
            cf, ctx, _, _, _, _, _ = token_budget.select_v3_h1_tokens(
                model=model, rgb_feat_map=rgb_pyr[0], visible_pcd=pcd_norm,
                context_feats=cf, context=ctx, context_world=cw, cond=cond,
                vlm_ring_boxes=vlm_ring if token_budget.needs_vlm_cond(cond) else [],
                vlm_pillar_boxes=vlm_pil if token_budget.needs_vlm_cond(cond) else [],
                crit_cap=0.5, seed=0,
            )
        else:
            cw = model.unnormalize_pos(ctx)
            idx, _ = token_budget.select_token_indices(cw, cond, [], [], crit_cap=0.5, seed=0)
            if idx is not None:
                cf = torch.gather(cf, 1, idx.unsqueeze(-1).expand(-1, -1, cf.shape[-1]))
                ctx = torch.gather(ctx, 1, idx.unsqueeze(-1).expand(-1, -1, 3))
    sel_fl = fc_sel.get_total_flops()

    with FlopCounterMode(display=False) as fc_post:
        ins_f, _ = model.encoder.encode_instruction(instr_in)
        cf = model.encoder.vision_language_attention(cf, ins_f)
        ag, _ = model.encoder.encode_curr_gripper(cg, cf, ctx)
        cp = model.encoder.relative_pe_layer(ctx)
        cf_t = cf.transpose(0, 1)
        n_fps = max(cf_t.shape[0] // model.encoder.fps_subsampling_factor, 1)
        fi = token_budget.gpu_farthest_point_sampler(cf.to(torch.float64), n_fps, start_idx=0)
        ff = torch.gather(cf_t, 0, einops.rearrange(fi.unsqueeze(-1).expand(-1, -1, cf_t.shape[2]), "b n c -> n b c"))
        fp = torch.gather(cp, 1, fi.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, cp.shape[2], cp.shape[3]))
    post_enc_fl = fc_post.get_total_flops()

    fixed_inputs = (cf, ctx, ins_f, ag, ff, fp)
    cond_data = torch.zeros((1, 1, cg.shape[-1]), device=rgb_01.device)
    ts = torch.ones((1,), device=rgb_01.device, dtype=torch.long) * 50
    with FlopCounterMode(display=False) as fc_step:
        model.policy_forward_pass(cond_data, ts, fixed_inputs)
    denoise_100 = fc_step.get_total_flops() * model.n_steps
    post_clip = sel_fl + post_enc_fl + denoise_100
    return {
        "clip_gflops": round(clip_fl / 1e9, 4),
        "h1_select_gflops": round(sel_fl / 1e9, 4),
        "post_enc_gflops": round(post_enc_fl / 1e9, 4),
        "denoise_100_gflops": round(denoise_100 / 1e9, 4),
        "post_clip_total_gflops": round(post_clip / 1e9, 4),
        "total_gflops": round((clip_fl + post_clip) / 1e9, 4),
    }


@torch.no_grad()
def main():
    device = "cuda"
    # Use held-out VAL Step-0 scenes (zero test-set touching)
    val_dir = Path(f"{ROOT}/data/e16_insert_peg_256/val")
    dat_files = sorted(glob.glob(str(val_dir / "ep*.dat")))[:5]
    assert len(dat_files) == 5, f"Expected >=5 VAL .dat files in {val_dir}, got {len(dat_files)}"
    vlm_cache, vlm_sha = vlm_tracker.load_vlm_cache(f"{E16_DIR}/vlm_grounding_cache.json")
    model = load_3dda_model(DEFAULT_CKPT, DEFAULT_BOUNDS, device=device)
    instrs = load_instructions(Path(DEFAULT_INSTR))

    scenes = []
    for i, fp in enumerate(dat_files):
        ep_d = pickle.loads(blosc.decompress(open(fp, "rb").read()))
        ep, var = int(ep_d.get("episode", i)), int(ep_d["variation"])
        rgb_01 = torch.from_numpy(ep_d["rgbs"][0]).float().unsqueeze(0).to(device) / 255.0
        pcd_world = torch.from_numpy(ep_d["pcds"][0]).float().unsqueeze(0).to(device)
        curr0 = torch.from_numpy(ep_d["curr_grippers"][0]).float().to(device)
        grip_in = curr0.unsqueeze(0).unsqueeze(0).repeat(1, 3, 1)
        pcd_norm = torch.permute(model.normalize_pos(torch.permute(pcd_world, [0, 1, 3, 4, 2])), [0, 1, 4, 2, 3])
        cg = grip_in[..., :7].clone()
        cg[..., :3] = model.normalize_pos(cg[..., :3])
        cg = model.convert_rot(cg)
        ins_t = instrs["insert_onto_square_peg"][var][0].to(device)
        if ins_t.ndim == 2:
            ins_t = ins_t.unsqueeze(0)
        vr, vp, _ = vlm_tracker.get_vlm_scene_boxes(vlm_cache, split="val", ep_idx=ep, expected_variation=var)
        scenes.append({
            "ep": ep, "variation": var, "rgb_01": rgb_01, "pcd_world": pcd_world, "pcd_norm": pcd_norm,
            "grip_in": grip_in, "cg": cg, "instr": ins_t, "vlm_ring": vr, "vlm_pillar": vp,
        })

    conds = [
        "dense",
        "vlm_checker_2048",
        "checker_2048",
        "uniform_1024",
        "stride2_1024",
        "vlm_lod_h1_1024",
        "pre_vl_fps_1024",
    ]
    n_warmup = 5
    n_iters = 50

    out = {
        "device": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "batch_size": 1,
        "traj_len_L": 1,
        "scene_split": "val",
        "scene_eps": [s["ep"] for s in scenes],
        "n_scenes": len(scenes),
        "schedule": "interleaved_round_robin_cyclic_shift",
        "warmup_rounds": n_warmup,
        "iters_per_cond": n_iters,
        "vlm_cache_sha256": vlm_sha,
        "step0_vlm_overhead_disclosure": (
            "Online Step-0 VLM 2D grounding runs once per episode on 4 initial RGB views "
            "(~1-3 s API call amortized over all episode steps; cached offline for deterministic "
            "paired closed-loop eval and not included in per-step policy latency)."
        ),
        "conditions": {},
    }

    # --- Pass 1: Round-robin warmup + Stage-Breakdown timing (50 iters/cond) ---
    print(f"[H1-BENCH] Pass 1: Stage-breakdown warmup ({n_warmup} rounds) + timed ({n_iters} rounds, round-robin)...", flush=True)
    for w in range(n_warmup):
        order = conds[w % len(conds):] + conds[:w % len(conds)]
        sc = scenes[w % len(scenes)]
        for cond in order:
            _timed_h1_step(model, sc, cond, w)

    stage_samps = {c: [] for c in conds}
    for it in range(n_iters):
        order = conds[it % len(conds):] + conds[:it % len(conds)]
        sc = scenes[it % len(scenes)]
        for cond in order:
            stage_samps[cond].append(_timed_h1_step(model, sc, cond, it))
        if (it + 1) % 10 == 0:
            print(f"  [Pass 1] completed round {it + 1}/{n_iters}", flush=True)

    # --- Pass 2: Round-robin warmup + True E2E model(..., run_inference=True) (NO empty_cache before loop!) ---
    print(f"[H1-BENCH] Pass 2: True E2E warmup ({n_warmup} rounds) + timed ({n_iters} rounds, round-robin, no empty_cache)...", flush=True)
    tmask = torch.zeros((1, 1), dtype=torch.bool, device=device)

    def _run_e2e(sc, cond: str, seed: int) -> float:
        uses_vlm = token_budget.needs_vlm_cond(cond)
        token_budget.STATE.update(
            cond=cond, crit=[], ctrl=[], ctrlbig=[],
            vlm_ring=[sc["vlm_ring"]] if uses_vlm else [],
            vlm_pillar=[sc["vlm_pillar"]] if uses_vlm else [],
            stage_flags=[0] if uses_vlm else None,
            crit_cap=0.5, bypass_fps=False, seed=seed,
        )
        _, ms = _ev_ms(lambda: model(None, tmask, sc["rgb_01"], sc["pcd_world"], sc["instr"], sc["grip_in"], run_inference=True))
        return ms

    for w in range(n_warmup):
        order = conds[w % len(conds):] + conds[:w % len(conds)]
        sc = scenes[w % len(scenes)]
        for cond in order:
            _run_e2e(sc, cond, w)

    e2e_samps = {c: [] for c in conds}
    for it in range(n_iters):
        order = conds[it % len(conds):] + conds[:it % len(conds)]
        sc = scenes[it % len(scenes)]
        for cond in order:
            e2e_samps[cond].append(_run_e2e(sc, cond, it))
        if (it + 1) % 10 == 0:
            print(f"  [Pass 2] completed round {it + 1}/{n_iters}", flush=True)

    # --- Pass 3: Isolated Peak VRAM & Exact FlopCounterMode (outside timing loops) ---
    print("[H1-BENCH] Pass 3: Isolated Peak VRAM + FlopCounterMode GFLOPs...", flush=True)
    def _stats(arr):
        a = np.asarray(arr, dtype=np.float64)
        p25, p50, p75 = np.percentile(a, [25, 50, 75])
        return {
            "median": round(float(p50), 2),
            "p25": round(float(p25), 2),
            "p75": round(float(p75), 2),
            "iqr": round(float(p75 - p25), 2),
            "mean": round(float(np.mean(a)), 2),
        }

    for cond in conds:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        _run_e2e(scenes[0], cond, 0)
        peak_mb = round(float(torch.cuda.max_memory_allocated() / (1024 ** 2)), 1)
        flops = _measure_h1_flops(model, scenes[0], cond)

        samps = stage_samps[cond]
        metrics = [
            "clip_ms", "h1_select_ms", "vl_grip_pe_ms", "stock_5x_fps_ms",
            "encoder_total_ms", "denoise_100_ms", "e2e_sum_ms",
        ]
        dist = {m: _stats([s[m] for s in samps]) for m in metrics}
        dist["e2e_true_ms"] = _stats(e2e_samps[cond])

        entry = {
            "n_kept": samps[0]["n_kept"],
            "n_post_fps": samps[0]["n_post_fps"],
            "clip_ms": dist["clip_ms"]["median"],
            "h1_select_ms": dist["h1_select_ms"]["median"],
            "vl_grip_pe_ms": dist["vl_grip_pe_ms"]["median"],
            "stock_5x_fps_ms": dist["stock_5x_fps_ms"]["median"],
            "encoder_total_ms": dist["encoder_total_ms"]["median"],
            "denoise_100_ms": dist["denoise_100_ms"]["median"],
            "e2e_sum_ms": dist["e2e_sum_ms"]["median"],
            "e2e_true_ms": dist["e2e_true_ms"]["median"],
            "iqr_ms": {k: v["iqr"] for k, v in dist.items()},
            "dist_ms": dist,
            "peak_vram_mb": peak_mb,
            "flops": flops,
        }
        out["conditions"][cond] = entry
        print(
            f"[H1-BENCH] {cond:16s} ({entry['n_kept']:4d}->{entry['n_post_fps']:3d}) | "
            f"CLIP={entry['clip_ms']:5.1f} (IQR {entry['iqr_ms']['clip_ms']:4.1f}) "
            f"sel={entry['h1_select_ms']:5.1f} VLG={entry['vl_grip_pe_ms']:4.1f} "
            f"FPS5x={entry['stock_5x_fps_ms']:5.1f} | "
            f"Enc={entry['encoder_total_ms']:5.1f} (IQR {entry['iqr_ms']['encoder_total_ms']:4.1f}) "
            f"Diff={entry['denoise_100_ms']:6.1f} | "
            f"E2E={entry['e2e_true_ms']:6.1f}ms (IQR {entry['iqr_ms']['e2e_true_ms']:5.1f}) | "
            f"GF={flops['total_gflops']:6.2f} (postCLIP={flops['post_clip_total_gflops']:6.2f}) | VRAM={peak_mb}MB",
            flush=True,
        )

    out_p = f"{E16_DIR}/results/h1_latency_flops_b1_l1.json"
    with open(out_p, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[H1-BENCH] Saved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
