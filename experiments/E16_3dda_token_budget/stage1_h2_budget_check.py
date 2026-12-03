"""Stage 1B Offline Check (Corrected per Gate 1 Audit):
Genuinely Unpatched Stock DiffuserActor vs H2 Hook Exactness + Feature-Space FPS at N=128 vs N=204.

Runs on paired open/closed training keyframes (never touches test set):
  1. Instantiates a genuinely UNPATCHED stock DiffuserActor (no token_budget.install;
     uses official DiffuserActor.encode_inputs with stock dgl.geometry.farthest_point_sampler
     on CPU for FPS) vs our H2 hook (after vision_language_attention, before encode_curr_gripper)
     under FULL production preprocessing (normalize_pos + convert_rot + curr_gripper[..., :7]),
     comparing ALL SIX output tensors bit-for-bit (max|delta| == 0.0).
  2. Compares global deterministic feature-space FPS at N=128 vs N=204 on the corrected
     production path using full DiffuserActor denoising loss (30*L1_pos + 10*L1_rot + BCE_openness
     across all prediction layers) with identical paired noise and timesteps.
"""
from __future__ import annotations

import blosc
import pickle
import sys
import time
from pathlib import Path

import einops
import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "third_party" / "3d_diffuser_actor"))
sys.path.insert(0, str(ROOT / "experiments" / "E15_sam2act_local_coarsening"))

import token_budget
from diffuser_actor.trajectory_optimization.diffuser_actor import DiffuserActor
from utils.common_utils import get_gripper_loc_bounds


def build_unpatched_stock_actor(ckpt_path: str, bounds_file: str, device: str) -> DiffuserActor:
    """Build a genuinely unpatched DiffuserActor (NO token_budget.install)."""
    bounds = get_gripper_loc_bounds(bounds_file, task=None, buffer=0.04)
    model = DiffuserActor(
        backbone="clip",
        image_size=(256, 256),
        embedding_dim=120,
        num_vis_ins_attn_layers=2,
        use_instruction=True,
        fps_subsampling_factor=5,
        gripper_loc_bounds=bounds,
        rotation_parametrization="6D",
        quaternion_format="wxyz",
        diffusion_timesteps=100,
        nhist=3,
        relative=False,
        lang_enhanced=False,
    )
    ckpt = torch.load(ckpt_path, map_location="cpu")
    sd = {k[7:] if k.startswith("module.") else k: v for k, v in ckpt["weight"].items()}
    missing, unexpected = model.load_state_dict(sd, strict=True)
    assert not missing and not unexpected, (missing, unexpected)
    model.to(device)
    model.eval()
    return model


@torch.no_grad()
def stock_encode_inputs_cpu_dgl(model: DiffuserActor, rgb, pcd_norm, instr, curr_g_6d):
    """Run genuinely unpatched stock DiffuserActor.encode_inputs.

    On WSL where PyPI DGL is CPU-only, stock run_fps only fails on CUDA tensors;
    we move ONLY the stock dgl FPS input to CPU (identical float64 call to stock Encoder.run_fps),
    while keeping all other layers untouched on the stock class method.
    """
    import dgl.geometry as dgl_geo

    orig_run_fps = model.encoder.run_fps

    def _cpu_dgl_run_fps(context_features, context_pos):
        npts, bs, ch = context_features.shape
        n_fps = npts // model.encoder.fps_subsampling_factor
        # Exact stock Encoder.run_fps formula (float64 on CPU for PyPI DGL)
        cf_cpu = einops.rearrange(context_features, "npts b c -> b npts c").detach().cpu().to(torch.float64)
        fps_inds = dgl_geo.farthest_point_sampler(cf_cpu, n_fps, 0).long().to(context_features.device)
        exp_f = fps_inds.unsqueeze(-1).expand(-1, -1, ch)
        fps_feats = torch.gather(
            context_features, 0, einops.rearrange(exp_f, "b npts c -> npts b c")
        )
        _, _, ch_p, npos = context_pos.shape
        exp_p = fps_inds.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, ch_p, npos)
        fps_pos = torch.gather(context_pos, 1, exp_p)
        return fps_feats, fps_pos

    model.encoder.run_fps = _cpu_dgl_run_fps
    try:
        # Call the UNPATCHED DiffuserActor.encode_inputs directly!
        return DiffuserActor.encode_inputs(model, rgb, pcd_norm, instr, curr_g_6d)
    finally:
        model.encoder.run_fps = orig_run_fps


@torch.no_grad()
def safe_masked_feature_fps(feats: torch.Tensor, mask: torch.Tensor, k: int) -> list[torch.Tensor]:
    """Bug-free deterministic masked feature-space FPS returning per-sample unique indices."""
    B, M, _ = feats.shape
    device = feats.device
    k = int(k)
    if k <= 0:
        return [torch.empty((0,), dtype=torch.long, device=device) for _ in range(B)]

    f64 = feats.to(torch.float64)
    sq = (f64 * f64).sum(dim=-1)  # (B, M)
    n_valid = mask.sum(dim=-1)  # (B,)
    k_max = int(min(k, int(n_valid.max().item())))
    if k_max == 0:
        return [torch.empty((0,), dtype=torch.long, device=device) for _ in range(B)]

    alive = mask.clone()
    has_any = n_valid > 0
    cur = torch.where(has_any, torch.argmax(alive.to(torch.int64), dim=-1), torch.zeros(B, dtype=torch.long, device=device))
    dists = torch.where(
        alive,
        torch.full((B, M), float("inf"), dtype=torch.float64, device=device),
        torch.full((B, M), -1.0, dtype=torch.float64, device=device),
    )
    inds = torch.empty((B, k_max), dtype=torch.long, device=device)
    b_idx = torch.arange(B, device=device)

    for i in range(k_max):
        inds[:, i] = cur
        alive[b_idx, cur] = False
        dists[b_idx, cur] = -1.0
        if i + 1 == k_max:
            break
        cent = f64[b_idx, cur]
        cent_sq = sq[b_idx, cur].unsqueeze(1)
        dot = torch.bmm(f64, cent.unsqueeze(-1)).squeeze(-1)
        d = (sq + cent_sq - 2.0 * dot).clamp_min_(0.0)
        dists = torch.where(alive, torch.minimum(dists, d), torch.full_like(dists, -1.0))
        cur = torch.argmax(dists, dim=-1)

    return [inds[b, : min(k, int(n_valid[b].item()))] for b in range(B)]


def full_diffuser_loss(model: DiffuserActor, gt_act_raw: torch.Tensor, fixed_inputs, noise: torch.Tensor, timesteps: torch.Tensor) -> float:
    """Exact production DiffuserActor.forward loss (pos L1 + rot6d L1 + openness BCE)."""
    gt_openness = gt_act_raw[..., 7:]
    gt_traj = gt_act_raw[..., :7].clone()
    gt_traj[:, :, :3] = model.normalize_pos(gt_traj[:, :, :3])
    gt_traj = model.convert_rot(gt_traj)  # (B, 1, 9)

    pos = model.position_noise_scheduler.add_noise(gt_traj[..., :3], noise[..., :3], timesteps)
    rot = model.rotation_noise_scheduler.add_noise(gt_traj[..., 3:9], noise[..., 3:9], timesteps)
    noisy_trajectory = torch.cat((pos, rot), dim=-1)

    preds = model.policy_forward_pass(noisy_trajectory, timesteps, fixed_inputs)
    total_loss = 0.0
    for layer_pred in preds:
        assert torch.isfinite(layer_pred).all(), "Non-finite prediction!"
        trans = layer_pred[..., :3]
        rot_p = layer_pred[..., 3:9]
        loss = (
            30.0 * F.l1_loss(trans, noise[..., :3], reduction="mean")
            + 10.0 * F.l1_loss(rot_p, noise[..., 3:9], reduction="mean")
        )
        if torch.numel(gt_openness) > 0:
            openess = layer_pred[..., 9:]
            loss = loss + F.binary_cross_entropy_with_logits(openess, gt_openness)
        total_loss = total_loss + float(loss.item())
    return total_loss


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = str(ROOT / "runs/E16_3dda_token_budget/ft_ckpts/dense/step_10000.pth")
    bounds_file = str(ROOT / "third_party/3d_diffuser_actor/tasks/18_peract_tasks_location_bounds.json")
    instr_path = str(ROOT / "data/e16_insert_peg_256/instructions_insert_onto_square_peg.pkl")
    instr_dict = pickle.load(open(instr_path, "rb"))["insert_onto_square_peg"]

    stock = build_unpatched_stock_actor(ckpt, bounds_file, device=device)

    tr_dir = ROOT / "data/e16_insert_peg_256/train"
    sel_eps = [7, 41, 30, 31, 2, 13, 23, 27, 84, 78]
    frames = []
    for ep in sel_eps:
        d = pickle.loads(blosc.decompress(open(tr_dir / f"ep{ep:03d}.dat", "rb").read()))
        opens = [int(round(float(g[7]))) for g in d["curr_grippers"]]
        i_open = opens.index(1)
        i_closed = opens.index(0)
        for fi, stage_name in ((i_open, "open"), (i_closed, "closed")):
            frames.append((ep, d["variation"], fi, stage_name, d))

    out_names = ("context_feats", "context", "instr_feats", "adaln_gripper_feats", "fps_feats", "fps_pos")
    per_tensor_max = {n: 0.0 for n in out_names}
    surv = {
        "dense": {"ring": [], "pil": [], "cam_min": [], "loss": []},
        204: {"ring": [], "pil": [], "cam_min": [], "loss": []},
        128: {"ring": [], "pil": [], "cam_min": [], "loss": []},
    }

    for ep, var, fi, sname, d in frames:
        rgb = torch.from_numpy(d["rgbs"][fi]).unsqueeze(0).float().to(device) / 255.0
        pcd_world = torch.from_numpy(d["pcds"][fi]).unsqueeze(0).float().to(device)
        gh = [d["curr_grippers"][max(0, fi - (2 - h))] for h in range(3)]
        curr_g_raw = torch.from_numpy(np.stack(gh, axis=0)).unsqueeze(0).float().to(device)
        gt_act = torch.from_numpy(d["target_actions"][fi]).unsqueeze(0).unsqueeze(0).float().to(device)
        ins = instr_dict[var][0]
        if isinstance(ins, np.ndarray):
            ins = torch.from_numpy(ins)
        ins = ins.unsqueeze(0).float().to(device) if ins.ndim == 2 else ins[:1].float().to(device)

        # EXACT production DiffuserActor.forward preprocessing!
        pcd_norm = torch.permute(
            stock.normalize_pos(torch.permute(pcd_world.clone(), [0, 1, 3, 4, 2])),
            [0, 1, 4, 2, 3],
        )
        curr_g_6d = curr_g_raw[..., :7].clone()
        curr_g_6d[..., :3] = stock.normalize_pos(curr_g_6d[..., :3])
        curr_g_6d = stock.convert_rot(curr_g_6d)

        # Paired noise & timestep across dense / 204 / 128
        g_rng = torch.Generator(device=device).manual_seed(ep * 100 + fi)
        noise = torch.randn((1, 1, 9), generator=g_rng, device=device)
        ts = torch.randint(0, 100, (1,), generator=g_rng, device=device).long()

        with torch.no_grad():
            # 1. Genuinely unpatched stock DiffuserActor.encode_inputs (CPU DGL FPS)
            out_stock = stock_encode_inputs_cpu_dgl(stock, rgb, pcd_norm, ins, curr_g_6d)

            # 2. H2 dense path (GPU float64 FPS, bypass_fps=False)
            rgb_pyr, pcd_pyr = stock.encoder.encode_images(rgb, pcd_norm)
            cf = einops.rearrange(rgb_pyr[0], "b ncam c h w -> b (ncam h w) c")
            ctx = pcd_pyr[0]
            inf, _ = stock.encoder.encode_instruction(ins)
            cf_vl = stock.encoder.vision_language_attention(cf, inf)
            ag, _ = stock.encoder.encode_curr_gripper(curr_g_6d, cf_vl, ctx)
            cpos = stock.encoder.relative_pe_layer(ctx)
            cf_t = cf_vl.transpose(0, 1)
            n_fps = cf_t.shape[0] // stock.encoder.fps_subsampling_factor
            fps_i = token_budget.gpu_farthest_point_sampler(cf_vl.to(torch.float64), n_fps, 0)
            ff = torch.gather(cf_t, 0, einops.rearrange(fps_i.unsqueeze(-1).expand(-1, -1, cf_t.shape[-1]), "b n c -> n b c"))
            fp = torch.gather(cpos, 1, fps_i.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, cpos.shape[2], cpos.shape[3]))
            out_h2 = (cf_vl, ctx, inf, ag, ff, fp)

            for name, a, b in zip(out_names, out_stock, out_h2):
                per_tensor_max[name] = max(per_tensor_max[name], float((a - b).abs().max().item()))

            # World 32x32 XYZ from unnormalized context (matches model path!)
            ctx_world = stock.unnormalize_pos(ctx)[0]
            ora_ring, ora_pil = d["crit_boxes"][fi]
            m_ring = token_budget.in_boxes(ctx_world, [ora_ring]).cpu().numpy()
            m_pil = token_budget.in_boxes(ctx_world, [ora_pil]).cpu().numpy()

            idx_819 = fps_i[0].cpu().numpy()
            surv["dense"]["ring"].append(int(m_ring[idx_819].sum()))
            surv["dense"]["pil"].append(int(m_pil[idx_819].sum()))
            surv["dense"]["cam_min"].append(int(np.bincount(idx_819 // 1024, minlength=4).min()))
            surv["dense"]["loss"].append(full_diffuser_loss(stock, gt_act, out_stock, noise, ts))

            all_true = torch.ones((1, 4096), dtype=torch.bool, device=device)
            for N in (128, 204):
                idx = safe_masked_feature_fps(cf_vl, all_true, N)[0].unsqueeze(0)
                idx2 = safe_masked_feature_fps(cf_vl, all_true, N)[0].unsqueeze(0)
                assert torch.equal(idx, idx2) and len(torch.unique(idx[0])) == N
                idx_np = idx[0].cpu().numpy()
                surv[N]["ring"].append(int(m_ring[idx_np].sum()))
                surv[N]["pil"].append(int(m_pil[idx_np].sum()))
                surv[N]["cam_min"].append(int(np.bincount(idx_np // 1024, minlength=4).min()))

                b_i = torch.zeros((1, N), dtype=torch.long, device=device)
                cf_n = cf_vl[b_i, idx]
                ctx_n = ctx[b_i, idx]
                ag_n, _ = stock.encoder.encode_curr_gripper(curr_g_6d, cf_n, ctx_n)
                ff_n = cf_n.transpose(0, 1)
                fp_n = stock.encoder.relative_pe_layer(ctx_n)
                surv[N]["loss"].append(full_diffuser_loss(stock, gt_act, (cf_n, ctx_n, inf, ag_n, ff_n, fp_n), noise, ts))

    print("=== STAGE 1B (CORRECTED): UNPATCHED STOCK DIFFUSERACTOR vs H2 HOOK (Production Preproc + Full Loss) ===")
    for name in out_names:
        print(f"  max|delta| [{name:20s}] = {per_tensor_max[name]:.2e}")
    overall_max = max(per_tensor_max.values())
    print(f"  OVERALL max|delta| vs unpatched stock DiffuserActor: {overall_max:.2e} (PASS={overall_max == 0.0})")
    assert overall_max == 0.0, f"H2 mismatch: {per_tensor_max}"

    for tag in ("dense", 204, 128):
        s = surv[tag]
        both_ok = sum(1 for r, p in zip(s["ring"], s["pil"]) if r > 0 and p > 0)
        print(
            f"  {str(tag):6s} | ring_toks med={np.median(s['ring']):4.1f} min={min(s['ring']):2d} | "
            f"pil_toks med={np.median(s['pil']):4.1f} min={min(s['pil']):2d} | both>0: {both_ok}/20 | "
            f"min_per_cam med={np.median(s['cam_min']):4.1f} | full_loss={np.mean(s['loss']):.4f}"
        )
    ratio = np.mean(surv[204]["loss"]) / max(1e-9, np.mean(surv[128]["loss"]))
    print(f"Full production loss ratio (204 / 128): {ratio:.4f} (threshold <= 1.10 -> {'PASS' if ratio <= 1.10 else 'WARN'})")


if __name__ == "__main__":
    main()
