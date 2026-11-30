"""E16: Minimal-diff token-budget truncation hook for 3D Diffuser Actor.

Hooks right after DiffuserActor.encode_inputs produces:
    context_feats: (B, M, C)   # M = ncam * 32 * 32 = 4096
    context:       (B, M, 3)   # normalized 3D coordinates of the 32x32 res3 tokens
and gathers BOTH tensors with the exact same index set idx (B, N) BEFORE
vision-language attention, gripper-history encoding, and feature-space FPS.

Supports both single-sample evaluation (B=1, STATE["crit"] = list of boxes)
and batched fine-tuning (B>=1, STATE["crit"] = list of B box-lists).

Also provides a deterministic float64 GPU farthest-point sampler matching
dgl.geometry.farthest_point_sampler(pos, npoints, 0) bit-for-bit, plus an
optional bypass flag for the second-stage FPS (ablation).
"""
import re
import einops
import torch


STATE = {
    "cond": "dense",        # dense | uniform_<N> | fps_<N> | lod_<N> | lodctrl_<N> | lodctrlbig_<N>
    "crit": [],             # single list of boxes (B=1) OR list of B box-lists
    "ctrl": [],             # equal-volume non-critical boxes
    "ctrlbig": [],          # whole distractor pillars (matched token-count non-critical pool)
    "crit_cap": 0.5,        # max fraction of budget N allocated to critical region
    "bypass_fps": False,    # if True, skip second-stage feature FPS completely
    "seed": 0,              # per-call deterministic seed for uniform/LoD subsampling
    "log": {},              # populated on every encode_inputs call
    "last_world_xyz": None, # optional capture for offline verification
    "capture_xyz": False,
}


def parse_cond(cond: str):
    if cond == "dense":
        return "dense", None
    m = re.fullmatch(r"(uniform|fps|lod|lodctrl|lodctrlbig)_(\d+)", cond)
    if not m:
        raise ValueError(f"Unknown E16 condition: {cond!r}")
    return m.group(1), int(m.group(2))


def _is_batched_boxes(boxes, B: int) -> bool:
    """Distinguish a list of boxes [(R,t,h), ...] from a batch of box-lists [[(R,t,h), ...], ...]."""
    if not boxes or not isinstance(boxes, list):
        return False
    first = boxes[0]
    if isinstance(first, list):
        assert len(boxes) == B, f"Expected {B} box-lists, got {len(boxes)}"
        return True
    return False


def _boxes_for_batch(boxes, b: int, B: int):
    if not boxes:
        return []
    if _is_batched_boxes(boxes, B):
        return boxes[b]
    return boxes


def in_boxes(pc: torch.Tensor, boxes) -> torch.Tensor:
    """Return boolean mask (M,) for world-frame points inside any oriented box."""
    mask = torch.zeros(pc.shape[0], dtype=torch.bool, device=pc.device)
    for R, t, half in boxes:
        R_t = torch.as_tensor(R, dtype=pc.dtype, device=pc.device)
        t_t = torch.as_tensor(t, dtype=pc.dtype, device=pc.device)
        h_t = torch.as_tensor(half, dtype=pc.dtype, device=pc.device)
        local = (pc - t_t) @ R_t
        mask |= (local.abs() <= h_t).all(dim=1)
    return mask


@torch.no_grad()
def gpu_farthest_point_sampler(pos: torch.Tensor, npoints: int, start_idx: int = 0) -> torch.Tensor:
    """Deterministic Euclidean FPS in float64 matching dgl.geometry.farthest_point_sampler.

    Uses squared-norm expansion (bmm) to avoid allocating (B, N, C) float64 per step,
    staying fast for B=32 on H100 while preserving exact float64 Euclidean ordering.
    """
    B, N, _ = pos.shape
    device = pos.device
    npoints = min(int(npoints), N)
    pos_f64 = pos.to(torch.float64)
    pos_sq = (pos_f64 * pos_f64).sum(dim=-1)  # (B, N)
    inds = torch.empty((B, npoints), dtype=torch.long, device=device)
    cur = torch.full((B,), int(start_idx), dtype=torch.long, device=device)
    dists = torch.full((B, N), float("inf"), dtype=torch.float64, device=device)
    batch_idx = torch.arange(B, device=device)
    for i in range(npoints):
        inds[:, i] = cur
        if i + 1 == npoints:
            break
        centroid = pos_f64[batch_idx, cur]  # (B, C)
        cent_sq = pos_sq[batch_idx, cur].unsqueeze(1)  # (B, 1)
        dot = torch.bmm(pos_f64, centroid.unsqueeze(-1)).squeeze(-1)  # (B, N)
        dist = pos_sq + cent_sq - 2.0 * dot
        dists = torch.minimum(dists, dist)
        cur = torch.argmax(dists, dim=-1)
    return inds


def _rand_choice(pool: torch.Tensor, k: int, gen: torch.Generator) -> torch.Tensor:
    """Sample k indices without replacement from 1-D index tensor pool."""
    if k <= 0:
        return pool[:0]
    if k >= pool.numel():
        return pool
    perm = torch.randperm(pool.numel(), generator=gen, device=pool.device)[:k]
    return pool[perm]


def select_token_indices(
    context_world: torch.Tensor,
    cond: str,
    crit_boxes,
    ctrl_boxes,
    ctrlbig_boxes=(),
    crit_cap: float = 0.5,
    seed: int = 0,
    return_fg_mask0: bool = False,
):
    """Select token indices (B, N) from context_world (B, M, 3).

    Returns (idx_or_None, info_dict) by default, or (idx_or_None, info_dict, fg_kept_mask0)
    when ``return_fg_mask0=True``. ``idx`` is sorted ascending along dim=1 so second-stage
    FPS ``start_idx=0`` has no region ordering bias.
    """
    kind, budget = parse_cond(cond)
    B, M, _ = context_world.shape
    device = context_world.device

    cb0 = _boxes_for_batch(crit_boxes, 0, B)
    kb0 = _boxes_for_batch(ctrl_boxes, 0, B)
    bb0 = _boxes_for_batch(ctrlbig_boxes, 0, B)

    crit_mask0 = in_boxes(context_world[0], cb0) if cb0 else torch.zeros(M, dtype=torch.bool, device=device)
    ctrl_mask0 = in_boxes(context_world[0], kb0) if kb0 else torch.zeros(M, dtype=torch.bool, device=device)
    ctrlbig_mask0 = in_boxes(context_world[0], bb0) if bb0 else torch.zeros(M, dtype=torch.bool, device=device)

    info = {
        "cond": cond,
        "n_total": int(M),
        "n_crit_raw": int(crit_mask0.sum().item()),
        "n_ctrl_raw": int(ctrl_mask0.sum().item()),
        "n_ctrlbig_raw": int(ctrlbig_mask0.sum().item()),
    }

    if kind == "dense" or budget >= M:
        info["n_kept"] = int(M)
        info["n_crit_kept"] = info["n_crit_raw"]
        info["n_ctrl_kept"] = info["n_ctrl_raw"]
        info["n_ctrlbig_kept"] = info["n_ctrlbig_raw"]
        info["n_fg_kept"] = 0
        if return_fg_mask0:
            return None, info, torch.zeros(M, dtype=torch.bool, device=device)
        return None, info

    N = int(budget)
    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed) & 0xFFFFFFFF)

    idx_list = []
    fg_mask0 = torch.zeros(M, dtype=torch.bool, device=device)
    for b in range(B):
        pts = context_world[b]
        if kind == "uniform":
            idx = torch.randperm(M, generator=gen, device=device)[:N]
        elif kind == "fps":
            idx = gpu_farthest_point_sampler(pts.unsqueeze(0), N, start_idx=0)[0]
        elif kind in ("lod", "lodctrl", "lodctrlbig"):
            cb = _boxes_for_batch(crit_boxes, b, B)
            cm = in_boxes(pts, cb) if cb else torch.zeros(M, dtype=torch.bool, device=device)
            cap = int(round(crit_cap * N))
            k_crit = min(int(cm.sum().item()), cap)
            if kind == "lod":
                fg_mask = cm
                k_fg = k_crit
            elif kind == "lodctrl":
                # P0-1: Equal-quota non-critical control — select strictly k_crit
                # nearest non-critical (~cm) tokens to ctrl_boxes centers in world XYZ.
                kb = _boxes_for_batch(ctrl_boxes, b, B)
                if kb and k_crit > 0:
                    ctr = torch.stack(
                        [torch.as_tensor(t, dtype=torch.float32, device=device) for _, t, _ in kb],
                        dim=0,
                    )
                    d = torch.cdist(pts.float(), ctr).min(dim=1).values
                    d[cm] = float("inf")  # never consume critical-region tokens
                    n_avail = int((~cm).sum().item())
                    k_fg = min(k_crit, n_avail)
                    sel = torch.topk(d, k_fg, largest=False).indices
                    fg_mask = torch.zeros(M, dtype=torch.bool, device=device)
                    fg_mask[sel] = True
                else:
                    fg_mask = torch.zeros(M, dtype=torch.bool, device=device)
                    k_fg = 0
            else:
                bb = _boxes_for_batch(ctrlbig_boxes, b, B)
                bm = in_boxes(pts, bb) if bb else torch.zeros(M, dtype=torch.bool, device=device)
                fg_mask = bm
                k_fg = min(int(bm.sum().item()), k_crit)
            if b == 0:
                fg_mask0 = fg_mask
            fg_pool = torch.nonzero(fg_mask, as_tuple=False).squeeze(-1)
            bg_pool = torch.nonzero(~fg_mask, as_tuple=False).squeeze(-1)
            fg_sel = _rand_choice(fg_pool, k_fg, gen)
            bg_need = N - fg_sel.numel()
            bg_sel = _rand_choice(bg_pool, bg_need, gen)
            idx = torch.cat([fg_sel, bg_sel], dim=0)
            if idx.numel() < N:
                chosen = torch.zeros(M, dtype=torch.bool, device=device)
                chosen[idx] = True
                rem = torch.nonzero(~chosen, as_tuple=False).squeeze(-1)
                idx = torch.cat([idx, _rand_choice(rem, N - idx.numel(), gen)], dim=0)
        else:
            raise ValueError(kind)

        idx, _ = torch.sort(idx)
        idx_list.append(idx)

    idx_batch = torch.stack(idx_list, dim=0)  # (B, N)
    fg_kept_mask0 = fg_mask0[idx_batch[0]]
    info["n_kept"] = int(N)
    info["n_crit_kept"] = int(crit_mask0[idx_batch[0]].sum().item())
    info["n_ctrl_kept"] = int(ctrl_mask0[idx_batch[0]].sum().item())
    info["n_ctrlbig_kept"] = int(ctrlbig_mask0[idx_batch[0]].sum().item())
    info["n_fg_kept"] = int(fg_kept_mask0.sum().item())
    if return_fg_mask0:
        return idx_batch, info, fg_kept_mask0
    return idx_batch, info


def install(model):
    """Install the minimal-diff token-budget hook and GPU FPS onto a DiffuserActor instance."""

    def hooked_encode_inputs(visible_rgb, visible_pcd, instruction, curr_gripper):
        rgb_feats_pyramid, pcd_pyramid = model.encoder.encode_images(
            visible_rgb, visible_pcd
        )
        context_feats = einops.rearrange(
            rgb_feats_pyramid[0],
            "b ncam c h w -> b (ncam h w) c"
        )
        context = pcd_pyramid[0]

        # World-frame coordinates of the 32x32 visual tokens (exact inverse of normalize_pos)
        context_world = model.unnormalize_pos(context)
        if STATE["capture_xyz"]:
            STATE["last_world_xyz"] = context_world[0].detach().cpu().numpy()

        # Minimal-diff 1-point token truncation (same idx for context_feats and context)
        idx, info, fg_kept_mask = select_token_indices(
            context_world=context_world,
            cond=STATE["cond"],
            crit_boxes=STATE["crit"],
            ctrl_boxes=STATE["ctrl"],
            ctrlbig_boxes=STATE["ctrlbig"],
            crit_cap=STATE["crit_cap"],
            seed=STATE["seed"],
            return_fg_mask0=True,
        )
        if idx is not None:
            context_feats = torch.gather(
                context_feats, 1, idx.unsqueeze(-1).expand(-1, -1, context_feats.shape[-1])
            )
            context = torch.gather(
                context, 1, idx.unsqueeze(-1).expand(-1, -1, 3)
            )
            context_world_kept = torch.gather(
                context_world, 1, idx.unsqueeze(-1).expand(-1, -1, 3)
            )
        else:
            context_world_kept = context_world

        # Instruction encoding & vision-language cross-attention (unchanged)
        instr_feats = None
        if model.use_instruction:
            instr_feats, _ = model.encoder.encode_instruction(instruction)
            context_feats = model.encoder.vision_language_attention(
                context_feats, instr_feats
            )

        # Gripper history encoding (unchanged, attends to truncated context_feats & context)
        adaln_gripper_feats, _ = model.encoder.encode_curr_gripper(
            curr_gripper, context_feats, context
        )

        # Second-stage feature-space FPS (official GPU-compatible implementation, or bypass)
        context_pos = model.encoder.relative_pe_layer(context)
        if STATE["bypass_fps"]:
            fps_feats = context_feats.transpose(0, 1)
            fps_pos = context_pos
            fps_inds = None
        else:
            cf_t = context_feats.transpose(0, 1)  # (Np, B, C)
            npts, _, ch = cf_t.shape
            n_fps = max(npts // model.encoder.fps_subsampling_factor, 1)
            fps_inds = gpu_farthest_point_sampler(
                context_feats.to(torch.float64), n_fps, start_idx=0
            )
            exp_f = fps_inds.unsqueeze(-1).expand(-1, -1, ch)
            fps_feats = torch.gather(
                cf_t, 0, einops.rearrange(exp_f, "b npts c -> npts b c")
            )
            _, _, ch_p, npos = context_pos.shape
            exp_p = fps_inds.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, ch_p, npos)
            fps_pos = torch.gather(context_pos, 1, exp_p)

        # Log post-FPS ROI survival (batch item 0)
        B = context_world_kept.shape[0]
        cb0 = _boxes_for_batch(STATE["crit"], 0, B)
        kb0 = _boxes_for_batch(STATE["ctrl"], 0, B)
        crit_kept_mask = (
            in_boxes(context_world_kept[0], cb0)
            if cb0
            else torch.zeros(context_world_kept.shape[1], dtype=torch.bool, device=context.device)
        )
        ctrl_kept_mask = (
            in_boxes(context_world_kept[0], kb0)
            if kb0
            else torch.zeros(context_world_kept.shape[1], dtype=torch.bool, device=context.device)
        )
        if fps_inds is not None:
            fi0 = fps_inds[0]
            info["n_post_fps"] = int(fi0.numel())
            info["n_crit_post_fps"] = int(crit_kept_mask[fi0].sum().item())
            info["n_ctrl_post_fps"] = int(ctrl_kept_mask[fi0].sum().item())
            info["n_fg_post_fps"] = int(fg_kept_mask[fi0].sum().item())
        else:
            info["n_post_fps"] = int(context_world_kept.shape[1])
            info["n_crit_post_fps"] = int(crit_kept_mask.sum().item())
            info["n_ctrl_post_fps"] = int(ctrl_kept_mask.sum().item())
            info["n_fg_post_fps"] = int(fg_kept_mask.sum().item())

        STATE["log"] = info
        return (
            context_feats,
            context,
            instr_feats,
            adaln_gripper_feats,
            fps_feats,
            fps_pos,
        )

    model.encode_inputs = hooked_encode_inputs
    return model
