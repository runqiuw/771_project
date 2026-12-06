"""E16: Minimal-diff token-budget truncation hook for 3D Diffuser Actor (v1 + v2).

Supports two clean hook paths without modifying third_party/3d_diffuser_actor:
  1. Legacy v1 conditions (dense | uniform_<N> | fps_<N> | lod_<N> | lodctrl_<N> | lodctrlbig_<N>):
     Hooks right after encode_images (before vision_language_attention), identical to v1.
  2. v2 VLM-LoD & feature-space FPS conditions (feat_fps_<N> | vlm_lod_fixed_<N> | vlm_lod_stage_<N>):
     Hooks at H2 — AFTER vision_language_attention, BEFORE encode_curr_gripper — gathering
     BOTH context_feats and context with the EXACT SAME deterministic index set idx (B, N),
     and bypassing second-stage FPS (bypass_fps=True).
     - ZERO reads of oracle STATE["crit"] / STATE["ctrl"] / STATE["ctrlbig"] during selection.
     - Computes VLM box membership on actual augmented/downsampled/unnormalized context_world.float().
     - Enforces strict 3-way disjoint masks (mask_ring, mask_pil & ~mask_ring, ~(ring|pil)).
     - Uses bug-free deterministic float64 batched_masked_feature_fps with exact N unique indices.
"""
import re
import einops
import torch
import torch.nn.functional as F


V2_KINDS = ("feat_fps", "vlm_lod_fixed", "vlm_lod_stage")
V3_H1_KINDS = ("pre_vl_fps", "stride2", "checker", "vlm_lod_h1", "vlm_checker", "ms_fixed", "ms_dup")
VLM_KINDS = ("vlm_lod_fixed", "vlm_lod_stage", "vlm_lod_h1", "vlm_checker", "ms_fixed", "ms_dup")


STATE = {
    "cond": "dense",        # v1: dense | uniform_<N> | fps_<N> | lod_<N> | lodctrl_<N> | lodctrlbig_<N>
                            # v2: feat_fps_<N> | vlm_lod_fixed_<N> | vlm_lod_stage_<N>
    "crit": [],             # oracle critical boxes (v1 selection OR v2 post-hoc logging ONLY!)
    "ctrl": [],             # v1 equal-volume non-critical boxes
    "ctrlbig": [],          # v1 whole distractor pillars
    "crit_cap": 0.5,        # v1 max fraction of budget N allocated to critical region
    "vlm_ring": [],         # v2 VLM tracked ring box(es): (R,t,h) or list of B boxes/box-lists
    "vlm_pillar": [],       # v2 VLM pillar_top box(es): (R,t,h) or list of B boxes/box-lists
    "stage_flags": None,    # v2 observed gripper stage per batch item: 0=open(grasp), 1=closed(place)
    "bypass_fps": False,    # if True, skip second-stage feature FPS completely (required for v2)
    "seed": 0,              # per-call deterministic seed for v1 uniform/LoD subsampling
    "log": {},              # populated on every encode_inputs call
    "last_world_xyz": None, # optional capture for offline verification
    "capture_xyz": False,
    "capture_idx": False,   # optional capture of selected v2 indices (for preflight tests)
    "last_idx": None,
}


def parse_cond(cond: str):
    if cond == "dense":
        return "dense", None
    m_v2 = re.fullmatch(r"(feat_fps|vlm_lod_fixed|vlm_lod_stage)_(\d+)", cond)
    if m_v2:
        return m_v2.group(1), int(m_v2.group(2))
    m_v3 = re.fullmatch(r"(pre_vl_fps|stride2|checker|vlm_lod_h1|vlm_checker|ms_fixed|ms_dup)_(\d+)", cond)
    if m_v3:
        return m_v3.group(1), int(m_v3.group(2))
    m_v1 = re.fullmatch(r"(uniform|fps|lod|lodctrl|lodctrlbig)_(\d+)", cond)
    if m_v1:
        return m_v1.group(1), int(m_v1.group(2))
    raise ValueError(f"Unknown E16 condition: {cond!r}")


def is_v2_cond(cond: str) -> bool:
    kind, _ = parse_cond(cond)
    return kind in V2_KINDS


def is_v3_h1_cond(cond: str) -> bool:
    kind, _ = parse_cond(cond)
    return kind in V3_H1_KINDS


def needs_vlm_cond(cond: str) -> bool:
    kind, _ = parse_cond(cond)
    return kind in VLM_KINDS


def _is_single_box(obj) -> bool:
    """True if obj is a single (R, t, half) box (tuple OR list after DataLoader pin_memory)."""
    if not isinstance(obj, (tuple, list)) or len(obj) != 3:
        return False
    r, t, h = obj
    return (
        hasattr(r, "shape") and tuple(r.shape) == (3, 3)
        and hasattr(t, "shape") and tuple(t.shape) == (3,)
        and hasattr(h, "shape") and tuple(h.shape) == (3,)
    )


def _is_batched_boxes(boxes, B: int) -> bool:
    """Distinguish a list of boxes [(R,t,h), ...] from a batch of box-lists [[(R,t,h), ...], ...]."""
    if not boxes or not isinstance(boxes, list) or _is_single_box(boxes):
        return False
    first = boxes[0]
    if isinstance(first, list) and not _is_single_box(first):
        assert len(boxes) == B, f"Expected {B} box-lists, got {len(boxes)}"
        return True
    return False


def _boxes_for_batch(boxes, b: int, B: int):
    if not boxes:
        return []
    if _is_single_box(boxes):
        return [boxes]
    if isinstance(boxes, list):
        if len(boxes) == B and _is_single_box(boxes[0]) and B > 1:
            return [boxes[b]]
        if _is_batched_boxes(boxes, B):
            return boxes[b]
        if len(boxes) == 1 and _is_single_box(boxes[0]):
            return boxes
        if B == 1:
            return boxes
        raise ValueError(f"Ambiguous box container of len {len(boxes)} for batch size B={B}")
    return boxes


def _vlm_box_for_batch(boxes, b: int, B: int):
    """Extract list of VLM boxes (0 or 1 box) for sample b without ambiguity at B=1 or B>1."""
    if boxes is None:
        return []
    if _is_single_box(boxes):
        return [boxes]
    if isinstance(boxes, list):
        if not boxes:
            return []
        if _is_single_box(boxes[0]):
            if len(boxes) == B:
                return [boxes[b]]
            if B == 1:
                return boxes
            raise ValueError(f"Expected {B} VLM boxes, got {len(boxes)}")
        if isinstance(boxes[0], list):
            assert len(boxes) == B, f"Expected {B} VLM box-lists, got {len(boxes)}"
            return boxes[b]
    raise ValueError(f"Unsupported VLM box container type: {type(boxes)}")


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


@torch.no_grad()
def batched_masked_feature_fps(
    feats: torch.Tensor,
    mask: torch.Tensor,
    k_per_sample,
) -> list:
    """Deterministic float64 batched feature-space FPS strictly restricted to boolean mask (B, M).

    Properties (verified in Gate G-B):
      - Canonical start = smallest True index per sample; ties broken by smallest index.
      - Explicit boolean `alive` mask + squared-distance clamp `.clamp_min_(0.0)` ensures
        dead/selected/masked-out tokens (-1.0) can NEVER be selected even under tied features
        or sparse/empty masks.
      - Returns a Python list of B 1-D LongTensors, each of length min(k_b, n_valid_b)
        with strictly unique, valid, in-mask indices (empty tensor if n_valid_b == 0 or k_b == 0).
    """
    B, M, _ = feats.shape
    device = feats.device
    if isinstance(k_per_sample, int):
        ks = [max(0, int(k_per_sample))] * B
    else:
        ks = [max(0, int(x)) for x in k_per_sample]
        assert len(ks) == B, f"Expected {B} quotas, got {len(ks)}"

    n_valid = mask.sum(dim=-1)  # (B,)
    eff_ks = [min(ks[b], int(n_valid[b].item())) for b in range(B)]
    k_max = max(eff_ks) if eff_ks else 0
    if k_max <= 0:
        return [torch.empty((0,), dtype=torch.long, device=device) for _ in range(B)]

    f64 = feats.to(torch.float64)
    sq = (f64 * f64).sum(dim=-1)  # (B, M)
    alive = mask.clone()
    has_any = n_valid > 0
    cur = torch.where(
        has_any,
        torch.argmax(alive.to(torch.int64), dim=-1),
        torch.zeros(B, dtype=torch.long, device=device),
    )
    neg_one = torch.full((B, M), -1.0, dtype=torch.float64, device=device)
    dists = torch.where(
        alive,
        torch.full((B, M), float("inf"), dtype=torch.float64, device=device),
        neg_one,
    )
    inds = torch.empty((B, k_max), dtype=torch.long, device=device)
    b_idx = torch.arange(B, device=device)

    for i in range(k_max):
        inds[:, i] = cur
        alive[b_idx, cur] = False
        dists[b_idx, cur] = -1.0
        if i + 1 == k_max:
            break
        cent = f64[b_idx, cur]  # (B, C)
        cent_sq = sq[b_idx, cur].unsqueeze(1)  # (B, 1)
        dot = torch.bmm(f64, cent.unsqueeze(-1)).squeeze(-1)  # (B, M)
        d = (sq + cent_sq - 2.0 * dot).clamp_min_(0.0)
        dists = torch.where(alive, torch.minimum(dists, d), neg_one)
        cur = torch.argmax(dists, dim=-1)

    return [inds[b, : eff_ks[b]] for b in range(B)]


def _v2_stage_quotas(kind: str, budget: int, stage_flag: int):
    """Compute (q_ring, q_pil, q_bg) summing to budget.

    For N=204:
      - vlm_lod_fixed_204: (32, 32, 140)
      - vlm_lod_stage_204: stage 0 (open/grasp) -> (48, 16, 140); stage 1 (closed/place) -> (16, 48, 140)
    """
    fg_cap = min(64, budget // 2)
    bg_q = budget - fg_cap
    if kind == "vlm_lod_fixed":
        q_ring = fg_cap // 2
        q_pil = fg_cap - q_ring
    elif kind == "vlm_lod_stage":
        hi = (fg_cap * 3) // 4
        lo = fg_cap - hi
        if int(stage_flag) == 0:
            q_ring, q_pil = hi, lo
        else:
            q_ring, q_pil = lo, hi
    else:
        raise ValueError(f"Unexpected LoD kind: {kind!r}")
    assert q_ring + q_pil + bg_q == budget
    return q_ring, q_pil, bg_q


@torch.no_grad()
def select_v2_token_indices(
    context_feats: torch.Tensor,
    context_world: torch.Tensor,
    cond: str,
    vlm_ring_boxes=None,
    vlm_pillar_boxes=None,
    stage_flags=None,
):
    """Deterministic v2 token selection at Hook H2 (ZERO oracle inputs).

    Returns (idx_batch (B, N), info_dict) where idx_batch is sorted ascending per row
    and verified to contain exact N unique, in-range indices per sample.
    """
    kind, budget = parse_cond(cond)
    assert kind in V2_KINDS, f"select_v2_token_indices called with non-v2 cond={cond!r}"
    B, M, _ = context_feats.shape
    N = int(budget)
    assert 0 < N <= M, f"Invalid v2 budget N={N} for M={M}"
    device = context_feats.device

    if kind == "feat_fps":
        all_true = torch.ones((B, M), dtype=torch.bool, device=device)
        sel_list = batched_masked_feature_fps(context_feats, all_true, N)
        idx_batch = torch.stack([torch.sort(s).values for s in sel_list], dim=0)
        assert idx_batch.shape == (B, N)
        assert int(idx_batch.min().item()) >= 0 and int(idx_batch.max().item()) < M
        assert bool((idx_batch[:, 1:] > idx_batch[:, :-1]).all().item()), "Duplicate FPS indices!"
        info = {
            "cond": cond,
            "hook": "H2",
            "n_total": int(M),
            "n_kept": int(N),
            "n_post_fps": int(N),
        }
        return idx_batch, info

    # vlm_lod_fixed_<N> or vlm_lod_stage_<N>
    if stage_flags is None:
        if kind == "vlm_lod_stage":
            raise ValueError("vlm_lod_stage requires explicit observed stage_flags (0=open, 1=closed)!")
        sflags = [0] * B
    elif torch.is_tensor(stage_flags):
        sflags = [int(x) for x in stage_flags.detach().cpu().tolist()]
    elif isinstance(stage_flags, (int, bool)):
        sflags = [int(stage_flags)] * B
    else:
        sflags = [int(x) for x in stage_flags]
    assert len(sflags) == B, f"Expected {B} stage_flags, got {len(sflags)}"

    # Build strict 3-way disjoint masks on actual augmented, downsampled, unnormalized world XYZ
    world_f32 = context_world.float()
    mask_ring = torch.zeros((B, M), dtype=torch.bool, device=device)
    mask_pil = torch.zeros((B, M), dtype=torch.bool, device=device)
    ring_centers = []
    pil_centers = []
    for b in range(B):
        rb = _vlm_box_for_batch(vlm_ring_boxes, b, B)
        pb = _vlm_box_for_batch(vlm_pillar_boxes, b, B)
        if not rb or not pb:
            raise ValueError(f"{cond} requires VLM ring & pillar boxes for batch item {b}!")
        mr = in_boxes(world_f32[b], rb)
        mp = in_boxes(world_f32[b], pb) & (~mr)  # strict disjoint priority to ring on overlap
        mask_ring[b] = mr
        mask_pil[b] = mp
        ring_centers.append(torch.as_tensor(rb[0][1], dtype=torch.float64, device=device).reshape(3))
        pil_centers.append(torch.as_tensor(pb[0][1], dtype=torch.float64, device=device).reshape(3))

    q_rings, q_pils, q_bgs = [], [], []
    for b in range(B):
        qr, qp, qb = _v2_stage_quotas(kind, N, sflags[b])
        q_rings.append(qr)
        q_pils.append(qp)
        q_bgs.append(qb)

    # 1. Strict ROI feature-space FPS inside each VLM box FIRST (preserves 100% of pillar_top!)
    sel_ring_strict = batched_masked_feature_fps(context_feats, mask_ring, q_rings)
    sel_pil_strict = batched_masked_feature_fps(context_feats, mask_pil, q_pils)

    # 2. Local-to-ROI 3D radial LoD expansion for any per-object deficit (NEVER steals from the other object!)
    idx_tie = torch.arange(M, dtype=torch.float64, device=device) * 1e-12
    world_f64 = context_world.to(torch.float64)
    ring_full_list, pil_full_list = [], []
    chosen_fg_mask = torch.zeros((B, M), dtype=torch.bool, device=device)
    need_bg = []

    for b in range(B):
        sr = sel_ring_strict[b]
        sp = sel_pil_strict[b]
        chosen_b = torch.zeros(M, dtype=torch.bool, device=device)
        if sr.numel() > 0:
            chosen_b[sr] = True
        if sp.numel() > 0:
            chosen_b[sp] = True

        # Expand ring quota radially around VLM ring center (excluding strict pillar tokens & already chosen)
        def_r = q_rings[b] - sr.numel()
        if def_r > 0:
            elig_r = (~chosen_b) & (~mask_pil[b])
            n_elig_r = int(elig_r.sum().item())
            k_r = min(def_r, n_elig_r)
            if k_r > 0:
                d_r = torch.linalg.norm(world_f64[b] - ring_centers[b], dim=-1) + idx_tie
                d_r = torch.where(elig_r, d_r, torch.full_like(d_r, float("inf")))
                extra_r = torch.topk(d_r, k_r, largest=False).indices
                sr = torch.cat([sr, extra_r], dim=0)
                chosen_b[extra_r] = True

        # Expand pillar quota radially around VLM pillar_top center (excluding strict ring tokens & already chosen)
        def_p = q_pils[b] - sp.numel()
        if def_p > 0:
            elig_p = (~chosen_b) & (~mask_ring[b])
            n_elig_p = int(elig_p.sum().item())
            k_p = min(def_p, n_elig_p)
            if k_p > 0:
                d_p = torch.linalg.norm(world_f64[b] - pil_centers[b], dim=-1) + idx_tie
                d_p = torch.where(elig_p, d_p, torch.full_like(d_p, float("inf")))
                extra_p = torch.topk(d_p, k_p, largest=False).indices
                sp = torch.cat([sp, extra_p], dim=0)
                chosen_b[extra_p] = True

        ring_full_list.append(sr)
        pil_full_list.append(sp)
        chosen_fg_mask[b] = chosen_b
        need_bg.append(N - int(sr.numel() + sp.numel()))

    # 3. Batched global background feature-space FPS over all remaining unselected tokens
    mask_bg_rem = ~chosen_fg_mask
    sel_bg = batched_masked_feature_fps(context_feats, mask_bg_rem, need_bg)

    idx_list = []
    for b in range(B):
        parts = [p for p in (ring_full_list[b], pil_full_list[b], sel_bg[b]) if p.numel() > 0]
        idx_b = torch.cat(parts, dim=0) if parts else torch.empty((0,), dtype=torch.long, device=device)
        if idx_b.numel() < N:
            chosen = torch.zeros(M, dtype=torch.bool, device=device)
            if idx_b.numel() > 0:
                chosen[idx_b] = True
            rem = ~chosen
            fill = batched_masked_feature_fps(
                context_feats[b : b + 1], rem.unsqueeze(0), N - idx_b.numel()
            )[0]
            idx_b = torch.cat([idx_b, fill], dim=0)
        idx_b = torch.sort(idx_b).values
        idx_list.append(idx_b)

    idx_batch = torch.stack(idx_list, dim=0)
    assert idx_batch.shape == (B, N), f"Expected shape {(B, N)}, got {tuple(idx_batch.shape)}"
    assert int(idx_batch.min().item()) >= 0 and int(idx_batch.max().item()) < M
    assert bool((idx_batch[:, 1:] > idx_batch[:, :-1]).all().item()), "Non-unique indices in v2 selection!"

    idx0 = idx_batch[0]
    info = {
        "cond": cond,
        "hook": "H2",
        "n_total": int(M),
        "n_kept": int(N),
        "n_post_fps": int(N),
        "stage_flag": int(sflags[0]),
        "q_ring": int(q_rings[0]),
        "q_pil": int(q_pils[0]),
        "q_bg": int(q_bgs[0]),
        "n_vlm_ring_raw": int(mask_ring[0].sum().item()),
        "n_vlm_pil_raw": int(mask_pil[0].sum().item()),
        "n_vlm_ring_strict_kept": int(mask_ring[0][idx0].sum().item()),
        "n_vlm_pil_strict_kept": int(mask_pil[0][idx0].sum().item()),
        "n_vlm_ring_kept": int(ring_full_list[0].numel()),
        "n_vlm_pil_kept": int(pil_full_list[0].numel()),
        "n_vlm_bg_kept": int(sel_bg[0].numel()),
        "n_fg_kept": int(ring_full_list[0].numel() + pil_full_list[0].numel()),
    }
    return idx_batch, info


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
    """Legacy v1 selection (dense | uniform | fps | lod | lodctrl | lodctrlbig)."""
    kind, budget = parse_cond(cond)
    assert kind not in V2_KINDS, f"v2 cond {cond!r} must use H2 select_v2_token_indices!"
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
                kb = _boxes_for_batch(ctrl_boxes, b, B)
                if kb and k_crit > 0:
                    ctr = torch.stack(
                        [torch.as_tensor(t, dtype=torch.float32, device=device) for _, t, _ in kb],
                        dim=0,
                    )
                    d = torch.cdist(pts.float(), ctr).min(dim=1).values
                    d[cm] = float("inf")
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


def select_v3_h1_tokens(
    model,
    rgb_feat_map: torch.Tensor,
    visible_pcd: torch.Tensor,
    context_feats: torch.Tensor,
    context: torch.Tensor,
    context_world: torch.Tensor,
    cond: str,
    vlm_ring_boxes=None,
    vlm_pillar_boxes=None,
    crit_cap: float = 0.5,
    seed: int = 0,
):
    """H1 (pre-VL) token selection for v3 pilot arms (ZERO oracle reads during selection).

    NOTE: Index/box selection runs under ``torch.no_grad()``, while feature ``torch.gather``
    (and bilinear ``rgb_feat_map`` upsampling for ``ms_*``) stays OUTSIDE ``no_grad()`` so
    gradients flow back into the trainable FPN (matching v1 ``select_indices`` + gather).

    Supports:
      - stride2_<N>:    deterministic 2x2 spatial grid (16x16x4 = 1024)
      - checker_<N>:     deterministic 50% checkerboard spatial grid ((y+x)%2==0 -> 512x4 = 2048)
      - vlm_checker_<N>: 100% deterministic VLM ROI (ring | pillar, up to crit_cap*N) + checkerboard bg fill
      - pre_vl_fps_<N>: deterministic feature-space FPS on FPN res3 context_feats (32x32)
      - vlm_lod_h1_<N>: Plan A — 32x32 VLM union (ring | pillar, up to crit_cap*N) + uniform bg
      - ms_fixed_<N>:   Plan B — 128x128 nearest-PCD + bilinear-res3 inside disjoint VLM boxes
                        (128 ring / 128 pillar via unifROI, unused -> 32x32 uniform ~vlm_32 bg,
                        coarse raster-sorted tokens placed FIRST so downstream FPS start_idx=0
                        matches stock)
      - ms_dup_<N>:     Softmax attention-weight confound control — identical slots/draws/order
                        to ms_fixed_<N>, except fine tokens copy their parent 32x32 cell's
                        res3 feature AND bilinear 32x32 coordinate.
    """
    kind, budget = parse_cond(cond)
    assert kind in V3_H1_KINDS, f"Unexpected v3 H1 cond={cond!r}"
    B, M, C = context_feats.shape
    N = int(budget)
    device = context_feats.device

    if kind == "stride2":
        # Deterministic 2x2 fixed-phase spatial subsampling (32x32 -> 16x16 per camera = 1024 tokens)
        with torch.no_grad():
            _, ncam, _, h_map, w_map = rgb_feat_map.shape
            assert h_map % 2 == 0 and w_map % 2 == 0, f"stride2 requires even H,W; got {(h_map, w_map)}"
            ys = torch.arange(0, h_map, 2, device=device, dtype=torch.long)
            xs = torch.arange(0, w_map, 2, device=device, dtype=torch.long)
            gy, gx = torch.meshgrid(ys, xs, indexing="ij")
            cam_ids = torch.arange(ncam, device=device, dtype=torch.long)[:, None, None]
            flat_idx = (cam_ids * (h_map * w_map) + gy[None, :, :] * w_map + gx[None, :, :]).reshape(-1)
            assert flat_idx.numel() == N, f"stride2_{N} expected {flat_idx.numel()} tokens, got N={N}"
            idx_batch = flat_idx.unsqueeze(0).expand(B, -1)
            fine_m0 = torch.zeros(N, dtype=torch.bool, device=device)
            ring_m0 = torch.zeros(N, dtype=torch.bool, device=device)
            pil_m0 = torch.zeros(N, dtype=torch.bool, device=device)
        # Keep gather outside torch.no_grad() so FPN receives gradients (matches v1)
        out_cf = torch.gather(context_feats, 1, idx_batch.unsqueeze(-1).expand(-1, -1, C))
        out_ctx = torch.gather(context, 1, idx_batch.unsqueeze(-1).expand(-1, -1, 3))
        out_w = torch.gather(context_world, 1, idx_batch.unsqueeze(-1).expand(-1, -1, 3))
        info = {
            "cond": cond,
            "hook": "H1",
            "n_total": int(M),
            "n_kept": int(N),
            "n_fine_kept": 0,
            "n_vlm_ring_kept_exact": 0,
            "n_vlm_pil_kept_exact": 0,
        }
        return out_cf, out_ctx, out_w, info, fine_m0, ring_m0, pil_m0

    if kind == "checker":
        # Deterministic 50% fixed-phase checkerboard subsampling ((y + x) % 2 == 0 -> 512/cam = 2048 tokens)
        with torch.no_grad():
            _, ncam, _, h_map, w_map = rgb_feat_map.shape
            assert (h_map * w_map) % 2 == 0, f"checker requires even H*W; got {(h_map, w_map)}"
            yy, xx = torch.meshgrid(
                torch.arange(h_map, device=device, dtype=torch.long),
                torch.arange(w_map, device=device, dtype=torch.long),
                indexing="ij",
            )
            ys, xs = torch.nonzero(((yy + xx) % 2) == 0, as_tuple=True)
            cam_ids = torch.arange(ncam, device=device, dtype=torch.long)[:, None]
            flat_idx = (cam_ids * (h_map * w_map) + ys[None, :] * w_map + xs[None, :]).reshape(-1)
            assert flat_idx.numel() == N, f"checker_{N} expected {flat_idx.numel()} tokens, got N={N}"
            assert int(flat_idx[0].item()) == 0, "checker must retain index 0 for stock FPS start_idx=0 parity"
            idx_batch = flat_idx.unsqueeze(0).expand(B, -1)
            fine_m0 = torch.zeros(N, dtype=torch.bool, device=device)
            ring_m0 = torch.zeros(N, dtype=torch.bool, device=device)
            pil_m0 = torch.zeros(N, dtype=torch.bool, device=device)
        # Keep gather outside torch.no_grad() so FPN receives gradients (matches v1/stride2)
        out_cf = torch.gather(context_feats, 1, idx_batch.unsqueeze(-1).expand(-1, -1, C))
        out_ctx = torch.gather(context, 1, idx_batch.unsqueeze(-1).expand(-1, -1, 3))
        out_w = torch.gather(context_world, 1, idx_batch.unsqueeze(-1).expand(-1, -1, 3))
        info = {
            "cond": cond,
            "hook": "H1",
            "n_total": int(M),
            "n_kept": int(N),
            "n_fine_kept": 0,
            "n_vlm_ring_kept_exact": 0,
            "n_vlm_pil_kept_exact": 0,
        }
        return out_cf, out_ctx, out_w, info, fine_m0, ring_m0, pil_m0

    if kind == "vlm_checker":
        # 100% deterministic VLM union (ring | pillar, up to crit_cap*N) + deterministic checkerboard bg fill
        with torch.no_grad():
            _, ncam, _, h_map, w_map = rgb_feat_map.shape
            assert (h_map * w_map) % 2 == 0, f"vlm_checker requires even H*W; got {(h_map, w_map)}"
            yy, xx = torch.meshgrid(
                torch.arange(h_map, device=device, dtype=torch.long),
                torch.arange(w_map, device=device, dtype=torch.long),
                indexing="ij",
            )
            ys, xs = torch.nonzero(((yy + xx) % 2) == 0, as_tuple=True)
            cam_ids = torch.arange(ncam, device=device, dtype=torch.long)[:, None]
            checker_idx = (cam_ids * (h_map * w_map) + ys[None, :] * w_map + xs[None, :]).reshape(-1)
            checker_mask = torch.zeros(M, dtype=torch.bool, device=device)
            checker_mask[checker_idx] = True

            world32 = context_world.detach().float()
            cap = int(round(crit_cap * N))
            idx_list = []
            ring_m0 = torch.zeros(N, dtype=torch.bool, device=device)
            pil_m0 = torch.zeros(N, dtype=torch.bool, device=device)
            r_raw0, p_raw0 = 0, 0

            def _det_sub(pool: torch.Tensor, k: int) -> torch.Tensor:
                if k <= 0:
                    return pool[:0]
                if pool.numel() <= k:
                    return pool
                pos = torch.linspace(0, pool.numel() - 1, steps=k, device=device).round().long()
                return pool[pos]

            for b in range(B):
                rb = _vlm_box_for_batch(vlm_ring_boxes, b, B)
                pb = _vlm_box_for_batch(vlm_pillar_boxes, b, B)
                assert rb and pb, f"{cond} requires VLM ring & pillar boxes!"
                mr = in_boxes(world32[b], rb)
                mp = in_boxes(world32[b], pb) & (~mr)
                mv = mr | mp
                fg_pool = torch.nonzero(mv, as_tuple=False).squeeze(-1)
                fg_sel = _det_sub(fg_pool, min(int(fg_pool.numel()), cap))
                need = N - int(fg_sel.numel())
                bg_checker = torch.nonzero((~mv) & checker_mask, as_tuple=False).squeeze(-1)
                if bg_checker.numel() >= need:
                    bg_sel = _det_sub(bg_checker, need)
                else:
                    rem = torch.nonzero((~mv) & (~checker_mask), as_tuple=False).squeeze(-1)
                    extra = _det_sub(rem, need - int(bg_checker.numel()))
                    bg_sel = torch.cat([bg_checker, extra], dim=0)
                idx_b = torch.sort(torch.cat([fg_sel, bg_sel], dim=0)).values
                if idx_b.numel() < N:
                    chosen = torch.zeros(M, dtype=torch.bool, device=device)
                    chosen[idx_b] = True
                    rem_all = torch.nonzero(~chosen, as_tuple=False).squeeze(-1)
                    idx_b = torch.sort(torch.cat([idx_b, _det_sub(rem_all, N - int(idx_b.numel()))])).values
                assert idx_b.numel() == N, f"vlm_checker_{N} got {idx_b.numel()} tokens"
                assert bool((idx_b[1:] > idx_b[:-1]).all().item()), f"vlm_checker_{N} produced duplicate indices!"
                idx_list.append(idx_b)
                if b == 0:
                    r_raw0 = int(mr.sum().item())
                    p_raw0 = int(mp.sum().item())
                    ring_m0 = mr[idx_b]
                    pil_m0 = mp[idx_b]
            idx_batch = torch.stack(idx_list, dim=0)
            fine_m0 = torch.zeros(N, dtype=torch.bool, device=device)
        # Keep gather outside torch.no_grad() so FPN receives gradients (matches v1/vlm_lod_h1)
        out_cf = torch.gather(context_feats, 1, idx_batch.unsqueeze(-1).expand(-1, -1, C))
        out_ctx = torch.gather(context, 1, idx_batch.unsqueeze(-1).expand(-1, -1, 3))
        out_w = torch.gather(context_world, 1, idx_batch.unsqueeze(-1).expand(-1, -1, 3))
        info = {
            "cond": cond,
            "hook": "H1",
            "n_total": int(M),
            "n_kept": int(N),
            "n_fine_kept": 0,
            "n_vlm_ring_raw": r_raw0,
            "n_vlm_pil_raw": p_raw0,
            "n_vlm_ring_kept_exact": int(ring_m0.sum().item()),
            "n_vlm_pil_kept_exact": int(pil_m0.sum().item()),
        }
        return out_cf, out_ctx, out_w, info, fine_m0, ring_m0, pil_m0

    if kind == "pre_vl_fps":
        with torch.no_grad():
            all_true = torch.ones((B, M), dtype=torch.bool, device=device)
            sel_list = batched_masked_feature_fps(context_feats.detach(), all_true, N)
            idx_batch = torch.stack([torch.sort(s).values for s in sel_list], dim=0)
            fine_m0 = torch.zeros(N, dtype=torch.bool, device=device)
            ring_m0 = torch.zeros(N, dtype=torch.bool, device=device)
            pil_m0 = torch.zeros(N, dtype=torch.bool, device=device)
        # Keep gather outside torch.no_grad() so FPN receives gradients (matches v1)
        out_cf = torch.gather(context_feats, 1, idx_batch.unsqueeze(-1).expand(-1, -1, C))
        out_ctx = torch.gather(context, 1, idx_batch.unsqueeze(-1).expand(-1, -1, 3))
        out_w = torch.gather(context_world, 1, idx_batch.unsqueeze(-1).expand(-1, -1, 3))
        info = {
            "cond": cond,
            "hook": "H1",
            "n_total": int(M),
            "n_kept": int(N),
            "n_fine_kept": 0,
            "n_vlm_ring_kept_exact": 0,
            "n_vlm_pil_kept_exact": 0,
        }
        return out_cf, out_ctx, out_w, info, fine_m0, ring_m0, pil_m0

    if kind == "vlm_lod_h1":
        with torch.no_grad():
            world32 = context_world.detach().float()
            gen = torch.Generator(device=device)
            gen.manual_seed(int(seed) & 0xFFFFFFFF)
            cap = int(round(crit_cap * N))
            idx_list = []
            ring_m0 = torch.zeros(N, dtype=torch.bool, device=device)
            pil_m0 = torch.zeros(N, dtype=torch.bool, device=device)
            r_raw0, p_raw0 = 0, 0
            for b in range(B):
                rb = _vlm_box_for_batch(vlm_ring_boxes, b, B)
                pb = _vlm_box_for_batch(vlm_pillar_boxes, b, B)
                assert rb and pb, f"{cond} requires VLM ring & pillar boxes!"
                mr = in_boxes(world32[b], rb)
                mp = in_boxes(world32[b], pb) & (~mr)
                mv = mr | mp
                fg_pool = torch.nonzero(mv, as_tuple=False).squeeze(-1)
                bg_pool = torch.nonzero(~mv, as_tuple=False).squeeze(-1)
                k_fg = min(int(fg_pool.numel()), cap)
                fg_sel = _rand_choice(fg_pool, k_fg, gen)
                bg_sel = _rand_choice(bg_pool, N - fg_sel.numel(), gen)
                idx_b = torch.sort(torch.cat([fg_sel, bg_sel], dim=0)).values
                if idx_b.numel() < N:
                    chosen = torch.zeros(M, dtype=torch.bool, device=device)
                    chosen[idx_b] = True
                    rem = torch.nonzero(~chosen, as_tuple=False).squeeze(-1)
                    idx_b = torch.sort(torch.cat([idx_b, _rand_choice(rem, N - idx_b.numel(), gen)])).values
                idx_list.append(idx_b)
                if b == 0:
                    r_raw0 = int(mr.sum().item())
                    p_raw0 = int(mp.sum().item())
                    ring_m0 = mr[idx_b]
                    pil_m0 = mp[idx_b]
            idx_batch = torch.stack(idx_list, dim=0)
            fine_m0 = torch.zeros(N, dtype=torch.bool, device=device)
        # Keep gather outside torch.no_grad() so FPN receives gradients (matches v1)
        out_cf = torch.gather(context_feats, 1, idx_batch.unsqueeze(-1).expand(-1, -1, C))
        out_ctx = torch.gather(context, 1, idx_batch.unsqueeze(-1).expand(-1, -1, 3))
        out_w = torch.gather(context_world, 1, idx_batch.unsqueeze(-1).expand(-1, -1, 3))
        info = {
            "cond": cond,
            "hook": "H1",
            "n_total": int(M),
            "n_kept": int(N),
            "n_fine_kept": 0,
            "n_vlm_ring_raw": r_raw0,
            "n_vlm_pil_raw": p_raw0,
            "n_vlm_ring_kept_exact": int(ring_m0.sum().item()),
            "n_vlm_pil_kept_exact": int(pil_m0.sum().item()),
        }
        return out_cf, out_ctx, out_w, info, fine_m0, ring_m0, pil_m0

    # ms_fixed_<N> or ms_dup_<N>: Multi-scale 128x128 nearest-PCD fine ROI + 32x32 uniform coarse BG
    fine_res = 128
    B_, ncam, C_, _, _ = rgb_feat_map.shape
    assert B_ == B and C_ == C
    fg_cap = min(256, N // 2)
    q_ring = fg_cap // 2
    q_pil = fg_cap - q_ring

    with torch.no_grad():
        world32 = context_world.detach().float()
        gen = torch.Generator(device=device)
        gen.manual_seed(int(seed) & 0xFFFFFFFF)

        # Exact 128x128 surface PCD via nearest (ZERO flying depth-edge jumps)
        pcd_128 = F.interpolate(
            visible_pcd.reshape(B * ncam, 3, visible_pcd.shape[-2], visible_pcd.shape[-1]),
            (fine_res, fine_res),
            mode="nearest",
        )
        pcd_128 = einops.rearrange(
            pcd_128.reshape(B, ncam, 3, fine_res, fine_res), "b ncam c h w -> b (ncam h w) c"
        )
        world_128 = model.unnormalize_pos(pcd_128).float()

        fine_sel_list, bg_sel_list = [], []
        fine_m0 = torch.zeros(N, dtype=torch.bool, device=device)
        ring_m0 = torch.zeros(N, dtype=torch.bool, device=device)
        pil_m0 = torch.zeros(N, dtype=torch.bool, device=device)
        r_raw0, p_raw0, r_kept0, p_kept0 = 0, 0, 0, 0

        for b in range(B):
            rb = _vlm_box_for_batch(vlm_ring_boxes, b, B)
            pb = _vlm_box_for_batch(vlm_pillar_boxes, b, B)
            assert rb and pb, f"{cond} requires VLM ring & pillar boxes!"

            mr128 = in_boxes(world_128[b], rb)
            mp128 = in_boxes(world_128[b], pb) & (~mr128)
            mr32 = in_boxes(world32[b], rb)
            mp32 = in_boxes(world32[b], pb) & (~mr32)
            mv32 = mr32 | mp32

            r_pool = torch.nonzero(mr128, as_tuple=False).squeeze(-1)
            p_pool = torch.nonzero(mp128, as_tuple=False).squeeze(-1)
            r_sel = _rand_choice(r_pool, min(int(r_pool.numel()), q_ring), gen)
            p_sel = _rand_choice(p_pool, min(int(p_pool.numel()), q_pil), gen)
            fine_sel = torch.cat([r_sel, p_sel], dim=0)
            n_r = int(r_sel.numel())
            n_p = int(p_sel.numel())
            n_fine = n_r + n_p

            # Unused ROI slots spill to coarse 32x32 uniform ~vlm_32 background (ZERO tabletop radial fill!)
            need_bg = N - n_fine
            bg_pool = torch.nonzero(~mv32, as_tuple=False).squeeze(-1)
            if need_bg <= bg_pool.numel():
                bg_sel = torch.sort(_rand_choice(bg_pool, need_bg, gen)).values
            else:
                extra = _rand_choice(torch.nonzero(mv32, as_tuple=False).squeeze(-1), need_bg - bg_pool.numel(), gen)
                bg_sel = torch.sort(torch.cat([bg_pool, extra], dim=0)).values

            fine_sel_list.append(fine_sel)
            bg_sel_list.append(bg_sel)

            if b == 0:
                r_raw0 = int(r_pool.numel())
                p_raw0 = int(p_pool.numel())
                r_kept0 = n_r
                p_kept0 = n_p
                n_bg = int(bg_sel.numel())
                fine_m0[n_bg:] = True
                ring_m0[n_bg : n_bg + n_r] = True
                pil_m0[n_bg + n_r : n_bg + n_fine] = True

    # Differentiable feature upsampling & gather outside torch.no_grad()
    feats_128 = None
    if kind == "ms_fixed":
        feats_128 = F.interpolate(
            rgb_feat_map.reshape(B * ncam, C, rgb_feat_map.shape[-2], rgb_feat_map.shape[-1]),
            (fine_res, fine_res),
            mode="bilinear",
            align_corners=False,
        )
        feats_128 = einops.rearrange(
            feats_128.reshape(B, ncam, C, fine_res, fine_res), "b ncam c h w -> b (ncam h w) c"
        )

    out_cf_ls, out_ctx_ls, out_w_ls = [], [], []
    for b in range(B):
        bg_sel = bg_sel_list[b]
        fine_sel = fine_sel_list[b]
        # Coarse tokens FIRST (stock raster order -> downstream FPS start_idx=0 matches stock!)
        cf_bg = context_feats[b, bg_sel]
        ctx_bg = context[b, bg_sel]
        w_bg = context_world[b, bg_sel]

        if kind == "ms_fixed":
            cf_fg = feats_128[b, fine_sel]
            ctx_fg = pcd_128[b, fine_sel]
            w_fg = world_128[b, fine_sel]
        else:
            # ms_dup: map each selected 128x128 pixel to its exact parent 32x32 cell
            cam_id = fine_sel // (fine_res * fine_res)
            rem = fine_sel % (fine_res * fine_res)
            y32 = (rem // fine_res) // 4
            x32 = (rem % fine_res) // 4
            parent32 = cam_id * 1024 + y32 * 32 + x32
            cf_fg = context_feats[b, parent32]
            ctx_fg = context[b, parent32]
            w_fg = context_world[b, parent32]

        out_cf_ls.append(torch.cat([cf_bg, cf_fg], dim=0))
        out_ctx_ls.append(torch.cat([ctx_bg, ctx_fg], dim=0))
        out_w_ls.append(torch.cat([w_bg, w_fg], dim=0))

    out_cf = torch.stack(out_cf_ls, dim=0)
    out_ctx = torch.stack(out_ctx_ls, dim=0)
    out_w = torch.stack(out_w_ls, dim=0)
    assert out_cf.shape == (B, N, C) and out_ctx.shape == (B, N, 3)

    info = {
        "cond": cond,
        "hook": "H1",
        "fine_res": fine_res,
        "n_total": int(M),
        "n_kept": int(N),
        "n_fine_kept": int(r_kept0 + p_kept0),
        "n_vlm_ring_raw_128": r_raw0,
        "n_vlm_pil_raw_128": p_raw0,
        "n_vlm_ring_kept_exact": r_kept0,
        "n_vlm_pil_kept_exact": p_kept0,
    }
    return out_cf, out_ctx, out_w, info, fine_m0, ring_m0, pil_m0


def install(model):
    """Install the minimal-diff token-budget hook (v1 + v2 Hook H2) onto a DiffuserActor instance."""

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

        cond = STATE["cond"]
        if is_v3_h1_cond(cond):
            # --- E16 v3 H1 pilot path (pre_vl_fps / vlm_lod_h1 / ms_fixed / ms_dup) ---
            assert not STATE["bypass_fps"], f"v3 H1 cond={cond!r} expects stock 5x FPS (bypass_fps=False)!"
            context_feats, context, context_world_kept, info, fine_m0, ring_m0, pil_m0 = select_v3_h1_tokens(
                model=model,
                rgb_feat_map=rgb_feats_pyramid[0],
                visible_pcd=visible_pcd,
                context_feats=context_feats,
                context=context,
                context_world=context_world,
                cond=cond,
                vlm_ring_boxes=STATE["vlm_ring"],
                vlm_pillar_boxes=STATE["vlm_pillar"],
                crit_cap=STATE["crit_cap"],
                seed=STATE["seed"],
            )

            instr_feats = None
            if model.use_instruction:
                instr_feats, _ = model.encoder.encode_instruction(instruction)
                context_feats = model.encoder.vision_language_attention(
                    context_feats, instr_feats
                )

            adaln_gripper_feats, _ = model.encoder.encode_curr_gripper(
                curr_gripper, context_feats, context
            )

            context_pos = model.encoder.relative_pe_layer(context)
            cf_t = context_feats.transpose(0, 1)  # (N, B, C)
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

            fi0 = fps_inds[0]
            info["n_post_fps"] = int(fi0.numel())
            info["n_fine_post_fps"] = int(fine_m0[fi0].sum().item())
            info["n_vlm_ring_post_fps"] = int(ring_m0[fi0].sum().item())
            info["n_vlm_pil_post_fps"] = int(pil_m0[fi0].sum().item())

            # Post-hoc oracle survival logging ONLY (strictly AFTER selection & FPS!)
            B = context_world.shape[0]
            cb0 = _boxes_for_batch(STATE["crit"], 0, B)
            if cb0:
                w0_raw = context_world[0].float()
                w0_kept = context_world_kept[0].float()
                crit_kept_m = in_boxes(w0_kept, cb0)
                info["n_crit_raw"] = int(in_boxes(w0_raw, cb0).sum().item())
                info["n_crit_kept"] = int(crit_kept_m.sum().item())
                info["n_crit_post_fps"] = int(crit_kept_m[fi0].sum().item())
            else:
                info["n_crit_raw"] = 0
                info["n_crit_kept"] = 0
                info["n_crit_post_fps"] = 0

            STATE["log"] = info
            return (
                context_feats,
                context,
                instr_feats,
                adaln_gripper_feats,
                fps_feats,
                fps_pos,
            )

        if is_v2_cond(cond):
            # --- E16 v2 Hook H2: vision-language attention on full 4096 tokens FIRST ---
            instr_feats = None
            if model.use_instruction:
                instr_feats, _ = model.encoder.encode_instruction(instruction)
                context_feats = model.encoder.vision_language_attention(
                    context_feats, instr_feats
                )

            # Select N tokens in feature space (+ VLM 3D ROI masks) with ZERO oracle reads
            idx, info = select_v2_token_indices(
                context_feats=context_feats,
                context_world=context_world,
                cond=cond,
                vlm_ring_boxes=STATE["vlm_ring"],
                vlm_pillar_boxes=STATE["vlm_pillar"],
                stage_flags=STATE["stage_flags"],
            )
            if STATE["capture_idx"]:
                STATE["last_idx"] = idx.detach().cpu()

            # Gather BOTH context_feats and context with the EXACT SAME idx
            context_feats = torch.gather(
                context_feats, 1, idx.unsqueeze(-1).expand(-1, -1, context_feats.shape[-1])
            )
            context = torch.gather(
                context, 1, idx.unsqueeze(-1).expand(-1, -1, 3)
            )
            context_world_kept = torch.gather(
                context_world, 1, idx.unsqueeze(-1).expand(-1, -1, 3)
            )

            # Gripper history encoding attends to the N compressed tokens
            adaln_gripper_feats, _ = model.encoder.encode_curr_gripper(
                curr_gripper, context_feats, context
            )

            # Bypass second-stage FPS (mandatory for v2 compressed arms)
            assert STATE["bypass_fps"], f"E16 v2 cond={cond!r} requires bypass_fps=True!"
            context_pos = model.encoder.relative_pe_layer(context)
            fps_feats = context_feats.transpose(0, 1)
            fps_pos = context_pos

            # Post-hoc oracle survival logging ONLY (strictly AFTER idx is finalized!)
            B = context_world.shape[0]
            cb0 = _boxes_for_batch(STATE["crit"], 0, B)
            if cb0:
                w0_raw = context_world[0].float()
                w0_kept = context_world_kept[0].float()
                info["n_crit_raw"] = int(in_boxes(w0_raw, cb0).sum().item())
                n_ck = int(in_boxes(w0_kept, cb0).sum().item())
                info["n_crit_kept"] = n_ck
                info["n_crit_post_fps"] = n_ck
            else:
                info["n_crit_raw"] = 0
                info["n_crit_kept"] = 0
                info["n_crit_post_fps"] = 0

            STATE["log"] = info
            return (
                context_feats,
                context,
                instr_feats,
                adaln_gripper_feats,
                fps_feats,
                fps_pos,
            )

        # --- Legacy v1 path (dense / *_1024) — 100% preserved ---
        idx, info, fg_kept_mask = select_token_indices(
            context_world=context_world,
            cond=cond,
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

        instr_feats = None
        if model.use_instruction:
            instr_feats, _ = model.encoder.encode_instruction(instruction)
            context_feats = model.encoder.vision_language_attention(
                context_feats, instr_feats
            )

        adaln_gripper_feats, _ = model.encoder.encode_curr_gripper(
            curr_gripper, context_feats, context
        )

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
