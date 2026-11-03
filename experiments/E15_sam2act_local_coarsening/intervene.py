"""Point-cloud interventions applied to SAM2Act's fused cloud, before rendering.

The agent calls rvt_utils.move_pc_in_bound(pc, img_feat, ...) once per act():
pc / img_feat are lists (batch) of (N, 3) tensors in world frame / RGB in [0, 1].
We wrap that function so the returned cloud is modified inside a set of oriented
boxes (the critical region or the matched control region).

Conditions
- none:          unmodified
- coarse<v>:     voxel-downsample points inside the critical boxes to one point per
                 v-mm world-aligned voxel (mean xyz, mean colour)
- ctrl<v>:       same, inside the control boxes (equal volume, non-critical)
- ctrlbig<v>:    same, inside a larger non-critical region (whole distractor objects)
- coarsepart<i>_<v>: coarse<v> inside critical box i only (insert peg: 0 = ring, 1 = pillar top)
- drop:          delete points inside the critical boxes (sanity reference only)
"""
import re

import numpy as np
import torch

STATE = {
    "cond": "none",
    "crit": [],  # list of (R (3,3), t (3,), half (3,)) world-frame oriented boxes
    "ctrl": [],
    "ctrlbig": [],
    "log": None,  # dict filled per call: points in region before / after
    "keep": False,  # if True, store the modified cloud in "kept"
    "kept": None,
}


def parse_cond(cond):
    if cond in ("none", "drop"):
        return cond, None
    m = re.fullmatch(r"coarsepart(\d+)_(\d+(?:\.\d+)?)", cond)
    if m:
        return "part%s" % m.group(1), float(m.group(2)) / 1000.0
    m = re.fullmatch(r"(coarse|ctrlbig|ctrl)(\d+(?:\.\d+)?)", cond)
    assert m, cond
    return m.group(1), float(m.group(2)) / 1000.0


def in_boxes(pc, boxes):
    mask = torch.zeros(pc.shape[0], dtype=torch.bool, device=pc.device)
    for R, t, half in boxes:
        R = torch.as_tensor(R, dtype=pc.dtype, device=pc.device)
        t = torch.as_tensor(t, dtype=pc.dtype, device=pc.device)
        half = torch.as_tensor(half, dtype=pc.dtype, device=pc.device)
        local = (pc - t) @ R  # rows: R^T (p - t)
        mask |= (local.abs() <= half).all(dim=1)
    return mask


def voxel_mean(pts, feat, voxel):
    keys = torch.floor(pts / voxel).long()
    _, inv = torch.unique(keys, dim=0, return_inverse=True)
    n = int(inv.max().item()) + 1 if inv.numel() else 0
    cnt = torch.zeros(n, device=pts.device, dtype=pts.dtype).index_add_(
        0, inv, torch.ones_like(inv, dtype=pts.dtype))
    mp = torch.zeros(n, 3, device=pts.device, dtype=pts.dtype).index_add_(0, inv, pts)
    mf = torch.zeros(n, feat.shape[1], device=pts.device, dtype=feat.dtype).index_add_(0, inv, feat)
    return mp / cnt[:, None], mf / cnt[:, None].to(feat.dtype)


def apply(pc, feat, cond, crit, ctrl, ctrlbig=()):
    kind, voxel = parse_cond(cond)
    info = {"n_total": int(pc.shape[0]),
            "n_crit": int(in_boxes(pc, crit).sum()) if crit else 0,
            "n_ctrl": int(in_boxes(pc, ctrl).sum()) if ctrl else 0,
            "n_ctrlbig": int(in_boxes(pc, ctrlbig).sum()) if ctrlbig else 0}
    if kind == "none":
        info["crit_nn_mm"] = 1000 * nn_spacing(pc, crit)
    if kind == "none":
        info["n_after"] = info["n_crit"]
        return pc, feat, info
    if kind.startswith("part"):
        boxes = [crit[int(kind[4:])]]
    else:
        boxes = {"ctrl": ctrl, "ctrlbig": ctrlbig}.get(kind, crit)
    if not boxes:
        info["n_after"] = 0
        return pc, feat, info
    mask = in_boxes(pc, boxes)
    if kind == "drop":
        info["n_after"] = 0
        return pc[~mask], feat[~mask], info
    p2, f2 = voxel_mean(pc[mask], feat[mask], voxel)
    info["n_after"] = int(p2.shape[0])
    return torch.cat([pc[~mask], p2]), torch.cat([feat[~mask], f2]), info


def install(rvt_utils):
    """Wrap rvt_utils.move_pc_in_bound (the agent looks it up on the module)."""
    orig = rvt_utils.move_pc_in_bound

    def wrapped(pc, img_feat, bounds, no_op=False):
        pc, img_feat = orig(pc, img_feat, bounds, no_op=no_op)
        out_pc, out_f = [], []
        for p, f in zip(pc, img_feat):
            p, f, info = apply(p, f, STATE["cond"], STATE["crit"], STATE["ctrl"], STATE["ctrlbig"])
            STATE["log"] = info
            if STATE["keep"]:
                STATE["kept"] = (p.detach().cpu().numpy(), f.detach().cpu().numpy())
            out_pc.append(p)
            out_f.append(f)
        return out_pc, out_f

    rvt_utils.move_pc_in_bound = wrapped
    return orig


def nn_spacing(pc, boxes):
    """Median nearest-neighbour spacing (m) of the cloud points inside boxes."""
    if not boxes:
        return float("nan")
    p = pc[in_boxes(pc, boxes)]
    if p.shape[0] < 2:
        return float("nan")
    if p.shape[0] > 6000:
        p = p[torch.randperm(p.shape[0], device=p.device)[:6000]]
    d = torch.cdist(p, p)
    d.fill_diagonal_(float("inf"))
    return float(d.min(dim=1).values.median())
