"""Samplers with the HANDOFF 9.3 interface

    sampler(points[M, 3+C], cam_id[M], ee_pos[3], seg_mask[M] | None, N, **kw) -> idx[N]

Columns 0:3 of `points` are world xyz in metres; extra columns are features.
Common keyword arguments
    seed  : int, makes every sampler deterministic (default 0)
    valid : bool (M,), points allowed to be sampled (default all)
    crop  : ((xmin, ymin, zmin), (xmax, ymax, zmax)) workspace box, optional
If fewer than N eligible points exist, the result is padded by repeating
already selected indices (so the output length is always N).
"""
from __future__ import annotations

import numpy as np

from .fps import fps, weighted_fps
from .weights import knn_linearity, w_max


# ----------------------------------------------------------------- helpers
def _eligible(points, valid=None, crop=None) -> np.ndarray:
    m = np.ones(len(points), bool) if valid is None else np.asarray(valid, bool).copy()
    if crop is not None:
        lo, hi = np.asarray(crop[0]), np.asarray(crop[1])
        xyz = points[:, :3]
        m &= np.all((xyz >= lo) & (xyz <= hi), axis=1)
    return m


def _finalize(idx, N, rng) -> np.ndarray:
    idx = np.asarray(idx, np.int64)
    if len(idx) == 0:
        raise ValueError("no eligible points to sample")
    if len(idx) < N:
        idx = np.concatenate([idx, rng.choice(idx, N - len(idx), replace=True)])
    return idx[:N]


def _fill_global(points, elig, chosen, N, rng, cols=slice(0, 3)):
    """Top up `chosen` to N with xyz FPS over eligible points, seeded by `chosen`."""
    chosen = np.asarray(chosen, np.int64)
    need = N - len(chosen)
    if need <= 0:
        return chosen[:N]
    rest = elig.copy()
    rest[chosen] = False
    extra = fps(points[:, cols], need, valid=rest, init_idx=chosen if len(chosen) else None, rng=rng)
    return np.concatenate([chosen, extra])


# ---------------------------------------------------------------- samplers
def fps_features(points, cam_id, ee_pos, seg_mask, N, *, seed=0, valid=None,
                 crop=None, features=None, cols=None, scale=None, **_):
    """Generic FPS. Distance on `features` (M, D) if given, else on
    points[:, cols] (default: all columns). `scale` multiplies feature columns
    (e.g. to weight rgb against xyz). Reused later for Adapt3R feature FPS."""
    rng = np.random.default_rng(seed)
    F = features if features is not None else (points if cols is None else points[:, cols])
    F = np.asarray(F, np.float32)
    if scale is not None:
        F = F * np.asarray(scale, np.float32)
    elig = _eligible(points, valid, crop)
    return _finalize(fps(F, N, valid=elig, rng=rng), N, rng)


def fps_xyz(points, cam_id, ee_pos, seg_mask, N, *, seed=0, valid=None, crop=None, **_):
    """Uniform FPS on xyz, optional crop box (DP3 / Adapt3R position-FPS)."""
    rng = np.random.default_rng(seed)
    elig = _eligible(points, valid, crop)
    return _finalize(fps(points[:, :3], N, valid=elig, rng=rng), N, rng)


def random_uniform(points, cam_id, ee_pos, seg_mask, N, *, seed=0, valid=None, crop=None, **_):
    """Uniform random subset (density follows raw, i.e. projection, density)."""
    rng = np.random.default_rng(seed)
    cand = np.flatnonzero(_eligible(points, valid, crop))
    return _finalize(rng.permutation(cand)[:N], N, rng)


def voxel_random(points, cam_id, ee_pos, seg_mask, N, *, seed=0, valid=None,
                 crop=None, voxel=0.005, **_):
    """iDP3-style: voxel-grid downsample (one random point per occupied voxel),
    then uniform random sampling of N voxels."""
    rng = np.random.default_rng(seed)
    cand = np.flatnonzero(_eligible(points, valid, crop))
    if len(cand) == 0:
        raise ValueError("no eligible points to sample")
    key = np.floor(points[cand, :3] / voxel).astype(np.int64)
    perm = rng.permutation(len(cand))
    _, first = np.unique(key[perm], axis=0, return_index=True)
    reps = cand[perm[first]]
    return _finalize(rng.permutation(reps)[:N], N, rng)


def camera_quota(points, cam_id, ee_pos, seg_mask, N, *, seed=0, valid=None,
                 crop=None, quota=None, **_):
    """xyz FPS inside each camera with a fixed share of the budget (H3).
    quota: {cam_id: fraction} (normalised); default equal split over cameras
    present. A camera with too few points passes its leftover to the others
    via a final global FPS seeded with everything already chosen."""
    rng = np.random.default_rng(seed)
    elig = _eligible(points, valid, crop)
    cams = np.unique(cam_id[elig])
    if quota is None:
        quota = {int(c): 1.0 for c in cams}
    q = np.array([quota.get(int(c), 0.0) for c in cams], float)
    q = q / q.sum()
    counts = np.floor(q * N).astype(int)
    counts[np.argmax(q)] += N - counts.sum()
    chosen = []
    for c, n_c in zip(cams, counts):
        if n_c > 0:
            chosen.append(fps(points[:, :3], n_c, valid=elig & (cam_id == c), rng=rng))
    chosen = np.concatenate(chosen) if chosen else np.zeros(0, np.int64)
    return _finalize(_fill_global(points, elig, chosen, N, rng), N, rng)


def global_plus_gripper(points, cam_id, ee_pos, seg_mask, N, *, seed=0, valid=None,
                        crop=None, radius=0.08, frac_local=0.3, self_mask=None, **_):
    """frac_local*N FPS points inside a ball of `radius` around ee_pos
    (excluding gripper self-points via self_mask), rest global xyz FPS seeded
    with the local picks."""
    rng = np.random.default_rng(seed)
    elig = _eligible(points, valid, crop)
    local = elig & (np.linalg.norm(points[:, :3] - np.asarray(ee_pos), axis=1) <= radius)
    if self_mask is not None:
        local &= ~np.asarray(self_mask, bool)
    chosen = fps(points[:, :3], int(round(frac_local * N)), valid=local, rng=rng)
    return _finalize(_fill_global(points, elig, chosen, N, rng), N, rng)


def anchor_balls(points, cam_id, ee_pos, seg_mask, N, *, seed=0, valid=None, crop=None,
                 anchors=None, radius=0.08, frac_local=0.5, self_mask=None, **_):
    """Temporal / predicted anchors (E07): frac_local*N xyz-FPS points inside
    the union of balls of `radius` around `anchors` (K, 3), gripper self-points
    excluded; the rest is the global safety quota, xyz FPS seeded with the
    local picks. anchors=None uses ee_pos, i.e. global_plus_gripper with a 50 %
    local share. Anchors can be future end-effector positions (privileged
    offline: they are the demo's action labels), points along a predicted EE
    path, or any other point of interest."""
    rng = np.random.default_rng(seed)
    elig = _eligible(points, valid, crop)
    A = np.asarray(ee_pos if anchors is None else anchors, np.float32).reshape(-1, 3)
    xyz = points[:, :3]
    local = np.zeros(len(points), bool)
    for a in A:
        local |= np.linalg.norm(xyz - a, axis=1) <= radius
    local &= elig
    if self_mask is not None:
        local &= ~np.asarray(self_mask, bool)
    chosen = fps(xyz, int(round(frac_local * N)), valid=local, rng=rng)
    return _finalize(_fill_global(points, elig, chosen, N, rng), N, rng)


def mask_fps(points, cam_id, ee_pos, seg_mask, N, *, seed=0, valid=None, crop=None,
             frac_global=0.1, **_):
    """xyz FPS inside seg_mask with (1-frac_global)*N points, the rest global
    FPS seeded with the mask picks (a few context points)."""
    if seg_mask is None:
        raise ValueError("mask_fps needs seg_mask")
    rng = np.random.default_rng(seed)
    elig = _eligible(points, valid, crop)
    n_in = N - int(round(frac_global * N))
    chosen = fps(points[:, :3], n_in, valid=elig & np.asarray(seg_mask, bool), rng=rng)
    return _finalize(_fill_global(points, elig, chosen, N, rng), N, rng)


def oracle_critical(points, cam_id, ee_pos, seg_mask, N, *, critical=None, seed=0,
                    valid=None, crop=None, frac_critical=0.5, **_):
    """Privileged oracle: frac_critical*N FPS points on the critical-geometry
    mask (kw `critical`), the rest global FPS seeded with them."""
    if critical is None:
        raise ValueError("oracle_critical needs critical=<bool mask>")
    rng = np.random.default_rng(seed)
    elig = _eligible(points, valid, crop)
    chosen = fps(points[:, :3], int(round(frac_critical * N)),
                 valid=elig & np.asarray(critical, bool), rng=rng)
    return _finalize(_fill_global(points, elig, chosen, N, rng), N, rng)


def weighted_fps_max(points, cam_id, ee_pos, seg_mask, N, *, seed=0, valid=None,
                     crop=None, weights=None, sigma_ee=0.05, eps=0.05, thin=None,
                     self_mask=None, thin_k=16, thin_radius=0.02, **_):
    """Proposal heuristic: w = max(w_ee, w_thin, w_task) floored at eps, then
    weighted FPS. Pass `weights` to override the weight computation.
    Known issues (ANALYSIS 4.4): max swamps the hierarchy when w_task is binary,
    eps controls the background share (areal density ~ w^2)."""
    rng = np.random.default_rng(seed)
    elig = _eligible(points, valid, crop)
    if weights is None:
        weights = w_max(points[:, :3], ee_pos, seg_mask, sigma_ee=sigma_ee, eps=eps,
                        thin=thin, self_mask=self_mask, thin_k=thin_k, thin_radius=thin_radius)
    return _finalize(weighted_fps(points[:, :3], weights, N, valid=elig, rng=rng), N, rng)


def weighted_fps_hier(points, cam_id, ee_pos, seg_mask, N, *, seed=0, valid=None,
                      crop=None, frac_object=0.4, frac_ee=0.2, radius=0.08,
                      beta=3.0, thin=None, self_mask=None, thin_k=16,
                      thin_radius=0.02, **_):
    """Hierarchical-budget variant (fixes the `max` swamping).

    1. object tier: frac_object*N points inside seg_mask, chosen by weighted
       FPS with w = 1 + beta*linearity (detail matters only *within* objects;
       w in [1, 1+beta]);
    2. gripper tier: frac_ee*N points by xyz FPS in a ball of `radius` around
       ee_pos, gripper self-points excluded, seeded with tier 1;
    3. global tier: the rest by xyz FPS over everything, seeded with 1+2.
    Unused tier budget (too few points) rolls into the global tier. Without a
    seg_mask the object tier covers all points.
    """
    rng = np.random.default_rng(seed)
    elig = _eligible(points, valid, crop)
    xyz = points[:, :3]
    obj = elig if seg_mask is None else elig & np.asarray(seg_mask, bool)
    if thin is None:
        thin = np.zeros(len(points), np.float32)
        if obj.any():
            thin[obj] = knn_linearity(xyz[obj], thin_k, thin_radius)
    w = 1.0 + beta * np.asarray(thin, np.float32)
    chosen = weighted_fps(xyz, w, int(round(frac_object * N)), valid=obj, rng=rng)
    near = elig & (np.linalg.norm(xyz - np.asarray(ee_pos), axis=1) <= radius)
    if self_mask is not None:
        near &= ~np.asarray(self_mask, bool)
    near[chosen] = False
    ee_pick = fps(xyz, int(round(frac_ee * N)), valid=near,
                  init_idx=chosen if len(chosen) else None, rng=rng)
    chosen = np.concatenate([chosen, ee_pick])
    return _finalize(_fill_global(points, elig, chosen, N, rng), N, rng)


SAMPLERS = {
    "fps_features": fps_features,
    "fps_xyz": fps_xyz,
    "random": random_uniform,
    "voxel_random": voxel_random,
    "camera_quota": camera_quota,
    "global_plus_gripper": global_plus_gripper,
    "anchor_balls": anchor_balls,
    "mask_fps": mask_fps,
    "weighted_fps_max": weighted_fps_max,
    "weighted_fps_hier": weighted_fps_hier,
    "oracle_critical": oracle_critical,
}


def get_sampler(name: str):
    return SAMPLERS[name]


def sample(name, points, cam_id, ee_pos, seg_mask, N, **kw) -> np.ndarray:
    """Dispatch by name: sample('fps_xyz', points, cam_id, ee_pos, None, 512)."""
    return SAMPLERS[name](np.asarray(points), np.asarray(cam_id), np.asarray(ee_pos),
                          seg_mask, int(N), **kw)
