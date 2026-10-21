"""Emulations of the point preprocessing of two baseline policies (E10). Index-returning, numpy only.

dp3_adapt3r_fps  -- Adapt3R's `encoder=dp3` path (third_party/Adapt3R):
    * config/algo/encoder/dp3.yaml:19,22-23  num_points 512, do_rgb false, do_hand_crop false;
    * point_cloud_base.py:18,51-53           do_crop True, MimicGen world box (-1,-1,0)-(1,1,2);
    * dp3.py:47,51,53                         all pixels of all cameras, out-of-box points are multiplied by
                                              the mask, i.e. moved to the origin, and stay in the cloud;
    * point_cloud_base.py:89                  dgl farthest_point_sampler(pcd, num_points, 0): xyz FPS
                                              starting at index 0, over the zeroed cloud.
    A sample that lands on a zeroed point is a wasted slot (its mask is 0 in the extractor).
idp3_voxel_uniform -- iDP3 (YanjieZe/Improved-3D-Diffusion-Policy, main, read 2026-10-21):
    * diffusion_policy_3d/common/multi_realsense.py:77-101  grid_sample_pcd: keys = floor(xyz / 0.005),
      one point per voxel, the first occurrence (np.unique(..., return_index=True));
    * same file :229-242  grid sampling, then np.random.choice(n, num_points, replace=True) (zero padding
      when fewer points than num_points), then shuffle; :250 front camera num_points 4096;
    * no workspace crop (only a camera-frame depth clip near/far, real-sensor specific, not emulated).
"""
from __future__ import annotations

import numpy as np

from .fps import fps

ADAPT3R_MIMICGEN_BOX = ((-1.0, -1.0, 0.0), (1.0, 1.0, 2.0))


def in_box(xyz, box=ADAPT3R_MIMICGEN_BOX) -> np.ndarray:
    lo, hi = np.asarray(box[0]), np.asarray(box[1])
    xyz = np.asarray(xyz)[:, :3]
    return np.all((xyz >= lo) & (xyz <= hi), axis=1)


def dp3_adapt3r_fps(xyz, N, box=ADAPT3R_MIMICGEN_BOX, start=0):
    """Adapt3R DP3 encoder downsampling. Returns (idx[N], wasted[N]) where wasted marks samples that are
    out-of-box points (zeroed to the origin by the crop mask, dp3.py:53)."""
    xyz = np.asarray(xyz, np.float32)[:, :3]
    keep = in_box(xyz, box)
    z = np.where(keep[:, None], xyz, 0.0).astype(np.float32)
    n = min(int(N), len(z))
    idx = fps(z, n, start=int(start))
    if n < N:   # dgl returns N indices; with distinct points exhausted it repeats -- emulate by repeating
        idx = np.concatenate([idx, np.resize(idx, N - n)])
    return idx, ~keep[idx]


def voxel_first(xyz, voxel=0.005, valid=None) -> np.ndarray:
    """iDP3 grid_sample_pcd: indices of the first point (in input order) of every occupied voxel,
    keys floor(xyz / voxel). Returned in key order like np.unique."""
    cand = np.arange(len(xyz)) if valid is None else np.flatnonzero(valid)
    keys = np.floor(np.asarray(xyz, np.float64)[cand, :3] / voxel).astype(np.int64)
    _, first = np.unique(keys, axis=0, return_index=True)
    return cand[first]


def idp3_voxel_uniform(xyz, N, voxel=0.005, valid=None, seed=0):
    """iDP3 preprocessing: voxel grid (first point per voxel) then uniform sampling WITH replacement to N.
    iDP3 zero-pads when there are fewer voxels than N; here the result is padded with index -1 instead, so
    the caller can count padding slots. Returns idx[N] (int64, may contain repeats and -1)."""
    rng = np.random.default_rng(seed)
    reps = voxel_first(xyz, voxel, valid)
    if len(reps) < N:
        out = np.concatenate([reps, np.full(N - len(reps), -1, np.int64)])
        rng.shuffle(out)
        return out
    return reps[rng.choice(len(reps), int(N), replace=True)]
