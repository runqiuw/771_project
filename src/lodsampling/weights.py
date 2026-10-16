"""Per-point weight terms for the proposal's LoD heuristic.

w_ee   : Gaussian of distance to the end effector (gripper self-points zeroed).
w_thin : kNN-PCA linearity (lambda1 - lambda2) / lambda1 in [0, 1].
w_task : binary task segmentation.
The depth-discontinuity part of the proposal's w_thin needs the image grid and
is not implemented here (the sampler interface only sees an unordered cloud).

kNN uses scipy.spatial.cKDTree when available (one of the allowed light
dependencies); everything else is numpy.
"""
from __future__ import annotations

import numpy as np


def w_ee(xyz: np.ndarray, ee_pos, sigma: float = 0.05,
         self_mask: np.ndarray | None = None) -> np.ndarray:
    d2 = np.sum((np.asarray(xyz, np.float64) - np.asarray(ee_pos, np.float64)) ** 2, axis=1)
    w = np.exp(-0.5 * d2 / sigma ** 2)
    if self_mask is not None:
        w[np.asarray(self_mask, bool)] = 0.0
    return w.astype(np.float32)


def knn_linearity(xyz: np.ndarray, k: int = 16, max_radius: float = 0.02,
                  isolated_value: float = 1.0) -> np.ndarray:
    """Linearity (l1 - l2) / l1 of the k-NN covariance (neighbours within
    max_radius). Points with fewer than 4 neighbours get `isolated_value`
    (a sparse, isolated return is usually a thin structure seen edge-on)."""
    from scipy.spatial import cKDTree  # local import keeps the package importable without scipy

    xyz = np.asarray(xyz, np.float64)
    tree = cKDTree(xyz)
    dist, nn = tree.query(xyz, k=k, distance_upper_bound=max_radius)
    ok = np.isfinite(dist)
    cnt = ok.sum(1)
    nn = np.where(ok, nn, np.arange(len(xyz))[:, None])  # pad with self
    P = xyz[nn]  # (M, k, 3)
    okf = ok[..., None].astype(np.float64)
    mu = (P * okf).sum(1) / np.maximum(cnt, 1)[:, None]
    Q = (P - mu[:, None, :]) * okf
    C = np.einsum("mki,mkj->mij", Q, Q) / np.maximum(cnt, 1)[:, None, None]
    ev = np.linalg.eigvalsh(C)  # ascending
    l1, l2 = ev[:, 2], ev[:, 1]
    lin = np.where(l1 > 1e-12, (l1 - l2) / np.maximum(l1, 1e-12), 0.0)
    lin[cnt < 4] = isolated_value
    return lin.astype(np.float32)


def w_max(xyz, ee_pos, seg_mask=None, *, sigma_ee=0.05, eps=0.05, thin=None,
          self_mask=None, thin_k=16, thin_radius=0.02) -> np.ndarray:
    """Proposal version: w = max(w_ee, w_thin, w_task), floored at eps."""
    terms = [w_ee(xyz, ee_pos, sigma_ee, self_mask)]
    if thin is None:
        thin = knn_linearity(xyz, thin_k, thin_radius)
    terms.append(np.asarray(thin, np.float32))
    if seg_mask is not None:
        terms.append(np.asarray(seg_mask, np.float32))
    return np.maximum(np.max(np.stack(terms), axis=0), eps).astype(np.float32)
