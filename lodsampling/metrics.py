"""Pilot metrics (HANDOFF 9.4)."""
from __future__ import annotations

import numpy as np


def nearest_dist(A: np.ndarray, B: np.ndarray, use_kdtree: bool = True) -> np.ndarray:
    """For each row of A (n, 3), Euclidean distance to the nearest row of B.
    Uses scipy's cKDTree when available, else chunked numpy brute force."""
    A = np.asarray(A, np.float32)
    B = np.asarray(B, np.float32)
    if len(B) == 0:
        return np.full(len(A), np.inf, np.float32)
    if use_kdtree:
        try:
            from scipy.spatial import cKDTree
            return cKDTree(B).query(A, k=1)[0].astype(np.float32)
        except ImportError:
            pass
    chunk = max(1, 4_000_000 // len(B))  # ~16 MB distance block
    out = np.empty(len(A), np.float32)
    bb = np.einsum("ij,ij->i", B, B)
    for s in range(0, len(A), chunk):
        a = A[s:s + chunk]
        d2 = np.einsum("ij,ij->i", a, a)[:, None] + bb[None, :] - 2.0 * a @ B.T
        out[s:s + chunk] = np.sqrt(np.maximum(d2.min(1), 0.0))
    return out


def points_on_target(sample_xyz, critical_xyz, r: float = 0.005):
    """(count, fraction) of samples within r of the critical geometry
    (given as a point set)."""
    d = nearest_dist(sample_xyz, critical_xyz)
    c = int((d <= r).sum())
    return c, c / max(len(sample_xyz), 1)


def coverage(critical_xyz, sample_xyz, r: float = 0.005) -> float:
    """Fraction of critical points with a sample within r."""
    if len(critical_xyz) == 0:
        return float("nan")
    return float((nearest_dist(critical_xyz, sample_xyz) <= r).mean())
