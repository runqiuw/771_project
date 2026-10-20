"""Temporal helpers (E07): move cached points between frames and fade them out.

A point cached at frame s is carried to frame t with the rigid motion of whatever
it is assumed to be attached to:
    p_t = T_t @ inv(T_s) @ p_s
with T the 4x4 world pose of that body (identity = assume static world,
end-effector pose = assume it moves with the hand, object pose = privileged
ground-truth tracking).
"""
from __future__ import annotations

import numpy as np


def carry(points, T_from, T_to) -> np.ndarray:
    """Apply the rigid motion T_to @ inv(T_from) to points (n, 3)."""
    D = np.asarray(T_to, np.float64) @ np.linalg.inv(np.asarray(T_from, np.float64))
    P = np.asarray(points, np.float64)
    return (P @ D[:3, :3].T + D[:3, 3]).astype(np.float32)


def decayed_memory(frames, tau: float, rng=None, min_keep: float = 0.0):
    """Merge cached point sets with exponential forgetting.

    frames: iterable of (points (n, 3), age) with age >= 0 in frames.
    Each point of a frame of age a is kept with probability exp(-a / tau)
    (frames whose keep probability is <= min_keep are dropped entirely).
    Returns (points (m, 3), age (m,)).
    """
    rng = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)
    P, A = [], []
    for pts, age in frames:
        pts = np.asarray(pts, np.float32).reshape(-1, 3)
        p = float(np.exp(-age / tau)) if tau > 0 else float(age == 0)
        if p <= min_keep or len(pts) == 0:
            continue
        keep = rng.random(len(pts)) < p
        P.append(pts[keep])
        A.append(np.full(keep.sum(), age, np.float32))
    if not P:
        return np.zeros((0, 3), np.float32), np.zeros(0, np.float32)
    return np.concatenate(P), np.concatenate(A)
