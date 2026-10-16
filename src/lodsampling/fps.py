"""Farthest point sampling (FPS) primitives, pure numpy.

`fps` works on any feature matrix (xyz, xyz+rgb, learned features, ...), so the
same code serves xyz FPS and Adapt3R-style feature-space FPS.

`weighted_fps` implements the proposal's warped criterion
    d(i, j) = 0.5 * (w_i + w_j) * ||x_i - x_j||.
This is NOT a metric (no triangle inequality when a low-weight point lies
between two others), so it is an "FPS-style selection rule" and does not inherit
FPS's covering guarantees (ANALYSIS.md 4.4).  In a region of locally constant
weight w the final spacing is ~ tau / w, so the sample density scales like
w^dim: w^2 on surfaces, w on curves.
"""
from __future__ import annotations

import numpy as np


def _as_rng(rng):
    if isinstance(rng, np.random.Generator):
        return rng
    return np.random.default_rng(rng)


def _sqdist_to(X: np.ndarray, x: np.ndarray) -> np.ndarray:
    # Column-wise accumulation avoids an (M, D) temporary for small D.
    if X.shape[1] <= 8:
        d = (X[:, 0] - x[0]) ** 2
        for k in range(1, X.shape[1]):
            d += (X[:, k] - x[k]) ** 2
        return d
    diff = X - x
    return np.einsum("ij,ij->i", diff, diff)


def fps(features: np.ndarray, n: int, *, valid: np.ndarray | None = None,
        init_idx=None, start: int | None = None, rng=None) -> np.ndarray:
    """Plain FPS over `features` (M, D) with Euclidean distance.

    valid:    optional bool mask (M,); only these points can be selected.
    init_idx: indices treated as already selected (they seed the distance
              field and are NOT returned). They may lie outside `valid`.
    start:    first index when there is no init set (default: random valid).
    Returns up to n unique indices into the full array, in selection order.
    """
    feats = np.asarray(features, dtype=np.float32)
    if feats.ndim == 1:
        feats = feats[:, None]
    cand = np.arange(len(feats)) if valid is None else np.flatnonzero(valid)
    n = int(min(n, len(cand)))
    if n <= 0:
        return np.zeros(0, dtype=np.int64)
    X = feats[cand]
    mind = np.full(len(X), np.inf, dtype=np.float32)
    init_idx = np.zeros(0, np.int64) if init_idx is None else np.asarray(init_idx, np.int64)
    for j in init_idx:
        np.minimum(mind, _sqdist_to(X, feats[j]), out=mind)
    out = np.empty(n, dtype=np.int64)
    if len(init_idx) == 0:
        if start is None:
            cur = int(_as_rng(rng).integers(len(X)))
        else:
            pos = np.flatnonzero(cand == start)
            if len(pos) == 0:
                raise ValueError("start index is not a valid candidate")
            cur = int(pos[0])
    else:
        cur = int(np.argmax(mind))
    for i in range(n):
        out[i] = cur
        np.minimum(mind, _sqdist_to(X, X[cur]), out=mind)
        mind[cur] = -1.0  # never re-pick
        cur = int(np.argmax(mind))
    return cand[out]


def weighted_fps(features: np.ndarray, weights: np.ndarray, n: int, *,
                 valid: np.ndarray | None = None, init_idx=None,
                 start: int | None = None, rng=None) -> np.ndarray:
    """FPS with the warped distance 0.5*(w_i + w_j)*||x_i - x_j||.

    Same arguments as `fps`; `weights` (M,) must be > 0 where valid.
    Default start is the highest-weight valid point (ties broken randomly).
    """
    feats = np.asarray(features, dtype=np.float32)
    if feats.ndim == 1:
        feats = feats[:, None]
    w_all = np.asarray(weights, dtype=np.float32)
    cand = np.arange(len(feats)) if valid is None else np.flatnonzero(valid)
    n = int(min(n, len(cand)))
    if n <= 0:
        return np.zeros(0, dtype=np.int64)
    X, w = feats[cand], w_all[cand]
    if np.any(w <= 0):
        raise ValueError("weights must be positive on valid points")
    mind = np.full(len(X), np.inf, dtype=np.float32)
    init_idx = np.zeros(0, np.int64) if init_idx is None else np.asarray(init_idx, np.int64)
    for j in init_idx:
        d = np.sqrt(_sqdist_to(X, feats[j])) * (0.5 * (w + w_all[j]))
        np.minimum(mind, d, out=mind)
    out = np.empty(n, dtype=np.int64)
    if len(init_idx) == 0:
        if start is None:
            top = np.flatnonzero(w == w.max())
            cur = int(top[_as_rng(rng).integers(len(top))])
        else:
            cur = int(np.flatnonzero(cand == start)[0])
    else:
        cur = int(np.argmax(mind))
    for i in range(n):
        out[i] = cur
        d = np.sqrt(_sqdist_to(X, X[cur])) * (0.5 * (w + w[cur]))
        np.minimum(mind, d, out=mind)
        mind[cur] = -1.0
        cur = int(np.argmax(mind))
    return cand[out]
