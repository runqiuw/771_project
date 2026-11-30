"""Fast, deterministic fixed-budget point-cloud samplers for ManiSkill3 Plan 2.

All four experimental groups share:
  - the exact same pre-sampling workspace crop & validity filter,
  - the exact same budget N (default 1024),
  - the exact same pre-sampling normalizer statistics.

Samplers:
  - ``fps``:      plain geometric FPS over all eligible points (DP3 baseline).
  - ``uniform``:  uniform random subset over all eligible points.
  - ``lod``:      allocates ``round(lod_frac * N)`` points by FPS inside
                  ``critical_mask`` (capping cleanly without duplicate inflation
                  if fewer raw critical points exist), then fills the remaining
                  budget with FPS over the non-critical points.
  - ``lod_ctrl``: identical allocation rule applied to ``control_mask`` using the
                  same target quota as ``lod`` (matched non-critical control).

Uses ``fpsample`` (KD-line bucket FPS, ~50-100x faster than Python numpy FPS)
when installed, with an exact fallback to pure-numpy FPS so local CPU unit tests
always run without compiled extensions.
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import numpy as np

try:
    import fpsample  # type: ignore

    _HAS_FPSAMPLE = True
except ImportError:
    fpsample = None
    _HAS_FPSAMPLE = False


SAMPLER_NAMES: Tuple[str, ...] = ("fps", "uniform", "lod", "lod_ctrl")


def _numpy_fps_indices(xyz: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """Exact pure-numpy FPS returning ``min(n, len(xyz))`` unique indices."""
    m = len(xyz)
    n = int(min(n, m))
    if n <= 0:
        return np.zeros(0, dtype=np.int64)
    if n >= m:
        return np.arange(m, dtype=np.int64)

    pts = np.asarray(xyz, dtype=np.float32)
    out = np.empty(n, dtype=np.int64)
    mind = np.full(m, np.inf, dtype=np.float32)
    cur = int(rng.integers(m))
    for i in range(n):
        out[i] = cur
        diff = pts - pts[cur]
        d2 = diff[:, 0] ** 2 + diff[:, 1] ** 2 + diff[:, 2] ** 2
        np.minimum(mind, d2, out=mind)
        mind[cur] = -1.0
        cur = int(np.argmax(mind))
    return out


def fast_fps_indices(
    xyz: np.ndarray,
    n: int,
    rng: np.random.Generator,
    use_fpsample: bool = True,
) -> np.ndarray:
    """Return ``min(n, len(xyz))`` FPS indices into ``xyz`` (M, 3)."""
    m = len(xyz)
    n = int(min(n, m))
    if n <= 0:
        return np.zeros(0, dtype=np.int64)
    if n >= m:
        return np.arange(m, dtype=np.int64)

    pts = np.ascontiguousarray(xyz, dtype=np.float32)
    if use_fpsample and _HAS_FPSAMPLE and m >= 64:
        start_idx = int(rng.integers(m))
        # Choose KD-line bucket depth h so each bucket stays small (~200-800 pts)
        if m >= 100_000:
            h = 9
        elif m >= 20_000:
            h = 7
        elif m >= 4096:
            h = 5
        else:
            h = 3
        try:
            idx = fpsample.bucket_fps_kdline_sampling(pts, n, h=h, start_idx=start_idx)
            return np.asarray(idx, dtype=np.int64)
        except TypeError:
            # Older fpsample builds do not accept start_idx on bucket_fps_kdline_sampling
            idx = fpsample.bucket_fps_kdline_sampling(pts, n, h=h)
            return np.asarray(idx, dtype=np.int64)
        except Exception:
            idx = fpsample.fps_sampling(pts, n, start_idx=start_idx)
            return np.asarray(idx, dtype=np.int64)
    return _numpy_fps_indices(pts, n, rng)


def _pad_to_budget(idx: np.ndarray, n_budget: int, rng: np.random.Generator) -> np.ndarray:
    idx = np.asarray(idx, dtype=np.int64)
    if len(idx) == 0:
        raise ValueError("Cannot sample from an empty point cloud")
    if len(idx) < n_budget:
        extra = rng.choice(idx, size=n_budget - len(idx), replace=True)
        idx = np.concatenate([idx, extra])
    return idx[:n_budget]


def sample_pointcloud_indices(
    xyz: np.ndarray,
    sampler: str,
    n_budget: int = 1024,
    *,
    critical_mask: Optional[np.ndarray] = None,
    control_mask: Optional[np.ndarray] = None,
    lod_frac: float = 0.5,
    seed: int = 0,
    use_fpsample: bool = True,
) -> np.ndarray:
    """Return ``n_budget`` indices into ``xyz`` (M, 3) for the chosen sampler.

    Notes on ``lod`` and ``lod_ctrl``:
      - ``lod`` reserves up to ``round(lod_frac * n_budget)`` points for
        ``critical_mask`` via FPS inside the critical subset; any unused quota
        (if fewer raw critical points exist) rolls into FPS over the remaining
        non-critical points so points are never artificially duplicated unless
        the entire cloud has fewer than ``n_budget`` points.
      - ``lod_ctrl`` matches the actual critical quota taken by ``lod`` (if
        ``critical_mask`` is provided) so ``lod_ctrl`` allocates the exact same
        number of extra points to ``control_mask``.
    """
    if sampler not in SAMPLER_NAMES:
        raise ValueError(f"Unknown sampler {sampler!r}; expected one of {SAMPLER_NAMES}")
    m = len(xyz)
    if m == 0:
        raise ValueError("Empty point cloud passed to sampler")

    rng = np.random.default_rng(seed)

    if sampler == "fps":
        idx = fast_fps_indices(xyz, n_budget, rng, use_fpsample=use_fpsample)
        return _pad_to_budget(idx, n_budget, rng)

    if sampler == "uniform":
        if m >= n_budget:
            idx = rng.choice(m, size=n_budget, replace=False).astype(np.int64)
        else:
            idx = _pad_to_budget(np.arange(m, dtype=np.int64), n_budget, rng)
        return idx

    target_quota = int(round(lod_frac * n_budget))
    if sampler == "lod":
        if critical_mask is None:
            raise ValueError("sampler='lod' requires critical_mask")
        focus_mask = np.asarray(critical_mask, dtype=bool)
        n_focus_target = target_quota
    else:  # lod_ctrl
        if control_mask is None:
            raise ValueError("sampler='lod_ctrl' requires control_mask")
        focus_mask = np.asarray(control_mask, dtype=bool)
        if critical_mask is not None:
            # Match actual quota achieved by LoD on this frame
            n_crit_avail = int(np.asarray(critical_mask, dtype=bool).sum())
            n_focus_target = min(target_quota, n_crit_avail)
        else:
            n_focus_target = target_quota

    focus_ids = np.flatnonzero(focus_mask)
    bg_ids = np.flatnonzero(~focus_mask)

    n_focus = min(n_focus_target, len(focus_ids))
    if n_focus > 0:
        local_pick = fast_fps_indices(xyz[focus_ids], n_focus, rng, use_fpsample=use_fpsample)
        chosen_focus = focus_ids[local_pick]
    else:
        chosen_focus = np.zeros(0, dtype=np.int64)

    n_bg_need = n_budget - len(chosen_focus)
    if n_bg_need > 0 and len(bg_ids) > 0:
        bg_pick = fast_fps_indices(xyz[bg_ids], n_bg_need, rng, use_fpsample=use_fpsample)
        chosen_bg = bg_ids[bg_pick]
    else:
        chosen_bg = np.zeros(0, dtype=np.int64)

    chosen = np.concatenate([chosen_focus, chosen_bg])
    if len(chosen) < n_budget:
        # If background was somehow smaller than n_bg_need, top up from remaining focus points
        used = np.zeros(m, dtype=bool)
        used[chosen] = True
        rem = np.flatnonzero(~used)
        if len(rem) > 0:
            extra_n = min(n_budget - len(chosen), len(rem))
            extra_pick = fast_fps_indices(xyz[rem], extra_n, rng, use_fpsample=use_fpsample)
            chosen = np.concatenate([chosen, rem[extra_pick]])

    return _pad_to_budget(chosen, n_budget, rng)


def sample_all_methods(
    xyz: np.ndarray,
    *,
    critical_mask: np.ndarray,
    control_mask: np.ndarray,
    n_budget: int = 1024,
    lod_frac: float = 0.5,
    seed: int = 0,
    methods: Sequence[str] = SAMPLER_NAMES,
    use_fpsample: bool = True,
) -> Dict[str, np.ndarray]:
    """Run all requested samplers on the same frame and return {method: idx[N]}."""
    out: Dict[str, np.ndarray] = {}
    for k, name in enumerate(methods):
        out[name] = sample_pointcloud_indices(
            xyz,
            name,
            n_budget=n_budget,
            critical_mask=critical_mask,
            control_mask=control_mask,
            lod_frac=lod_frac,
            seed=seed + k * 17,
            use_fpsample=use_fpsample,
        )
    return out


# ---------------------------------------------------------------------------
# Coverage & shared pre-sampling normalizer utilities
# ---------------------------------------------------------------------------

def critical_coverage(
    xyz: np.ndarray,
    sampled_idx: np.ndarray,
    critical_mask: np.ndarray,
    taus_m: Sequence[float] = (0.002, 0.005),
) -> Dict[str, float]:
    """Measure how well ``sampled_idx`` covers ``xyz[critical_mask]``.

    Returns:
      - ``n_crit_raw``: number of raw critical points
      - ``n_crit_sampled``: number of unique sampled points lying in critical_mask
      - ``cov_<mm>mm``: fraction of raw critical points whose nearest sampled
        point is within ``tau`` meters.
    """
    crit_mask = np.asarray(critical_mask, dtype=bool)
    n_raw = int(crit_mask.sum())
    uniq_idx = np.unique(sampled_idx)
    n_samp = int(crit_mask[uniq_idx].sum())
    res: Dict[str, float] = {
        "n_crit_raw": float(n_raw),
        "n_crit_sampled": float(n_samp),
    }
    if n_raw == 0:
        for tau in taus_m:
            res[f"cov_{int(round(tau * 1000))}mm"] = float("nan")
        return res

    crit_pts = xyz[crit_mask].astype(np.float32, copy=False)
    samp_pts = xyz[uniq_idx].astype(np.float32, copy=False)

    # Chunked exact L2 nearest-neighbor distance (fast for typical <= 50k crit pts x 1024)
    min_d2 = np.empty(n_raw, dtype=np.float32)
    chunk = 4096
    s_norm2 = np.sum(samp_pts * samp_pts, axis=1)  # (N,)
    for i in range(0, n_raw, chunk):
        c = crit_pts[i : i + chunk]
        c_norm2 = np.sum(c * c, axis=1, keepdims=True)
        d2 = c_norm2 + s_norm2[None, :] - 2.0 * (c @ samp_pts.T)
        np.maximum(d2, 0.0, out=d2)
        min_d2[i : i + chunk] = d2.min(axis=1)

    for tau in taus_m:
        key = f"cov_{int(round(tau * 1000))}mm"
        res[key] = float(np.mean(min_d2 <= (tau * tau)))
    return res


class RunningMinMaxNormalizer:
    """Streaming exact min/max accumulator across pre-sampling training frames.

    Used to build the **shared** DP3 ``LinearNormalizer`` statistics for
    ``point_cloud``, ``agent_pos``, and ``action`` BEFORE sampling so every
    experimental group (FPS / Uniform / LoD / LoD-ctrl) uses identical scaling.
    """

    def __init__(self) -> None:
        self.mins: Dict[str, np.ndarray] = {}
        self.maxs: Dict[str, np.ndarray] = {}
        self.counts: Dict[str, int] = {}

    def update(self, key: str, arr: np.ndarray) -> None:
        x = np.asarray(arr, dtype=np.float32)
        if x.size == 0:
            return
        flat = x.reshape(-1, x.shape[-1])
        mn = flat.min(axis=0)
        mx = flat.max(axis=0)
        if key not in self.mins:
            self.mins[key] = mn.copy()
            self.maxs[key] = mx.copy()
            self.counts[key] = len(flat)
        else:
            np.minimum(self.mins[key], mn, out=self.mins[key])
            np.maximum(self.maxs[key], mx, out=self.maxs[key])
            self.counts[key] += len(flat)

    def to_npz_dict(self) -> Dict[str, np.ndarray]:
        d: Dict[str, np.ndarray] = {}
        for k in self.mins:
            d[f"{k}_min"] = self.mins[k].astype(np.float32)
            d[f"{k}_max"] = self.maxs[k].astype(np.float32)
            d[f"{k}_count"] = np.array([self.counts[k]], dtype=np.int64)
        return d

    def save(self, path: str) -> None:
        np.savez(path, **self.to_npz_dict())
