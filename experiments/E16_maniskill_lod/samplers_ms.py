"""Fast, deterministic fixed-budget point-cloud samplers for ManiSkill3 Plan 2.

Audit-hardened invariants (P0-5, P1-3, P1-4, P2-4):
  1. All four groups share the exact same pre-sampling crop, validity mask,
     budget N (default 1024), and train-only pre-sampling normalizer stats.
  2. Deterministic RNG is derived from ``(frame_seed, fixed_method_id)`` so
     changing ``--methods`` order/subset never alters outputs, and offline (S2)
     matches online (S4) bit-for-bit.
  3. When ``n_focus == 0`` (e.g. ``crit == 0`` on an occluded frame), ``lod``
     and ``lod_ctrl`` degrade to full-cloud FPS with the exact same start seed
     as ``fps`` — never excluding the control region from background candidates.
  4. Strict input validation on budget, ``lod_frac``, and mask shapes.
"""
from __future__ import annotations

import hashlib
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

try:
    import fpsample  # type: ignore

    _HAS_FPSAMPLE = True
except ImportError:
    fpsample = None
    _HAS_FPSAMPLE = False


SAMPLER_NAMES: Tuple[str, ...] = ("fps", "uniform", "lod", "lod_ctrl")

# Fixed per-method seed offsets independent of CLI --methods ordering (P1-4)
METHOD_SEED_OFFSETS: Dict[str, int] = {
    "fps": 0,
    "uniform": 10_007,
    "lod": 20_011,
    "lod_ctrl": 30_013,
}


def derive_sampler_seed(frame_seed: int, sampler: str) -> int:
    """Deterministic seed shared identically by offline (S2) and online (S4) paths."""
    if sampler not in METHOD_SEED_OFFSETS:
        raise ValueError(f"Unknown sampler {sampler!r}; expected one of {SAMPLER_NAMES}")
    # Mix stably into unsigned 63-bit integer
    val = (int(frame_seed) * 1_000_003 + METHOD_SEED_OFFSETS[sampler]) & 0x7FFF_FFFF_FFFF_FFFF
    return int(val)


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

    pts = np.ascontiguousarray(xyz[:, :3], dtype=np.float32)
    if use_fpsample and _HAS_FPSAMPLE and m >= 64:
        start_idx = int(rng.integers(m))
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


def _validate_mask(mask: Optional[np.ndarray], m: int, name: str) -> np.ndarray:
    if mask is None:
        raise ValueError(f"{name} is required")
    arr = np.asarray(mask, dtype=bool)
    if arr.ndim != 1 or len(arr) != m:
        raise ValueError(f"{name} shape mismatch: expected ({m},), got {arr.shape}")
    return arr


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

    Guarantees (P0-5, P1-4, P2-4):
      - Validates ``n_budget > 0``, ``0.0 <= lod_frac <= 1.0``, and mask shapes.
      - Uses ``derive_sampler_seed(seed, sampler)`` (independent of call context).
      - If ``n_focus == 0`` for ``lod`` or ``lod_ctrl`` (e.g. ``critical_mask``
        empty on an occluded frame), falls back cleanly to full-cloud FPS with
        the exact same RNG stream as ``fps`` (never excluding ``control_mask``).
    """
    if sampler not in SAMPLER_NAMES:
        raise ValueError(f"Unknown sampler {sampler!r}; expected one of {SAMPLER_NAMES}")
    if not isinstance(n_budget, (int, np.integer)) or int(n_budget) <= 0:
        raise ValueError(f"n_budget must be a positive integer, got {n_budget!r}")
    n_budget = int(n_budget)
    if not (0.0 <= float(lod_frac) <= 1.0):
        raise ValueError(f"lod_frac must lie in [0, 1], got {lod_frac!r}")

    pts = np.asarray(xyz, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[1] < 3:
        raise ValueError(f"xyz must have shape (M, >=3), got {pts.shape}")
    m = len(pts)
    if m == 0:
        raise ValueError("Empty point cloud passed to sampler")

    fps_rng = np.random.default_rng(derive_sampler_seed(seed, "fps"))

    if sampler == "fps":
        idx = fast_fps_indices(pts, n_budget, fps_rng, use_fpsample=use_fpsample)
        return _pad_to_budget(idx, n_budget, fps_rng)

    rng = np.random.default_rng(derive_sampler_seed(seed, sampler))

    if sampler == "uniform":
        if m >= n_budget:
            return rng.choice(m, size=n_budget, replace=False).astype(np.int64)
        return _pad_to_budget(np.arange(m, dtype=np.int64), n_budget, rng)

    target_quota = int(round(float(lod_frac) * n_budget))
    if sampler == "lod":
        focus_mask = _validate_mask(critical_mask, m, "critical_mask")
        n_focus_target = target_quota
    else:  # lod_ctrl
        focus_mask = _validate_mask(control_mask, m, "control_mask")
        if critical_mask is not None:
            crit_arr = _validate_mask(critical_mask, m, "critical_mask")
            n_crit_avail = int(crit_arr.sum())
            n_focus_target = min(target_quota, n_crit_avail)
        else:
            n_focus_target = target_quota

    focus_ids = np.flatnonzero(focus_mask)
    n_focus = min(n_focus_target, len(focus_ids))

    # P0-5 fix: if no focus points are allocated (e.g. crit == 0), degrade to
    # exact full-cloud FPS with the same start seed as `fps` (never excluding
    # control_mask from background candidates!).
    if n_focus == 0:
        idx = fast_fps_indices(pts, n_budget, fps_rng, use_fpsample=use_fpsample)
        return _pad_to_budget(idx, n_budget, fps_rng)

    bg_ids = np.flatnonzero(~focus_mask)
    local_pick = fast_fps_indices(pts[focus_ids], n_focus, rng, use_fpsample=use_fpsample)
    chosen_focus = focus_ids[local_pick]

    n_bg_need = n_budget - len(chosen_focus)
    if n_bg_need > 0 and len(bg_ids) > 0:
        bg_pick = fast_fps_indices(pts[bg_ids], n_bg_need, rng, use_fpsample=use_fpsample)
        chosen_bg = bg_ids[bg_pick]
    else:
        chosen_bg = np.zeros(0, dtype=np.int64)

    chosen = np.concatenate([chosen_focus, chosen_bg])
    if len(chosen) < n_budget:
        # Background smaller than n_bg_need: top up from remaining focus points
        used = np.zeros(m, dtype=bool)
        used[chosen] = True
        rem = np.flatnonzero(~used)
        if len(rem) > 0:
            extra_n = min(n_budget - len(chosen), len(rem))
            extra_pick = fast_fps_indices(pts[rem], extra_n, rng, use_fpsample=use_fpsample)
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
    """Run all requested samplers on the same frame and return {method: idx[N]}.

    Order-independent (P1-4): passes the same ``seed`` to each method; per-method
    separation comes from fixed ``METHOD_SEED_OFFSETS``.
    """
    out: Dict[str, np.ndarray] = {}
    for name in methods:
        out[name] = sample_pointcloud_indices(
            xyz,
            name,
            n_budget=n_budget,
            critical_mask=critical_mask,
            control_mask=control_mask,
            lod_frac=lod_frac,
            seed=seed,
            use_fpsample=use_fpsample,
        )
    return out


# ---------------------------------------------------------------------------
# Coverage & shared pre-sampling train-only normalizer utilities
# ---------------------------------------------------------------------------

def critical_coverage(
    xyz: np.ndarray,
    sampled_idx: np.ndarray,
    critical_mask: np.ndarray,
    taus_m: Sequence[float] = (0.002, 0.005),
) -> Dict[str, float]:
    """Measure how well ``sampled_idx`` covers ``xyz[critical_mask]``."""
    crit_mask = _validate_mask(critical_mask, len(xyz), "critical_mask")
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

    crit_pts = xyz[crit_mask, :3].astype(np.float32, copy=False)
    samp_pts = xyz[uniq_idx, :3].astype(np.float32, copy=False)

    min_d2 = np.empty(n_raw, dtype=np.float32)
    chunk = 4096
    s_norm2 = np.sum(samp_pts * samp_pts, axis=1)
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

    Supports both full-array ``update(key, arr)`` and pre-computed GPU
    ``update_bounds(key, mn, mx, count)``, plus episode-level merging
    (``from_episode_stats``) so validation episodes never leak into the
    shared normalizer (P1-3).
    """

    def __init__(self) -> None:
        self.mins: Dict[str, np.ndarray] = {}
        self.maxs: Dict[str, np.ndarray] = {}
        self.counts: Dict[str, int] = {}

    def update_bounds(self, key: str, mn: np.ndarray, mx: np.ndarray, count: int) -> None:
        if count <= 0:
            return
        mn_a = np.asarray(mn, dtype=np.float32).reshape(-1)
        mx_a = np.asarray(mx, dtype=np.float32).reshape(-1)
        if key not in self.mins:
            self.mins[key] = mn_a.copy()
            self.maxs[key] = mx_a.copy()
            self.counts[key] = int(count)
        else:
            np.minimum(self.mins[key], mn_a, out=self.mins[key])
            np.maximum(self.maxs[key], mx_a, out=self.maxs[key])
            self.counts[key] += int(count)

    def update(self, key: str, arr: np.ndarray) -> None:
        x = np.asarray(arr, dtype=np.float32)
        if x.size == 0:
            return
        flat = x.reshape(-1, x.shape[-1])
        self.update_bounds(key, flat.min(axis=0), flat.max(axis=0), len(flat))

    def merge(self, other: "RunningMinMaxNormalizer") -> None:
        for k in other.mins:
            self.update_bounds(k, other.mins[k], other.maxs[k], other.counts[k])

    @classmethod
    def from_episode_stats(
        cls,
        episodes: Sequence["RunningMinMaxNormalizer"],
        indices: Iterable[int],
    ) -> "RunningMinMaxNormalizer":
        acc = cls()
        for idx in indices:
            acc.merge(episodes[int(idx)])
        return acc

    def to_npz_dict(self) -> Dict[str, np.ndarray]:
        d: Dict[str, np.ndarray] = {}
        for k in sorted(self.mins.keys()):
            d[f"{k}_min"] = self.mins[k].astype(np.float32)
            d[f"{k}_max"] = self.maxs[k].astype(np.float32)
            d[f"{k}_count"] = np.array([self.counts[k]], dtype=np.int64)
        return d

    def content_sha256(self) -> str:
        """Deterministic content hash of normalized bounds (for P0-7 identity checks)."""
        h = hashlib.sha256()
        for k in sorted(self.mins.keys()):
            h.update(k.encode("utf-8"))
            h.update(self.mins[k].astype(np.float32).tobytes())
            h.update(self.maxs[k].astype(np.float32).tobytes())
        return h.hexdigest()

    def save(self, path: str, extra_meta: Optional[Dict[str, str]] = None) -> str:
        d = self.to_npz_dict()
        sha = self.content_sha256()
        d["normalizer_sha256"] = np.array(sha)
        if extra_meta:
            for k, v in extra_meta.items():
                d[f"meta_{k}"] = np.array(str(v))
        np.savez(path, **d)
        return sha


def compute_normalizer_npz_sha256(npz_path: str) -> str:
    """Recompute deterministic bounds hash from a saved normalizer .npz."""
    data = np.load(npz_path, allow_pickle=False)
    h = hashlib.sha256()
    keys = sorted(k[:-4] for k in data.files if k.endswith("_min") and not k.startswith("meta_"))
    for k in keys:
        h.update(k.encode("utf-8"))
        h.update(data[f"{k}_min"].astype(np.float32).tobytes())
        h.update(data[f"{k}_max"].astype(np.float32).tobytes())
    return h.hexdigest()


def make_train_val_split(
    n_episodes: int,
    val_ratio: float = 0.05,
    seed: int = 42,
) -> Tuple[List[int], List[int]]:
    """Deterministic episode-level train/val split shared by S2 and S3 (P1-3)."""
    if n_episodes <= 0:
        raise ValueError(f"n_episodes must be positive, got {n_episodes}")
    if not (0.0 <= val_ratio < 1.0):
        raise ValueError(f"val_ratio must lie in [0, 1), got {val_ratio}")
    n_val = min(max(1, int(round(n_episodes * val_ratio))), n_episodes - 1) if (val_ratio > 0 and n_episodes > 1) else 0
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_episodes)
    val_idx = sorted(int(i) for i in perm[:n_val])
    train_idx = sorted(int(i) for i in perm[n_val:])
    return train_idx, val_idx
