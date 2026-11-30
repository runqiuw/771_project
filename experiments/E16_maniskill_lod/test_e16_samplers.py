"""Local CPU unit tests for E16 ManiSkill3 Plan-2 samplers & utilities."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import samplers_ms  # noqa: E402


def _make_synthetic_scene(n_bg=3000, n_crit=400, n_ctrl=400, seed=0):
    rng = np.random.default_rng(seed)
    bg = rng.uniform([-0.3, -0.4, 0.0], [0.3, 0.5, 0.3], size=(n_bg, 3)).astype(np.float32)
    crit = rng.uniform([0.0, 0.2, 0.08], [0.04, 0.24, 0.12], size=(n_crit, 3)).astype(np.float32)
    ctrl = rng.uniform([0.0, 0.36, 0.08], [0.04, 0.40, 0.12], size=(n_ctrl, 3)).astype(np.float32)
    xyz = np.concatenate([bg, crit, ctrl], axis=0)
    crit_mask = np.zeros(len(xyz), dtype=bool)
    ctrl_mask = np.zeros(len(xyz), dtype=bool)
    crit_mask[n_bg : n_bg + n_crit] = True
    ctrl_mask[n_bg + n_crit :] = True
    return xyz, crit_mask, ctrl_mask


def test_all_samplers_fixed_budget_and_determinism():
    xyz, crit_mask, ctrl_mask = _make_synthetic_scene()
    N = 256
    for method in samplers_ms.SAMPLER_NAMES:
        i1 = samplers_ms.sample_pointcloud_indices(
            xyz, method, n_budget=N, critical_mask=crit_mask, control_mask=ctrl_mask, lod_frac=0.5, seed=7
        )
        i2 = samplers_ms.sample_pointcloud_indices(
            xyz, method, n_budget=N, critical_mask=crit_mask, control_mask=ctrl_mask, lod_frac=0.5, seed=7
        )
        assert i1.shape == (N,)
        assert np.array_equal(i1, i2)
        assert len(np.unique(i1)) == N


def test_lod_quota_and_leftover_rollover_no_duplicates():
    # Fewer raw critical points (60) than target quota (128) -> take all 60, fill 196 from bg
    xyz, crit_mask, ctrl_mask = _make_synthetic_scene(n_bg=1500, n_crit=60, n_ctrl=300)
    N = 256
    idx_lod = samplers_ms.sample_pointcloud_indices(
        xyz, "lod", n_budget=N, critical_mask=crit_mask, control_mask=ctrl_mask, lod_frac=0.5, seed=3
    )
    assert len(np.unique(idx_lod)) == N
    assert int(crit_mask[idx_lod].sum()) == 60

    # lod_ctrl must match actual quota achieved by lod (60), not 128
    idx_ctrl = samplers_ms.sample_pointcloud_indices(
        xyz, "lod_ctrl", n_budget=N, critical_mask=crit_mask, control_mask=ctrl_mask, lod_frac=0.5, seed=3
    )
    assert len(np.unique(idx_ctrl)) == N
    assert int(ctrl_mask[idx_ctrl].sum()) == 60


def test_lod_beats_fps_and_ctrl_on_critical_coverage():
    xyz, crit_mask, ctrl_mask = _make_synthetic_scene(n_bg=4000, n_crit=400, n_ctrl=400)
    N = 256
    sampled = samplers_ms.sample_all_methods(
        xyz, critical_mask=crit_mask, control_mask=ctrl_mask, n_budget=N, lod_frac=0.5, seed=11
    )
    cov_fps = samplers_ms.critical_coverage(xyz, sampled["fps"], crit_mask, taus_m=(0.005, 0.010))
    cov_lod = samplers_ms.critical_coverage(xyz, sampled["lod"], crit_mask, taus_m=(0.005, 0.010))
    cov_ctrl = samplers_ms.critical_coverage(xyz, sampled["lod_ctrl"], crit_mask, taus_m=(0.005, 0.010))

    assert cov_lod["n_crit_sampled"] == 128
    assert cov_lod["n_crit_sampled"] > cov_fps["n_crit_sampled"] * 3
    assert cov_lod["cov_5mm"] > cov_fps["cov_5mm"]
    assert cov_lod["cov_5mm"] > cov_ctrl["cov_5mm"]


def test_running_minmax_normalizer_exact():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(50, 3)).astype(np.float32)
    b = rng.normal(loc=2.0, size=(30, 3)).astype(np.float32)
    acc = samplers_ms.RunningMinMaxNormalizer()
    acc.update("point_cloud", a)
    acc.update("point_cloud", b)
    d = acc.to_npz_dict()
    both = np.concatenate([a, b], axis=0)
    np.testing.assert_allclose(d["point_cloud_min"], both.min(axis=0))
    np.testing.assert_allclose(d["point_cloud_max"], both.max(axis=0))
    assert int(d["point_cloud_count"][0]) == 80
