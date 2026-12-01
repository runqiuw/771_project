"""Local CPU unit tests for E16 ManiSkill3 Plan-2 pipeline & G2-a audit fixes.

Covers all locally verifiable items from G2A_AUDIT_FIX_LIST.md:
  P0-1 (dict_apply / DictConfig shape_meta), P0-3 (strict final metrics),
  P0-5 (LoD-ctrl crit=0 fallback & equal-volume box_ctrl without half-box fallback),
  P0-6 (Step 1 & Step 2 strict gate evaluators), P0-7 (manifest/ckpt mismatch guards),
  P1-2 (pure-numpy analytic mask hits under rotation), P1-3 (train-only normalizer),
  P1-4 (order-independent offline/online RNG), P1-5 (disjoint worker & held-out seeds),
  P1-7 (last-To chunk obs capture), P1-8 (max_steps vs num_epochs scheduling),
  P2-1 (2-method diagnostic plot & safe_copy_file), P2-2 (temporal/budget validation),
  P2-3 (paired bootstrap CI & exact McNemar p-value), P2-4 (sampler boundary validation).
"""
from __future__ import annotations

import math
import sys
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pytest

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import envs_ms  # noqa: E402
import samplers_ms  # noqa: E402
import step1_generate_and_convert as s1  # noqa: E402
import step2_render_and_audit_g2a as s2  # noqa: E402
import step3_train_dp3_g2b as s3  # noqa: E402
import step4_eval_dp3_g2b as s4  # noqa: E402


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


# ---------------------------------------------------------------------------
# Core sampler, P0-5, P1-4, P2-4 tests
# ---------------------------------------------------------------------------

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


def test_p05_zero_critical_falls_back_identically_to_fps():
    """P0-5 regression: when crit=0 and ctrl>0, lod & lod_ctrl MUST match fps index-for-index
    and MUST NOT exclude control_mask from background!"""
    xyz, _, ctrl_mask = _make_synthetic_scene(n_bg=800, n_crit=0, n_ctrl=200, seed=42)
    crit_mask = np.zeros(len(xyz), dtype=bool)
    N = 128

    idx_fps = samplers_ms.sample_pointcloud_indices(
        xyz, "fps", n_budget=N, critical_mask=crit_mask, control_mask=ctrl_mask, lod_frac=0.5, seed=6072
    )
    idx_lod = samplers_ms.sample_pointcloud_indices(
        xyz, "lod", n_budget=N, critical_mask=crit_mask, control_mask=ctrl_mask, lod_frac=0.5, seed=6072
    )
    idx_ctrl = samplers_ms.sample_pointcloud_indices(
        xyz, "lod_ctrl", n_budget=N, critical_mask=crit_mask, control_mask=ctrl_mask, lod_frac=0.5, seed=6072
    )

    assert np.array_equal(idx_lod, idx_fps)
    assert np.array_equal(idx_ctrl, idx_fps)
    # Control region MUST be sampled normally (not zeroed out!)
    assert int(ctrl_mask[idx_ctrl].sum()) > 0


def test_p05_quota_scarcity_both_directions_and_small_clouds():
    # Case A: crit scarce (60 < 128), ctrl abundant (300) -> lod_ctrl matches achieved 60
    xyz, crit_mask, ctrl_mask = _make_synthetic_scene(n_bg=1500, n_crit=60, n_ctrl=300)
    N = 256
    idx_lod = samplers_ms.sample_pointcloud_indices(
        xyz, "lod", n_budget=N, critical_mask=crit_mask, control_mask=ctrl_mask, lod_frac=0.5, seed=3
    )
    idx_ctrl = samplers_ms.sample_pointcloud_indices(
        xyz, "lod_ctrl", n_budget=N, critical_mask=crit_mask, control_mask=ctrl_mask, lod_frac=0.5, seed=3
    )
    assert len(np.unique(idx_lod)) == N and int(crit_mask[idx_lod].sum()) == 60
    assert len(np.unique(idx_ctrl)) == N and int(ctrl_mask[idx_ctrl].sum()) == 60

    # Case B: reverse scarcity (crit=300, ctrl=25) -> lod_ctrl takes all 25 ctrl + 231 bg, no duplicates
    xyz2, crit2, ctrl2 = _make_synthetic_scene(n_bg=600, n_crit=300, n_ctrl=25, seed=5)
    idx_ctrl2 = samplers_ms.sample_pointcloud_indices(
        xyz2, "lod_ctrl", n_budget=N, critical_mask=crit2, control_mask=ctrl2, lod_frac=0.5, seed=9
    )
    assert len(np.unique(idx_ctrl2)) == N
    assert int(ctrl2[idx_ctrl2].sum()) == 25

    # Case C: tiny background (n_bg=20, n_crit=300, n_ctrl=300, N=256) -> no duplicates
    xyz3, crit3, ctrl3 = _make_synthetic_scene(n_bg=20, n_crit=300, n_ctrl=300, seed=13)
    for m in samplers_ms.SAMPLER_NAMES:
        idx3 = samplers_ms.sample_pointcloud_indices(
            xyz3, m, n_budget=N, critical_mask=crit3, control_mask=ctrl3, lod_frac=0.5, seed=13
        )
        assert idx3.shape == (N,)
        assert len(np.unique(idx3)) == N

    # Case D: total cloud smaller than budget (M=70 < N=128) -> deterministic padded length 128
    xyz4, crit4, ctrl4 = _make_synthetic_scene(n_bg=30, n_crit=20, n_ctrl=20, seed=17)
    for m in samplers_ms.SAMPLER_NAMES:
        idx4 = samplers_ms.sample_pointcloud_indices(
            xyz4, m, n_budget=128, critical_mask=crit4, control_mask=ctrl4, lod_frac=0.5, seed=17
        )
        assert idx4.shape == (128,)
        assert np.all((idx4 >= 0) & (idx4 < len(xyz4)))


def test_p14_order_independence_and_offline_online_parity():
    """P1-4: Changing --methods order/subset must not change indices, and offline
    sample_all_methods must match online sample_pointcloud_indices bit-for-bit."""
    xyz, crit_mask, ctrl_mask = _make_synthetic_scene(n_bg=1200, n_crit=250, n_ctrl=250, seed=99)
    N = 128
    frame_seed = 42 * 1000 + 73

    full_fwd = samplers_ms.sample_all_methods(
        xyz, n_budget=N, critical_mask=crit_mask, control_mask=ctrl_mask, lod_frac=0.5, seed=frame_seed,
        methods=("fps", "uniform", "lod", "lod_ctrl"),
    )
    full_rev = samplers_ms.sample_all_methods(
        xyz, n_budget=N, critical_mask=crit_mask, control_mask=ctrl_mask, lod_frac=0.5, seed=frame_seed,
        methods=("lod_ctrl", "lod", "uniform", "fps"),
    )
    subset = samplers_ms.sample_all_methods(
        xyz, n_budget=N, critical_mask=crit_mask, control_mask=ctrl_mask, lod_frac=0.5, seed=frame_seed,
        methods=("lod", "fps"),
    )
    for m in samplers_ms.SAMPLER_NAMES:
        online = samplers_ms.sample_pointcloud_indices(
            xyz, m, n_budget=N, critical_mask=crit_mask, control_mask=ctrl_mask, lod_frac=0.5, seed=frame_seed
        )
        assert np.array_equal(full_fwd[m], full_rev[m])
        assert np.array_equal(full_fwd[m], online)
    assert np.array_equal(subset["fps"], full_fwd["fps"])
    assert np.array_equal(subset["lod"], full_fwd["lod"])


def test_p24_sampler_input_validation_and_fallback_path(monkeypatch):
    xyz, crit_mask, ctrl_mask = _make_synthetic_scene(n_bg=100, n_crit=20, n_ctrl=20)
    with pytest.raises(ValueError):
        samplers_ms.sample_pointcloud_indices(xyz, "fps", n_budget=0)
    with pytest.raises(ValueError):
        samplers_ms.sample_pointcloud_indices(xyz, "lod", n_budget=16, critical_mask=crit_mask, lod_frac=-0.1)
    with pytest.raises(ValueError):
        samplers_ms.sample_pointcloud_indices(xyz, "lod", n_budget=16, critical_mask=crit_mask, lod_frac=1.2)
    with pytest.raises(ValueError):
        samplers_ms.sample_pointcloud_indices(np.zeros((0, 3), dtype=np.float32), "fps", n_budget=16)
    with pytest.raises(ValueError):
        samplers_ms.sample_pointcloud_indices(xyz, "lod", n_budget=16, critical_mask=crit_mask[:-1])
    with pytest.raises(ValueError):
        samplers_ms.sample_pointcloud_indices(xyz, "invalid_method", n_budget=16)

    # Explicitly exercise NumPy fallback path
    monkeypatch.setattr(samplers_ms, "_HAS_FPSAMPLE", False)
    idx_np = samplers_ms.fast_fps_indices(xyz, 32, np.random.default_rng(5))
    assert idx_np.shape == (32,)
    assert len(np.unique(idx_np)) == 32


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


# ---------------------------------------------------------------------------
# P0-5 & P1-2: Pure-numpy analytic geometry masks
# ---------------------------------------------------------------------------

def test_p05_p12_analytic_part_masks_equal_volume_and_no_half_box_fallback():
    L = 0.10
    hole_r = 0.022
    yaw_peg = np.radians(35.0)
    yaw_box = np.radians(80.0)

    def _rz(a):
        c, s = np.cos(a), np.sin(a)
        return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)

    R_peg, t_peg = _rz(yaw_peg), np.array([0.05, -0.10, 0.08], dtype=np.float32)
    R_box, t_box = _rz(yaw_box), np.array([0.00, 0.28, 0.10], dtype=np.float32)
    hole_offset_local = np.array([0.0, 0.01, -0.01], dtype=np.float32)
    R_hole = R_box
    t_hole = t_box + R_box @ hole_offset_local

    # Construct 6 known points in their local frames
    peg_local_pts = np.array(
        [
            [L - 0.01, 0.0, 0.0],    # 0: peg_tip
            [-L + 0.01, 0.0, 0.0],   # 1: peg_tail
            [0.0, 0.0, 0.0],         # 2: peg_mid (neither)
        ],
        dtype=np.float32,
    )
    peg_world = (peg_local_pts @ R_peg.T) + t_peg

    # 3: hole_rim (in box_hole frame), 4: box_ctrl (top-back edge), 5: box_far_bottom (MUST NOT match box_ctrl!)
    p_rim_world = t_hole + R_hole @ np.array([-L + 0.01, 0.01, 0.01], dtype=np.float32)
    p_ctrl_world = t_box + R_box @ np.array([L - 0.01, 0.0, L - 0.01], dtype=np.float32)
    p_far_bot_world = t_box + R_box @ np.array([L - 0.01, 0.0, -L + 0.01], dtype=np.float32)

    xyz = np.vstack([peg_world, p_rim_world[None], p_ctrl_world[None], p_far_bot_world[None]])
    seg = np.array([10, 10, 10, 20, 20, 20], dtype=np.int32)

    m = envs_ms.compute_peg_part_masks_from_geometry(
        xyz, seg,
        peg_id=10, box_id=20, peg_half_len=L, hole_r=hole_r,
        R_peg=R_peg, t_peg=t_peg, R_hole=R_hole, t_hole=t_hole, R_box=R_box, t_box=t_box,
    )
    assert list(np.flatnonzero(m["peg_tip"])) == [0]
    assert list(np.flatnonzero(m["peg_tail"])) == [1]
    assert list(np.flatnonzero(m["hole_rim"])) == [3]
    assert list(np.flatnonzero(m["box_ctrl"])) == [4]
    assert not m["box_ctrl"][5], "Far-bottom box point must NOT be absorbed into box_ctrl!"
    assert not np.any(m["critical"] & m["control"])

    # Confirm NO half-box fallback even when top-back box_ctrl point is occluded/absent
    xyz_no_ctrl = np.delete(xyz, 4, axis=0)
    seg_no_ctrl = np.delete(seg, 4, axis=0)
    m2 = envs_ms.compute_peg_part_masks_from_geometry(
        xyz_no_ctrl, seg_no_ctrl,
        peg_id=10, box_id=20, peg_half_len=L, hole_r=hole_r,
        R_peg=R_peg, t_peg=t_peg, R_hole=R_hole, t_hole=t_hole, R_box=R_box, t_box=t_box,
    )
    assert int(m2["box_ctrl"].sum()) == 0


# ---------------------------------------------------------------------------
# P1-3: Train-only shared normalizer (zero validation leakage)
# ---------------------------------------------------------------------------

def test_p13_train_only_normalizer_immune_to_val_outliers(tmp_path):
    rng = np.random.default_rng(0)
    train_idx, val_idx = samplers_ms.make_train_val_split(20, val_ratio=0.1, seed=42)
    assert len(train_idx) == 18 and len(val_idx) == 2
    assert set(train_idx).isdisjoint(set(val_idx))

    ep_stats = []
    for i in range(20):
        acc = samplers_ms.RunningMinMaxNormalizer()
        if i in val_idx:
            # Inject extreme outliers ONLY in validation episodes
            acc.update("point_cloud", np.array([[1e6, -1e6, 5e5]], dtype=np.float32))
            acc.update("agent_pos", np.full((1, 16), 9999.0, dtype=np.float32))
            acc.update("action", np.full((1, 7), -9999.0, dtype=np.float32))
        else:
            acc.update("point_cloud", rng.uniform(-0.3, 0.3, size=(50, 3)).astype(np.float32))
            acc.update("agent_pos", rng.uniform(-1.0, 1.0, size=(10, 16)).astype(np.float32))
            acc.update("action", rng.uniform(-0.5, 0.5, size=(10, 7)).astype(np.float32))
        ep_stats.append(acc)

    train_norm = samplers_ms.RunningMinMaxNormalizer.from_episode_stats(ep_stats, train_idx)
    d = train_norm.to_npz_dict()
    assert float(d["point_cloud_max"].max()) <= 0.31
    assert float(d["point_cloud_min"].min()) >= -0.31
    assert float(d["agent_pos_max"].max()) <= 1.01
    assert float(d["action_min"].min()) >= -0.51

    p1 = tmp_path / "norm1.npz"
    sha1 = train_norm.save(str(p1), extra_meta={"z_min": "-0.005", "env_id": "PegInsertionSide2mm-v1"})
    assert sha1 == samplers_ms.compute_normalizer_npz_sha256(str(p1))

    # Perturbing any bound must change SHA256
    train_norm.update("action", np.full((1, 7), 0.9, dtype=np.float32))
    p2 = tmp_path / "norm2.npz"
    sha2 = train_norm.save(str(p2))
    assert sha1 != sha2


# ---------------------------------------------------------------------------
# P0-6 & P1-5: Step 1 & Step 2 hard Gate evaluators + disjoint worker seeds
# ---------------------------------------------------------------------------

def test_p06_step1_and_step2_gates_reject_shortfalls_and_failures():
    # Step 1 production requesting 500 eps but only saving 31 MUST FAIL!
    assert not s1.evaluate_step1_gate(
        mode="production", target_num_traj=500, saved_total=31,
        verify_rate=1.0, e2e_replay_rate=1.0,
    )
    assert s1.evaluate_step1_gate(
        mode="production", target_num_traj=500, saved_total=500,
        verify_rate=0.95, e2e_replay_rate=0.93,
    )
    assert not s1.evaluate_step1_gate(
        mode="pilot", target_num_traj=50, saved_total=50,
        verify_rate=0.85, e2e_replay_rate=0.95,
    )

    # Step 2 failed replay or storage overrun MUST FAIL!
    v2_bad_replay = s2.evaluate_step2_gate(
        mode="production", float_precision_ok=True, replay_success_rate=0.80,
        saved_episodes=40, expected_min_episodes=50, skip_audit=True,
        raw_crit_p50=None, fps_crit_p50=None, fps_cov2_p50=None, fps_cov5_p50=None,
        extrap_1000_gb=6.0,
    )
    assert not v2_bad_replay["pass"]

    v2_bad_disk = s2.evaluate_step2_gate(
        mode="pilot", float_precision_ok=True, replay_success_rate=1.0,
        saved_episodes=50, expected_min_episodes=30, skip_audit=False,
        raw_crit_p50=500.0, fps_crit_p50=7.0, fps_cov2_p50=0.05, fps_cov5_p50=0.15,
        extrap_1000_gb=200.0,
    )
    assert not v2_bad_disk["storage_within_budget"]
    assert not v2_bad_disk["pass"]

    v2_ok = s2.evaluate_step2_gate(
        mode="pilot", float_precision_ok=True, replay_success_rate=1.0,
        saved_episodes=50, expected_min_episodes=30, skip_audit=False,
        raw_crit_p50=500.0, fps_crit_p50=7.0, fps_cov2_p50=0.05, fps_cov5_p50=0.15,
        extrap_1000_gb=6.0,
    )
    assert v2_ok["pass"]


def test_p15_worker_seed_ranges_disjoint_and_below_heldout_floor():
    ranges = s1.compute_worker_seed_ranges(num_procs=4, num_traj=1000, start_seed=0)
    assert len(ranges) == 4
    assert sum(n_i for n_i, _, _ in ranges) == 1000
    seen = set()
    for _, start, max_att in ranges:
        assert start + max_att < s1.HELD_OUT_SEED_FLOOR
        r = set(range(start, start + max_att))
        assert seen.isdisjoint(r)
        seen |= r

    with pytest.raises(ValueError):
        s1.compute_worker_seed_ranges(num_procs=4, num_traj=100, start_seed=s1.HELD_OUT_SEED_FLOOR - 10)


# ---------------------------------------------------------------------------
# P0-1, P1-8, P2-2: DP3 dict_apply / DictConfig, temporal checks, LR schedule
# ---------------------------------------------------------------------------

def test_p01_dict_apply_crashes_on_plain_dict_but_succeeds_on_non_dict_mapping():
    """Exact reproduction of upstream DP3 common/pytorch_util.py dict_apply behavior."""
    def upstream_dict_apply(x, func):
        result = {}
        for k, v in x.items():
            if isinstance(v, dict):
                result[k] = upstream_dict_apply(v, func)
            else:
                result[k] = func(v)
        return result

    plain = {
        "point_cloud": {"shape": [1024, 3], "type": "point_cloud"},
        "agent_pos": {"shape": [16], "type": "low_dim"},
    }
    with pytest.raises(TypeError):
        upstream_dict_apply(plain, lambda x: x["shape"])

    class NonDictConfig(Mapping):
        def __init__(self, d):
            self._d = d
        def __getitem__(self, k):
            return self._d[k]
        def __iter__(self):
            return iter(self._d)
        def __len__(self):
            return len(self._d)

    cfg_obs = NonDictConfig({k: NonDictConfig(v) for k, v in plain.items()})
    parsed = upstream_dict_apply(cfg_obs, lambda x: x["shape"])
    assert parsed == {"point_cloud": [1024, 3], "agent_pos": [16]}

    if s3.OmegaConf is not None:
        sm = s3.make_shape_meta(1024, 16, 7)
        parsed_oc = upstream_dict_apply(sm["obs"], lambda x: x["shape"])
        assert list(parsed_oc["point_cloud"]) == [1024, 3]
        assert list(parsed_oc["agent_pos"]) == [16]


def test_p18_p22_training_schedule_and_horizon_validation():
    # max_steps > num_epochs * steps_per_epoch MUST ignore num_epochs (max_epochs=None)
    assert s3.compute_training_schedule(steps_per_epoch=50, max_steps=60000, num_epochs=10) == (60000, None)
    assert s3.compute_training_schedule(steps_per_epoch=50, max_steps=200, num_epochs=300) == (200, None)
    assert s3.compute_training_schedule(steps_per_epoch=50, max_steps=None, num_epochs=10) == (500, 10)

    # To - 1 + Ta > H must fail fast
    s3.validate_horizon_and_budget(horizon=16, n_obs_steps=2, n_action_steps=8, batch_size=32, max_steps=100)
    with pytest.raises(ValueError):
        s3.validate_horizon_and_budget(horizon=16, n_obs_steps=2, n_action_steps=16, batch_size=32, max_steps=100)
    with pytest.raises(ValueError):
        s3.validate_horizon_and_budget(horizon=16, n_obs_steps=2, n_action_steps=8, batch_size=0, max_steps=100)
    with pytest.raises(ValueError):
        s3.validate_horizon_and_budget(horizon=16, n_obs_steps=2, n_action_steps=8, batch_size=32, max_steps=0, num_epochs=0)


# ---------------------------------------------------------------------------
# P0-7, P1-5, P1-7, P2-3: Step 4 config guards, obs schedule, paired stats
# ---------------------------------------------------------------------------

def test_p07_p15_eval_config_provenance_and_disjoint_seeds():
    ckpt_cfg = {
        "env_id": "PegInsertionSide2mm-v1",
        "sampler": "lod",
        "lod_frac": 0.5,
        "z_min": -0.005,
        "resolution": [512, 512],
        "crop_bounds": [[-0.35, -0.45, -0.005], [0.35, 0.30, 0.55]],
        "mask_version": envs_ms.MASK_VERSION,
        "n_points": 1024,
        "state_dim": 16,
        "action_dim": 7,
        "horizon": 16,
        "n_obs_steps": 2,
        "n_action_steps": 8,
        "encoder_output_dim": 64,
    }
    ecfg = s4.resolve_and_verify_eval_config(ckpt_cfg)
    assert ecfg["sampler"] == "lod" and ecfg["env_id"] == "PegInsertionSide2mm-v1" and not ecfg["is_cross_eval"]

    with pytest.raises(ValueError):
        s4.resolve_and_verify_eval_config(ckpt_cfg, sampler="fps")
    with pytest.raises(ValueError):
        s4.resolve_and_verify_eval_config(ckpt_cfg, lod_frac=0.25)
    with pytest.raises(ValueError):
        s4.resolve_and_verify_eval_config(ckpt_cfg, z_min=0.005)
    with pytest.raises(ValueError):
        s4.resolve_and_verify_eval_config(ckpt_cfg, env_id="PegInsertionSide1mm-v1")

    cross = s4.resolve_and_verify_eval_config(ckpt_cfg, env_id="PegInsertionSide1mm-v1", allow_cross_eval=True)
    assert cross["is_cross_eval"] and cross["env_id"] == "PegInsertionSide1mm-v1"

    s4.assert_disjoint_eval_seeds([100000, 100001], train_seeds=[0, 1, 2], val_seeds=[3])
    with pytest.raises(ValueError):
        s4.assert_disjoint_eval_seeds([100000, 3], train_seeds=[0, 1, 2], val_seeds=[3])


def test_p17_p23_chunk_obs_schedule_and_paired_mcnemar_stats():
    # Over 24 steps (3 chunks of 8, To=2), only steps {7, 8, 15, 16, 23} capture (+ step 0 = 6 renders)
    captured = []
    step = 0
    while step < 24:
        for a_i in range(8):
            step += 1
            if s4.should_capture_obs_at_chunk_step(a_i, n_action_steps=8, n_obs_steps=2, next_step=step, max_steps=24):
                captured.append(step)
    assert captured == [7, 8, 15, 16, 23]

    # Exact McNemar & paired bootstrap CI
    eps_lod = [{"seed": 100000 + i, "success_final": (i < 16)} for i in range(20)]
    eps_fps = [{"seed": 100000 + i, "success_final": (i < 4)} for i in range(20)]
    comp = s4.paired_comparison_stats(eps_lod, eps_fps, metric_key="success_final", n_bootstrap=2000, boot_seed=0)
    assert comp["contingency"] == {"both_pass": 4, "a_only": 12, "b_only": 0, "both_fail": 4}
    assert math.isclose(comp["diff_a_minus_b"], 0.60, abs_tol=1e-4)
    assert math.isclose(comp["mcnemar_exact_p"], 2.0 * (0.5**12), abs_tol=1e-6)
    assert comp["paired_bootstrap_ci95"][0] > 0.3

    # Mismatched seed sets must fail fast
    with pytest.raises(ValueError):
        s4.paired_comparison_stats(eps_lod, [{"seed": 999999, "success_final": False}])


# ---------------------------------------------------------------------------
# P2-1: Dynamic diagnostic plotting with 2 methods & safe_copy_file guard
# ---------------------------------------------------------------------------

def test_p21_two_method_diagnostic_plot_and_safe_copy_same_file(tmp_path):
    xyz, crit_mask, ctrl_mask = _make_synthetic_scene(n_bg=300, n_crit=80, n_ctrl=80, seed=1)
    sampled = samplers_ms.sample_all_methods(
        xyz, n_budget=64, critical_mask=crit_mask, control_mask=ctrl_mask,
        lod_frac=0.5, seed=100, methods=("fps", "lod"),
    )
    out_png = tmp_path / "diag_two_methods.png"
    ok = s2.save_diagnostic_plot(
        out_png=out_png, xyz=xyz, crit=crit_mask, ctrl=ctrl_mask,
        sampled=sampled, methods=["fps", "lod"],
        title="Two-method smoke test",
    )
    assert ok is True
    assert out_png.exists() and out_png.stat().st_size > 1000

    # Copying a file onto itself must cleanly no-op instead of raising shutil.SameFileError
    s2.safe_copy_file(out_png, out_png)
    dst_copy = tmp_path / "diag_copy.png"
    s2.safe_copy_file(out_png, dst_copy)
    assert dst_copy.exists() and dst_copy.stat().st_size == out_png.stat().st_size


def test_frozen_g2b_defaults_and_step4_sharding_merge(tmp_path):
    """Verify frozen Gate G2-b defaults (z_min=+0.003, step4 physx_cpu) and sharded eval merge."""
    assert math.isclose(envs_ms.DEFAULT_Z_MIN, 0.003, abs_tol=1e-9)
    assert math.isclose(envs_ms.DEFAULT_PEG_CROP_BOUNDS[0][2], 0.003, abs_tol=1e-9)
    assert math.isclose(envs_ms.make_crop_bounds()[0][2], 0.003, abs_tol=1e-9)

    a2 = s2.parse_args(["--traj-path", "a.h5", "--out-dir", "o"])
    assert math.isclose(a2.z_min, 0.003, abs_tol=1e-9)

    a4 = s4.parse_args(["--dp3-repo", "r", "--ckpt", "c.pt", "--out-json", "o.json"])
    assert a4.sim_backend == "physx_cpu"
    assert a4.num_envs == 1
    assert a4.shard_idx == 0 and a4.num_shards == 1

    # Strided sharding covers all 100 items disjointly and in exact union
    all_seeds = [100000 + i for i in range(100)]
    num_shards = 4
    shard_payloads = []
    shard_files = []
    for sh_i in range(num_shards):
        g_idx, sh_seeds = s4.select_shard_items(all_seeds, sh_i, num_shards)
        assert len(sh_seeds) == 25
        eps = [
            {
                "global_index": gi,
                "seed": sd,
                "eval_steps": 300,
                "success_final": (gi % 3 == 0),
                "success_ever": (gi % 2 == 0),
                "ever_grasped": True,
                "ever_near_hole": (gi % 2 == 0),
                "ever_aligned_strict": (gi % 3 == 0),
            }
            for gi, sd in zip(g_idx, sh_seeds)
        ]
        agg = s4.aggregate_episode_metrics(eps)
        payload = {
            "primary_endpoint": "strict_final_success_at_step_300",
            "ckpt": "/runs/lod/ckpt_final.pt",
            "ckpt_weights_key": "ema_state_dict",
            "ckpt_global_step": 60000,
            "ckpt_normalizer_sha256": "abc123",
            "ckpt_dp3_git_commit": "47385d9d6f5b",
            "env_id": "PegInsertionSide2mm-v1",
            "sampler": "lod",
            "n_points": 1024,
            "lod_frac": 0.5,
            "z_min": 0.003,
            "crop_bounds": [[-0.35, -0.45, 0.003], [0.35, 0.55, 0.45]],
            "mask_version": envs_ms.MASK_VERSION,
            "is_cross_eval": False,
            "cross_eval_overrides": [],
            "init_manifest": "heldout_100.h5",
            "max_init_fingerprint_diff": 3e-7 if sh_i < 3 else 5e-7,
            "diffusion_rng_mode": "fork_rng_per_batch_decision_step",
            "sim_backend": "physx_cpu",
            "num_envs": 1,
            "max_steps": 300,
            "shard_idx": sh_i,
            "num_shards": num_shards,
            "total_requested_episodes": 100,
            **agg,
            "total_sim_steps": 25 * 300,
            "total_render_captures": 25 * 75,
            "wall_sec": 120.0 + sh_i * 5.0,
            "episodes": eps,
        }
        shard_payloads.append(payload)
        fp = tmp_path / f"shard_{sh_i}.json"
        s4._atomic_write_json(fp, payload)
        shard_files.append(str(fp))

    # Merge via CLI mode --merge-shards (shuffled order!)
    merged_out = tmp_path / "merged.json"
    s4.main(["--merge-shards", shard_files[2], shard_files[0], shard_files[3], shard_files[1], "--out-json", str(merged_out)])
    import json
    merged = json.loads(merged_out.read_text(encoding="utf-8"))
    assert merged["n_episodes"] == 100
    assert merged["merged_from_shards"] == 4
    assert [e["seed"] for e in merged["episodes"]] == all_seeds
    assert merged["success_final_count"] == sum(1 for i in range(100) if i % 3 == 0)
    assert merged["success_ever_count"] == 50
    assert merged["total_sim_steps"] == 30000
    assert merged["total_render_captures"] == 7500
    assert math.isclose(merged["max_init_fingerprint_diff"], 5e-7, abs_tol=1e-9)
    assert math.isclose(merged["wall_sec"], 135.0, abs_tol=1e-6)
    assert math.isclose(merged["sum_shard_wall_sec"], 510.0, abs_tol=1e-6)

    # Negative merge guards: missing shard, duplicate shard, provenance mismatch, duplicate seed
    with pytest.raises(ValueError):
        s4.merge_eval_shards(shard_payloads[:3])
    with pytest.raises(ValueError):
        s4.merge_eval_shards([shard_payloads[0], shard_payloads[0], shard_payloads[2], shard_payloads[3]])
    bad_prov = dict(shard_payloads[3], sampler="fps")
    with pytest.raises(ValueError):
        s4.merge_eval_shards(shard_payloads[:3] + [bad_prov])
    bad_dup_seed = dict(shard_payloads[3], episodes=[dict(shard_payloads[0]["episodes"][0])] + shard_payloads[3]["episodes"][1:])
    with pytest.raises(ValueError):
        s4.merge_eval_shards(shard_payloads[:3] + [bad_dup_seed])


# ---------------------------------------------------------------------------
# Cross-module AST symbol, call-signature, and CLI-flag regression test
# ---------------------------------------------------------------------------

def test_cross_module_symbols_kwargs_and_cli_flags():
    """Verify every envs_ms/samplers_ms attribute & kwarg call across all E16 scripts
    (including step2b_g4_smoke_and_diag.py) and every CLI invocation in step2b & .sh runners."""
    import ast
    import inspect
    import re
    import g4_sm120_preflight as preflight
    import step2b_g4_smoke_and_diag as s2b

    mods = {"envs_ms": envs_ms, "samplers_ms": samplers_ms}
    errors = []

    for pyf in sorted(_THIS_DIR.glob("*.py")):
        tree = ast.parse(pyf.read_text(encoding="utf-8"), filename=str(pyf))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name)
                and node.value.id in mods
            ):
                if not hasattr(mods[node.value.id], node.attr):
                    errors.append(f"{pyf.name}:{node.lineno}: missing {node.value.id}.{node.attr}")
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id in mods
            ):
                fn = getattr(mods[node.func.value.id], node.func.attr, None)
                if callable(fn):
                    sig = inspect.signature(fn)
                    has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
                    for kw in node.keywords:
                        if kw.arg is not None and not has_varkw and kw.arg not in sig.parameters:
                            errors.append(
                                f"{pyf.name}:{node.lineno}: bad kwarg {kw.arg!r} for "
                                f"{node.func.value.id}.{node.func.attr}{sig}"
                            )

    # Validate every --flag used in .sh runners against target script's parse_args
    script_parsers = {
        "step1_generate_and_convert.py": s1.parse_args,
        "step2_render_and_audit_g2a.py": s2.parse_args,
        "step2b_g4_smoke_and_diag.py": s2b.parse_args,
        "step3_train_dp3_g2b.py": s3.parse_args,
        "step4_eval_dp3_g2b.py": s4.parse_args,
        "g4_sm120_preflight.py": preflight.parse_args,
    }
    defined_flags = {
        name: set(re.findall(r'"(--[a-z0-9-]+)"', inspect.getsource(fn)))
        for name, fn in script_parsers.items()
    }
    for shf in sorted(_THIS_DIR.glob("*.sh")):
        text = shf.read_text(encoding="utf-8")
        for sname, valid_flags in defined_flags.items():
            if sname not in text:
                continue
            for m in re.finditer(re.escape(sname) + r"(.*?)(?:\n\n|\Z)", text, re.S):
                used = set(re.findall(r"(--[a-z0-9-]+)", m.group(1)))
                unknown = used - valid_flags
                if unknown:
                    errors.append(f"{shf.name} -> {sname}: unknown flags {sorted(unknown)}")

    # Parse every subprocess CLI list constructed inside step2b_g4_smoke_and_diag.py directly via AST!
    s2b_tree = ast.parse((_THIS_DIR / "step2b_g4_smoke_and_diag.py").read_text(encoding="utf-8"))
    for node in ast.walk(s2b_tree):
        if isinstance(node, ast.List) and len(node.elts) >= 2:
            # Look for lists whose 2nd element references a step*.py script
            src_seg = ast.unparse(node.elts[1])
            for sname, valid_flags in defined_flags.items():
                if sname in src_seg:
                    flags = [
                        e.value
                        for e in node.elts[2:]
                        if isinstance(e, ast.Constant) and isinstance(e.value, str) and e.value.startswith("--")
                    ]
                    unknown = set(flags) - valid_flags
                    if unknown:
                        errors.append(f"step2b_g4_smoke_and_diag.py:{node.lineno} -> {sname}: unknown flags {sorted(unknown)}")

    # Concrete parse_args smoke check for step2b & step2/3/4 invocations
    s2.parse_args([
        "--traj-path", "a.h5", "--out-dir", "o", "--zarr-dir", "z", "--mode", "pilot",
        "--max-traj", "10", "--min-episodes", "10", "--methods", "fps,lod",
        "--sample-workers", "8", "--diag-plots", "1", "--overwrite",
    ])
    s3.parse_args([
        "--dp3-repo", "r", "--zarr-path", "z", "--shared-norm", "n", "--sampler", "lod",
        "--seed", "42", "--batch-size", "32", "--num-workers", "2", "--max-steps", "8",
        "--stop-after-steps", "4", "--log-every-steps", "2", "--val-every-steps", "4", "--out-dir", "o",
    ])
    s4.parse_args([
        "--dp3-repo", "r", "--ckpt", "c.pt", "--init-manifest", "m.h5", "--sim-backend", "physx_cuda",
        "--num-episodes", "4", "--num-envs", "4", "--max-steps", "24", "--out-json", "o.json",
    ])
    s2b.parse_args([
        "--traj-path", "a.h5", "--dp3-repo", "r", "--work-dir", "w", "--out-dir", "o",
        "--checks", "p04_gpu_replay,p12_p11_diag,p02_init_manifest,p01_dp3_roundtrip",
    ])

    assert errors == [], "Cross-module audit failures:\n" + "\n".join(errors)


def test_step4_exec_steps_override_and_history_alignment():
    """Verify --exec-steps validation, exact obs history cadence, and shard provenance."""
    import collections
    import step4_eval_dp3_g2b as s4

    base_cfg = {
        "env_id": "PegInsertionSide2mm-v1",
        "sampler": "lod",
        "lod_frac": 0.5,
        "resolution": [512, 512],
        "z_min": 0.003,
        "n_points": 1024,
        "state_dim": 16,
        "action_dim": 7,
        "horizon": 16,
        "n_obs_steps": 2,
        "n_action_steps": 8,
        "encoder_output_dim": 64,
    }
    ecfg_def = s4.resolve_and_verify_eval_config(base_cfg)
    assert ecfg_def["exec_steps"] == 8 and ecfg_def["n_action_steps"] == 8
    ecfg_2 = s4.resolve_and_verify_eval_config(base_cfg, exec_steps=2)
    assert ecfg_2["exec_steps"] == 2 and ecfg_2["n_action_steps"] == 8

    for bad in (0, -1, 9):
        try:
            s4.resolve_and_verify_eval_config(base_cfg, exec_steps=bad)
            raise AssertionError(f"Expected ValueError for exec_steps={bad}")
        except ValueError:
            pass

    # Exact observation-history invariant over 300 steps for exec_steps in (8, 2, 1)
    for k, expected_captures in ((8, 75), (2, 300), (1, 300)):
        hist = collections.deque([0, 0], maxlen=2)
        captures = 1
        step = 0
        while step < 300:
            assert list(hist) == [max(step - 1, 0), step]
            for a_i in range(k):
                if step >= 300:
                    break
                step += 1
                if s4.should_capture_obs_at_chunk_step(a_i, k, 2, step, 300):
                    hist.append(step)
                    captures += 1
        assert captures == expected_captures

    # merge_eval_shards must reject mismatched exec_steps across shards
    sh0 = {
        "primary_endpoint": "strict_final_success_at_step_300",
        "ckpt": "c.pt",
        "ckpt_weights_key": "ema_state_dict",
        "ckpt_global_step": 20000,
        "ckpt_normalizer_sha256": "abc",
        "ckpt_dp3_git_commit": "47385d9",
        "env_id": "PegInsertionSide2mm-v1",
        "sampler": "lod",
        "n_points": 1024,
        "lod_frac": 0.5,
        "z_min": 0.003,
        "crop_bounds": [[-0.35, -0.45, 0.003], [0.35, 0.55, 0.45]],
        "mask_version": "v2_equal_vol_oracle_gt",
        "horizon": 16,
        "n_obs_steps": 2,
        "n_action_steps": 8,
        "exec_steps": 2,
        "is_cross_eval": False,
        "cross_eval_overrides": [],
        "init_manifest": "m.h5",
        "sim_backend": "physx_cpu",
        "num_envs": 1,
        "max_steps": 300,
        "shard_idx": 0,
        "num_shards": 2,
        "total_requested_episodes": 2,
        "episodes": [{"global_index": 0, "seed": 100000, "success_final": False, "success_ever": False, "ever_grasped": True, "ever_near_hole": True, "ever_aligned_strict": False}],
    }
    sh1 = dict(sh0, shard_idx=1, exec_steps=8, episodes=[dict(sh0["episodes"][0], global_index=1, seed=100001)])
    try:
        s4.merge_eval_shards([sh0, sh1])
        raise AssertionError("Expected ValueError for mismatched exec_steps across shards")
    except ValueError as exc:
        assert "exec_steps" in str(exc)
    sh1["exec_steps"] = 2
    merged = s4.merge_eval_shards([sh0, sh1])
    assert merged["exec_steps"] == 2 and merged["n_action_steps"] == 8 and merged["horizon"] == 16


def test_hand_frame_transform_bounds_and_attention_extractor():
    """Verify world->TCP hand-frame transform, sampler-independent bounds, and AttentionExtractor."""
    import torch
    import envs_ms
    import step3_train_dp3_g2b as s3

    rng = np.random.default_rng(7)
    # Test quaternion -> rotmat orthogonality & exact 90-deg Z rotation
    q90 = np.array([np.cos(np.pi / 4), 0.0, 0.0, np.sin(np.pi / 4)], dtype=np.float32)
    R90 = envs_ms.quat_wxyz_to_rotmat(q90)
    assert np.allclose(R90 @ R90.T, np.eye(3), atol=1e-6)
    # Local x-axis [1,0,0] rotated +90 deg around Z -> world [0,1,0], so world [0,1,0] -> local [1,0,0]
    st = np.zeros((2, 16), dtype=np.float32)
    st[:, 9:12] = np.array([[0.1, -0.2, 0.3], [0.0, 0.0, 0.0]], dtype=np.float32)
    st[:, 12:16] = q90
    pc_w = np.array(
        [
            [[0.1, 0.8, 0.3], [0.1, -0.2, 0.3]],
            [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]],
        ],
        dtype=np.float32,
    )
    pc_h_np = envs_ms.world_points_to_tcp_frame(pc_w, st)
    assert np.allclose(pc_h_np[0, 0], [1.0, 0.0, 0.0], atol=1e-5)
    assert np.allclose(pc_h_np[0, 1], [0.0, 0.0, 0.0], atol=1e-5)
    assert np.allclose(pc_h_np[1, 0], [1.0, 0.0, 0.0], atol=1e-5)
    assert np.allclose(pc_h_np[1, 1], [0.0, -1.0, 0.0], atol=1e-5)

    # Torch/numpy parity on (B, T, N, 3)
    pc_t = torch.from_numpy(pc_w).unsqueeze(0)  # (1, 2, 2, 3)
    st_t = torch.from_numpy(st).unsqueeze(0)    # (1, 2, 16)
    pc_h_t = envs_ms.world_points_to_tcp_frame(pc_t, st_t)
    assert isinstance(pc_h_t, torch.Tensor)
    assert np.allclose(pc_h_t.numpy()[0], pc_h_np, atol=1e-6)

    # Sampler-independent hand-frame bounding box encloses all world points in [lo, hi]
    lo = np.array([-0.35, -0.45, 0.003], dtype=np.float32)
    hi = np.array([0.35, 0.55, 0.45], dtype=np.float32)
    M = 20
    rand_st = np.zeros((M, 16), dtype=np.float32)
    rand_st[:, 9:12] = rng.uniform(-0.2, 0.2, size=(M, 3)).astype(np.float32)
    q_raw = rng.normal(size=(M, 4)).astype(np.float32)
    rand_st[:, 12:16] = q_raw / np.linalg.norm(q_raw, axis=-1, keepdims=True)
    h_min, h_max = envs_ms.compute_hand_frame_pc_bounds(lo, hi, rand_st)
    pts_w = rng.uniform(lo, hi, size=(M, 64, 3)).astype(np.float32)
    pts_h = envs_ms.world_points_to_tcp_frame(pts_w, rand_st)
    assert np.all(pts_h >= h_min[None, None, :] - 1e-5)
    assert np.all(pts_h <= h_max[None, None, :] + 1e-5)

    # AttentionExtractor forward shape, grad flow, and point-density sensitivity
    torch.manual_seed(0)
    ext = s3.PointCloudAttentionExtractor(in_channels=3, out_channels=128, hidden_dim=256, num_heads=4)
    p_base = torch.randn(1, 32, 3)
    p_dup = torch.cat([p_base, p_base[:, :1, :].repeat(1, 32, 1)], dim=1)
    y_base = ext(p_base)
    y_dup = ext(p_dup)
    assert y_base.shape == (1, 128) and y_dup.shape == (1, 128)
    # Unlike global max-pool, softmax attention MUST respond to point density
    assert float((y_base - y_dup).abs().max().item()) > 1e-3
    y_base.sum().backward()
    assert ext.queries.grad is not None and float(ext.queries.grad.abs().sum().item()) > 0.0
