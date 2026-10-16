import json

import numpy as np
import pytest

from lodsampling import SAMPLERS, coverage, fps, nearest_dist, points_on_target, sample, weighted_fps
from lodsampling.io import load_cloud, save_cloud
from lodsampling.weights import knn_linearity, w_max


def run(scene, name, N, **kw):
    kw.setdefault("critical", scene["critical"])
    kw.setdefault("self_mask", scene["self_mask"])
    return sample(name, scene["points"], scene["cam_id"], scene["ee_pos"], scene["seg_mask"], N, **kw)


@pytest.mark.parametrize("name", list(SAMPLERS))
@pytest.mark.parametrize("N", [128, 1024])
def test_interface_shape_range_determinism(scene, name, N):
    idx = run(scene, name, N, seed=3)
    assert idx.shape == (N,) and idx.dtype == np.int64
    assert idx.min() >= 0 and idx.max() < len(scene["points"])
    assert np.array_equal(idx, run(scene, name, N, seed=3))
    assert len(np.unique(idx)) == N  # scene has plenty of points: no padding


@pytest.mark.parametrize("name", ["random", "fps_xyz", "voxel_random"])
def test_seed_changes_result(scene, name):
    assert not np.array_equal(run(scene, name, 256, seed=0), run(scene, name, 256, seed=1))


def test_padding_when_budget_exceeds_points():
    pts = np.random.default_rng(0).uniform(size=(50, 3)).astype(np.float32)
    for name in ["fps_xyz", "random", "voxel_random", "camera_quota"]:
        idx = sample(name, pts, np.zeros(50, np.int8), np.zeros(3), None, 128)
        assert idx.shape == (128,)
        assert len(np.unique(idx)) == (50 if name != "voxel_random" else len(np.unique(idx)))
    idx = sample("fps_xyz", pts, np.zeros(50, np.int8), np.zeros(3), None, 128)
    assert len(np.unique(idx)) == 50


def test_fps_is_spread_out():
    # FPS on a dense grid must give a near-uniform covering radius
    g = np.linspace(0, 1, 101)
    X, Y = np.meshgrid(g, g)
    P = np.c_[X.ravel(), Y.ravel()].astype(np.float32)
    idx = fps(P, 100, rng=0)
    assert len(np.unique(idx)) == 100
    cover = nearest_dist(P, P[idx]).max()
    rnd = np.random.default_rng(0).choice(len(P), 100, replace=False)
    assert cover < 0.12 < nearest_dist(P, P[rnd]).max()  # ideal ~0.07 for a 10x10 lattice


def test_fps_valid_and_init():
    P = np.random.default_rng(1).uniform(size=(1000, 3)).astype(np.float32)
    valid = P[:, 0] < 0.5
    init = np.flatnonzero(~valid)[:10]
    idx = fps(P, 50, valid=valid, init_idx=init, rng=0)
    assert valid[idx].all() and not np.intersect1d(idx, init).size


def test_fps_features_uses_columns(scene):
    # xyz+rgb FPS differs from xyz-only FPS; cols=slice(0,3) equals fps_xyz
    a = run(scene, "fps_features", 256, seed=0)
    b = run(scene, "fps_features", 256, seed=0, cols=slice(0, 3))
    c = run(scene, "fps_xyz", 256, seed=0)
    assert np.array_equal(b, c) and not np.array_equal(a, b)
    feats = np.random.default_rng(0).normal(size=(len(scene["points"]), 8))
    d = run(scene, "fps_features", 64, features=feats)
    assert d.shape == (64,)


def test_crop(scene):
    crop = ((-0.2, -0.2, -0.01), (0.2, 0.2, 0.2))
    for name in ["fps_xyz", "random", "voxel_random", "camera_quota"]:
        idx = run(scene, name, 512, crop=crop)
        xyz = scene["points"][idx, :3]
        assert np.all((xyz >= crop[0]) & (xyz <= crop[1]))


def test_voxel_one_per_voxel(scene):
    idx = run(scene, "voxel_random", 1024, voxel=0.01)
    keys = np.floor(scene["points"][idx, :3] / 0.01).astype(int)
    assert len(np.unique(keys, axis=0)) == 1024


def test_camera_quota(scene):
    idx = run(scene, "camera_quota", 400, quota={0: 0.3, 1: 0.7})
    assert abs((scene["cam_id"][idx] == 1).sum() - 280) <= 1
    # camera 1 has only 500 points -> leftover goes to camera 0
    idx = run(scene, "camera_quota", 1000, quota={0: 0.1, 1: 0.9})
    assert len(np.unique(idx)) == 1000
    assert (scene["cam_id"][idx] == 1).sum() == 500


def test_mask_fps(scene):
    idx = run(scene, "mask_fps", 1000, frac_global=0.1)
    assert scene["seg_mask"][idx].sum() >= 900


def test_oracle(scene):
    idx = run(scene, "oracle_critical", 512, frac_critical=0.5)
    assert scene["critical"][idx].sum() >= 256
    with pytest.raises(ValueError):
        sample("oracle_critical", scene["points"], scene["cam_id"], scene["ee_pos"], None, 64)


def test_gripper_neighbourhood_excludes_self(scene):
    r = 0.08
    idx = run(scene, "global_plus_gripper", 1000, radius=r, frac_local=0.3)
    near = np.linalg.norm(scene["points"][idx, :3] - scene["ee_pos"], axis=1) <= r
    local_self = (scene["self_mask"][idx] & near).sum()
    assert near.sum() >= 300
    # self points only enter through the global tier, never the local budget
    base = run(scene, "fps_xyz", 1000)
    assert local_self <= max(5, 2 * scene["self_mask"][base].sum())


def test_weighted_constant_equals_fps_coverage(scene):
    P = scene["points"][:, :3]
    w = np.full(len(P), 2.0, np.float32)
    a = weighted_fps(P, w, 300, rng=0)
    b = fps(P, 300, rng=0)
    ca, cb = nearest_dist(P, P[a]).max(), nearest_dist(P, P[b]).max()
    assert abs(ca - cb) / cb < 0.3


def test_weighted_density_scaling():
    # surface: two halves with weights 1 and k -> count ratio ~ k^2
    g = np.linspace(0, 1, 200)
    X, Y = np.meshgrid(g, g)
    P = np.c_[X.ravel(), Y.ravel(), np.zeros(X.size)].astype(np.float32)
    k = 3.0
    w = np.where(P[:, 0] > 0.5, k, 1.0).astype(np.float32)
    idx = weighted_fps(P, w, 400, rng=0)
    ratio = (P[idx, 0] > 0.5).sum() / (P[idx, 0] <= 0.5).sum()
    assert 0.6 * k ** 2 < ratio < 1.4 * k ** 2
    # line: ratio ~ k
    L = np.c_[np.linspace(0, 1, 20000), np.zeros(20000), np.zeros(20000)].astype(np.float32)
    wl = np.where(L[:, 0] > 0.5, k, 1.0).astype(np.float32)
    idx = weighted_fps(L, wl, 200, rng=0)
    ratio = (L[idx, 0] > 0.5).sum() / (L[idx, 0] <= 0.5).sum()
    assert 0.8 * k < ratio < 1.2 * k


def test_linearity(scene):
    P = scene["points"][:, :3]
    lin = knn_linearity(P)
    crit = scene["critical"]
    plane = np.arange(len(P)) < 120 * 120
    assert np.median(lin[crit]) > 0.9 and np.median(lin[plane]) < 0.3


def test_w_max_floor_and_self(scene):
    P = scene["points"][:, :3]
    w = w_max(P, scene["ee_pos"], scene["seg_mask"], eps=0.05, self_mask=scene["self_mask"])
    assert w.min() >= 0.05 and w.max() <= 1.0
    assert np.all(w[scene["seg_mask"]] == 1.0)  # max swamps: every object point is 1


def test_metrics():
    crit = np.array([[0, 0, 0], [1, 0, 0]], np.float32)
    s = np.array([[0, 0, 0.004], [0, 0, 0.006], [5, 5, 5]], np.float32)
    c, f = points_on_target(s, crit, 0.005)
    assert c == 1 and np.isclose(f, 1 / 3)
    assert coverage(crit, s, 0.005) == 0.5
    A = np.random.default_rng(0).normal(size=(500, 3))
    B = np.random.default_rng(1).normal(size=(300, 3))
    brute = np.sqrt(((A[:, None] - B[None]) ** 2).sum(-1)).min(1)
    assert np.allclose(nearest_dist(A, B), brute, atol=1e-4)
    assert np.allclose(nearest_dist(A, B, use_kdtree=False), brute, atol=1e-4)


def test_npz_roundtrip_and_cli(scene, tmp_path):
    from lodsampling import eval_npz
    part = np.where(scene["seg_mask"], 2, 0)
    part[scene["self_mask"]] = 1
    save_cloud(tmp_path / "a.npz", points=scene["points"][:, :3], cam_id=scene["cam_id"],
               cam_names=["scene", "wrist"], ee_pos=scene["ee_pos"], part_id=part,
               part_names=["bg", "robot", "obj"], critical=scene["critical"],
               meta={"task": "unit"}, rgb=(scene["points"][:, 3:] * 255).astype(np.uint8))
    d = load_cloud(tmp_path / "a.npz")
    assert d["meta"]["task"] == "unit" and d["seg_mask"].sum() == scene["seg_mask"].sum()
    out = tmp_path / "out.csv"
    eval_npz.main(["--in", str(tmp_path), "--out", str(out), "--N", "64,128"])
    lines = out.read_text().strip().splitlines()
    assert len(lines) == 1 + len(SAMPLERS) * 2
