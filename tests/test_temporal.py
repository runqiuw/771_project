import numpy as np

from lodsampling import sample
from lodsampling.temporal import carry, decayed_memory


def run(scene, name, N, **kw):
    kw.setdefault("self_mask", scene["self_mask"])
    return sample(name, scene["points"], scene["cam_id"], scene["ee_pos"], scene["seg_mask"], N, **kw)


def test_anchor_balls_default_is_gripper_ball(scene):
    a = run(scene, "anchor_balls", 512, seed=2)
    b = run(scene, "global_plus_gripper", 512, seed=2, frac_local=0.5)
    assert np.array_equal(a, b)


def test_anchor_balls_local_quota_follows_anchor(scene):
    xyz = scene["points"][:, :3]
    crit_c = xyz[scene["critical"]].mean(0)
    r, N = 0.08, 400
    idx = run(scene, "anchor_balls", N, anchors=crit_c, radius=r, frac_local=0.5)
    near = np.linalg.norm(xyz[idx] - crit_c, axis=1) <= r
    assert near.sum() >= N // 2
    # moving the anchor far from the curve leaves the curve to the global quota only
    far = run(scene, "anchor_balls", N, anchors=[0.25, 0.25, 0.0], radius=r, frac_local=0.5)
    assert scene["critical"][idx].sum() > 2 * scene["critical"][far].sum()


def test_anchor_balls_union_of_anchors(scene):
    xyz = scene["points"][:, :3]
    A = np.array([[-0.25, -0.25, 0.0], [0.25, 0.25, 0.0]], np.float32)
    r = 0.04
    idx = run(scene, "anchor_balls", 200, anchors=A, radius=r, frac_local=0.5)
    for a in A:
        assert (np.linalg.norm(xyz[idx] - a, axis=1) <= r).sum() >= 30


def test_carry_rigid_motion():
    rng = np.random.default_rng(0)
    P = rng.normal(size=(50, 3)).astype(np.float32)
    th = 0.7
    R = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
    T0 = np.eye(4); T0[:3, 3] = [0.1, 0.2, 0.3]
    T1 = np.eye(4); T1[:3, :3] = R; T1[:3, 3] = [-0.4, 0.0, 1.0]
    assert np.allclose(carry(P, T0, T0), P, atol=1e-6)
    # a point rigidly attached to the body keeps its body-frame coordinates
    body = (P - T0[:3, 3])
    assert np.allclose(carry(P, T0, T1), body @ R.T + T1[:3, 3], atol=1e-5)
    assert np.allclose(carry(carry(P, T0, T1), T1, T0), P, atol=1e-5)


def test_decayed_memory():
    P = np.zeros((10000, 3), np.float32)
    pts, age = decayed_memory([(P, 0)], tau=4.0, rng=0)
    assert len(pts) == 10000 and np.all(age == 0)
    pts, age = decayed_memory([(P, 4), (P[:100], 400)], tau=4.0, rng=0, min_keep=1e-3)
    assert abs(len(pts) / 10000 - np.exp(-1)) < 0.02 and np.all(age == 4)
    pts, _ = decayed_memory([], tau=4.0)
    assert pts.shape == (0, 3)
