import numpy as np

from lodsampling.baselines import dp3_adapt3r_fps, idp3_voxel_uniform, in_box, voxel_first
from lodsampling.degrade import degrade_points, local_thickness, scurve_keep


def test_dp3_zeroes_out_of_box_and_wastes_at_most_one(scene):
    xyz = scene["points"][:, :3].copy()
    xyz[:500] += np.array([0, 0, -5.0], np.float32)          # 500 points below the box
    box = ((-1, -1, -1), (1, 1, 1))
    idx, wasted = dp3_adapt3r_fps(xyz, 256, box=box)
    assert idx.shape == (256,) and idx[0] == 0                 # dgl start index 0
    assert wasted[0]                                           # index 0 is out of the box -> origin
    assert wasted.sum() == 1                                   # all zeroed points coincide: picked once
    assert np.array_equal(wasted, ~in_box(xyz[idx], box))


def test_dp3_all_in_box_equals_fps_from_zero(scene):
    from lodsampling.fps import fps
    xyz = scene["points"][:, :3]
    idx, wasted = dp3_adapt3r_fps(xyz, 128, box=((-1, -1, -1), (1, 1, 1)))
    assert not wasted.any()
    assert np.array_equal(idx, fps(xyz, 128, start=0))


def test_voxel_first_keeps_first_occurrence():
    xyz = np.array([[0.001, 0, 0], [0.002, 0, 0], [0.006, 0, 0], [-0.001, 0, 0]], np.float32)
    rep = voxel_first(xyz, 0.005)
    assert sorted(rep.tolist()) == [0, 2, 3]                  # floor keys: 0, 0, 1, -1


def test_idp3_with_replacement_and_padding():
    rng = np.random.default_rng(0)
    xyz = rng.uniform(0, 0.2, (5000, 3)).astype(np.float32)
    idx = idp3_voxel_uniform(xyz, 4096, seed=1)
    assert idx.shape == (4096,) and idx.min() >= 0
    assert len(np.unique(idx)) < 4096                          # replace=True gives repeats
    assert set(idx.tolist()) <= set(voxel_first(xyz).tolist())
    small = idp3_voxel_uniform(xyz[:100], 256, seed=1)
    assert (small == -1).sum() == 256 - len(voxel_first(xyz[:100]))


def test_local_thickness_strip_widths():
    img = np.zeros((60, 80), bool)
    img[10:13, 5:70] = True      # 3 px strip
    img[30:37, 5:70] = True      # 7 px strip
    img[45:46, 5:70] = True      # 1 px line
    th = local_thickness(img)
    assert np.allclose(th[11, 10:60], 3) and np.allclose(th[10, 10:60], 3)
    assert np.allclose(th[33, 10:60], 7) and np.allclose(th[30, 10:60], 7)
    assert np.allclose(th[45, 10:60], 1)
    assert th[0, 0] == 0
    blob = np.zeros((80, 80), bool)
    blob[10:70, 10:70] = True
    th = local_thickness(blob)
    assert np.allclose(th[10:70, 14:66], 15.0) and np.allclose(th[40, 10:70], 15.0)   # wide -> cap (corners lower)


def test_scurve_and_degrade():
    assert scurve_keep(5.8855) == 0.5 or abs(scurve_keep(5.8855) - 0.5) < 1e-3
    assert scurve_keep(2) < 0.02 and scurve_keep(10) > 0.98
    pts = np.zeros((1000, 3), np.float32)
    bg = np.ones((1000, 3), np.float32)
    aff = np.zeros(1000, bool)
    aff[:500] = True
    pk = np.full(1000, 0.3)
    out, lost = degrade_points(pts, aff, pk, bg, rng=0)
    assert not lost[500:].any() and 0.6 < lost[:500].mean() < 0.8
    assert np.all(out[lost] == 1) and np.all(out[~lost] == 0)
    out_t, lost_t = degrade_points(pts, aff, pk, bg, mode="threshold")
    assert np.array_equal(lost_t, aff)
