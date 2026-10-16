import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))


def make_scene(seed=0):
    """Plane (table, cam 0) + box surface (cam 0) + thin helix-ish curve (cam 1).
    Returns points (M, 3+3 rgb), cam_id, ee_pos, seg_mask, critical, self_mask."""
    rng = np.random.default_rng(seed)
    g = np.linspace(-0.3, 0.3, 120)
    X, Y = np.meshgrid(g, g)
    plane = np.c_[X.ravel(), Y.ravel(), np.zeros(X.size)]
    # box top + one side
    b = np.linspace(0, 0.1, 40)
    BX, BY = np.meshgrid(b, b)
    top = np.c_[BX.ravel() + 0.1, BY.ravel() + 0.1, np.full(BX.size, 0.1)]
    side = np.c_[BX.ravel() + 0.1, np.full(BX.size, 0.1), BY.ravel()]
    box = np.r_[top, side]
    # thin curve: 15 cm arc at 5 cm height, 0.5 mm spacing
    t = np.linspace(0, 1, 300)
    curve = np.c_[-0.1 + 0.15 * t, -0.05 + 0.03 * np.sin(4 * t), 0.05 + 0.0 * t]
    # gripper "self" points
    grip = np.c_[rng.uniform(-0.01, 0.01, (200, 2)) + [0.0, -0.02], rng.uniform(0.08, 0.1, 200)]
    xyz = np.r_[plane, box, curve, grip].astype(np.float32)
    rgb = rng.uniform(0, 1, (len(xyz), 3)).astype(np.float32)
    cam = np.r_[np.zeros(len(plane) + len(box)), np.ones(len(curve) + len(grip))].astype(np.int8)
    n0, n1, n2 = len(plane), len(plane) + len(box), len(plane) + len(box) + len(curve)
    seg = np.zeros(len(xyz), bool)
    seg[n0:n2] = True
    crit = np.zeros(len(xyz), bool)
    crit[n1:n2] = True
    self_mask = np.zeros(len(xyz), bool)
    self_mask[n2:] = True
    ee = np.array([0.0, -0.02, 0.07], np.float32)
    return dict(points=np.c_[xyz, rgb], cam_id=cam, ee_pos=ee, seg_mask=seg,
                critical=crit, self_mask=self_mask)


@pytest.fixture(scope="session")
def scene():
    return make_scene()
