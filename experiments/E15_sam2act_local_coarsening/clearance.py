"""Gate 2: per-side clearance of insert peg (ring hole vs pillar) and sort shape
(shape footprint vs sorter hole), measured from the simulator meshes.

Writes experiments/E15_sam2act_local_coarsening/clearance.json.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from pyrep.objects.dummy import Dummy
from pyrep.objects.shape import Shape
from rlbench.action_modes.action_mode import MoveArmThenGripper
from rlbench.action_modes.arm_action_modes import JointVelocity
from rlbench.action_modes.gripper_action_modes import Discrete
from rlbench.backend.utils import task_file_to_task_class
from rlbench.environment import Environment
from rlbench.observation_config import ObservationConfig
from scipy.spatial.transform import Rotation


def world_verts(shape):
    v, _, _ = shape.get_mesh_data()  # vertices in the shape frame
    p = shape.get_pose()
    return Rotation.from_quat(p[3:]).apply(v) + np.asarray(p[:3]), v


def local_in(frame_obj, pts):
    p = frame_obj.get_pose()
    return Rotation.from_quat(p[3:]).inv().apply(pts - np.asarray(p[:3]))


def square_inner_half(vxy):
    """Inner half-width of a square ring (vertices in the ring's xy plane)."""
    c = (vxy.max(0) + vxy.min(0)) / 2
    d = np.abs(vxy - c)
    return float(np.max(d, axis=1).min()), c


def insert_peg(env):
    task = env.get_task(task_file_to_task_class("insert_onto_square_peg"))
    task.reset()
    ring = Shape("square_ring")
    rw, _ = world_verts(ring)
    rl = local_in(ring, rw)
    out = {"ring_bbox_local": list(map(float, ring.get_bounding_box()))}
    # hole axis = the local axis with the smallest extent (ring thickness)
    ext = rl.max(0) - rl.min(0)
    ax = int(np.argmin(ext))
    plane = [i for i in range(3) if i != ax]
    # the ring is a compound of cuboids (8 vertices each): inner half = outer half - bar width
    _, vloc = world_verts(ring)
    cub = vloc.reshape(-1, 8, 3)
    widths = [float(np.min((c.max(0) - c.min(0))[plane])) for c in cub]
    outer_half = float((ext[plane]).max() / 2)
    inner_half = outer_half - max(widths)
    out["ring_n_cuboids"] = len(cub)
    out["ring_bar_widths_mm"] = [1000 * w for w in widths]
    out.update(ring_extent_m=ext.tolist(), ring_axis=ax, ring_inner_half_mm=1000 * inner_half,
               ring_outer_half_mm=1000 * outer_half)
    pillars = []
    for i in range(3):
        p = Shape("pillar%d" % i)
        pw, _ = world_verts(p)
        top = pw[:, 2].max()
        # cross-section of the top 5 cm, in the pillar frame
        pl = local_in(p, pw[pw[:, 2] > top - 0.05])
        half = (pl.max(0) - pl.min(0)) / 2
        full = local_in(p, pw)
        pillars.append({"top_z": float(top), "height_m": float(pw[:, 2].max() - pw[:, 2].min()),
                        "top_half_xy_mm": (1000 * half[:2]).tolist(),
                        "bbox_local": list(map(float, p.get_bounding_box())),
                        "full_extent_m": (full.max(0) - full.min(0)).tolist()})
    out["pillars"] = pillars
    ph = max(pillars[0]["top_half_xy_mm"])
    out["per_side_clearance_mm"] = out["ring_inner_half_mm"] - ph
    a, b = out["ring_inner_half_mm"], ph
    # max ring yaw misalignment for a square peg in a square hole: b (cos t + sin t) <= a
    if a >= b * np.sqrt(2):
        out["max_yaw_deg"] = 45.0
    else:
        t = np.arcsin(a / (b * np.sqrt(2))) - np.pi / 4
        out["max_yaw_deg"] = float(np.degrees(t))
    return out


def hole_extent(top, drop, step=0.0005, half=0.03):
    """Free extent of the sorter's (collision) top plate around a drop point.
    shape_sorter_top is a compound of cuboids (8 vertices each); each is projected onto
    the plate plane and rasterised; the hole is the free run through the drop point."""
    from matplotlib.path import Path
    from scipy.spatial import ConvexHull
    _, v = world_verts(top)
    ext = v.max(0) - v.min(0)
    ax = int(np.argmin(ext))
    plane = [i for i in range(3) if i != ax]
    d = local_in(top, np.asarray(drop.get_position())[None])[0][plane]
    g = np.arange(-half, half + 1e-9, step)
    X, Y = np.meshgrid(g, g, indexing="ij")
    P = np.stack([X.ravel(), Y.ravel()], 1) + d
    solid = np.zeros(len(P), bool)
    for c in v.reshape(-1, 8, 3):
        q = c[:, plane]
        hull = q[ConvexHull(q).vertices]
        solid |= Path(hull).contains_points(P, radius=1e-6)
    S = solid.reshape(X.shape)
    m = len(g) // 2
    if S[m, m]:
        return {"error": "drop point inside solid"}

    def run(line):
        l = m
        while l > 0 and not line[l - 1]:
            l -= 1
        r = m
        while r < len(line) - 1 and not line[r + 1]:
            r += 1
        return float(g[r] - g[l] + step), bool(l == 0 or r == len(line) - 1)
    hx, ox = run(S[:, m])
    hy, oy = run(S[m, :])
    # largest inscribed square centred at the drop point (free-space distance)
    free = ~S
    rr = np.max(np.abs(np.stack([X, Y])), axis=0)
    r_sq = float(rr[S].min()) if S.any() else float("nan")
    rc = np.hypot(X, Y)
    r_c = float(rc[S].min()) if S.any() else float("nan")
    return {"hole_u_mm": 1000 * hx, "hole_v_mm": 1000 * hy, "open_edge": ox or oy,
            "inscribed_square_half_mm": 1000 * r_sq, "inscribed_circle_r_mm": 1000 * r_c,
            "n_cuboids": int(len(v) // 8)}


def sort_shape(env):
    task = env.get_task(task_file_to_task_class("place_shape_in_shape_sorter"))
    task.reset()
    sorter = Shape("shape_sorter")
    out = {}
    for n in ["cube", "cylinder", "triangular_prism", "star", "moon"]:
        s = Shape(n)
        sw, sl = world_verts(s)
        ext = sl.max(0) - sl.min(0)
        h = hole_extent(Shape("shape_sorter_top"), Dummy("%s_drop_point" % n))
        rec = {"shape_extent_local_mm": (1000 * ext).tolist(), "shape_n_cuboids": int(len(sl) // 8), "hole": h}
        if "hole_u_mm" in h:
            # per side along the plate axes, vs the shape's two largest extents (approx.:
            # assumes the shape is aligned with the hole; the exact cross-section differs for star / moon)
            w = sorted(1000 * ext)[-2:]
            rec["per_side_clearance_mm_approx"] = [(h["hole_u_mm"] - w[1]) / 2, (h["hole_v_mm"] - w[0]) / 2,
                                                   (h["hole_u_mm"] - w[0]) / 2, (h["hole_v_mm"] - w[1]) / 2]
        out[n] = rec
    return out


def main():
    oc = ObservationConfig()
    oc.set_all(False)
    env = Environment(MoveArmThenGripper(JointVelocity(), Discrete()), obs_config=oc, headless=True)
    env.launch()
    res = {"insert_onto_square_peg": insert_peg(env), "place_shape_in_shape_sorter": sort_shape(env)}
    env.shutdown()
    with open(os.path.join(HERE, "clearance.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
