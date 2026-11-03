"""Gate 2 (sort shape): hole sizes from the sorter's visual mesh (shape_sorter_visual,
the top plate with the holes), vs the shapes' footprints.

Rasterises the plate's triangles in the plate plane (0.25 mm grid), saves an image
(figs/sorter_plate.png) with drop points marked, and measures for each hole the
free run through the drop point along the plate axes and the inscribed square /
circle. Each shape's footprint is rasterised the same way (its mesh projected
along the sorter's vertical axis at its spawn pose), giving its extents.
Writes clearance_sorter.json.
"""
import json
import os

import numpy as np
from matplotlib.path import Path
from pyrep.objects.dummy import Dummy
from pyrep.objects.shape import Shape
from rlbench.action_modes.action_mode import MoveArmThenGripper
from rlbench.action_modes.arm_action_modes import JointVelocity
from rlbench.action_modes.gripper_action_modes import Discrete
from rlbench.backend.utils import task_file_to_task_class
from rlbench.environment import Environment
from rlbench.observation_config import ObservationConfig
from scipy.spatial.transform import Rotation

HERE = os.path.dirname(os.path.abspath(__file__))
NAMES = ["cube", "cylinder", "triangular_prism", "star", "moon"]
STEP = 0.00025


def tris_world(s):
    v, idx, _ = s.get_mesh_data()
    p = s.get_pose()
    w = Rotation.from_quat(p[3:]).apply(v) + np.asarray(p[:3])
    return w[np.asarray(idx).reshape(-1, 3)]


def raster(tri2d, origin, n):
    g = origin[None] + STEP * np.stack(np.meshgrid(np.arange(n[0]), np.arange(n[1]), indexing="ij"), -1).reshape(-1, 2)
    solid = np.zeros(len(g), bool)
    for t in tri2d:
        lo, hi = t.min(0), t.max(0)
        m = (g[:, 0] >= lo[0]) & (g[:, 0] <= hi[0]) & (g[:, 1] >= lo[1]) & (g[:, 1] <= hi[1])
        if m.any():
            solid[np.where(m)[0][Path(t).contains_points(g[m], radius=1e-7)]] = True
    return solid.reshape(n), g.reshape(n[0], n[1], 2)


def main():
    oc = ObservationConfig()
    oc.set_all(False)
    env = Environment(MoveArmThenGripper(JointVelocity(), Discrete()), obs_config=oc, headless=True)
    env.launch()
    t = env.get_task(task_file_to_task_class("place_shape_in_shape_sorter"))
    t.reset()
    vis = Shape("shape_sorter_visual")
    T = tris_world(vis)
    R = Rotation.from_quat(vis.get_pose()[3:]).as_matrix()
    ext = np.ptp(Rotation.from_quat(vis.get_pose()[3:]).inv().apply(T.reshape(-1, 3)), axis=0)
    ax = int(np.argmin(ext))  # plate normal (local)
    U, V = [R[:, i] for i in range(3) if i != ax]
    N = R[:, ax]
    proj = lambda P: np.stack([P @ U, P @ V], -1)
    # keep only triangles of the outer (top) face: the face farthest along the up-pointing normal
    up = N if N[2] > 0 else -N
    h = T @ up
    top = h.max()
    keep = (h > top - 0.003).all(1)
    t2 = proj(T[keep])
    lo, hi = t2.reshape(-1, 2).min(0), t2.reshape(-1, 2).max(0)
    n = np.ceil((hi - lo) / STEP).astype(int) + 1
    S, G = raster(t2, lo, n)
    out = {"plate_extent_mm": (1000 * ext).tolist(), "n_top_tris": int(keep.sum()), "holes": {}}
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axp = plt.subplots(figsize=(7, 7))
    axp.imshow(S.T, origin="lower", extent=[lo[0], hi[0], lo[1], hi[1]], cmap="gray_r")
    for name in NAMES:
        d = proj(np.asarray(Dummy("%s_drop_point" % name).get_position())[None])[0]
        i, j = np.round((d - lo) / STEP).astype(int)
        rec = {"drop_uv_mm": (1000 * d).tolist()}
        if not (0 <= i < n[0] and 0 <= j < n[1]) or S[i, j]:
            rec["error"] = "drop point not over a hole"
        else:
            def run(line, c):
                l = c
                while l > 0 and not line[l - 1]:
                    l -= 1
                r = c
                while r < len(line) - 1 and not line[r + 1]:
                    r += 1
                return 1000 * STEP * (r - l + 1)
            rec["hole_u_mm"], rec["hole_v_mm"] = run(S[:, j], i), run(S[i, :], j)
            dd = G - d
            rec["inscribed_circle_r_mm"] = 1000 * float(np.hypot(dd[..., 0], dd[..., 1])[S].min())
            rec["inscribed_square_half_mm"] = 1000 * float(np.abs(dd).max(-1)[S].min())
        # shape footprint along the sorter's normal
        st = proj(tris_world(Shape(name)))
        flo, fhi = st.reshape(-1, 2).min(0), st.reshape(-1, 2).max(0)
        rec["shape_footprint_uv_mm"] = (1000 * (fhi - flo)).tolist()
        rec["shape_height_mm"] = float(1000 * np.ptp(tris_world(Shape(name)).reshape(-1, 3) @ up))
        if "hole_u_mm" in rec:
            fu, fv = sorted(rec["shape_footprint_uv_mm"])
            hu, hv = sorted([rec["hole_u_mm"], rec["hole_v_mm"]])
            rec["per_side_clearance_mm_bbox"] = [(hu - fu) / 2, (hv - fv) / 2]
        out["holes"][name] = rec
        axp.plot(*d, "r+")
        axp.annotate(name, d, color="r", fontsize=8)
    os.makedirs(os.path.join(HERE, "figs"), exist_ok=True)
    fig.savefig(os.path.join(HERE, "figs", "sorter_plate.png"), dpi=120)
    env.shutdown()
    json.dump(out, open(os.path.join(HERE, "clearance_sorter.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
