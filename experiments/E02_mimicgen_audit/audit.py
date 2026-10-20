"""P2 point-cloud audit for MimicGen Threading / Square (no training).

For selected demos x timesteps (reach / align / insert phases) this script:
  * restores the sim state from the raw MimicGen hdf5,
  * renders RGB, depth and geom segmentation for every camera at several resolutions,
  * back-projects depth with the same K / extrinsic convention as Adapt3R
    (robomimic EnvRobosuite.get_camera_{intrinsic,extrinsic}_matrix),
  * labels every point with a part id derived from MuJoCo geoms (needle, needle tip, ring rim, ...),
  * counts raw points per camera per part, and how many survive Adapt3R's default pipeline
    (uint16-mm depth, 128x128 render -> nearest resize to the 32x32 CLIP-RN50 layer1 grid,
    world-box crop, hand-frame crop), plus a uniform xyz-FPS(512) reference,
  * exports clouds to data/p2_clouds/*.npz with the PRELIM_PLAN.md section 6 schema.

Run through experiments/E02_mimicgen_audit/run.sh (Adapt3R venv, MUJOCO_GL=glx).
"""
import argparse
import json
import os

import h5py
import numpy as np
import torch

import mimicgen  # noqa: F401  (registers MimicGen envs)
import mimicgen.utils.robomimic_utils as RobomimicUtils
import robomimic.utils.file_utils as FileUtils
import mujoco

PROJ = "/mnt/d/scripts/771 project"
CAMS = ("agentview", "robot0_eye_in_hand")
ADAPT3R_RES = 128          # config/task/mimicgen.yaml img_height/img_width
ADAPT3R_FEAT = 32          # CLIP RN50 layer1 output for 128x128 input (stride 4)
NEEDLE_TIP_LEN = 0.02      # needle_tip = last 2 cm of the 12 cm needle shaft

# ---------------------------------------------------------------------------------------------
# Part definitions (geom-name based). part ids: 0 background/table, 1 robot, >=2 object parts.
# ---------------------------------------------------------------------------------------------
PARTS = {
    "threading": ["background", "robot", "needle", "needle_tip", "needle_handle", "ring_rim", "tripod"],
    "square": ["background", "robot", "nut_rim", "nut_handle", "peg_square", "peg_round"],
}
CRITICAL = {
    "threading": {"needle", "needle_tip", "ring_rim"},
    "square": {"nut_rim", "peg_square"},
}


def geom_part(task, name, body):
    """Map a geom (name, body name) to a part name."""
    name = name or ""
    if body.startswith(("robot0_", "gripper0_", "mount0_")) or name.startswith(("robot0_", "gripper0_", "mount0_")):
        return "robot"
    if task == "threading":
        if name.startswith("needle_obj_needle"):
            return "needle"            # split into needle / needle_tip geometrically later
        if name.startswith("needle_obj_handle"):
            return "needle_handle"
        if name.startswith("tripod_obj_ring_"):
            return "ring_rim"
        if name.startswith("tripod_obj_"):
            return "tripod"
    else:
        if name.startswith("SquareNut_g4"):       # SquareNut g0-g3 form the square rim, g4 is the handle
            return "nut_handle"
        if name.startswith("SquareNut_"):
            return "nut_rim"
        if body == "peg1":                         # peg geoms are unnamed; match by body
            return "peg_square"
        if body == "peg2":
            return "peg_round"
    return "background"


def build_geom_table(task, model):
    names = PARTS[task]
    table = np.zeros(model.ngeom, dtype=np.int16)
    for g in range(model.ngeom):
        gname = model.geom_id2name(g) or ""
        bname = model.body_id2name(model.geom_bodyid[g]) or ""
        table[g] = names.index(geom_part(task, gname, bname))
    return table


def real_depth(model, d):
    extent = model.stat.extent
    far = model.vis.map.zfar * extent
    near = model.vis.map.znear * extent
    return near / (1.0 - d * (1.0 - near / far)), far


def intrinsic(model, cam, h, w):
    fovy = model.cam_fovy[model.camera_name2id(cam)]
    f = 0.5 * h / np.tan(fovy * np.pi / 360)
    return np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]])


def extrinsic(sim, cam):
    cid = sim.model.camera_name2id(cam)
    R = np.eye(4)
    R[:3, :3] = sim.data.cam_xmat[cid].reshape(3, 3)
    R[:3, 3] = sim.data.cam_xpos[cid]
    return R @ np.diag([1.0, -1.0, -1.0, 1.0])


def backproject(depth, K, E):
    h, w = depth.shape
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    x = (u - K[0, 2]) * depth / K[0, 0]
    y = (v - K[1, 2]) * depth / K[1, 1]
    pc = np.stack([x, y, depth, np.ones_like(depth)], -1).reshape(-1, 4)
    return (pc @ E.T)[:, :3]


def render_cam(sim, cam, res):
    rgb, d = sim.render(width=res, height=res, camera_name=cam, depth=True)
    seg = sim.render(width=res, height=res, camera_name=cam, segmentation=True)
    # OpenGL images are bottom-up; flip like robomimic EnvRobosuite.get_observation.
    return rgb[::-1].copy(), d[::-1].copy(), seg[::-1].copy()


EDGE_TOL_NB = 0.05     # m: a labelled pixel this far behind its nearest same-label 3x3 neighbour is mislabelled
EDGE_TOL_ISO = 0.10    # m: same test for isolated pixels, against the label's median depth in the image


def clean_edge_labels(part, depth):
    """Relabel object-part pixels (id >= 2) whose depth belongs to the surface behind them as background (0).

    The depth render is multisampled (offsamples=4) but the segmentation render is not, so on the
    silhouette of thin parts some pixels are labelled e.g. 'needle' while their depth is the table
    0.3 m behind; back-projected, they become 'needle' points lying on the table (see
    tmp/e02_label_check/REPORT.md). Adapt3R itself never reads the segmentation, so only labels are
    fixed here; depth and point positions are untouched.
    Returns the cleaned label image and the number of relabelled pixels per part id.
    """
    h, w = part.shape
    out = part.copy()
    pad_p = np.pad(part, 1, constant_values=-1)
    pad_d = np.pad(depth, 1, constant_values=np.inf)
    # nearest depth among the 8 neighbours that carry the same label
    nb_min = np.full((h, w), np.inf)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            p = pad_p[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
            d = pad_d[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
            nb_min = np.where(p == part, np.minimum(nb_min, d), nb_min)
    moved = {}
    for pid in np.unique(part):
        if pid <= 1:   # background, and robot: its links overlap each other at different depths legitimately
            continue
        m = part == pid
        has_nb = np.isfinite(nb_min)
        bad = m & has_nb & (depth > nb_min + EDGE_TOL_NB)
        bad |= m & ~has_nb & (depth > np.median(depth[m]) + EDGE_TOL_ISO)
        if bad.any():
            out[bad] = 0
            moved[int(pid)] = int(bad.sum())
    return out, moved


def needle_tip_mask(sim, pts):
    """Points within NEEDLE_TIP_LEN of the free (non-handle) end of the needle shaft."""
    m = sim.model
    gn = m.geom_name2id("needle_obj_needle")
    gh = m.geom_name2id("needle_obj_handle")
    c = sim.data.geom_xpos[gn]
    R = sim.data.geom_xmat[gn].reshape(3, 3)
    half = m.geom_size[gn]
    ax = int(np.argmax(half))
    axis = R[:, ax]
    hdir = np.sign(np.dot(sim.data.geom_xpos[gh] - c, axis))
    tip = c - hdir * half[ax] * axis
    s = (pts - tip) @ (-hdir * axis)   # distance from the tip going toward the handle
    return (s >= -0.002) & (s <= NEEDLE_TIP_LEN), tip


def task_geometry(task, sim):
    """Return a dict of key positions used for phase labelling."""
    m, d = sim.model, sim.data
    if task == "threading":
        _, tip = needle_tip_mask(sim, np.zeros((1, 3)))
        ring = np.mean([d.geom_xpos[m.geom_name2id(f"tripod_obj_ring_{i}")] for i in range(20)], 0)
        return {"tip": tip, "target": ring, "obj": d.geom_xpos[m.geom_name2id("needle_obj_needle")].copy()}
    nut = d.body_xpos[m.body_name2id("SquareNut_main")].copy()
    peg = d.body_xpos[m.body_name2id("peg1")].copy()
    return {"tip": nut, "target": peg, "obj": nut}


def pick_phases(task, env, states):
    """Pick reach / align / insert timesteps from object-target distances along the demo."""
    sim = env.env.sim
    dist, objz = [], []
    for s in states:
        env.reset_to({"states": s})
        g = task_geometry(task, sim)
        dist.append(np.linalg.norm(g["tip"] - g["target"]))
        objz.append(g["obj"][2])
    dist, objz = np.array(dist), np.array(objz)
    lifted = np.nonzero(objz > objz[0] + 0.02)[0]
    t_lift = int(lifted[0]) if len(lifted) else len(states) // 3
    t_reach = max(0, t_lift // 2)
    t_ins = int(np.argmin(dist))
    after = np.arange(t_lift, t_ins + 1)
    far = after[dist[after] > 0.06]
    t_align = int(far[-1]) if len(far) else (t_lift + t_ins) // 2
    return {"reach": t_reach, "align": t_align, "insert": t_ins}, dist


def adapt3r_effective(depth_m, seg_part, cam_pts_fn, res):
    """Mimic Adapt3R: uint16-mm depth, then nearest resize res->32 (indices floor(i*res/32))."""
    dq = np.floor(depth_m * 1000).astype(np.uint16).astype(np.float32) / 1000.0
    idx = np.floor(np.arange(ADAPT3R_FEAT) * (res / ADAPT3R_FEAT)).astype(int)
    return dq[np.ix_(idx, idx)], seg_part[np.ix_(idx, idx)]


def adapt3r_masks(pts, hand_mat_inv):
    """Default MimicGen crop (point_cloud_base.py:51-52) and hand-frame crop (point_cloud_base.py:60, 158-169)."""
    world = np.all(pts > np.array([-1, -1, 0]), -1) & np.all(pts < np.array([1, 1, 2]), -1)
    ph = pts @ hand_mat_inv[:3, :3].T + hand_mat_inv[:3, 3]
    hand = np.all(ph > np.array([-1, -1, 0]), -1) & np.all(ph < np.array([1, 1, 1]), -1)
    return world, hand


def fps_count(pts, n, seed_idx=0):
    import dgl.geometry as dgl_geo
    t = torch.tensor(pts[None], dtype=torch.float32, device="cuda")
    return dgl_geo.farthest_point_sampler(t, n, seed_idx)[0].cpu().numpy()


def hand_mats(sim):
    from adapt3r.utils.geometry import posRotMat2Mat, quat2mat
    b = sim.data.body("gripper0_eef")
    M = posRotMat2Mat(b.xpos, quat2mat(b.xquat))
    return M, np.linalg.inv(M)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="threading", choices=["threading", "square"])
    ap.add_argument("--demos", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--res", type=int, nargs="+", default=[84, 128, 256])
    ap.add_argument("--out_csv", default=f"{PROJ}/experiments/E02_mimicgen_audit/counts_{{task}}.csv")
    ap.add_argument("--npz_dir", default=f"{PROJ}/data/p2_clouds")
    a = ap.parse_args()
    task = a.task
    h5 = f"{PROJ}/data/mimicgen/core/{task}_d1.hdf5"
    names = PARTS[task]
    crit_ids = np.array([names.index(n) for n in CRITICAL[task]])
    os.makedirs(a.npz_dir, exist_ok=True)
    os.makedirs(os.path.dirname(a.out_csv.format(task=task)), exist_ok=True)

    meta = FileUtils.get_env_metadata_from_dataset(h5)
    env = RobomimicUtils.create_env(env_meta=meta, camera_names=list(CAMS), camera_height=ADAPT3R_RES,
                                    camera_width=ADAPT3R_RES, use_depth_obs=True)
    f = h5py.File(h5, "r")
    rows = []
    for di in a.demos:
        grp = f[f"data/demo_{di}"]
        states = grp["states"][()]
        env.reset()
        env.reset_to({"states": states[0], "model": grp.attrs["model_file"]})
        sim = env.env.sim
        gtab = build_geom_table(task, sim.model)
        phases, dist = pick_phases(task, env, states)
        print(f"demo {di}: len {len(states)} phases {phases} min dist {dist.min():.4f}", flush=True)
        for phase, t in phases.items():
            env.reset_to({"states": states[t]})
            hand_M, hand_Minv = hand_mats(sim)
            ee_pos = sim.data.body("gripper0_eef").xpos.astype(np.float32)
            for res in a.res:
                P, C, PART, RGB = [], [], [], []
                for ci, cam in enumerate(CAMS):
                    rgb, dn, seg = render_cam(sim, cam, res)
                    depth, far = real_depth(sim.model, dn)
                    K, E = intrinsic(sim.model, cam, res, res), extrinsic(sim, cam)
                    part = np.zeros(seg.shape[:2], dtype=np.int16)
                    is_geom = seg[..., 0] == int(mujoco.mjtObj.mjOBJ_GEOM)
                    part[is_geom] = gtab[seg[..., 1][is_geom]]
                    part, moved = clean_edge_labels(part, depth)
                    for pid, k in moved.items():
                        rows.append(dict(task=task, demo=di, phase=phase, t=t, res=res, cam=cam, stage="relabeled_edge",
                                         part=names[pid], n=k, n_crop=0))
                    valid = (depth < 0.99 * far).reshape(-1)
                    pts = backproject(depth, K, E)
                    pflat = part.reshape(-1).copy()
                    if task == "threading":
                        tipm, _ = needle_tip_mask(sim, pts)
                        pflat[(pflat == names.index("needle")) & tipm] = names.index("needle_tip")
                    world, hand = adapt3r_masks(pts, hand_Minv)
                    for pid, pname in enumerate(names):
                        sel = valid & (pflat == pid)
                        rows.append(dict(task=task, demo=di, phase=phase, t=t, res=res, cam=cam, stage="raw",
                                         part=pname, n=int(sel.sum()), n_crop=int((sel & world & hand).sum())))
                    P.append(pts[valid]); C.append(np.full(valid.sum(), ci, np.int8))
                    PART.append(pflat[valid]); RGB.append(rgb.reshape(-1, 3)[valid])

                    if res == ADAPT3R_RES:
                        # Adapt3R-effective cloud for this camera (32x32 grid of the 128 render)
                        dq, pq = adapt3r_effective(depth, pflat.reshape(res, res), None, res)
                        Kq = intrinsic(sim.model, cam, res, res)
                        idx = np.floor(np.arange(ADAPT3R_FEAT) * (res / ADAPT3R_FEAT)).astype(int)
                        uu, vv = np.meshgrid(idx, idx)
                        x = (uu - Kq[0, 2]) * dq / Kq[0, 0]
                        y = (vv - Kq[1, 2]) * dq / Kq[1, 1]
                        cam_h = np.stack([x, y, dq, np.ones_like(dq)], -1).reshape(-1, 4)
                        pq_pts32 = (cam_h @ E.T)[:, :3]
                        # depth2fgpcd_batch allocates fp16 (point_cloud_utils.py:35) and
                        # batch_transform_point_cloud casts the extrinsic to fp16 (point_cloud_utils.py:90)
                        pq_pts = (cam_h.astype(np.float16).astype(np.float32)
                                  @ E.astype(np.float16).astype(np.float32).T)[:, :3]
                        pq_pts = pq_pts.astype(np.float16).astype(np.float32)
                        pqf = pq.reshape(-1)
                        fin = np.isfinite(pq_pts).all(-1) & (dq.reshape(-1) > 0)
                        err = np.linalg.norm(pq_pts - pq_pts32, axis=-1)[fin]
                        rows.append(dict(task=task, demo=di, phase=phase, t=t, res=res, cam=cam,
                                         stage="fp16_err_mm", part="all", n=round(float(np.median(err)) * 1000, 3),
                                         n_crop=round(float(np.max(err)) * 1000, 3)))
                        w2, h2 = adapt3r_masks(pq_pts, hand_Minv)
                        keep = w2 & h2
                        for pid, pname in enumerate(names):
                            sel = pqf == pid
                            rows.append(dict(task=task, demo=di, phase=phase, t=t, res=res, cam=cam,
                                             stage="adapt3r_grid32", part=pname, n=int(sel.sum()),
                                             n_crop=int((sel & keep).sum())))
                        if ci == 0:
                            eff_P, eff_C, eff_PART, eff_keep = [], [], [], []
                        eff_P.append(pq_pts); eff_C.append(np.full(len(pq_pts), ci, np.int8))
                        eff_PART.append(pqf); eff_keep.append(keep)

                pts = np.concatenate(P).astype(np.float32)
                partv = np.concatenate(PART).astype(np.int16)
                base_meta = dict(task=f"{task}_d1", demo=int(di), t=int(t), phase=phase, render_res=int(res),
                                 cropped=False, depth="float_zbuffer_linearized", frame="world",
                                 critical_def=sorted(CRITICAL[task]), needle_tip_len_m=NEEDLE_TIP_LEN)
                np.savez_compressed(
                    f"{a.npz_dir}/{task}_d{di}_t{t:03d}_{phase}_r{res}.npz",
                    points=pts, rgb=np.concatenate(RGB).astype(np.uint8), cam_id=np.concatenate(C),
                    cam_names=np.array(CAMS), ee_pos=ee_pos, part_id=partv, part_names=np.array(names),
                    critical=np.isin(partv, crit_ids), meta=json.dumps(base_meta))

                if res == ADAPT3R_RES:
                    ep = np.concatenate(eff_P).astype(np.float32)
                    epart = np.concatenate(eff_PART).astype(np.int16)
                    ekeep = np.concatenate(eff_keep)
                    # uniform xyz-FPS(512) on the cropped Adapt3R-effective cloud, as a reference count
                    kept = np.nonzero(ekeep)[0]
                    sel = kept[fps_count(ep[kept], min(512, len(kept)))]
                    for pid, pname in enumerate(names):
                        rows.append(dict(task=task, demo=di, phase=phase, t=t, res=res, cam="all",
                                         stage="adapt3r_grid32_xyzfps512", part=pname,
                                         n=int((epart[kept] == pid).sum()), n_crop=int((epart[sel] == pid).sum())))
                    m2 = dict(base_meta, cropped=True, depth="uint16_mm", grid="32x32 nearest of 128 (Adapt3R CLIP RN50 layer1)",
                              crop="world (-1,-1,0)-(1,1,2) & hand-frame (-1,-1,0)-(1,1,1)")
                    np.savez_compressed(
                        f"{a.npz_dir}/{task}_d{di}_t{t:03d}_{phase}_adapt3r.npz",
                        points=ep[kept], cam_id=np.concatenate(eff_C)[kept], cam_names=np.array(CAMS),
                        ee_pos=ee_pos, part_id=epart[kept], part_names=np.array(names),
                        critical=np.isin(epart[kept], crit_ids), meta=json.dumps(m2))
            print(f"  {phase} t={t} done", flush=True)

    import csv
    out = a.out_csv.format(task=task)
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("wrote", out, len(rows))


if __name__ == "__main__":
    main()
