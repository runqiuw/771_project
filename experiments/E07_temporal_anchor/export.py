"""E07 export: consecutive-frame clouds over the reach -> align -> insert window (no training).

Reuses E02's rendering, back-projection, part labelling (incl. the 2026-10-19 clean_edge_labels fix)
and Adapt3R-input emulation, but exports every `--stride`-th frame from the E02 `reach` timestep to
the closest-approach timestep, for a few demos per task. Per demo it also writes a trajectory file
with the end-effector pose and per-part object poses for EVERY frame, so the evaluation can place
anchors k steps ahead and transform cached points between frames.

Outputs (runs/E07_temporal_anchor/clouds/, PRELIM_PLAN section 6 schema + extra keys):
  {task}_d{demo}_t{t:03d}_r128.npz     full 128 px cloud, both cameras, uncropped, world frame
  {task}_d{demo}_t{t:03d}_adapt3r.npz  Adapt3R encoder input (32x32 grid, uint16 mm, fp16, world+hand crop)
  {task}_d{demo}_traj.npz              ee_pos (T,3), ee_mat (T,4,4), part_pose (T,P,4,4), tip_target_dist (T,),
                                       phase times, per-frame phase label
Extra keys in the cloud files: ee_mat (4,4), part_pose (P,4,4) (pose of the rigid body each part belongs to;
identity for background, the EE for the robot).

Run through experiments/E02_mimicgen_audit/run.sh (Adapt3R venv, MUJOCO_GL=glx).
"""
import argparse
import json
import os
import sys
import time

import h5py
import numpy as np

PROJ = "/mnt/d/scripts/771 project"
sys.path.insert(0, f"{PROJ}/experiments/E02_mimicgen_audit")
import audit as A  # noqa: E402  (E02 helpers: rendering, labels, Adapt3R emulation)
import mujoco  # noqa: E402
import mimicgen.utils.robomimic_utils as RobomimicUtils  # noqa: E402
import robomimic.utils.file_utils as FileUtils  # noqa: E402

RES = A.ADAPT3R_RES
INSERT_DIST = {"threading": 0.02, "square": 0.03}   # tip-target distance below which a frame is 'insert'


def set_state(sim, s):
    """Same as robomimic EnvRobosuite.reset_to({'states': s}) without rendering the observation."""
    sim.set_state_from_flattened(s)
    sim.forward()


def pose(xpos, xmat):
    M = np.eye(4)
    M[:3, :3] = np.asarray(xmat).reshape(3, 3)
    M[:3, 3] = xpos
    return M


def part_poses(task, sim, names, ee_M):
    """4x4 world pose of the rigid body each part belongs to."""
    m, d = sim.model, sim.data
    if task == "threading":
        g_needle = m.geom_name2id("needle_obj_needle")
        g_ring = m.geom_name2id("tripod_obj_ring_0")
        src = {"needle": g_needle, "needle_tip": g_needle, "needle_handle": g_needle,
               "ring_rim": g_ring, "tripod": g_ring}
        get = lambda g: pose(d.geom_xpos[g], d.geom_xmat[g])
    else:
        b = {n: m.body_name2id(n) for n in ("SquareNut_main", "peg1", "peg2")}
        src = {"nut_rim": b["SquareNut_main"], "nut_handle": b["SquareNut_main"],
               "peg_square": b["peg1"], "peg_round": b["peg2"]}
        get = lambda i: pose(d.body_xpos[i], d.body_xmat[i])
    out = np.tile(np.eye(4), (len(names), 1, 1))
    for i, n in enumerate(names):
        if n == "robot":
            out[i] = ee_M
        elif n in src:
            out[i] = get(src[n])
    return out


def trajectory(task, sim, states, names):
    """EE pose, part poses and tip-target distance for every frame, plus E02-style phase times."""
    T = len(states)
    ee_M = np.zeros((T, 4, 4)); pp = np.zeros((T, len(names), 4, 4))
    dist = np.zeros(T); objz = np.zeros(T)
    for t, s in enumerate(states):
        set_state(sim, s)
        M, _ = A.hand_mats(sim)
        ee_M[t] = M
        pp[t] = part_poses(task, sim, names, M)
        g = A.task_geometry(task, sim)
        dist[t] = np.linalg.norm(g["tip"] - g["target"])
        objz[t] = g["obj"][2]
    # identical rules to audit.pick_phases
    lifted = np.nonzero(objz > objz[0] + 0.02)[0]
    t_lift = int(lifted[0]) if len(lifted) else T // 3
    t_reach = max(0, t_lift // 2)
    t_ins = int(np.argmin(dist))
    after = np.arange(t_lift, t_ins + 1)
    far = after[dist[after] > 0.06]
    t_align = int(far[-1]) if len(far) else (t_lift + t_ins) // 2
    # per-frame phase label inside the window [t_reach, t_ins]
    phase = np.array(["out"] * T, dtype=object)
    for t in range(t_reach, t_ins + 1):
        if t < t_lift:
            phase[t] = "reach"
        elif t <= t_align:
            phase[t] = "transport"
        elif dist[t] > INSERT_DIST[task]:
            phase[t] = "align"
        else:
            phase[t] = "insert"
    times = dict(t_reach=t_reach, t_lift=t_lift, t_align=t_align, t_ins=t_ins, T=T)
    return ee_M, pp, dist, phase.astype(str), times


def render_frame(task, sim, gtab, names, crit_ids, hand_Minv):
    """Full 128 px cloud (both cameras) and the Adapt3R-input cloud for the current sim state."""
    P, C, PART, RGB, relabeled = [], [], [], [], 0
    eff_P, eff_C, eff_PART, eff_keep = [], [], [], []
    for ci, cam in enumerate(A.CAMS):
        rgb, dn, seg = A.render_cam(sim, cam, RES)
        depth, far = A.real_depth(sim.model, dn)
        K, E = A.intrinsic(sim.model, cam, RES, RES), A.extrinsic(sim, cam)
        part = np.zeros(seg.shape[:2], dtype=np.int16)
        is_geom = seg[..., 0] == int(mujoco.mjtObj.mjOBJ_GEOM)
        part[is_geom] = gtab[seg[..., 1][is_geom]]
        part, moved = A.clean_edge_labels(part, depth)
        relabeled += sum(moved.values())
        valid = (depth < 0.99 * far).reshape(-1)
        pts = A.backproject(depth, K, E)
        pflat = part.reshape(-1).copy()
        if task == "threading":
            tipm, _ = A.needle_tip_mask(sim, pts)
            pflat[(pflat == names.index("needle")) & tipm] = names.index("needle_tip")
        P.append(pts[valid]); C.append(np.full(valid.sum(), ci, np.int8))
        PART.append(pflat[valid]); RGB.append(rgb.reshape(-1, 3)[valid])

        # Adapt3R encoder input for this camera (same emulation as audit.py)
        dq, pq = A.adapt3r_effective(depth, pflat.reshape(RES, RES), None, RES)
        idx = np.floor(np.arange(A.ADAPT3R_FEAT) * (RES / A.ADAPT3R_FEAT)).astype(int)
        uu, vv = np.meshgrid(idx, idx)
        x = (uu - K[0, 2]) * dq / K[0, 0]
        y = (vv - K[1, 2]) * dq / K[1, 1]
        cam_h = np.stack([x, y, dq, np.ones_like(dq)], -1).reshape(-1, 4)
        pq_pts = (cam_h.astype(np.float16).astype(np.float32)
                  @ E.astype(np.float16).astype(np.float32).T)[:, :3]
        pq_pts = pq_pts.astype(np.float16).astype(np.float32)
        w2, h2 = A.adapt3r_masks(pq_pts, hand_Minv)
        eff_P.append(pq_pts); eff_C.append(np.full(len(pq_pts), ci, np.int8))
        eff_PART.append(pq.reshape(-1)); eff_keep.append(w2 & h2)
    full = dict(points=np.concatenate(P).astype(np.float32), rgb=np.concatenate(RGB).astype(np.uint8),
                cam_id=np.concatenate(C), part_id=np.concatenate(PART).astype(np.int16))
    full["critical"] = np.isin(full["part_id"], crit_ids)
    keep = np.concatenate(eff_keep)
    eff = dict(points=np.concatenate(eff_P)[keep].astype(np.float32), cam_id=np.concatenate(eff_C)[keep],
               part_id=np.concatenate(eff_PART)[keep].astype(np.int16))
    eff["critical"] = np.isin(eff["part_id"], crit_ids)
    return full, eff, relabeled


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="threading", choices=["threading", "square"])
    ap.add_argument("--demos", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--out", default=f"{PROJ}/runs/E07_temporal_anchor/clouds")
    ap.add_argument("--traj_only", action="store_true", help="only write the per-demo trajectory files")
    a = ap.parse_args()
    task = a.task
    h5 = f"{PROJ}/data/mimicgen/core/{task}_d1.hdf5"
    names = A.PARTS[task]
    crit_ids = np.array([names.index(n) for n in A.CRITICAL[task]])
    os.makedirs(a.out, exist_ok=True)

    meta = FileUtils.get_env_metadata_from_dataset(h5)
    env = RobomimicUtils.create_env(env_meta=meta, camera_names=list(A.CAMS), camera_height=RES,
                                    camera_width=RES, use_depth_obs=True)
    f = h5py.File(h5, "r")
    for di in a.demos:
        t0 = time.time()
        grp = f[f"data/demo_{di}"]
        states = grp["states"][()]
        env.reset()
        env.reset_to({"states": states[0], "model": grp.attrs["model_file"]})
        sim = env.env.sim
        gtab = A.build_geom_table(task, sim.model)
        ee_M, pp, dist, phase, times = trajectory(task, sim, states, names)
        frames = list(range(times["t_reach"], times["t_ins"] + 1, a.stride))
        np.savez_compressed(f"{a.out}/{task}_d{di}_traj.npz", ee_pos=ee_M[:, :3, 3].astype(np.float32),
                            ee_mat=ee_M.astype(np.float32), part_pose=pp.astype(np.float32),
                            part_names=np.array(names), tip_target_dist=dist.astype(np.float32),
                            phase=phase, frames=np.array(frames), meta=json.dumps(dict(times, task=f"{task}_d1",
                            demo=di, stride=a.stride, insert_dist=INSERT_DIST[task])))
        print(f"{task} demo {di}: {times}  window {len(frames)} frames  "
              f"phases {dict(zip(*np.unique(phase[frames], return_counts=True)))}", flush=True)
        if a.traj_only:
            continue
        nrel = 0
        for t in frames:
            set_state(sim, states[t])
            hand_M, hand_Minv = A.hand_mats(sim)
            full, eff, rel = render_frame(task, sim, gtab, names, crit_ids, hand_Minv)
            nrel += rel
            base = dict(task=f"{task}_d1", demo=int(di), t=int(t), phase=str(phase[t]), render_res=RES,
                        frame="world", critical_def=sorted(A.CRITICAL[task]), needle_tip_len_m=A.NEEDLE_TIP_LEN,
                        tip_target_dist=float(dist[t]), **times)
            common = dict(cam_names=np.array(A.CAMS), ee_pos=hand_M[:3, 3].astype(np.float32),
                          part_names=np.array(names), ee_mat=hand_M.astype(np.float32),
                          part_pose=pp[t].astype(np.float32))
            np.savez_compressed(f"{a.out}/{task}_d{di}_t{t:03d}_r128.npz", **full, **common,
                                meta=json.dumps(dict(base, cropped=False, depth="float_zbuffer_linearized")))
            np.savez_compressed(f"{a.out}/{task}_d{di}_t{t:03d}_adapt3r.npz", **eff, **common,
                                meta=json.dumps(dict(base, cropped=True, depth="uint16_mm",
                                                     grid="32x32 nearest of 128 (Adapt3R CLIP RN50 layer1)",
                                                     crop="world (-1,-1,0)-(1,1,2) & hand-frame (-1,-1,0)-(1,1,1)")))
        print(f"  rendered {len(frames)} frames in {time.time() - t0:.0f} s, {nrel} edge pixels relabelled", flush=True)


if __name__ == "__main__":
    main()
