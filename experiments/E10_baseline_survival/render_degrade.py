"""E10 step 3 input: per-pixel survival probability of object pixels under the E04/E06 raw-SGM S-curve,
and the depth behind the task objects (where a lost pixel lands). No training.

For every E07 cloud frame used in the E07 anchor study (every 2nd reach/transport frame, every align/insert
frame) and both cameras:
  1. Render the MuJoCo segmentation at the angular resolution of a D415-class depth stream
     (fx = 920 px, SAPIEN's D415 preset used in E04; 1280x720), i.e. res_hi = 2 * 920 * tan(fovy / 2):
     agentview (fovy 45) -> 762 px, robot0_eye_in_hand (fovy 75) -> 1412 px.
     The camera pose and field of view are the simulator's; only the pixel pitch is the sensor's.
  2. Group object-part pixels (part id >= 2) into masks (needle shaft = needle + needle_tip, needle handle,
     ring rim, tripod; nut rim, nut handle, square peg, round peg) and compute the local thickness of each mask in sensor pixels: the diameter of the
     largest inscribed disk containing the pixel (radii 1 .. 8 px in 0.5 px steps, width = 2r - 1;
     >= 15 px is reported as 15, where the curve is flat).
  3. p(w) = logistic(w; w50 = 5.886 px, k = 0.907 px) from experiments/E06_depth_restore/scurve_fit.csv
     (group D415, method raw), normalised to its plateau (0.917), so wide surfaces keep all pixels and only
     the width-driven loss is modelled.
  4. Per 128 px pixel (the policy's render resolution): pkeep = mean p(w) over the sensor pixels of its block
     that belong to an object body (0 if the block has none: the structure is sub-pixel at sensor pitch),
     wmean = mean width over those pixels.
  5. Background: render 128 px depth with every task-object geom hidden (geom group 5 switched off) and
     back-project with the same K, E as E07, so a lost pixel can be moved to the surface behind it (E04:
     lost thin pixels are filled with the background depth, not left as holes).

  Lower-resolution depth streams are approximated by scaling the measured width by s in SCALES
  (pkeep_s{s}); the main analysis uses s = 1.

Output: runs/E10_baseline_survival/degrade/{stem}_t{t:03d}.npz with pkeep (2,128,128) f16 (= s 1.0), pkeep_s* , wmean (2,128,128) f16,
bg_points (2,128,128,3) f32, part_hi_frac (2,128,128) f16 (object share of the block at sensor pitch).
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
sys.path.insert(0, f"{PROJ}/experiments/E07_temporal_anchor")
import export as X  # noqa: E402  (E07 export; X.A = E02 audit helpers)
import mujoco  # noqa: E402
sys.path.insert(0, f"{PROJ}/src")
from lodsampling.degrade import D415_RAW, local_thickness, scurve_keep as p_keep  # noqa: E402  (tested in tests/)
import mimicgen.utils.robomimic_utils as RobomimicUtils  # noqa: E402
import robomimic.utils.file_utils as FileUtils  # noqa: E402

A = X.A
RES = X.RES
FX_SENSOR = 920.0
W50, K_SLOPE = D415_RAW["w50"], D415_RAW["k"]      # scurve_fit.csv D415 raw
# width is measured per mask below; needle/needle_tip is one shaft (the split is a label, not an edge)
BODIES = {"threading": [["needle", "needle_tip"], ["needle_handle"], ["ring_rim"], ["tripod"]],
          "square": [["nut_rim"], ["nut_handle"], ["peg_square"], ["peg_round"]]}
# sensor pitch scales: 1.0 = fx 920 (1280x720); 0.663 = 848x480 (fx 610); 0.5 = 640x360 (fx 460)
SCALES = (1.0, 0.663, 0.5)
HIDE_GROUP = 5


def hide_objects(model, gtab):
    g = model._model.geom_group
    obj = np.nonzero(gtab >= 2)[0]
    old = g[obj].copy()
    g[obj] = HIDE_GROUP
    return obj, old


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="threading", choices=["threading", "square"])
    ap.add_argument("--demos", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--clouds", default=f"{PROJ}/runs/E07_temporal_anchor/clouds")
    ap.add_argument("--out", default=f"{PROJ}/runs/E10_baseline_survival/degrade")
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--debug", action="store_true", help="also dump the sensor-pitch part / width images")
    ap.add_argument("--max_frames", type=int, default=0, help="debug: stop after this many frames per demo")
    a = ap.parse_args()
    task = a.task
    h5 = f"{PROJ}/data/mimicgen/core/{task}_d1.hdf5"
    names = A.PARTS[task]
    body_of = np.full(len(names), -1, np.int16)
    for bi, parts in enumerate(BODIES[task]):
        for p in parts:
            body_of[names.index(p)] = bi
    os.makedirs(a.out, exist_ok=True)
    env = RobomimicUtils.create_env(env_meta=FileUtils.get_env_metadata_from_dataset(h5), camera_names=list(A.CAMS),
                                    camera_height=RES, camera_width=RES, use_depth_obs=True)
    f = h5py.File(h5, "r")
    for di in a.demos:
        t0 = time.time()
        tz = np.load(f"{a.clouds}/{task}_d{di}_traj.npz")
        frames_all = list(tz["frames"])
        phase = tz["phase"]
        sel = [t for i, t in enumerate(frames_all) if str(phase[t]) in ("align", "insert") or i % a.stride == 0]
        if a.max_frames:
            sel = sel[:a.max_frames]
        grp = f[f"data/demo_{di}"]
        states = grp["states"][()]
        env.reset()
        env.reset_to({"states": states[0], "model": grp.attrs["model_file"]})
        sim = env.env.sim
        gtab = A.build_geom_table(task, sim.model)
        ctx = sim._render_context_offscreen
        stats = []
        for t in sel:
            X.set_state(sim, states[t])
            pk = np.zeros((len(SCALES), 2, RES, RES), np.float16)
            wm = np.zeros((2, RES, RES), np.float16)
            fr = np.zeros((2, RES, RES), np.float16)
            bg = np.zeros((2, RES, RES, 3), np.float32)
            for ci, cam in enumerate(A.CAMS):
                cid = sim.model.camera_name2id(cam)
                fovy = float(sim.model.cam_fovy[cid])
                R = int(round(2 * FX_SENSOR * np.tan(np.deg2rad(fovy) / 2)))
                seg = sim.render(width=R, height=R, camera_name=cam, segmentation=True)[::-1]
                part = np.zeros((R, R), np.int16)
                is_geom = seg[..., 0] == int(mujoco.mjtObj.mjOBJ_GEOM)
                part[is_geom] = gtab[seg[..., 1][is_geom]]
                body = np.where(part >= 2, body_of[np.maximum(part, 0)], -1)
                width = np.zeros((R, R), np.float32)
                for bi in range(len(BODIES[task])):
                    m = body == bi
                    if m.any():
                        width[m] = local_thickness(m)[m]
                obj = body >= 0
                # block of sensor pixels behind each 128 px pixel: rows floor(v * 128 / R)
                bi_ = (np.arange(R) * RES // R).astype(np.int64)
                flat = (bi_[:, None] * RES + bi_[None, :]).ravel()
                n_obj = np.bincount(flat, weights=obj.ravel(), minlength=RES * RES)
                n_all = np.bincount(flat, minlength=RES * RES)
                s_w = np.bincount(flat, weights=(width * obj).ravel(), minlength=RES * RES)
                with np.errstate(invalid="ignore", divide="ignore"):
                    for si, sc in enumerate(SCALES):
                        p = np.where(obj, p_keep(width * sc), 0.0)
                        s_p = np.bincount(flat, weights=p.ravel(), minlength=RES * RES)
                        pk[si, ci] = np.where(n_obj > 0, s_p / np.maximum(n_obj, 1), 0.0).reshape(RES, RES)
                    wm[ci] = np.where(n_obj > 0, s_w / np.maximum(n_obj, 1), 0.0).reshape(RES, RES)
                fr[ci] = (n_obj / np.maximum(n_all, 1)).reshape(RES, RES)
                # depth behind the task objects, same K / E / back-projection as E07 (export.render_frame)
                hid, old = hide_objects(sim.model, gtab)
                ctx.vopt.geomgroup[HIDE_GROUP] = 0
                try:
                    _, dn, _ = A.render_cam(sim, cam, RES)
                finally:
                    sim.model._model.geom_group[hid] = old
                depth, far = A.real_depth(sim.model, dn)
                K, E = A.intrinsic(sim.model, cam, RES, RES), A.extrinsic(sim, cam)
                bg[ci] = A.backproject(depth, K, E).reshape(RES, RES, 3)
                stats.append((cam, R, float(obj.mean()), float(np.median(width[obj])) if obj.any() else np.nan))
                if a.debug:
                    np.savez_compressed(f"{a.out}/debug_{task}_d{di}_t{t:03d}_{cam}.npz", part=part, width=width)
            np.savez_compressed(f"{a.out}/{task}_d{di}_t{t:03d}.npz", pkeep=pk[0], **{f"pkeep_s{sc}": pk[si] for si, sc in enumerate(SCALES)}, wmean=wm, part_hi_frac=fr,
                                bg_points=bg, meta=json.dumps(dict(task=task, demo=int(di), t=int(t), fx_sensor=FX_SENSOR,
                                                                   w50=W50, k=K_SLOPE, res_hi=[s[1] for s in stats[-2:]])))
        print(f"{task} demo {di}: {len(sel)} frames in {time.time() - t0:.0f} s; last {stats[-2:]}", flush=True)


if __name__ == "__main__":
    main()
