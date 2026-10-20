"""E08: render the frames after E07's window (closest approach -> end of demo), where Square releases
the nut. Same rendering / labels / Adapt3R emulation as E07 (imports E07 export.py); same file names,
written to runs/E08_tool_tip_anchor/clouds_tail/. Run through experiments/E02_mimicgen_audit/run.sh.
"""
import argparse
import json
import os
import sys

import h5py
import numpy as np

PROJ = "/mnt/d/scripts/771 project"
sys.path.insert(0, f"{PROJ}/experiments/E07_temporal_anchor")
import export as X  # noqa: E402  (E07 export: render_frame, set_state, part_poses; imports E02 audit as X.A)
import mimicgen.utils.robomimic_utils as RobomimicUtils  # noqa: E402
import robomimic.utils.file_utils as FileUtils  # noqa: E402

A = X.A


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="square")
    ap.add_argument("--demos", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--traj", default=f"{PROJ}/runs/E07_temporal_anchor/clouds")
    ap.add_argument("--out", default=f"{PROJ}/runs/E08_tool_tip_anchor/clouds_tail")
    a = ap.parse_args()
    task = a.task
    h5 = f"{PROJ}/data/mimicgen/core/{task}_d1.hdf5"
    names = A.PARTS[task]
    crit_ids = np.array([names.index(n) for n in A.CRITICAL[task]])
    os.makedirs(a.out, exist_ok=True)
    env = RobomimicUtils.create_env(env_meta=FileUtils.get_env_metadata_from_dataset(h5), camera_names=list(A.CAMS),
                                    camera_height=X.RES, camera_width=X.RES, use_depth_obs=True)
    f = h5py.File(h5, "r")
    for di in a.demos:
        tz = np.load(f"{a.traj}/{task}_d{di}_traj.npz")
        meta = json.loads(str(tz["meta"]))
        grp = f[f"data/demo_{di}"]
        states = grp["states"][()]
        env.reset()
        env.reset_to({"states": states[0], "model": grp.attrs["model_file"]})
        sim = env.env.sim
        gtab = A.build_geom_table(task, sim.model)
        frames = list(range(meta["t_ins"] + 1, len(states)))
        for t in frames:
            X.set_state(sim, states[t])
            hand_M, hand_Minv = A.hand_mats(sim)
            full, eff, _ = X.render_frame(task, sim, gtab, names, crit_ids, hand_Minv)
            base = dict(task=f"{task}_d1", demo=int(di), t=int(t), phase="post", render_res=X.RES, frame="world",
                        critical_def=sorted(A.CRITICAL[task]), tip_target_dist=float(tz["tip_target_dist"][t]))
            common = dict(cam_names=np.array(A.CAMS), ee_pos=hand_M[:3, 3].astype(np.float32),
                          part_names=np.array(names), ee_mat=hand_M.astype(np.float32),
                          part_pose=tz["part_pose"][t])
            np.savez_compressed(f"{a.out}/{task}_d{di}_t{t:03d}_r128.npz", **full, **common,
                                meta=json.dumps(dict(base, cropped=False)))
            np.savez_compressed(f"{a.out}/{task}_d{di}_t{t:03d}_adapt3r.npz", **eff, **common,
                                meta=json.dumps(dict(base, cropped=True, depth="uint16_mm")))
        print(task, di, "tail frames", frames[0], "-", frames[-1], flush=True)


if __name__ == "__main__":
    main()
