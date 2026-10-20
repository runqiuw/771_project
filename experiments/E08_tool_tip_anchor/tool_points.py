"""E08: the tool-tip point in the held object's frame (rigid, so one value per task).

Threading: free end of the needle shaft (E02 audit.needle_tip_mask), in the frame of geom
`needle_obj_needle` (= E07 part_pose of needle / needle_tip / needle_handle).
Square: centre of the nut rim (mean of the SquareNut rim geoms g0-g3), in the frame of body
`SquareNut_main` (= E07 part_pose of nut_rim / nut_handle).
Checked on several demos; writes tool_points.json next to this file.
Run through experiments/E02_mimicgen_audit/run.sh (Adapt3R venv, MUJOCO_GL=glx).
"""
import json
import os
import sys

import h5py
import numpy as np

PROJ = "/mnt/d/scripts/771 project"
sys.path.insert(0, f"{PROJ}/experiments/E02_mimicgen_audit")
import audit as A  # noqa: E402
import mimicgen.utils.robomimic_utils as RobomimicUtils  # noqa: E402
import robomimic.utils.file_utils as FileUtils  # noqa: E402


def pose(xpos, xmat):
    M = np.eye(4)
    M[:3, :3] = np.asarray(xmat).reshape(3, 3)
    M[:3, 3] = xpos
    return M


def tool_point(task, sim):
    m, d = sim.model, sim.data
    if task == "threading":
        g = m.geom_name2id("needle_obj_needle")
        P = pose(d.geom_xpos[g], d.geom_xmat[g])
        _, tip = A.needle_tip_mask(sim, np.zeros((1, 3)))
        world = tip
    else:
        b = m.body_name2id("SquareNut_main")
        P = pose(d.body_xpos[b], d.body_xmat[b])
        gtab = A.build_geom_table(task, m)
        rim = A.PARTS[task].index("nut_rim")
        ids = [g for g in range(m.ngeom) if gtab[g] == rim and m.geom_bodyid[g] == b]
        world = np.mean([d.geom_xpos[g] for g in ids], 0)
    return (np.linalg.inv(P) @ np.r_[world, 1.0])[:3]


def main():
    out = {}
    for task in ("threading", "square"):
        h5 = f"{PROJ}/data/mimicgen/core/{task}_d1.hdf5"
        env = RobomimicUtils.create_env(env_meta=FileUtils.get_env_metadata_from_dataset(h5),
                                        camera_names=list(A.CAMS), camera_height=128, camera_width=128,
                                        use_depth_obs=True)
        f = h5py.File(h5, "r")
        vals = []
        for di in range(5):
            grp = f[f"data/demo_{di}"]
            states = grp["states"][()]
            env.reset()
            env.reset_to({"states": states[0], "model": grp.attrs["model_file"]})
            for t in (0, len(states) // 2):
                env.env.sim.set_state_from_flattened(states[t])
                env.env.sim.forward()
                vals.append(tool_point(task, env.env.sim))
        vals = np.array(vals)
        print(task, "tool point in object frame:", vals.mean(0).round(5), "spread (m):", np.ptp(vals, 0).round(6))
        out[task] = vals.mean(0).tolist()
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "tool_points.json"), "w") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
