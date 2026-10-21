"""E09: replay every MimicGen D1 demo state (no physics stepping) and dump per-frame geometry.

For each demo: restore the model xml + each recorded flattened state, sim.forward(), and save
  tip, axis, side, center, R (target frame [a,u,v]), part_center    (lodsampling.entry_plane)
  grip_pos, grip_mat   gripper0_grip_site world pose
  open                 finger opening (sum |qpos| of gripper0_finger_joint*), as E08 gripper_state.py
  contact              any MuJoCo contact between the inserted part and the target this frame
                       (Threading: needle_obj_{needle,handle} vs tripod_obj_ring_*;
                        Square: SquareNut_g0-g4 vs the peg1 collision box)
  contact_any          inserted part vs any non-robot geom other than the table (diagnostic)
to runs/E09_demo_audit/raw/{task}_{demo}.npz (float32).

Run (WSL, Adapt3R venv):  MUJOCO_GL=glx bash experiments/E02_mimicgen_audit/run.sh \
    "$PROJ/experiments/E09_demo_audit/extract.py" --task threading --workers 8
"""
import argparse
import multiprocessing as mp
import os
import sys
import time

import h5py
import numpy as np

PROJ = "/mnt/d/scripts/771 project"
sys.path.insert(0, f"{PROJ}/src")
OUT = f"{PROJ}/runs/E09_demo_audit/raw"


def worker(args):
    task, demos = args
    import mimicgen  # noqa: F401
    import mimicgen.utils.robomimic_utils as RU
    import robomimic.utils.file_utils as FU
    from lodsampling.entry_plane import square_state, threading_state

    h5 = f"{PROJ}/data/mimicgen/core/{task}_d1.hdf5"
    env = RU.create_env(env_meta=FU.get_env_metadata_from_dataset(h5), camera_names=[],
                        render=False, render_offscreen=False, use_image_obs=False)
    f = h5py.File(h5, "r")
    state_fn = threading_state if task == "threading" else square_state
    for di in demos:
        path = f"{OUT}/{task}_{di}.npz"
        if os.path.exists(path):
            continue
        grp = f[f"data/demo_{di}"]
        states = grp["states"][()]
        env.reset_to(  # reset_to does the full reset + xml reload itself (robomimic env_robosuite.py:181-190)
{"states": states[0], "model": grp.attrs["model_file"]})
        sim = env.env.sim
        m = sim.model
        names = [m.geom_id2name(g) or "" for g in range(m.ngeom)]
        if task == "threading":
            part = {g for g, n in enumerate(names) if n in ("needle_obj_needle", "needle_obj_handle")}
            target = {g for g, n in enumerate(names) if n.startswith("tripod_obj_ring_")}
        else:
            part = {g for g, n in enumerate(names) if n.startswith("SquareNut_g") and not n.endswith("visual")}
            pb = m.body_name2id("peg1")
            target = {g for g in range(m.ngeom) if m.geom_bodyid[g] == pb and m.geom_contype[g]}
        robot = {g for g, n in enumerate(names)
                 if (m.body_id2name(m.geom_bodyid[g]) or "").startswith(("robot0_", "gripper0_", "mount0_"))}
        table = {g for g, n in enumerate(names) if n.startswith("table")}
        fj = [m.jnt_qposadr[m.joint_name2id(n)] for n in m.joint_names if n.startswith("gripper0_finger_joint")]
        gs = m.site_name2id("gripper0_grip_site")
        rec = {k: [] for k in ("tip", "axis", "side", "center", "R", "part_center", "grip_pos",
                               "grip_mat", "open", "contact", "contact_any")}
        for st in states:
            sim.set_state_from_flattened(st)
            sim.forward()
            d = sim.data
            S = state_fn(sim)
            for k in ("tip", "axis", "side", "center", "R", "part_center"):
                rec[k].append(S[k])
            rec["grip_pos"].append(d.site_xpos[gs].copy())
            rec["grip_mat"].append(d.site_xmat[gs].reshape(3, 3).copy())
            rec["open"].append(sum(abs(d.qpos[a]) for a in fj))
            c1 = c2 = False
            for i in range(d.ncon):
                c = d.contact[i]
                g1, g2 = c.geom1, c.geom2
                if (g1 in part and g2 in target) or (g2 in part and g1 in target):
                    c1 = True
                o = g2 if g1 in part else g1 if g2 in part else None
                if o is not None and o not in robot and o not in table and o not in part:
                    c2 = True
            rec["contact"].append(c1)
            rec["contact_any"].append(c2)
        np.savez(path, **{k: np.asarray(v, np.float32 if k not in ("contact", "contact_any") else bool)
                          for k, v in rec.items()})
    return len(demos)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="threading")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    chunks = [(a.task, list(range(i, a.n, a.workers))) for i in range(a.workers)]
    t0 = time.time()
    if a.workers == 1:
        worker(chunks[0])
    else:
        with mp.get_context("spawn").Pool(a.workers) as p:
            p.map(worker, chunks)
    print(a.task, "done", a.n, "demos in %.1f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
