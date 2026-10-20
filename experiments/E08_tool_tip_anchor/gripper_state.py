"""E08: gripper finger opening for every frame of the E07 demos (to find the release frame).

Writes runs/E08_tool_tip_anchor/gripper_{task}_d{demo}.npy: (T,) finger opening in metres
(sum of |qpos| of the gripper0 finger joints). Run through experiments/E02_mimicgen_audit/run.sh.
"""
import os

import h5py
import numpy as np
import mimicgen.utils.robomimic_utils as RobomimicUtils
import robomimic.utils.file_utils as FileUtils

PROJ = "/mnt/d/scripts/771 project"
OUT = f"{PROJ}/runs/E08_tool_tip_anchor"

os.makedirs(OUT, exist_ok=True)
for task in ("threading", "square"):
    h5 = f"{PROJ}/data/mimicgen/core/{task}_d1.hdf5"
    env = RobomimicUtils.create_env(env_meta=FileUtils.get_env_metadata_from_dataset(h5),
                                    camera_names=["agentview"], camera_height=84, camera_width=84)
    f = h5py.File(h5, "r")
    for di in range(5):
        grp = f[f"data/demo_{di}"]
        states = grp["states"][()]
        env.reset()
        env.reset_to({"states": states[0], "model": grp.attrs["model_file"]})
        sim = env.env.sim
        m = sim.model
        joints = [m.joint_name2id(n) for n in m.joint_names if n.startswith("gripper0_finger_joint")]
        adr = [m.jnt_qposadr[j] for j in joints]
        op = []
        for s in states:
            sim.set_state_from_flattened(s)
            sim.forward()
            op.append(sum(abs(sim.data.qpos[a]) for a in adr))
        op = np.array(op)
        np.save(f"{OUT}/gripper_{task}_d{di}.npy", op)
        print(task, di, "joints", len(adr), "open min/max %.4f/%.4f" % (op.min(), op.max()), flush=True)
