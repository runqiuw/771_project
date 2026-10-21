import h5py, numpy as np, sys
import mimicgen  # noqa
import mimicgen.utils.robomimic_utils as RU
import robomimic.utils.file_utils as FU
import robosuite
print("robosuite", robosuite.__file__)
PROJ = "/mnt/d/scripts/771 project"
for task in ("threading", "square"):
    h5 = f"{PROJ}/data/mimicgen/core/{task}_d1.hdf5"
    f = h5py.File(h5, "r")
    keys = list(f["data"].keys())
    lens = [f[f"data/{k}"].attrs["num_samples"] for k in keys]
    print(task, len(keys), "demos, len min/mean/max", min(lens), np.mean(lens), max(lens))
    print(dict(f["data"].attrs))
    env = RU.create_env(env_meta=FU.get_env_metadata_from_dataset(h5), camera_names=["agentview"], camera_height=84, camera_width=84)
    grp = f["data/demo_0"]; st = grp["states"][()]
    env.reset(); env.reset_to({"states": st[0], "model": grp.attrs["model_file"]})
    sim = env.env.sim; m = sim.model
    print("ctrl freq", env.env.control_freq, "dt", m.opt.timestep)
    print([n for n in m.site_names if "grip" in n or "eef" in n][:10])
    if task == "threading":
        ids = [m.geom_name2id(f"tripod_obj_ring_{i}") for i in range(20)]
        R = sim.data.geom_xmat[ids[0]].reshape(3,3); c = sim.data.geom_xpos[ids].mean(0)
        loc = (sim.data.geom_xpos[ids]-c) @ R
        print("ring local coords (mm):\n", (loc*1000).round(1))
        print("ring sizes", m.geom_size[ids[0]], "allsame xmat", np.ptp(sim.data.geom_xmat[ids],0).max())
        print("needle size", m.geom_size[m.geom_name2id("needle_obj_needle")])
    else:
        print([m.geom_id2name(g) for g in range(m.ngeom) if (m.geom_id2name(g) or "").startswith("SquareNut")])
        b = m.body_name2id("peg1"); gs=[g for g in range(m.ngeom) if m.geom_bodyid[g]==b]
        print("peg geoms", [(m.geom_size[g], m.geom_contype[g], m.geom_conaffinity[g]) for g in gs], sim.data.body_xpos[b])
        for g in range(m.ngeom):
            n = m.geom_id2name(g) or ""
            if n.startswith("SquareNut"): print(n, m.geom_size[g], m.geom_pos[g], m.geom_contype[g])
