"""Sanity checks for the audit: hand-frame z of parts, part-centroid vs geom position, and debug images."""
import glob, json, sys, numpy as np, h5py
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, "/mnt/d/scripts/771 project/experiments/E02_mimicgen_audit")
import audit
import mimicgen.utils.robomimic_utils as RobomimicUtils
import robomimic.utils.file_utils as FileUtils
task = sys.argv[1]; demo = int(sys.argv[2]); ts = [int(x) for x in sys.argv[3:]]
P = f"{audit.PROJ}/data/mimicgen/core/{task}_d1.hdf5"
env = RobomimicUtils.create_env(env_meta=FileUtils.get_env_metadata_from_dataset(P), camera_names=list(audit.CAMS), camera_height=128, camera_width=128, use_depth_obs=True)
f = h5py.File(P); g = f[f"data/demo_{demo}"]; S = g["states"][()]
env.reset(); env.reset_to({"states": S[0], "model": g.attrs["model_file"]}); sim = env.env.sim
if task == "square":
    print([sim.model.geom_id2name(i) for i in range(sim.model.ngeom) if sim.model.geom_id2name(i) and ("Nut" in sim.model.geom_id2name(i) or "peg" in sim.model.geom_id2name(i))])
    print([sim.model.body_id2name(i) for i in range(sim.model.nbody)])
gt = audit.build_geom_table(task, sim.model); names = audit.PARTS[task]
fig, axs = plt.subplots(len(ts), 4, figsize=(12, 3 * len(ts)), squeeze=False)
for r, t in enumerate(ts):
    env.reset_to({"states": S[t]}); M, Minv = audit.hand_mats(sim)
    for ci, cam in enumerate(audit.CAMS):
        rgb, dn, seg = audit.render_cam(sim, cam, 256)
        depth, far = audit.real_depth(sim.model, dn)
        part = np.zeros(seg.shape[:2], np.int16); isg = seg[..., 0] == 5; part[isg] = gt[seg[..., 1][isg]]
        pts = audit.backproject(depth, audit.intrinsic(sim.model, cam, 256, 256), audit.extrinsic(sim, cam))
        ph = pts @ Minv[:3, :3].T + Minv[:3, 3]
        for pid, n in enumerate(names):
            m = part.reshape(-1) == pid
            if m.sum() and n not in ("background",):
                print(f"t={t} {cam[:9]} {n:14s} n={m.sum():5d} world_c={np.round(pts[m].mean(0),3)} hand_z[min,med,max]={np.round(np.percentile(ph[m,2],[0,50,100]),3)}")
        axs[r, 2 * ci].imshow(rgb); axs[r, 2 * ci].set_title(f"{cam} t={t}")
        axs[r, 2 * ci + 1].imshow(part, cmap="tab10", vmin=0, vmax=9); axs[r, 2 * ci + 1].set_title("parts")
    if task == "threading":
        print("needle geom pos", np.round(sim.data.geom_xpos[sim.model.geom_name2id("needle_obj_needle")], 3), "eef", np.round(M[:3, 3], 3), "eef z-axis(world)", np.round(M[:3, 2], 3))
for a in axs.flat: a.axis("off")
plt.tight_layout(); plt.savefig(f"{audit.PROJ}/experiments/E02_mimicgen_audit/debug_{task}_d{demo}.png", dpi=80)
