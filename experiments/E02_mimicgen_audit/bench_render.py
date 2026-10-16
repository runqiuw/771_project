import os, time, h5py, numpy as np, mujoco
import mimicgen
import robomimic.utils.file_utils as FileUtils
import mimicgen.utils.robomimic_utils as RobomimicUtils
P = "/mnt/d/scripts/771 project/data/mimicgen/core/threading_d1.hdf5"
meta = FileUtils.get_env_metadata_from_dataset(P)
env = RobomimicUtils.create_env(env_meta=meta, camera_names=["agentview","robot0_eye_in_hand"], camera_height=128, camera_width=128, use_depth_obs=True)
f = h5py.File(P); d = f["data/demo_0"]
env.reset(); env.reset_to({"states": d["states"][0], "model": d.attrs["model_file"]})
sim = env.env.sim
ctx = sim._render_context_offscreen
print("offscreen buf", sim.model.vis.global_.offwidth, sim.model.vis.global_.offheight, "nlight", sim.model.nlight, "ngeom", sim.model.ngeom, "nmesh", sim.model.nmesh)
def bench(tag, **kw):
    sim.render(width=128, height=128, camera_name="agentview", **kw)
    t = time.time()
    for _ in range(10): sim.render(width=128, height=128, camera_name="agentview", **kw)
    print(tag, round((time.time() - t) / 10 * 1000, 1), "ms")
bench("rgb"); bench("rgb+depth", depth=True)
for fl in ["mjRND_SHADOW", "mjRND_REFLECTION", "mjRND_SKYBOX"]:
    ctx.scn.flags[getattr(mujoco.mjtRndFlag, fl)] = 0
bench("noshadow rgb"); bench("noshadow rgb+depth", depth=True)
