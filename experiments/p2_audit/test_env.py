import os, time, json, h5py, numpy as np
import mimicgen  # registers envs
import robomimic.utils.file_utils as FileUtils
import mimicgen.utils.robomimic_utils as RobomimicUtils
P = "/mnt/d/scripts/771 project/data/mimicgen/core/threading_d1.hdf5"
meta = FileUtils.get_env_metadata_from_dataset(P)
print(json.dumps(meta)[:800])
env = RobomimicUtils.create_env(env_meta=meta, camera_names=["agentview","robot0_eye_in_hand"], camera_height=128, camera_width=128, use_depth_obs=True)
f = h5py.File(P); d = f["data/demo_0"]; print(list(f["data"].keys())[:3], len(f["data"]), d["states"].shape, list(d["obs"].keys()))
env.reset(); obs = env.reset_to({"states": d["states"][0], "model": d.attrs["model_file"]})
print({k: (v.shape, v.dtype, float(v.min()), float(v.max())) for k, v in obs.items() if "depth" in k or "image" in k})
sim = env.env.sim
from OpenGL import GL
try: print("GL", GL.glGetString(GL.GL_RENDERER), GL.glGetString(GL.GL_VERSION))
except Exception as e: print("glget", e)
t = time.time()
for i in range(20): o = env.reset_to({"states": d["states"][i]})
print("20 reset_to+obs", time.time() - t)
out = sim.render(width=256, height=256, camera_name="agentview", depth=True, segmentation=True)
print(type(out), [np.asarray(x).shape for x in (out if isinstance(out, tuple) else [out])])
m = sim.model
print("ngeom", m.ngeom, [m.geom_id2name(i) for i in range(m.ngeom) if m.geom_id2name(i) and ("needle" in m.geom_id2name(i) or "tripod" in m.geom_id2name(i) or "ring" in m.geom_id2name(i))])
