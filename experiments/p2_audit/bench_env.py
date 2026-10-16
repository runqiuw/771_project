import os, time, h5py, numpy as np
import mimicgen
import robomimic.utils.file_utils as FileUtils
import mimicgen.utils.robomimic_utils as RobomimicUtils
P = "/mnt/d/scripts/771 project/data/mimicgen/core/threading_d1.hdf5"
meta = FileUtils.get_env_metadata_from_dataset(P)
env = RobomimicUtils.create_env(env_meta=meta, camera_names=["agentview","robot0_eye_in_hand"], camera_height=128, camera_width=128, use_depth_obs=True)
from OpenGL import GL
f = h5py.File(P); d = f["data/demo_0"]
env.reset(); env.reset_to({"states": d["states"][0], "model": d.attrs["model_file"]})
print("RENDERER", GL.glGetString(GL.GL_RENDERER))
t = time.time()
for i in range(50):
    env.reset_to({"states": d["states"][i]}); o, *_ = env.step(d["actions"][i])
print("50 reset_to+step(+obs)", round(time.time() - t, 2))
np.save(os.environ["TMPDIR"] + "/depth_%s.npy" % os.environ.get("TAG","x"), o["agentview_depth"])
