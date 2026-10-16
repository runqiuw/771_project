import os, time, h5py, numpy as np, cProfile, pstats
import mimicgen
import robomimic.utils.file_utils as FileUtils
import mimicgen.utils.robomimic_utils as RobomimicUtils
P = "/mnt/d/scripts/771 project/data/mimicgen/core/threading_d1.hdf5"
meta = FileUtils.get_env_metadata_from_dataset(P)
env = RobomimicUtils.create_env(env_meta=meta, camera_names=["agentview","robot0_eye_in_hand"], camera_height=128, camera_width=128, use_depth_obs=True)
f = h5py.File(P); d = f["data/demo_0"]; S = d["states"][()]; A = d["actions"][()]
env.reset(); env.reset_to({"states": S[0], "model": d.attrs["model_file"]})
for i in range(5): env.reset_to({"states": S[i]}); env.step(A[i])
pr = cProfile.Profile(); pr.enable()
for i in range(20): env.reset_to({"states": S[i]}); env.step(A[i])
pr.disable(); pstats.Stats(pr).sort_stats("cumtime").print_stats(25)
