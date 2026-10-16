import os, time, numpy as np
print("MUJOCO_GL", os.environ.get("MUJOCO_GL"))
import dgl.geometry, torch
print("dgl ok", dgl.__version__)
x = torch.rand(2, 1000, 3, device="cuda"); print("fps", dgl.geometry.farthest_point_sampler(x, 16).shape)
import mujoco
m = mujoco.MjModel.from_xml_string("<mujoco><worldbody><light pos='0 0 1'/><geom type='sphere' size='.1'/><camera name='c' pos='0 -1 0' xyaxes='1 0 0 0 0 1'/></worldbody></mujoco>")
d = mujoco.MjData(m); mujoco.mj_forward(m, d)
r = mujoco.Renderer(m, 128, 128)
t = time.time(); r.update_scene(d, camera="c"); img = r.render(); print("rgb", img.shape, img.mean(), time.time() - t)
r.enable_depth_rendering(); r.update_scene(d, camera="c"); dep = r.render(); print("depth", dep.min(), dep.max())
print("mujoco", mujoco.__version__)
