"""Check whether a plain camera's get_picture_cuda works (Vulkan->CUDA interop)."""
import sys
import sapien
import numpy as np

scene = sapien.Scene()
scene.add_ground(0)
cam = scene.add_camera("c", 64, 48, 1.0, 0.1, 10)
cam.entity.set_pose(sapien.Pose([0, 0, 0.5]))
scene.update_render()
cam.take_picture()
print("cpu picture ok", cam.get_picture("Color").shape, flush=True)
d = sapien.Device("cuda") if hasattr(sapien, "Device") else None
print("device", d, flush=True)
step = sys.argv[1] if len(sys.argv) > 1 else "cuda"
if step == "cuda":
    c = cam.get_picture_cuda("Color")
    print("cuda picture ok", c.shape, c.typestr, flush=True)
