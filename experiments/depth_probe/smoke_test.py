"""Smoke test: does SAPIEN 3 StereoDepthSensor (simsense, CUDA) run on this GPU?"""
import sys
import time
import traceback

import numpy as np
import sapien
import simsense_shim  # noqa: F401  (dtype fix, see file)
from sapien.sensor import StereoDepthSensor, StereoDepthSensorConfig


def main(mode):
    print('mode', mode)
    print("sapien", sapien.__version__, "python", sys.version.split()[0])
    scene = sapien.Scene()
    scene.set_ambient_light([0.3, 0.3, 0.3])
    b = scene.create_actor_builder()
    b.add_box_visual(half_size=[0.05, 0.05, 0.05])
    b.add_box_collision(half_size=[0.05, 0.05, 0.05])
    b.build_static().set_pose(sapien.Pose([0.5, 0, 0.05]))
    scene.add_ground(0)

    mount = sapien.Entity()
    mount.set_pose(sapien.Pose([0, 0, 0.3]))
    scene.add_entity(mount)
    cfg = StereoDepthSensorConfig("D415")
    sensor = StereoDepthSensor(cfg, mount)
    scene.update_render()
    for i in range(3):
        t0 = time.perf_counter()
        sensor.take_picture()
        if mode == "cuda":
            sensor.compute_depth()
        else:
            # CPU path: read IR images back and feed the uint8 overload of the engine
            l = sensor._cam_ir_l.get_picture("Color")[..., 0]
            r = sensor._cam_ir_r.get_picture("Color")[..., 0]
            to8 = lambda x: np.ascontiguousarray((x.clip(0, 1) * 255).astype(np.uint8))
            sensor._ss.compute(to8(l), to8(r))
        d = sensor.get_depth()
        dt = time.perf_counter() - t0
        print(f"frame {i}: {dt*1000:.1f} ms depth shape {d.shape} dtype {d.dtype} "
              f"valid {np.mean(d > 0):.3f} median {np.median(d[d > 0]) if (d > 0).any() else float('nan'):.3f}")


if __name__ == "__main__":
    try:
        main(sys.argv[1] if len(sys.argv) > 1 else 'cpu')
        print("SMOKE_OK")
    except Exception:
        traceback.print_exc()
        print("SMOKE_FAIL")
