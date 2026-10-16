"""Regenerate the S3 thin-cylinder scenes and dump every input the r4 models need.

Scene / camera / sensor setup is copied from experiments/E04_stereo_depth_probe/probe.py (same table
texture, pitch, layout, D415/D405 configs). Extensions:
  * two cylinder sets per distance: A = 1/2/5 mm (identical to the probe), B = 0.5/3/8 mm
  * RGB image from the sensor's RGB camera, which sits at the left-IR pose (trans_pose_l = 0)
  * background depth: ideal depth re-rendered with the cylinders removed (for "bg-filled")
  * extra SGM references on the same IR pair: census/block 5x5 and 3x3 (SimSenseComponent)
Each frame is written to <out>/<config>_<dist>_<set>_f<k>.npz.

Usage: envs/sapien/Scripts/python experiments/E06_depth_restore/gen_scenes.py [--frames 3]
"""
import argparse
import json
import os
import time

import numpy as np

import sapien
import simsense_shim  # noqa: F401  (dtype fix for sapien 3.0.3 + numpy 2)
from sapien.sensor import StereoDepthSensor, StereoDepthSensorConfig
from sapien.sensor.simsense_component import SimSenseComponent

HERE = os.path.dirname(os.path.abspath(__file__))
D415_PATTERN = os.path.join(os.path.dirname(sapien.sensor.__file__), "assets/patterns/d415.png")

CYL_SETS = {"A": [0.001, 0.002, 0.005], "B": [0.0005, 0.003, 0.008]}
CYL_LEN = 0.12
PITCH = np.deg2rad(30.0)
TARGET_Z = 0.06

CONFIGS = {
    "D415": dict(W=1280, H=720, fx=920.0, baseline=0.055, pattern=D415_PATTERN,
                 light_fov=1.57, max_disp=256, min_depth=0.2, dists=[0.3, 0.45, 0.6]),
    # extra control (not in the probe): D415 geometry with the projector off
    "D415_passive": dict(W=1280, H=720, fx=920.0, baseline=0.055, pattern=None,
                         light_fov=1.57, max_disp=256, min_depth=0.2, dists=[0.3, 0.45, 0.6]),
    "D405_active": dict(W=1280, H=720, fx=674.0, baseline=0.018, pattern=D415_PATTERN,
                        light_fov=1.9, max_disp=256, min_depth=0.07, dists=[0.1, 0.2, 0.3, 0.6]),
    "D405_passive": dict(W=1280, H=720, fx=674.0, baseline=0.018, pattern=None,
                         light_fov=1.9, max_disp=256, min_depth=0.07, dists=[0.1, 0.2, 0.3, 0.6]),
}
SGM_VARIANTS = {"sgm5": 5, "sgm3": 3}  # census = block window size


def look_pose(pos, fwd):
    f = np.asarray(fwd, float) / np.linalg.norm(fwd)
    left = np.cross([0, 0, 1.0], f)
    left /= np.linalg.norm(left)
    up = np.cross(f, left)
    T = np.eye(4)
    T[:3, :3] = np.stack([f, left, up], axis=1)
    T[:3, 3] = pos
    return sapien.Pose(T)


def make_config(c):
    cfg = StereoDepthSensorConfig("D415")
    K = np.array([[c["fx"], 0, c["W"] / 2], [0, c["fx"], c["H"] / 2], [0, 0, 1.0]])
    cfg.rgb_resolution = (c["W"], c["H"])
    cfg.ir_resolution = (c["W"], c["H"])
    cfg.rgb_intrinsic = K
    cfg.ir_intrinsic = K
    cfg.trans_pose_l = sapien.Pose([0, 0, 0])
    cfg.trans_pose_r = sapien.Pose([0, -c["baseline"], 0])
    cfg.pose_rgb_irproj = sapien.Pose([0, -c["baseline"] / 2, 0])
    cfg.light_pattern = c["pattern"] or D415_PATTERN
    cfg.active_light_fov = c["light_fov"]
    cfg.max_disp = c["max_disp"]
    cfg.min_depth = c["min_depth"]
    cfg.depth_dilation = False
    return cfg


def extra_sgm(cfg, win):
    return SimSenseComponent(
        cfg.rgb_resolution, cfg.ir_resolution, cfg.rgb_intrinsic, cfg.ir_intrinsic,
        cfg.trans_pose_l, cfg.trans_pose_r, cfg.min_depth, cfg.max_depth, cfg.ir_noise_seed,
        cfg.ir_speckle_noise, cfg.ir_thermal_noise, cfg.rectified, win, win, cfg.max_disp,
        win, win, cfg.p1_penalty, cfg.p2_penalty, cfg.uniqueness_ratio, cfg.lr_max_diff,
        cfg.median_filter_size, cfg.depth_dilation)


def build_scene(dist, tex_path, diams):
    scene = sapien.Scene()
    scene.set_ambient_light([0.35, 0.35, 0.35])
    scene.add_directional_light([0.3, 0.2, -1.0], [0.8, 0.8, 0.8])
    fwd = np.array([np.cos(PITCH), 0, -np.sin(PITCH)])
    target = np.array([0.0, 0.0, TARGET_Z])
    cam_pos = target - dist * fwd

    tex = sapien.render.RenderTexture2D(tex_path)
    table_mat = sapien.render.RenderMaterial(base_color=[1, 1, 1, 1], roughness=0.8)
    table_mat.base_color_texture = tex
    b = scene.create_actor_builder()
    b.add_box_visual(half_size=[0.6, 0.6, 0.01], material=table_mat)
    table = b.build_static(name="table")
    table.set_pose(sapien.Pose([0, 0, -0.01]))

    spacing = float(np.clip(0.25 * dist, 0.025, 0.06))
    cyl_mat = sapien.render.RenderMaterial(base_color=[0.8, 0.8, 0.8, 1], roughness=0.5)
    q_vertical = [np.cos(np.pi / 4), 0, np.sin(np.pi / 4), 0]
    cyls = []
    for i, d in enumerate(diams):
        b = scene.create_actor_builder()
        b.add_cylinder_visual(radius=d / 2, half_length=CYL_LEN / 2, material=cyl_mat)
        a = b.build_static(name=f"cyl_{d*1000:.1f}mm")
        y = (i - 1) * spacing
        a.set_pose(sapien.Pose([0, y, CYL_LEN / 2], q_vertical))
        cyls.append(dict(entity=a, d=d, xy=np.array([0.0, y])))

    b = scene.create_actor_builder()
    box_mat = sapien.render.RenderMaterial(base_color=[0.6, 0.35, 0.2, 1], roughness=0.6)
    b.add_box_visual(half_size=[0.02, 0.02, 0.02], material=box_mat)
    box = b.build_static(name="box")
    box.set_pose(sapien.Pose([0.0, -(spacing + 0.045), 0.02]))

    mount = sapien.Entity()
    scene.add_entity(mount)
    mount.set_pose(look_pose(cam_pos, fwd))
    return scene, mount, cyls, cam_pos


def ideal_depth(scene, cam, with_rgb=False):
    scene.update_render()
    cam.take_picture()
    pos = cam.get_picture("Position")
    d = -pos[..., 2]
    d[pos[..., 3] >= 1] = 0
    out = dict(ideal=d.astype(np.float32), seg=cam.get_picture("Segmentation")[..., 1].astype(np.int32))
    if with_rgb:
        out["rgb"] = (cam.get_picture("Color")[..., :3].clip(0, 1) * 255).astype(np.uint8)
    return out


def capture_ir(scene, sensor):
    sensor._ir_mode()
    scene.update_render()
    sensor._cam_ir_l.take_picture()
    sensor._cam_ir_r.take_picture()
    to8 = lambda x: np.ascontiguousarray((x[..., 0].clip(0, 1) * 255).astype(np.uint8))
    ir_l = to8(sensor._cam_ir_l.get_picture("Color"))
    ir_r = to8(sensor._cam_ir_r.get_picture("Color"))
    sensor._normal_mode()
    return ir_l, ir_r


def run(args):
    os.makedirs(args.out, exist_ok=True)
    tex_path = os.path.join(HERE, "table_texture.png")
    for cname in args.configs.split(","):
        c = CONFIGS[cname]
        for dist in c["dists"]:
            if args.dists and dist not in [float(x) for x in args.dists.split(",")]:
                continue
            for sname, diams in CYL_SETS.items():
                if os.path.exists(os.path.join(args.out, f"{cname}_{dist}_{sname}_f{args.frames-1}.npz")):
                    continue
                scene, mount, cyls, cam_pos = build_scene(dist, tex_path, diams)
                cfg = make_config(c)
                sensor = StereoDepthSensor(cfg, mount)
                if c["pattern"] is None:
                    sensor._ir_mode = lambda: None
                extras = {k: extra_sgm(cfg, w) for k, w in SGM_VARIANTS.items()}
                for comp in extras.values():
                    mount.add_component(comp)
                K = np.asarray(cfg.rgb_intrinsic, np.float64)
                pose_mat = mount.get_pose().to_transformation_matrix()
                frames = []
                for f in range(args.frames):
                    t0 = time.perf_counter()
                    rec = ideal_depth(scene, sensor._cam_rgb, with_rgb=True)
                    ir_l, ir_r = capture_ir(scene, sensor)
                    sensor._ss.compute(ir_l, ir_r)
                    rec["stereo"] = sensor._ss.get_ndarray().astype(np.float32).copy()
                    for k, comp in extras.items():
                        comp.compute(ir_l, ir_r)
                        rec[k] = comp.get_ndarray().astype(np.float32).copy()
                    rec["ir_l"], rec["ir_r"] = ir_l, ir_r
                    frames.append(rec)
                    print(f"{cname} {dist} {sname} f{f} {time.perf_counter()-t0:.2f}s", flush=True)
                ids = [cy["entity"].per_scene_id for cy in cyls]
                for cy in cyls:  # background depth: same view without the cylinders
                    cy["entity"].remove_from_scene()
                bg = ideal_depth(scene, sensor._cam_rgb)["ideal"]
                meta = dict(config=cname, dist=dist, set=sname, K=K.tolist(), baseline=c["baseline"],
                            cam_pose=pose_mat.tolist(), cam_pos=cam_pos.tolist(),
                            cyl_ids=ids, cyl_d=[cy["d"] for cy in cyls],
                            cyl_xy=[cy["xy"].tolist() for cy in cyls], cyl_len=CYL_LEN,
                            max_disp=c["max_disp"], min_depth=c["min_depth"],
                            active=c["pattern"] is not None)
                for f, rec in enumerate(frames):
                    name = f"{cname}_{dist}_{sname}_f{f}"
                    np.savez_compressed(os.path.join(args.out, name + ".npz"), bg=bg,
                                        meta=json.dumps(meta), **rec)
                del sensor, extras, scene
    # one process per (config, dist) avoids the memory growth seen when many scenes are built
    # in one process; the index lists everything present in the folder
    index = sorted(f[:-4] for f in os.listdir(args.out) if f.endswith(".npz"))
    with open(os.path.join(args.out, "index.json"), "w") as fh:
        json.dump(index, fh, indent=0)
    print("index:", len(index), "frames in", args.out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=3)
    ap.add_argument("--configs", default="D415,D405_active,D405_passive")
    ap.add_argument("--dists", default="")
    ap.add_argument("--out", default=os.path.join(HERE, "..", "..", "runs", "E06_depth_restore", "data"))
    run(ap.parse_args())
