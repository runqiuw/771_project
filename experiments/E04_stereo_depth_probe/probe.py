"""Thin-structure probe: ideal depth vs SAPIEN simulated active-stereo depth (simsense).

Scene: textured table, a 4 cm box, and three vertical cylinders (d = 1/2/5 mm, 12 cm long)
standing side by side at slant distance `dist` from the sensor (sensor pitched 30 deg down).
For each config x distance we capture ideal depth (rasterizer Position buffer) and
simulated stereo depth (IR pair -> simsense SGM on GPU) in the SAME frame (left IR camera,
i.e. the frame of a RealSense depth stream), then measure per-cylinder retention.

Usage: python probe.py [--frames 5] [--out experiments/E04_stereo_depth_probe]
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np

import sapien
import simsense_shim  # noqa: F401  (dtype fix for sapien 3.0.3 + numpy 2, see file)
from sapien.sensor import StereoDepthSensor, StereoDepthSensorConfig

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS_DIR = os.path.join(HERE, "..", "..", "runs", "E04_stereo_depth_probe"); os.makedirs(RUNS_DIR, exist_ok=True)
D415_PATTERN = os.path.join(os.path.dirname(sapien.sensor.__file__), "assets/patterns/d415.png")

DIAMETERS = [0.001, 0.002, 0.005]
CYL_LEN = 0.12
PITCH = np.deg2rad(30.0)
TARGET_Z = 0.06

# fx from HFOV: D415 depth 1280x720 ~ 65 deg -> fx ~ 920 (SAPIEN preset); baseline 55 mm.
# D405: 1280x720, HFOV 87 deg -> fx = 640 / tan(43.5 deg) ~ 674; baseline 18 mm; min-Z 7 cm.
# D405 is a passive sensor; the "active" variant borrows the D415 dot pattern (optimistic).
CONFIGS = {
    "D415_disp128": dict(W=1280, H=720, fx=920.0, baseline=0.055, pattern=D415_PATTERN,
                         light_fov=1.57, max_disp=128, min_depth=0.2, dists=[0.3, 0.45, 0.6]),
    "D415_disp256": dict(W=1280, H=720, fx=920.0, baseline=0.055, pattern=D415_PATTERN,
                         light_fov=1.57, max_disp=256, min_depth=0.2, dists=[0.3, 0.45, 0.6]),
    "D415_disp256_nonoise": dict(W=1280, H=720, fx=920.0, baseline=0.055, pattern=D415_PATTERN,
                                 light_fov=1.57, max_disp=256, min_depth=0.2, dists=[0.3, 0.45, 0.6],
                                 noise=0.0),
    "D405_active": dict(W=1280, H=720, fx=674.0, baseline=0.018, pattern=D415_PATTERN,
                        light_fov=1.9, max_disp=256, min_depth=0.07, dists=[0.1, 0.2, 0.3, 0.6]),
    "D405_passive": dict(W=1280, H=720, fx=674.0, baseline=0.018, pattern=None,
                         light_fov=1.9, max_disp=256, min_depth=0.07, dists=[0.1, 0.2, 0.3, 0.6]),
}


def look_pose(pos, fwd):
    """SAPIEN camera convention: x forward, y left, z up."""
    f = np.asarray(fwd, float) / np.linalg.norm(fwd)
    left = np.cross([0, 0, 1.0], f)
    left /= np.linalg.norm(left)
    up = np.cross(f, left)
    T = np.eye(4)
    T[:3, :3] = np.stack([f, left, up], axis=1)
    T[:3, 3] = pos
    return sapien.Pose(T)


def make_texture(path, size=512, seed=0):
    """Mid-contrast multi-scale noise, a stand-in for a wood/laminate table top."""
    import cv2
    rng = np.random.default_rng(seed)
    img = np.zeros((size, size), np.float32)
    for s, w in [(4, 0.5), (16, 0.3), (64, 0.2)]:
        n = rng.random((size // s, size // s)).astype(np.float32)
        img += w * cv2.resize(n, (size, size), interpolation=cv2.INTER_CUBIC)
    img = (0.35 + 0.4 * (img - img.min()) / (img.max() - img.min()))
    cv2.imwrite(path, (np.stack([img * 0.9, img * 0.95, img], -1) * 255).astype(np.uint8))


def make_config(c):
    cfg = StereoDepthSensorConfig("D415")
    K = np.array([[c["fx"], 0, c["W"] / 2], [0, c["fx"], c["H"] / 2], [0, 0, 1.0]])
    cfg.rgb_resolution = (c["W"], c["H"])
    cfg.ir_resolution = (c["W"], c["H"])
    cfg.rgb_intrinsic = K
    cfg.ir_intrinsic = K
    # depth is reported in the left-IR frame (like a RealSense depth stream)
    cfg.trans_pose_l = sapien.Pose([0, 0, 0])
    cfg.trans_pose_r = sapien.Pose([0, -c["baseline"], 0])
    cfg.pose_rgb_irproj = sapien.Pose([0, -c["baseline"] / 2, 0])
    # sapien 3 always needs a texture for the projector; passive configs never switch it on
    cfg.light_pattern = c["pattern"] or D415_PATTERN
    cfg.active_light_fov = c["light_fov"]
    cfg.max_disp = c["max_disp"]
    cfg.min_depth = c["min_depth"]
    cfg.depth_dilation = False
    if c.get("noise") == 0.0:
        cfg.ir_speckle_noise = 0.0
        cfg.ir_thermal_noise = 0.0
    return cfg


def build_scene(dist, tex_path):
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
    q_vertical = [np.cos(np.pi / 4), 0, np.sin(np.pi / 4), 0]  # rotate cylinder x-axis onto z
    cyls = []
    for i, d in enumerate(DIAMETERS):
        b = scene.create_actor_builder()
        b.add_cylinder_visual(radius=d / 2, half_length=CYL_LEN / 2, material=cyl_mat)
        a = b.build_static(name=f"cyl_{d*1000:.0f}mm")
        y = (i - 1) * spacing
        a.set_pose(sapien.Pose([0, y, CYL_LEN / 2], q_vertical))
        cyls.append(dict(entity=a, d=d, xy=np.array([0.0, y])))

    b = scene.create_actor_builder()
    box_mat = sapien.render.RenderMaterial(base_color=[0.6, 0.35, 0.2, 1], roughness=0.6)
    b.add_box_visual(half_size=[0.02, 0.02, 0.02], material=box_mat)
    box = b.build_static(name="box")
    box.set_pose(sapien.Pose([0.0, -(spacing + 0.045), 0.02]))  # >2 cm from every cylinder axis

    mount = sapien.Entity()
    scene.add_entity(mount)
    mount.set_pose(look_pose(cam_pos, fwd))
    return scene, mount, cyls, cam_pos


def capture(scene, sensor):
    """Returns ideal depth, entity seg, left/right IR (uint8), stereo depth, timings."""
    t0 = time.perf_counter()
    scene.update_render()
    cam = sensor._cam_rgb
    cam.take_picture()
    pos = cam.get_picture("Position")
    seg = cam.get_picture("Segmentation")
    ideal = -pos[..., 2]
    ideal[pos[..., 3] >= 1] = 0  # background / far plane
    t1 = time.perf_counter()
    sensor._ir_mode()
    scene.update_render()
    sensor._cam_ir_l.take_picture()
    sensor._cam_ir_r.take_picture()
    to8 = lambda x: np.ascontiguousarray((x[..., 0].clip(0, 1) * 255).astype(np.uint8))
    ir_l = to8(sensor._cam_ir_l.get_picture("Color"))
    ir_r = to8(sensor._cam_ir_r.get_picture("Color"))
    sensor._normal_mode()
    t2 = time.perf_counter()
    # simsense GPU stereo on CPU-side uint8 images (CUDA interop path segfaults on Windows)
    sensor._ss.compute(ir_l, ir_r)
    stereo = sensor._ss.get_ndarray().copy()
    t3 = time.perf_counter()
    return ideal, seg[..., 1], ir_l, ir_r, stereo, dict(ideal=t1 - t0, ir=t2 - t1, sgm=t3 - t2)


def backproject_world(depth, K, cam_pose_mat):
    H, W = depth.shape
    v, u = np.mgrid[0:H, 0:W].astype(np.float32)
    z = depth
    x_cv = (u + 0.5 - K[0, 2]) * z / K[0, 0]
    y_cv = (v + 0.5 - K[1, 2]) * z / K[1, 1]
    # OpenCV (x right, y down, z fwd) -> SAPIEN cam (x fwd, y left, z up)
    p = np.stack([z, -x_cv, -y_cv, np.ones_like(z)], -1)
    return (p @ cam_pose_mat.T)[..., :3]


def cyl_stats(depth, P, valid, cyl, delta):
    """Split valid points above the table by radial distance to the cylinder axis:
    on: <= r+delta;  near (thickening): (r+delta, r+5mm];  halo (flying): (r+5mm, r+20mm]."""
    r = cyl["d"] / 2
    rad = np.linalg.norm(P[..., :2] - cyl["xy"], axis=-1)
    inz = valid & (P[..., 2] > 0.005) & (P[..., 2] < CYL_LEN - 0.002)
    on = inz & (rad <= r + delta)
    near = inz & (rad > r + delta) & (rad <= r + 0.005)
    halo = inz & (rad > r + 0.005) & (rad <= r + 0.02)
    return on, near, halo


def run(args):
    os.makedirs(args.out, exist_ok=True)
    fig_dir = os.path.join(args.out, "figs")
    os.makedirs(fig_dir, exist_ok=True)
    tex_path = os.path.join(HERE, "table_texture.png")
    if not os.path.exists(tex_path):
        make_texture(tex_path)

    rows, timing_rows, dumps = [], [], {}
    configs = args.configs.split(",") if args.configs else list(CONFIGS)
    for cname in configs:
        c = CONFIGS[cname]
        for dist in c["dists"]:
            scene, mount, cyls, cam_pos = build_scene(dist, tex_path)
            cfg = make_config(c)
            sensor = StereoDepthSensor(cfg, mount)
            if c["pattern"] is None:
                sensor._ir_mode = lambda: None  # passive stereo: IR = scene-lit grey image
            K = cfg.rgb_intrinsic
            pose_mat = mount.get_pose().to_transformation_matrix()
            per_frame = []
            for f in range(args.frames):
                ideal, seg, ir_l, ir_r, stereo, tm = capture(scene, sensor)
                timing_rows.append(dict(config=cname, dist=dist, frame=f, **tm))
                Pi = backproject_world(ideal, K, pose_mat)
                Ps = backproject_world(stereo, K, pose_mat)
                for cyl in cyls:
                    mask = seg == cyl["entity"].per_scene_id
                    n_mask = int(mask.sum())
                    on_i, _, _ = cyl_stats(ideal, Pi, ideal > 0, cyl, args.delta)
                    on_s, near_s, halo_s = cyl_stats(stereo, Ps, stereo > 0, cyl, args.delta)
                    sv = mask & (stereo > 0)
                    err = (stereo - ideal)[sv]
                    good = sv & (np.abs(stereo - ideal) < args.tol)
                    true_dist = float(np.linalg.norm(np.r_[cyl["xy"], TARGET_Z] - cam_pos))
                    per_frame.append(dict(
                        config=cname, dist=dist, diam_mm=cyl["d"] * 1000, frame=f,
                        true_dist=true_dist,
                        width_px=cyl["d"] * K[0, 0] / true_dist,
                        n_mask=n_mask,
                        n_on_ideal=int(on_i.sum()),
                        n_on_stereo=int(on_s.sum()),
                        n_near_stereo=int(near_s.sum()),
                        n_halo_stereo=int(halo_s.sum()),
                        frac_mask_valid=float(sv.sum() / max(n_mask, 1)),
                        frac_mask_correct=float(good.sum() / max(n_mask, 1)),
                        med_err_mm=float(np.median(err) * 1000) if err.size else float("nan"),
                        mad_err_mm=float(np.median(np.abs(err)) * 1000) if err.size else float("nan"),
                    ))
                if f == 0:
                    dumps[f"{cname}_{dist}"] = dict(ideal=ideal, stereo=stereo, ir_l=ir_l, seg=seg,
                                                   ids=[cy["entity"].per_scene_id for cy in cyls])
            rows += per_frame
            agg = {}
            for r in per_frame:
                agg.setdefault(r["diam_mm"], []).append(r)
            for dmm, rs in agg.items():
                m = lambda k: np.mean([r[k] for r in rs])
                print(f"{cname:13s} d={dist:.2f} diam={dmm:.0f}mm w={m('width_px'):5.1f}px "
                      f"mask={m('n_mask'):7.0f} on_ideal={m('n_on_ideal'):7.0f} on_stereo={m('n_on_stereo'):7.0f} "
                      f"near={m('n_near_stereo'):6.0f} halo={m('n_halo_stereo'):6.0f} valid={m('frac_mask_valid'):.3f} "
                      f"correct={m('frac_mask_correct'):.3f} mederr={m('med_err_mm'):+.2f}mm", flush=True)
            del sensor, scene

    with open(os.path.join(args.out, "per_frame.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(args.out, "timing.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(timing_rows[0]))
        w.writeheader()
        w.writerows(timing_rows)
    np.savez_compressed(os.path.join(RUNS_DIR, "frames_f0.npz"),
                        **{f"{k}__{kk}": v for k, d in dumps.items() for kk, v in d.items() if kk != "ids"},
                        ids=json.dumps({k: d["ids"] for k, d in dumps.items()}))
    print("wrote", args.out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=5)
    ap.add_argument("--delta", type=float, default=0.001, help="radial slack for on-cylinder points (m)")
    ap.add_argument("--tol", type=float, default=0.005, help="depth tolerance for a 'correct' pixel (m)")
    ap.add_argument("--configs", default="")
    ap.add_argument("--out", default=HERE)
    run(ap.parse_args())
