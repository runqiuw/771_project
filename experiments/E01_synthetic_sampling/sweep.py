"""P1 sweep: samplers x N x cylinder diameter on ray-cast synthetic scenes.

Writes (under experiments/E01_synthetic_sampling/):
  sweep.csv          one row per (diameter, scene seed, sampler, N)
  sensor_raw.csv     raw critical points per camera vs render resolution
  eps_sweep.csv      weighted_fps_max background share vs eps floor
and the scenes themselves as PRELIM_PLAN 6 npz under runs/E01_synthetic_sampling/clouds/.

Run from the project root with envs/win-p1 activated:
  python experiments/E01_synthetic_sampling/sweep.py [--seeds 8] [--workers 8]
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(PROJ, "src"))
sys.path.insert(0, HERE)

from lodsampling import SAMPLERS, nearest_dist  # noqa: E402
from lodsampling.io import save_cloud  # noqa: E402
from lodsampling.weights import knn_linearity  # noqa: E402
from scene import Scene  # noqa: E402

OUT = HERE
CLOUDS = os.path.join(PROJ, "runs", "E01_synthetic_sampling", "clouds")
DIAMETERS_MM = (1, 2, 5, 10)
NS = (128, 256, 512, 1024, 2048)
R = 0.005
CROP = ((-0.25, -0.20, -0.01), (0.25, 0.20, 0.30))  # Adapt3R/DP3-style workspace box

# name in csv -> (sampler fn name, kwargs)
CONFIGS = {
    "fps_xyz": ("fps_xyz", {}),
    "fps_xyz_crop": ("fps_xyz", {"crop": CROP}),
    "random": ("random", {}),
    "voxel_random": ("voxel_random", {"voxel": 0.005}),
    "camera_quota": ("camera_quota", {}),  # 50/50 scene/wrist
    "global_plus_gripper": ("global_plus_gripper", {"radius": 0.08, "frac_local": 0.3}),
    "mask_fps": ("mask_fps", {"frac_global": 0.1}),
    "weighted_fps_max": ("weighted_fps_max", {"eps": 0.05, "sigma_ee": 0.05}),
    "weighted_fps_hier": ("weighted_fps_hier", {"frac_object": 0.4, "frac_ee": 0.2, "beta": 3.0}),
    "oracle_critical": ("oracle_critical", {"frac_critical": 0.5}),
}


def scene_job(args):
    d_mm, seed = args
    sc = Scene(d_mm / 1000.0, seed)
    c = sc.render()
    pts, cam, part = c["points"], c["cam_id"], c["part_id"]
    seg, crit, selfm = part >= 2, c["critical"], part == 1
    meta = dict(task="E01_synthetic_sampling", diameter_mm=d_mm, seed=seed, scene_res=sc.scene_cam.res,
                wrist_res=sc.wrist_cam.res, cropped=False)
    save_cloud(os.path.join(CLOUDS, f"d{d_mm:02d}mm_s{seed}.npz"), meta=meta, **c)
    thin = knn_linearity(pts)
    crit_xyz = pts[crit]
    gt = sc.gt_surface()
    ceiling = float((nearest_dist(gt, pts) <= R).mean())  # best possible: every raw point kept
    base = dict(diameter_mm=d_mm, seed=seed, M=len(pts), n_crit_raw=int(crit.sum()),
                n_crit_scene=int((crit & (cam == 0)).sum()), n_crit_wrist=int((crit & (cam == 1)).sum()),
                n_self=int(selfm.sum()), cov_gt_ceiling=round(ceiling, 4))
    rows = []
    for cname, (fname, kw) in CONFIGS.items():
        kw = dict(kw, self_mask=selfm, critical=crit, thin=thin)
        for N in NS:
            t0 = time.perf_counter()
            idx = SAMPLERS[fname](pts, cam, sc.ee_pos, seg, N, seed=seed, **kw)
            dt = time.perf_counter() - t0
            sx = pts[idx]
            dist = sc.dist_to_critical(sx)
            uniq = np.unique(idx)
            rows.append(dict(base, sampler=cname, N=N,
                             on_target_count=int((dist <= R).sum()),
                             on_target_frac=round(float((dist <= R).mean()), 5),
                             on_critical_unique=int(crit[uniq].sum()),
                             cov_vis=round(float((nearest_dist(crit_xyz, sx) <= R).mean()), 4),
                             cov_gt=round(float((nearest_dist(gt, sx) <= R).mean()), 4),
                             frac_table=round(float((part[idx] == 0).mean()), 4),
                             frac_robot=round(float((part[idx] == 1).mean()), 4),
                             frac_wrist=round(float((cam[idx] == 1).mean()), 4),
                             n_unique=len(uniq), seconds=round(dt, 4)))
    return rows


def eps_job(args):
    d_mm, seed = args
    sc = Scene(d_mm / 1000.0, seed)
    c = sc.render()
    pts, part = c["points"], c["part_id"]
    knn = knn_linearity(pts)
    seg = part >= 2
    rows = []
    for N in (256, 1024):
        # Uniform FPS counts are proportional to visible area: use them as the
        # area proxy for the w^2 prediction of the background share
        # (background = table + robot, both at weight eps when thin is off).
        f = SAMPLERS["fps_xyz"](pts, c["cam_id"], sc.ee_pos, seg, 2048, seed=seed)
        a_bg, a_obj = (~seg[f]).sum(), seg[f].sum()
        for thin_mode in ("knn", "none"):
            thin = knn if thin_mode == "knn" else np.zeros(len(pts), np.float32)
            for eps in (0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0):
                idx = SAMPLERS["weighted_fps_max"](pts, c["cam_id"], sc.ee_pos, seg, N, seed=seed,
                                                   eps=eps, thin=thin, self_mask=part == 1)
                dist = sc.dist_to_critical(pts[idx])
                pred_bg = eps ** 2 * a_bg / (eps ** 2 * a_bg + a_obj)
                rows.append(dict(diameter_mm=d_mm, seed=seed, thin=thin_mode, eps=eps, N=N,
                             frac_background=round(float((~seg[idx]).mean()), 4),
                             pred_background_w2=round(float(pred_bg), 4),
                             frac_table=round(float((part[idx] == 0).mean()), 4),
                             frac_box=round(float((part[idx] == 2).mean()), 4),
                             frac_critical=round(float((part[idx] >= 3).mean()), 4),
                             on_target_count=int((dist <= R).sum()),
                             cov_vis=round(float((nearest_dist(pts[part >= 3], pts[idx]) <= R).mean()), 4)))
    return rows


def sensor_rows(seeds):
    rows = []
    for d_mm in DIAMETERS_MM:
        for seed in range(seeds):
            for sres in (84, 128, 224, 320):
                for wres in (84, 128, 224):
                    sc = Scene(d_mm / 1000.0, seed, scene_res=sres, wrist_res=wres)
                    c = sc.render()
                    crit, cam = c["critical"], c["cam_id"]
                    rows.append(dict(diameter_mm=d_mm, seed=seed, scene_res=sres, wrist_res=wres,
                                     M=len(cam), n_crit_scene=int((crit & (cam == 0)).sum()),
                                     n_crit_wrist=int((crit & (cam == 1)).sum()),
                                     scene_dist=round(float(np.linalg.norm(sc.scene_cam.pos - sc.scene_cam.target)), 3),
                                     wrist_dist=round(float(np.linalg.norm(sc.wrist_cam.pos - sc.tip)), 3)))
    return rows


def write_csv(path, rows):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows -> {path}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--only", choices=["all", "sweep", "eps", "sensor"], default="all")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(CLOUDS, exist_ok=True)
    t0 = time.time()
    jobs = [(d, s) for d in DIAMETERS_MM for s in range(a.seeds)]
    with Pool(a.workers) as pool:
        if a.only in ("all", "sweep"):
            rows = [r for rs in pool.imap_unordered(scene_job, jobs) for r in rs]
            write_csv(os.path.join(OUT, "sweep.csv"),
                      sorted(rows, key=lambda r: (r["diameter_mm"], r["seed"], r["sampler"], r["N"])))
        if a.only in ("all", "eps"):
            eps = [r for rs in pool.imap_unordered(eps_job, [(d, s) for d in (2, 5) for s in range(a.seeds)])
                   for r in rs]
            write_csv(os.path.join(OUT, "eps_sweep.csv"), eps)
    if a.only in ("all", "sensor"):
        write_csv(os.path.join(OUT, "sensor_raw.csv"), sensor_rows(a.seeds))
    if a.only != "all":
        return
    with open(os.path.join(OUT, "sweep_meta.json"), "w") as fh:
        json.dump(dict(seeds=a.seeds, diameters_mm=DIAMETERS_MM, N=NS, r=R, crop=CROP,
                       configs={k: [v[0], {kk: vv for kk, vv in v[1].items()}] for k, v in CONFIGS.items()},
                       wall_seconds=round(time.time() - t0, 1)), fh, indent=1)
    print(f"total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
