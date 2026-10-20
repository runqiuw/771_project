"""E01: synthetic sampling study -> charts JSON + per-scene point cloud packs with precomputed sampler indices."""
import os
import sys
import time
from collections import defaultdict

import numpy as np

from common import EXP, PROJ, RUNS, read_csv, write_json, write_pack, quantize_xyz

E01 = os.path.join(EXP, "E01_synthetic_sampling")
CLOUDS = os.path.join(RUNS, "E01_synthetic_sampling", "clouds")
NS = (128, 256, 512, 1024, 2048)
CROP = ((-0.25, -0.20, -0.01), (0.25, 0.20, 0.30))
# same configs as experiments/E01_synthetic_sampling/sweep.py CONFIGS
CONFIGS = {
    "fps_xyz": ("fps_xyz", {}),
    "fps_xyz_crop": ("fps_xyz", {"crop": CROP}),
    "random": ("random", {}),
    "voxel_random": ("voxel_random", {"voxel": 0.005}),
    "camera_quota": ("camera_quota", {}),
    "global_plus_gripper": ("global_plus_gripper", {"radius": 0.08, "frac_local": 0.3}),
    "mask_fps": ("mask_fps", {"frac_global": 0.1}),
    "weighted_fps_max": ("weighted_fps_max", {"eps": 0.05, "sigma_ee": 0.05}),
    "weighted_fps_hier": ("weighted_fps_hier", {"frac_object": 0.4, "frac_ee": 0.2, "beta": 3.0}),
    "oracle_critical": ("oracle_critical", {"frac_critical": 0.5}),
}


def mean_std(vals):
    a = np.asarray(vals, dtype=float)
    return float(a.mean()), float(a.std())


def charts():
    sw = read_csv(os.path.join(E01, "sweep.csv"))
    g = defaultdict(list)
    for r in sw:
        g[(r["diameter_mm"], r["sampler"], r["N"])].append(r)
    cells = []
    for (d, s, n), rs in sorted(g.items()):
        c = dict(d=d, sampler=s, N=n, n=len(rs))
        for k in ("on_target_count", "cov_vis", "cov_gt", "on_critical_unique", "frac_table"):
            c[k], c[k + "_sd"] = mean_std([x[k] for x in rs])
        cells.append(c)
    ceil = {}
    for d in sorted({r["diameter_mm"] for r in sw}):
        v = [r["cov_gt_ceiling"] for r in sw if r["diameter_mm"] == d and r["sampler"] == "fps_xyz" and r["N"] == 128]
        ceil[d] = float(np.mean(v))
    raw = defaultdict(list)
    for r in sw:
        if r["sampler"] == "fps_xyz" and r["N"] == 128:
            raw[r["diameter_mm"]].append(r)
    rawpts = {d: dict(n_crit_raw=float(np.mean([x["n_crit_raw"] for x in v])),
                      scene=float(np.mean([x["n_crit_scene"] for x in v])),
                      wrist=float(np.mean([x["n_crit_wrist"] for x in v])),
                      M=float(np.mean([x["M"] for x in v]))) for d, v in raw.items()}
    write_json("e01/sweep.json", dict(cells=cells, ceiling=ceil, rawpts=rawpts,
                                      samplers=sorted({c["sampler"] for c in cells})))

    ep = read_csv(os.path.join(E01, "eps_sweep.csv"))
    g = defaultdict(list)
    for r in ep:
        g[(r["diameter_mm"], r["thin"], r["eps"], r["N"])].append(r)
    rows = []
    for (d, thin, eps, n), rs in sorted(g.items()):
        rows.append(dict(d=d, thin=thin, eps=eps, N=n, n=len(rs),
                         table=np.mean([x["frac_table"] for x in rs]), box=np.mean([x["frac_box"] for x in rs]),
                         critical=np.mean([x["frac_critical"] for x in rs]),
                         background=np.mean([x["frac_background"] for x in rs]),
                         pred=np.mean([x["pred_background_w2"] for x in rs]),
                         cov_vis=np.mean([x["cov_vis"] for x in rs])))
    write_json("e01/eps.json", dict(rows=rows))

    ws = read_csv(os.path.join(E01, "weight_scaling.csv"))
    wr = read_csv(os.path.join(E01, "weight_scaling_ramp.csv"))
    write_json("e01/weight.json", dict(step=ws, ramp=wr))

    sr = read_csv(os.path.join(E01, "sensor_raw.csv"))
    g = defaultdict(list)
    for r in sr:
        g[(r["diameter_mm"], r["scene_res"], r["wrist_res"])].append(r)
    rows = [dict(d=d, scene_res=s, wrist_res=w, scene=np.mean([x["n_crit_scene"] for x in rs]),
                 wrist=np.mean([x["n_crit_wrist"] for x in rs]), M=np.mean([x["M"] for x in rs]), n=len(rs))
            for (d, s, w), rs in sorted(g.items())]
    write_json("e01/sensor.json", dict(rows=rows))


def clouds():
    sys.path.insert(0, os.path.join(PROJ, "src"))
    from lodsampling import SAMPLERS
    from lodsampling.weights import knn_linearity
    names = sorted(f for f in os.listdir(CLOUDS) if f.endswith(".npz"))
    index = []
    for f in names:
        t0 = time.time()
        z = np.load(os.path.join(CLOUDS, f), allow_pickle=True)
        pts, cam, part, crit = z["points"], z["cam_id"], z["part_id"], z["critical"]
        ee = z["ee_pos"]
        seg, selfm = part >= 2, part == 1
        thin = knn_linearity(pts)
        key = f[:-4]
        diam = int(key[1:3])
        seed = int(key.split("_s")[1])
        idxs, order = [], []
        for cname, (fname, kw) in CONFIGS.items():
            kw = dict(kw, self_mask=selfm, critical=crit, thin=thin)
            for N in NS:
                idx = SAMPLERS[fname](pts, cam, ee, seg, N, seed=seed, **kw)
                idxs.append(np.asarray(idx, dtype=np.uint16))
                order.append([cname, N, len(idx)])
        q, lo, hi = quantize_xyz(pts)
        flags = (part.astype(np.uint8) & 0x7F) | (crit.astype(np.uint8) << 7)
        hdr = dict(M=len(pts), lo=lo, hi=hi, ee=ee.tolist(), part_names=[str(x) for x in z["part_names"]],
                   order=order, diameter_mm=diam, seed=seed, cam_names=[str(x) for x in z["cam_names"]])
        n = write_pack(f"e01/scenes/{key}.bin", hdr,
                       [("xyz", q), ("flags", flags), ("cam", cam.astype(np.uint8)),
                        ("idx", np.concatenate(idxs))])
        index.append(dict(key=key, diameter_mm=diam, seed=seed, M=len(pts), bytes=n))
        print(f"  E01 {key}: M={len(pts)} {n/1024:.0f} KB  {time.time()-t0:.1f}s", flush=True)
    write_json("e01/index.json", dict(scenes=index, samplers=list(CONFIGS), Ns=list(NS)))


def build(only_charts=False):
    charts()
    if not only_charts:
        clouds()
