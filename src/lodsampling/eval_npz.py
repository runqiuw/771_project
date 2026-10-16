"""Run every sampler on a directory of PRELIM_PLAN 6 npz clouds and write a csv.

    python -m lodsampling.eval_npz --in data/p2_clouds --out experiments/E02_mimicgen_audit/samplers.csv

Metrics per (file, sampler, N): points-on-target (count, fraction of samples
within r of any critical point) and coverage (fraction of critical points
within r of a sample). The critical geometry is the cloud's own critical
points, so this measures sampling loss only (sensor loss is upstream).
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
import time

import numpy as np

from .io import load_cloud
from .metrics import coverage, points_on_target
from .samplers import SAMPLERS

DEFAULT_N = (128, 256, 512, 1024, 2048)


def run_file(path, samplers, Ns, r=0.005, seeds=(0,), crop=None, use_rgb=False):
    d = load_cloud(path)
    pts = d["points"].astype(np.float32)
    if use_rgb and "rgb" in d:
        pts = np.concatenate([pts, d["rgb"].astype(np.float32) / 255.0], axis=1)
    crit = d["critical"]
    crit_xyz = d["points"][crit]
    seg = d["seg_mask"] if d["seg_mask"].any() else None
    meta = d["meta"]
    rows = []
    for name in samplers:
        fn = SAMPLERS[name]
        kw = dict(crop=crop, self_mask=d["self_mask"], critical=crit)
        if name in ("mask_fps",) and seg is None:
            continue
        if name == "oracle_critical" and not crit.any():
            continue
        if name == "fps_features" and not use_rgb:
            kw["cols"] = slice(0, 3)
        for N in Ns:
            for seed in seeds:
                t0 = time.perf_counter()
                idx = fn(pts, d["cam_id"], d["ee_pos"], seg, N, seed=seed, **kw)
                dt = time.perf_counter() - t0
                sx = d["points"][idx]
                cnt, frac = points_on_target(sx, crit_xyz, r)
                rows.append(dict(
                    file=os.path.basename(path), task=meta.get("task", ""),
                    sampler=name, N=N, seed=seed, M=len(pts),
                    n_critical_raw=int(crit.sum()),
                    on_target_count=cnt, on_target_frac=round(frac, 5),
                    n_unique_critical=int(np.unique(idx[crit[idx]]).size),
                    coverage=round(coverage(crit_xyz, sx, r), 5),
                    seconds=round(dt, 4)))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="inp", required=True, help="directory with *.npz (PRELIM_PLAN 6 schema)")
    ap.add_argument("--out", required=True, help="output csv path")
    ap.add_argument("--samplers", default=",".join(SAMPLERS), help="comma separated")
    ap.add_argument("--N", default=",".join(map(str, DEFAULT_N)))
    ap.add_argument("--r", type=float, default=0.005)
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--crop", default=None, help="xmin,ymin,zmin,xmax,ymax,zmax")
    ap.add_argument("--rgb", action="store_true", help="fps_features uses xyz+rgb")
    a = ap.parse_args(argv)
    files = sorted(glob.glob(os.path.join(a.inp, "*.npz")))
    if not files:
        raise SystemExit(f"no npz files in {a.inp}")
    crop = None
    if a.crop:
        v = [float(x) for x in a.crop.split(",")]
        crop = (v[:3], v[3:])
    samplers = [s for s in a.samplers.split(",") if s]
    Ns = [int(x) for x in a.N.split(",")]
    seeds = [int(x) for x in a.seeds.split(",")]
    rows = []
    for f in files:
        rows += run_file(f, samplers, Ns, a.r, seeds, crop, a.rgb)
        print(f"{os.path.basename(f)}: {len(rows)} rows so far", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows to {a.out}")


if __name__ == "__main__":
    main()
