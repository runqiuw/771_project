"""E02: MimicGen audit -> counts for funnel/heatmap + point cloud packs (per task/demo/phase, 4 variants)."""
import os
import re
import time

import numpy as np

from common import DATA, EXP, read_csv, write_json, write_pack, quantize_xyz

E02 = os.path.join(EXP, "E02_mimicgen_audit")
CLOUDS = os.path.join(DATA, "p2_clouds")
CAP = 24000
VARIANTS = ["r84", "r128", "r256", "adapt3r"]


def charts():
    out = {}
    for task in ("threading", "square"):
        rows = read_csv(os.path.join(E02, f"counts_{task}.csv"))
        rows = [r for r in rows if r["stage"] != "fp16_err_mm"]
        out[task] = dict(
            cols=["demo", "phase", "t", "res", "cam", "stage", "part", "n", "n_crop"],
            rows=[[r["demo"], r["phase"], r["t"], r["res"], r["cam"], r["stage"], r["part"], r["n"], r["n_crop"]]
                  for r in rows])
    write_json("e02/counts.json", out)


def clouds():
    pat = re.compile(r"^(threading|square)_d(\d+)_t(\d+)_(reach|align|insert)_(r84|r128|r256|adapt3r)\.npz$")
    groups = {}
    for f in sorted(os.listdir(CLOUDS)):
        m = pat.match(f)
        if m:
            groups.setdefault((m[1], int(m[2]), int(m[3]), m[4]), {})[m[5]] = f
    rng = np.random.default_rng(0)
    index = []
    for (task, demo, t, phase), vs in sorted(groups.items()):
        t0 = time.time()
        arrays, vh = [], []
        ee = pn = cn = None
        for v in VARIANTS:
            if v not in vs:
                continue
            z = np.load(os.path.join(CLOUDS, vs[v]), allow_pickle=True)
            pts, part, crit, cam = z["points"], z["part_id"], z["critical"], z["cam_id"]
            n_full = len(pts)
            keep = np.flatnonzero(crit)
            rest = np.flatnonzero(~crit)
            if len(rest) > CAP:
                rest = np.sort(rng.choice(rest, CAP, replace=False))
            sel = np.sort(np.concatenate([keep, rest]))
            q, lo, hi = quantize_xyz(pts[sel])
            flags = (part[sel].astype(np.uint8) & 0x7F) | (crit[sel].astype(np.uint8) << 7)
            arrays += [(f"{v}_xyz", q), (f"{v}_flags", flags), (f"{v}_cam", cam[sel].astype(np.uint8))]
            vh.append(dict(v=v, n=len(sel), n_full=n_full, n_crit=int(crit.sum()), lo=lo, hi=hi))
            ee, pn = z["ee_pos"].tolist(), [str(x) for x in z["part_names"]]
            cn = [str(x) for x in z["cam_names"]]
        hdr = dict(task=task, demo=demo, t=t, phase=phase, variants=vh, ee=ee, part_names=pn, cam_names=cn)
        key = f"{task}_d{demo}_{phase}"
        n = write_pack(f"e02/clouds/{key}.bin", hdr, arrays)
        index.append(dict(key=key, task=task, demo=demo, phase=phase, t=t, part_names=pn, bytes=n))
        print(f"  E02 {key}: {n/1024:.0f} KB {time.time()-t0:.1f}s", flush=True)
    write_json("e02/index.json", dict(clouds=index))


def build(only_charts=False):
    charts()
    if not only_charts:
        clouds()
