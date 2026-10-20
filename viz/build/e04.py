"""E04: stereo depth probe -> summary json + ROI depth packs (ir / ideal / stereo / seg) for the depth comparer."""
import os

import numpy as np

from common import EXP, RUNS, read_csv, write_json, write_pack

E04 = os.path.join(EXP, "E04_stereo_depth_probe")
CYL_IDS = [3, 4, 5]          # entity ids of the 1/2/5 mm cylinders (checked against frames_f0.npz seg histograms)
CYL_D = [1.0, 2.0, 5.0]


def to_mm(d):
    d = np.nan_to_num(np.asarray(d, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    return np.clip(np.rint(d * 1000), 0, 65535).astype(np.uint16)


def roi(seg, ids, margin, shape):
    m = np.isin(seg, ids)
    ys, xs = np.where(m)
    y0, y1 = max(ys.min() - margin, 0), min(ys.max() + margin + 1, shape[0])
    x0, x1 = max(xs.min() - margin, 0), min(xs.max() + margin + 1, shape[1])
    return int(y0), int(y1), int(x0), int(x1)


def build(only_charts=False):
    summ = read_csv(os.path.join(E04, "summary.csv"))
    write_json("e04/summary.json", dict(rows=summ))
    if only_charts:
        return
    z = np.load(os.path.join(RUNS, "E04_stereo_depth_probe", "frames_f0.npz"))
    keys = sorted(k[:-7] for k in z.files if k.endswith("__ideal"))
    index = []
    for k in keys:
        seg = z[k + "__seg"]
        y0, y1, x0, x1 = roi(seg, CYL_IDS, 30, seg.shape)
        sl = (slice(y0, y1), slice(x0, x1))
        s8 = np.zeros(seg[sl].shape, np.uint8)
        for i, cid in enumerate(CYL_IDS):
            s8[seg[sl] == cid] = i + 1
        cfg, dist = k.rsplit("_", 1)
        hdr = dict(key=k, config=cfg, dist=float(dist), w=x1 - x0, h=y1 - y0, x0=x0, y0=y0,
                   full=[seg.shape[1], seg.shape[0]], cyl_d=CYL_D, units="mm")
        n = write_pack(f"e04/scenes/{k}.bin", hdr,
                       [("ir", z[k + "__ir_l"][sl]), ("ideal", to_mm(z[k + "__ideal"][sl])),
                        ("stereo", to_mm(z[k + "__stereo"][sl])), ("seg", s8)])
        index.append(dict(key=k, config=cfg, dist=float(dist), w=x1 - x0, h=y1 - y0, bytes=n))
        print(f"  E04 {k}: {x1-x0}x{y1-y0} {n/1024:.0f} KB", flush=True)
    write_json("e04/index.json", dict(scenes=index))
