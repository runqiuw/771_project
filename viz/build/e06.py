"""E06: depth restoration -> summary/scurve json, ROI depth packs (frame 0 of every config/dist/set), static crop figs."""
import json
import os

import numpy as np

from common import EXP, RUNS, read_csv, write_json, write_pack, out_path
from e04 import to_mm, roi

E06 = os.path.join(EXP, "E06_depth_restore")
FRAMES = os.path.join(RUNS, "E06_depth_restore", "data")
KEEP = ["method", "config", "dist", "diam_mm", "width_px", "frac_valid", "frac_correct", "frac_bg", "frac_fg",
        "frac_20mm", "frac_hole", "med_err_mm", "retention", "near", "halo"]


def build(only_charts=False):
    s = read_csv(os.path.join(E06, "summary.csv"))
    rows = [[r[k] for k in KEEP] for r in s]
    fit = read_csv(os.path.join(E06, "scurve_fit.csv"))
    write_json("e06/summary.json", dict(cols=KEEP, rows=rows, fit=fit))
    # static crops of the learned-model outputs (preds/ was deleted, so these are the only learned-model visuals)
    from PIL import Image
    figs = []
    for f in sorted(os.listdir(os.path.join(E06, "figs"))):
        if f.startswith("crop_") and f.endswith(".png"):
            im = Image.open(os.path.join(E06, "figs", f)).convert("RGB")
            name = f[:-4] + ".jpg"
            im.save(out_path("e06", "figs", name), quality=90)
            figs.append(dict(file=name, w=im.width, h=im.height, title=f[5:-4]))
    write_json("e06/figs.json", dict(figs=figs))
    if only_charts:
        return
    index = []
    for f in sorted(os.listdir(FRAMES)):
        if not f.endswith("_f0.npz"):
            continue
        z = np.load(os.path.join(FRAMES, f))
        meta = json.loads(str(z["meta"]))
        seg = z["seg"]
        ids = meta["cyl_ids"]
        y0, y1, x0, x1 = roi(seg, ids, 30, seg.shape)
        sl = (slice(y0, y1), slice(x0, x1))
        s8 = np.zeros(seg[sl].shape, np.uint8)
        for i, cid in enumerate(ids):
            s8[seg[sl] == cid] = i + 1
        key = f[:-7]
        hdr = dict(key=key, config=meta["config"], dist=meta["dist"], set=meta["set"], w=x1 - x0, h=y1 - y0,
                   x0=x0, y0=y0, full=[seg.shape[1], seg.shape[0]], cyl_d=[d * 1000 for d in meta["cyl_d"]],
                   fx=meta["K"][0][0], baseline=meta["baseline"], active=meta["active"])
        arrays = [("ir", z["ir_l"][sl]), ("seg", s8)]
        for k in ("ideal", "bg", "stereo", "sgm5", "sgm3"):
            arrays.append((k, to_mm(z[k][sl])))
        n = write_pack(f"e06/scenes/{key}.bin", hdr, arrays)
        index.append(dict(key=key, config=meta["config"], dist=meta["dist"], set=meta["set"], w=x1 - x0,
                          h=y1 - y0, cyl_d=hdr["cyl_d"], bytes=n))
        print(f"  E06 {key}: {x1-x0}x{y1-y0} {n/1024:.0f} KB", flush=True)
    write_json("e06/index.json", dict(scenes=index))
