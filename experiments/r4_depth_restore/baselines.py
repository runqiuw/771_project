"""Non-learned references on the raw stereo depth (CPU only).

  fill     RealSense-style hole filling: each invalid pixel takes the farthest valid depth among
           its 4-neighbourhood, iterated until filled (librealsense 'farest_from_around' mode).
  guided   hole fill, then a guided filter (He et al. 2010, r=4, eps=1e-4) with the grey RGB image
           as guide: edge-aware smoothing that could, in principle, pull depth toward RGB edges.
  sgm5/3   SAPIEN simsense with census/block windows 5x5 and 3x3 on the same IR pair; these are
           computed in gen_scenes.py and only copied here into the preds/ layout.
"""
import argparse

import cv2
import numpy as np

import common


def fill_farthest(d):
    d = d.copy()
    for _ in range(200):
        hole = d <= 0
        if not hole.any():
            break
        nb = np.stack([np.roll(d, s, a) for s in (1, -1) for a in (0, 1)])
        cand = nb.max(0)
        upd = hole & (cand > 0)
        if not upd.any():
            break
        d[upd] = cand[upd]
    return d


def box(x, r):
    return cv2.boxFilter(x, -1, (2 * r + 1, 2 * r + 1), normalize=True, borderType=cv2.BORDER_REFLECT)


def guided(I, p, r=4, eps=1e-4):
    mI, mp = box(I, r), box(p, r)
    cov = box(I * p, r) - mI * mp
    var = box(I * I, r) - mI * mI
    a = cov / (var + eps)
    b = mp - a * mI
    return box(a, r) * I + box(b, r)


def main(a):
    for name in common.frames(a.filter):
        rec = common.load(name)
        raw = np.where(rec["stereo"] > 0, rec["stereo"], 0).astype(np.float32)
        with common.Timer() as t:
            f = fill_farthest(raw)
        common.save_pred("fill", name, f, t.s)
        with common.Timer() as t:
            g = cv2.cvtColor(rec["rgb"], cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
            gd = guided(g, f).astype(np.float32)
        common.save_pred("guided", name, gd, t.s)
        for k in ("sgm5", "sgm3", "stereo"):
            common.save_pred(k if k != "stereo" else "raw", name, rec[k], 0.0)
        common.save_pred("ideal", name, rec["ideal"], 0.0)
        print(name, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--filter", default="")
    main(ap.parse_args())
