"""Example crops: rows = methods, columns = depth (shared colour scale) and signed error.

For each chosen frame, crop a window around the three cylinders (from the segmentation),
then show IR/RGB, ideal, and each method's depth and error (pred - ideal, clipped +-50 mm,
cylinder outlines in black). Writes experiments/E06_depth_restore/figs/crop_<frame>.png.
"""
import argparse
import os

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import common
from evaluate import ORDER, LABEL

DEFAULT = "D415_0.3_A_f0,D415_0.45_B_f0,D415_0.6_A_f0,D405_active_0.2_A_f0,D405_passive_0.2_A_f0"


def main(a):
    methods = [m for m in ORDER if m != "ideal" and os.path.isdir(os.path.join(common.PRED, m))]
    for name in a.frames.split(","):
        rec = common.load(name)
        seg, ideal = rec["seg"], rec["ideal"]
        cyl = np.isin(seg, rec["meta"]["cyl_ids"])
        ys, xs = np.nonzero(cyl)
        y0, y1 = max(ys.min() - 20, 0), min(ys.max() + 20, seg.shape[0])
        x0, x1 = max(xs.min() - 40, 0), min(xs.max() + 40, seg.shape[1])
        sl = (slice(y0, y1), slice(x0, x1))
        vmin, vmax = np.percentile(ideal[sl][ideal[sl] > 0], [1, 99])
        edge = cv2.morphologyEx(cyl.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
        n = len(methods) + 1
        fig, axs = plt.subplots(n, 2, figsize=(9, 2.1 * n * (y1 - y0) / (x1 - x0) * 2.2 + 0.6))
        axs[0, 0].imshow(rec["ir_l"][sl], cmap="gray")
        axs[0, 0].set_title("left IR", fontsize=8)
        axs[0, 1].imshow(ideal[sl], cmap="turbo", vmin=vmin, vmax=vmax)
        axs[0, 1].set_title("ideal depth", fontsize=8)
        for i, m in enumerate(methods, 1):
            p = os.path.join(common.PRED, m, name + ".npz")
            if not os.path.exists(p):
                continue
            d = np.load(p)["depth"]
            dd = np.ma.masked_where(d[sl] <= 0, d[sl])
            cm = matplotlib.colormaps["turbo"].copy()
            cm.set_bad("k")
            axs[i, 0].imshow(dd, cmap=cm, vmin=vmin, vmax=vmax)
            axs[i, 0].set_title(LABEL.get(m, m) + ": depth (black = invalid)", fontsize=8)
            err = np.where(d > 0, d - ideal, np.nan)[sl] * 1000
            cm2 = matplotlib.colormaps["coolwarm"].copy()
            cm2.set_bad("0.6")
            axs[i, 1].imshow(np.ma.masked_invalid(err), cmap=cm2, vmin=-50, vmax=50)
            axs[i, 1].contour(edge[sl], levels=[0.5], colors="k", linewidths=0.4)
            axs[i, 1].set_title("error, blue -50 .. red +50 mm (grey = invalid)", fontsize=8)
        for ax in axs.ravel():
            ax.set_xticks([])
            ax.set_yticks([])
        diams = ", ".join(f"{d*1000:g}" for d in rec["meta"]["cyl_d"][::-1])
        fig.suptitle(f"{name}: cylinders left->right {diams} mm", fontsize=9)
        fig.tight_layout()
        fig.savefig(os.path.join(common.RES, "figs", f"crop_{name}.png"), dpi=110)
        plt.close(fig)
        print("crop", name)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", default=DEFAULT)
    main(ap.parse_args())
