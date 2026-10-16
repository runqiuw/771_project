"""Figures + summary table for the depth probe (reads per_frame.csv here and runs/E04_stereo_depth_probe/frames_f0.npz)."""
import csv
import json
import os
import sys
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(OUT, "..", "..", "runs", "E04_stereo_depth_probe")
FIG = os.path.join(OUT, "figs")
os.makedirs(FIG, exist_ok=True)

# ---- summary table (mean over frames)
rows = list(csv.DictReader(open(os.path.join(OUT, "per_frame.csv"))))
groups = defaultdict(list)
for r in rows:
    groups[(r["config"], float(r["dist"]), float(r["diam_mm"]))].append(r)
keys = ["width_px", "n_mask", "n_on_ideal", "n_on_stereo", "n_near_stereo", "n_halo_stereo",
        "frac_mask_valid", "frac_mask_correct", "med_err_mm", "mad_err_mm"]
summary = []
for (cfg, dist, dmm), rs in groups.items():
    s = dict(config=cfg, dist=dist, diam_mm=dmm)
    for k in keys:
        v = np.array([float(r[k]) for r in rs])
        s[k] = float(np.nanmean(v)) if np.isfinite(v).any() else float("nan")
    s["frac_correct_std"] = float(np.std([float(r["frac_mask_correct"]) for r in rs]))
    s["retention"] = s["n_on_stereo"] / max(s["n_on_ideal"], 1)
    summary.append(s)
with open(os.path.join(OUT, "summary.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(summary[0]))
    w.writeheader()
    w.writerows(summary)

# markdown table for the report
with open(os.path.join(OUT, "summary_table.md"), "w", encoding="utf8") as fh:
    fh.write("| config | dist (m) | diam (mm) | width (px) | ideal pts | stereo pts on cyl | retention | mask correct (±5 mm) | median err (mm) | near pts (r+1..5 mm) | halo pts (r+5..20 mm) |\n")
    fh.write("|---|---|---|---|---|---|---|---|---|---|---|\n")
    for s in summary:
        fh.write(f"| {s['config']} | {s['dist']:.2f} | {s['diam_mm']:.0f} | {s['width_px']:.1f} | {s['n_on_ideal']:.0f} | "
                 f"{s['n_on_stereo']:.0f} | {s['retention']:.2f} | {s['frac_mask_correct']:.2f} | "
                 f"{s['med_err_mm']:+.1f} | {s['n_near_stereo']:.0f} | {s['n_halo_stereo']:.0f} |\n")

# ---- dropout curve: correct fraction / retention vs apparent width in pixels
fig, axs = plt.subplots(1, 2, figsize=(10, 4))
markers = {"D415_disp128": "o", "D415_disp256": "s", "D415_disp256_nonoise": "x", "D405_active": "^", "D405_passive": "v"}
for cfg in markers:
    ss = [s for s in summary if s["config"] == cfg]
    if not ss:
        continue
    w = [s["width_px"] for s in ss]
    axs[0].scatter(w, [s["retention"] for s in ss], marker=markers[cfg], label=cfg)
    axs[1].scatter(w, [s["frac_mask_correct"] for s in ss], marker=markers[cfg], label=cfg)
for ax, t in zip(axs, ["stereo pts within r+1 mm / ideal pts (>1 = fattening)", "fraction of cylinder pixels with |err|<5 mm"]):
    ax.set_xscale("log")
    ax.set_xlabel("cylinder width in depth image (px)")
    ax.set_ylabel(t)
    ax.axvline(7, color="grey", ls=":", lw=1)
    ax.set_ylim(-0.05, 1.1 if ax is axs[1] else 2.8)
    ax.grid(alpha=0.3)
axs[0].legend(fontsize=8)
axs[0].set_title("retention vs width (dotted: 7 px matching block)")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "retention_vs_width.png"), dpi=130)
plt.close(fig)

# ---- depth image crops
z = np.load(os.path.join(RUNS, "frames_f0.npz"))
ids = json.loads(str(z["ids"]))
for key, idl in ids.items():
    ideal, stereo, ir, seg = (z[f"{key}__{k}"] for k in ["ideal", "stereo", "ir_l", "seg"])
    m = np.isin(seg, idl)
    vv, uu = np.nonzero(m)
    if vv.size == 0:
        continue
    pad = 40
    v0, v1 = max(vv.min() - pad, 0), min(vv.max() + pad, seg.shape[0])
    u0, u1 = max(uu.min() - pad, 0), min(uu.max() + pad, seg.shape[1])
    sl = (slice(v0, v1), slice(u0, u1))
    vals = ideal[sl][ideal[sl] > 0]
    lo, hi = np.percentile(vals, 1), np.percentile(vals, 99)
    err = np.where((stereo > 0) & (ideal > 0), stereo - ideal, np.nan)
    fig, axs = plt.subplots(1, 4, figsize=(16, 4.2))
    axs[0].imshow(ir[sl], cmap="gray"); axs[0].set_title("left IR (as rendered)")
    axs[1].imshow(np.where(ideal[sl] > 0, ideal[sl], np.nan), cmap="turbo", vmin=lo, vmax=hi); axs[1].set_title("ideal depth")
    sd = np.where(stereo[sl] > 0, stereo[sl], np.nan)
    im = axs[2].imshow(sd, cmap="turbo", vmin=lo, vmax=hi); axs[2].set_title("simulated stereo depth (black = invalid)")
    axs[2].set_facecolor("black")
    plt.colorbar(im, ax=axs[2], fraction=0.03, label="m")
    im = axs[3].imshow(err[sl] * 1000, cmap="coolwarm", vmin=-30, vmax=30); axs[3].set_title("stereo - ideal (mm); contour = cylinders")
    axs[3].contour(m[sl], levels=[0.5], colors="k", linewidths=0.6)
    axs[3].set_facecolor("black")
    plt.colorbar(im, ax=axs[3], fraction=0.03)
    for a in axs:
        a.set_xticks([]); a.set_yticks([])
    fig.suptitle(f"{key}  (cylinders left->right: 5, 2, 1 mm)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, f"crop_{key}.png"), dpi=110)
    plt.close(fig)
print("figs in", FIG)
