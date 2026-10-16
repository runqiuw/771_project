"""Evaluate every method in experiments/E06_depth_restore/runs/E06_depth_restore/preds/ with the probe metrics.

Outputs (experiments/E06_depth_restore/):
  per_frame.csv      one row per method x frame x cylinder
  summary.csv        mean over frames, per method x config x dist x diameter
  summary_table.md   compact tables (correct / bg-filled / median error) per sensor group
  scurve_fit.csv     logistic fit of frac_correct vs width_px: w50 and plateau per method x group
  figs/scurve_<group>.png, figs/bgfill_<group>.png
"""
import argparse
import csv
import os
import warnings

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

import common
import metrics as M

GROUPS = {"D415": "D415 (active, 55 mm, fx 920)", "D415_passive": "D415 geometry, projector off (passive)",
          "D405_active": "D405 geometry + D415 dots (active)",
          "D405_passive": "D405 (passive, 18 mm, fx 674)"}
ORDER = ["ideal", "raw", "sgm5", "sgm3", "fill", "guided", "fs_vits_full", "fs_vits_half", "fs_vitl_half",
         "fs_vitl_full", "cdm_s518", "cdm_s728", "cdm_s518_truergb", "cdm_s518_idealprompt", "swindr_full",
         "swindr_tile"]
DIAG = {"cdm_s518_truergb", "cdm_s518_idealprompt"}  # diagnostics: tables only, not in the S-curve plots
LABEL = {"ideal": "ideal (GT)", "raw": "raw SGM 7x7 (SAPIEN)", "sgm5": "SGM 5x5", "sgm3": "SGM 3x3",
         "fill": "hole fill", "guided": "fill + guided filter",
         "fs_vits_full": "FoundationStereo ViT-S, full res", "fs_vits_half": "FoundationStereo ViT-S, 1/2 res",
         "fs_vitl_half": "FoundationStereo ViT-L, 1/2 res", "fs_vitl_full": "FoundationStereo ViT-L, full res",
         "cdm_s518": "CDM (518 px short side)", "cdm_s728": "CDM (728 px short side)",
         "cdm_s518_truergb": "CDM 518, RGB order fixed", "cdm_s518_idealprompt": "CDM 518, ideal depth as prompt",
         "swindr_full": "SwinDRNet (full frame->224)", "swindr_tile": "SwinDRNet (224 tiles, 1:1)"}
STYLE = {"ideal": dict(c="k", ls=":"), "raw": dict(c="k", ls="-", lw=2.5), "sgm5": dict(c="0.5", ls="--"),
         "sgm3": dict(c="0.7", ls="--"), "fill": dict(c="tab:brown", ls="-."), "guided": dict(c="tab:pink", ls="-."),
         "fs_vits_full": dict(c="tab:blue"), "fs_vits_half": dict(c="tab:cyan"), "fs_vitl_half": dict(c="tab:purple"),
         "fs_vitl_full": dict(c="navy"), "cdm_s518": dict(c="tab:red"), "cdm_s728": dict(c="tab:orange"),
         "swindr_full": dict(c="tab:green"), "swindr_tile": dict(c="olive")}


def logistic(w, w50, k, top):
    return top / (1 + np.exp(-(w - w50) / k))


def eval_frame(args):
    name, methods = args
    rec = common.load(name)
    meta = rec["meta"]
    rows = []
    for m in methods:
        p = os.path.join(common.PRED, m, name + ".npz")
        if not os.path.exists(p):
            continue
        z = np.load(p)
        pred, sec = z["depth"], float(z["seconds"])
        sc = M.scene_metrics(pred, rec)
        for c in M.cylinder_metrics(pred, rec):
            rows.append(dict(method=m, frame=name, config=meta["config"], dist=meta["dist"], set=meta["set"],
                             seconds=sec, **c, **sc))
    return rows


def main(a):
    from multiprocessing import Pool
    os.makedirs(os.path.join(common.RES, "figs"), exist_ok=True)
    methods = [m for m in ORDER if os.path.isdir(os.path.join(common.PRED, m))]
    methods += sorted(set(os.listdir(common.PRED)) - set(methods))
    jobs = [(n, methods) for n in common.frames()]
    if a.workers <= 1:
        rows = [r for j in jobs for r in eval_frame(j)]
    else:
        with Pool(a.workers) as pool:
            rows = [r for rs in pool.map(eval_frame, jobs) for r in rs]
    keys = list(rows[0])
    with open(os.path.join(common.RES, "per_frame.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    # aggregate over frames
    agg = {}
    for r in rows:
        agg.setdefault((r["method"], r["config"], r["dist"], r["diam_mm"]), []).append(r)
    num = [k for k in keys if k not in ("method", "frame", "config", "set")]
    summ = []
    for (m, cfg, dist, dmm), rs in agg.items():
        s = dict(method=m, config=cfg, dist=dist, diam_mm=dmm, n_frames=len(rs))
        for k in num:
            if k in ("dist", "diam_mm"):
                continue
            s[k] = float(np.nanmean([r[k] for r in rs]))
        summ.append(s)
    summ.sort(key=lambda s: (s["config"], ORDER.index(s["method"]) if s["method"] in ORDER else 99, s["dist"], s["diam_mm"]))
    with open(os.path.join(common.RES, "summary.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summ[0]))
        w.writeheader()
        w.writerows(summ)

    fits, md = [], []
    for g, gtitle in GROUPS.items():
        gs = [s for s in summ if s["config"] == g]
        if not gs:
            continue
        gm = [m for m in methods if any(s["method"] == m for s in gs)]
        # table: rows = (dist, diam), columns = methods
        cells = sorted({(s["dist"], s["diam_mm"]) for s in gs}, key=lambda x: (x[0], x[1]))
        look = {(s["method"], s["dist"], s["diam_mm"]): s for s in gs}
        for metric, fmt, title in [("frac_correct", "{:.2f}", "correct fraction (|err|<5 mm)"),
                                   ("frac_fg", "{:.2f}", "present fraction (valid and not background-filled)"),
                                   ("frac_20mm", "{:.2f}", "fraction with |err| < 20 mm"),
                                   ("frac_bg", "{:.2f}", "background-filled fraction"),
                                   ("med_err_mm", "{:+.0f}", "median error (mm)"),
                                   ("near", "{:.2f}", "near (r+1..r+5 mm) points / ideal on-cylinder points")]:
            md.append(f"\n### {gtitle}: {title}\n")
            md.append("| dist | diam | w (px) | " + " | ".join(gm) + " |")
            md.append("|---" * (3 + len(gm)) + "|")
            for dist, dmm in cells:
                wpx = look[("raw", dist, dmm)]["width_px"] if ("raw", dist, dmm) in look else np.nan
                vals = [fmt.format(look[(m, dist, dmm)][metric]) if (m, dist, dmm) in look else "–" for m in gm]
                md.append(f"| {dist} | {dmm:g} | {wpx:.1f} | " + " | ".join(vals) + " |")
        # S-curve + bg plots
        for metric, fname, ylab in [("frac_correct", "scurve", "fraction of cylinder pixels with |err| < 5 mm"),
                                    ("frac_fg", "present", "fraction of cylinder pixels present (valid, not background-filled)"),
                                    ("frac_bg", "bgfill", "fraction of cylinder pixels filled with background depth")]:
            fig, axs = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
            panels = [("stereo matching (from the IR pair)", lambda m: m in ("ideal", "raw") or m.startswith(("sgm", "fs_"))),
                      ("depth restoration (from RGB + raw depth)", lambda m: m in ("ideal", "raw", "fill", "guided")
                       or m.startswith(("cdm", "swindr")))]
            for ax, (ptitle, sel) in zip(axs, panels):
                for m in [m for m in gm if m not in DIAG and sel(m)]:
                    pts = sorted((s["width_px"], s[metric]) for s in gs if s["method"] == m)
                    x, y = np.array(pts).T
                    ax.plot(x, y, marker="o", ms=4, label=LABEL.get(m, m), **STYLE.get(m, {}))
                ax.set_xscale("log")
                ax.set_xticks([1, 2, 3, 4, 6, 8, 12, 16, 24, 40])
                ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
                ax.axvspan(0.5, 6, color="0.93", zorder=0)
                ax.set_xlim(0.6, 60)
                ax.set_ylim(-0.03, 1.03)
                ax.set_xlabel("cylinder width in the depth image (px, log)")
                ax.set_title(gtitle + "\n" + ptitle, fontsize=10)
                ax.grid(alpha=0.3)
                ax.legend(fontsize=7.5, loc="best")
            axs[0].set_ylabel(ylab, fontsize=9)
            fig.tight_layout()
            fig.savefig(os.path.join(common.RES, "figs", f"{fname}_{g}.png"), dpi=130)
            plt.close(fig)
        for m in gm:
            pts = np.array(sorted((s["width_px"], s["frac_correct"], s["frac_bg"], s["frac_fg"], s["frac_20mm"])
                                  for s in gs if s["method"] == m))
            x, y = pts[:, 0], pts[:, 1]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    p, _ = curve_fit(logistic, x, y, p0=[6, 1, 0.9], bounds=([0.1, 0.05, 0.05], [100, 20, 1.0]))
                except Exception:
                    p = [np.nan] * 3
            sub = x < 6
            fits.append(dict(group=g, method=m, w50_px=p[0], slope_px=p[1], plateau=p[2],
                             correct_sub6px=float(y[sub].mean()) if sub.any() else np.nan,
                             bg_sub6px=float(pts[sub, 2].mean()) if sub.any() else np.nan,
                             present_sub6px=float(pts[sub, 3].mean()) if sub.any() else np.nan,
                             within20_sub6px=float(pts[sub, 4].mean()) if sub.any() else np.nan,
                             within20_ge8px=float(pts[x >= 8, 4].mean()) if (x >= 8).any() else np.nan,
                             correct_ge8px=float(y[x >= 8].mean()) if (x >= 8).any() else np.nan,
                             n_points=len(x)))
    with open(os.path.join(common.RES, "scurve_fit.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(fits[0]))
        w.writeheader()
        w.writerows(fits)
    md.insert(0, "## S-curve summary (logistic fit of correct fraction vs width; sub-6px = mean over cylinders < 6 px)\n\n"
              "| group | method | w50 (px) | plateau | correct <6px | ±20mm <6px | present <6px | bg-filled <6px "
              "| correct ≥8px | ±20mm ≥8px |\n|---|---|---|---|---|---|---|---|---|---|\n" +
              "\n".join(f"| {f['group']} | {f['method']} | {f['w50_px']:.1f} | {f['plateau']:.2f} | {f['correct_sub6px']:.2f} | "
                        f"{f['within20_sub6px']:.2f} | {f['present_sub6px']:.2f} | {f['bg_sub6px']:.2f} | "
                        f"{f['correct_ge8px']:.2f} | {f['within20_ge8px']:.2f} |" for f in fits))
    with open(os.path.join(common.RES, "summary_table.md"), "w", encoding="utf8") as fh:
        fh.write("\n".join(md) + "\n")
    print("\n".join(md[:1]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=1)
    main(ap.parse_args())
