"""Aggregate experiments/E01_synthetic_sampling/*.csv into summary tables (markdown) and plots."""
from __future__ import annotations

import csv
import os
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(os.path.dirname(HERE))
OUT = HERE

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ORDER = ["fps_xyz", "fps_xyz_crop", "random", "voxel_random", "camera_quota", "global_plus_gripper",
         "mask_fps", "weighted_fps_max", "weighted_fps_hier", "oracle_critical"]
NS = [128, 256, 512, 1024, 2048]
DS = [1, 2, 5, 10]


def read(name):
    with open(os.path.join(OUT, name)) as fh:
        return list(csv.DictReader(fh))


def agg(rows, keys, val):
    g = defaultdict(list)
    for r in rows:
        g[tuple(r[k] for k in keys)].append(float(r[val]))
    return {k: (np.mean(v), np.std(v), len(v)) for k, v in g.items()}


def main():
    sw = read("sweep.csv")
    md = []
    for val, fmt in (("on_target_count", "{:.1f}"), ("on_target_frac", "{:.3f}"),
                     ("on_critical_unique", "{:.1f}"), ("cov_vis", "{:.2f}"), ("cov_gt", "{:.2f}")):
        a = agg(sw, ("sampler", "diameter_mm", "N"), val)
        for d in DS:
            md.append(f"\n#### {val}, diameter {d} mm (mean over seeds)\n")
            md.append("| sampler | " + " | ".join(f"N={n}" for n in NS) + " |")
            md.append("|---|" + "---|" * len(NS))
            for s in ORDER:
                md.append(f"| {s} | " + " | ".join(fmt.format(a[(s, str(d), str(n))][0]) for n in NS) + " |")
    # raw critical counts / ceiling
    a_raw = agg([r for r in sw if r["sampler"] == "fps_xyz" and r["N"] == "128"], ("diameter_mm",), "n_crit_raw")
    a_sc = agg([r for r in sw if r["sampler"] == "fps_xyz" and r["N"] == "128"], ("diameter_mm",), "n_crit_scene")
    a_wr = agg([r for r in sw if r["sampler"] == "fps_xyz" and r["N"] == "128"], ("diameter_mm",), "n_crit_wrist")
    a_ce = agg([r for r in sw if r["sampler"] == "fps_xyz" and r["N"] == "128"], ("diameter_mm",), "cov_gt_ceiling")
    a_M = agg([r for r in sw if r["sampler"] == "fps_xyz" and r["N"] == "128"], ("diameter_mm",), "M")
    md.append("\n#### raw cloud (default res: scene 224, wrist 128)\n")
    md.append("| diameter | M | critical raw (scene / wrist) | cov_gt ceiling |")
    md.append("|---|---|---|---|")
    for d in DS:
        k = (str(d),)
        md.append(f"| {d} mm | {a_M[k][0]:.0f} | {a_raw[k][0]:.0f} ({a_sc[k][0]:.0f} / {a_wr[k][0]:.0f}) | {a_ce[k][0]:.2f} |")
    # extras: table/robot/wrist share and runtime at N=1024
    md.append("\n#### composition and runtime, N = 1024 (all diameters)\n")
    md.append("| sampler | frac_table | frac_robot | frac_wrist | seconds |")
    md.append("|---|---|---|---|---|")
    sub = [r for r in sw if r["N"] == "1024"]
    comp = {v: agg(sub, ("sampler",), v) for v in ("frac_table", "frac_robot", "frac_wrist", "seconds")}
    for s in ORDER:
        md.append(f"| {s} | " + " | ".join(f"{comp[v][(s,)][0]:.3f}" for v in comp) + " |")
    # sensor table
    sr = read("sensor_raw.csv")
    md.append("\n#### raw critical points vs render resolution (mean over seeds)\n")
    a_s = agg(sr, ("diameter_mm", "scene_res"), "n_crit_scene")
    a_w = agg(sr, ("diameter_mm", "wrist_res"), "n_crit_wrist")
    md.append("| diameter | scene 84 | scene 128 | scene 224 | scene 320 | wrist 84 | wrist 128 | wrist 224 |")
    md.append("|---|---|---|---|---|---|---|---|")
    for d in DS:
        md.append(f"| {d} mm | " + " | ".join(f"{a_s[(str(d), str(r))][0]:.0f}" for r in (84, 128, 224, 320)) + " | "
                  + " | ".join(f"{a_w[(str(d), str(r))][0]:.0f}" for r in (84, 128, 224)) + " |")
    zero_wrist = np.mean([float(r["n_crit_wrist"]) == 0 for r in sr if r["wrist_res"] == "128"])
    md.append(f"\nwrist camera (128 px) sees no critical point in {zero_wrist:.0%} of scene draws.")
    # eps
    ep = read("eps_sweep.csv")
    md.append("\n#### weighted_fps_max vs eps floor (d = 2 and 5 mm, mean). thin=knn: proposal w_thin; "
              "thin=none: w = max(w_ee, w_task, eps). pred_background_w2 = eps^2*A_bg/(eps^2*A_bg + A_obj), "
              "areas from uniform-FPS counts\n")
    cols = ("frac_background", "pred_background_w2", "frac_box", "frac_critical", "on_target_count", "cov_vis")
    md.append("| thin | eps | N | " + " | ".join(cols) + " |")
    md.append("|---|---|---|" + "---|" * len(cols))
    e = {v: agg(ep, ("thin", "eps", "N"), v) for v in cols}
    for tm in ("knn", "none"):
        for eps in sorted({r["eps"] for r in ep}, key=float):
            for N in ("256", "1024"):
                md.append(f"| {tm} | {eps} | {N} | " + " | ".join(f"{e[v][(tm, eps, N)][0]:.3f}" for v in cols) + " |")
    # weight scaling
    for name in ("weight_scaling.csv", "weight_scaling_ramp.csv"):
        ws = read(name)
        a = agg(ws, ("geometry", "N", "k"), "exponent")
        md.append(f"\n#### {name}: fitted exponent mean ± sd (expected 2 surface, 1 curve)\n")
        ks = sorted({r["k"] for r in ws}, key=float)
        md.append("| geometry | N | " + " | ".join(f"k={k}" for k in ks) + " |")
        md.append("|---|---|" + "---|" * len(ks))
        for g, Ns in (("surface", ("256", "1024")), ("curve", ("64", "256"))):
            for N in Ns:
                md.append(f"| {g} | {N} | " + " | ".join(f"{a[(g, N, k)][0]:.2f}±{a[(g, N, k)][1]:.2f}" for k in ks) + " |")
    with open(os.path.join(OUT, "tables.md"), "w", encoding="utf-8") as fh:
        fh.write("# P1 tables (auto-generated by experiments/E01_synthetic_sampling/analyze.py)\n" + "\n".join(md) + "\n")

    # ---- plots
    cmap = plt.get_cmap("tab10")
    for val, ylabel, fname in (("on_target_count", "samples within 5 mm of critical", "on_target_count.png"),
                               ("cov_vis", "coverage of visible critical points (r=5 mm)", "coverage_vis.png"),
                               ("cov_gt", "coverage of full critical surface (r=5 mm)", "coverage_gt.png")):
        a = agg(sw, ("sampler", "diameter_mm", "N"), val)
        fig, axs = plt.subplots(1, 4, figsize=(17, 4.2), sharey=True)
        for ax, d in zip(axs, DS):
            for i, s in enumerate(ORDER):
                m = [a[(s, str(d), str(n))][0] for n in NS]
                ls = "-" if s.startswith(("fps", "random", "voxel")) else "--"
                ax.plot(NS, m, ls, marker="o", ms=3, color=cmap(i), label=s)
            if val == "cov_gt":
                ax.axhline(a_ce[(str(d),)][0], color="k", lw=0.8, ls=":", label="ceiling (all raw points)")
            ax.set_xscale("log", base=2)
            if val == "on_target_count":
                ax.set_yscale("log")
            ax.set_title(f"diameter {d} mm")
            ax.set_xlabel("N")
            ax.grid(alpha=0.3)
        axs[0].set_ylabel(ylabel)
        axs[-1].legend(fontsize=7, loc="best")
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, fname), dpi=120)
        plt.close(fig)
    # weight scaling plot
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    for ax, name in zip(axs, ("weight_scaling.csv", "weight_scaling_ramp.csv")):
        ws = read(name)
        a = agg(ws, ("geometry", "N", "k"), "exponent")
        for g, Ns, c in (("surface", ("256", "1024"), "C0"), ("curve", ("64", "256"), "C1")):
            for N, mk in zip(Ns, ("o", "s")):
                ks = sorted({float(r["k"]) for r in ws})
                ax.errorbar(ks, [a[(g, N, str(k))][0] for k in ks], [a[(g, N, str(k))][1] for k in ks],
                            marker=mk, color=c, label=f"{g} N={N}", capsize=2)
        ax.axhline(2, color="C0", ls=":"); ax.axhline(1, color="C1", ls=":")
        ax.set_xlabel("weight ratio k"); ax.set_ylabel("fitted density exponent")
        ax.set_title(name.replace(".csv", "")); ax.legend(fontsize=7); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "weight_scaling.png"), dpi=120); plt.close(fig)
    print("wrote tables.md and plots to", OUT)


if __name__ == "__main__":
    main()
