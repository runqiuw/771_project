"""E15 figures: closed-loop success (Wilson 95 % CI) and teacher-forced prediction shift per condition.

usage: python figs.py <task_prefix> e.g. peg  (reads runs/E15_sam2act_local_coarsening/<prefix>_*)
"""
import glob
import json
import os
import sys
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analyze import COND_ORDER, RUNS, SYM_K, order, sym_deg, wilson

HERE = os.path.dirname(os.path.abspath(__file__))


def main(prefix):
    recs = []
    for d in sorted(glob.glob(os.path.join(RUNS, prefix + "_*"))):
        f = os.path.join(d, "episodes.jsonl")
        if os.path.exists(f) and not d.endswith("_parts"):  # the part split has its own condition set
            recs += [json.loads(l) for l in open(f, encoding="utf-8")]
    fig, ax = plt.subplots(1, 3, figsize=(17, 4))
    g = defaultdict(list)
    for r in recs:
        if r["mode"] == "closed":
            g[r["cond"]].append(r["success"])
    cs = sorted(g, key=order)
    if cs:
        k = np.array([sum(g[c]) for c in cs])
        n = np.array([len(g[c]) for c in cs])
        p = k / n
        ci = np.array([wilson(a, b) for a, b in zip(k, n)])
        col = ["#4c72b0" if c == "none" else "#c44e52" if c.startswith("coarse") or c == "drop" else "#8c8c8c" for c in cs]
        ax[0].bar(range(len(cs)), p, color=col)
        ax[0].errorbar(range(len(cs)), p, yerr=[p - ci[:, 0], ci[:, 1] - p], fmt="none", ecolor="k", capsize=3)
        ax[0].set_xticks(range(len(cs)))
        short = {"coarsepart0_20": "ring20", "coarsepart1_20": "pillar20"}
        ax[0].set_xticklabels([f"{short.get(c, c)}\n{a}/{b}" for c, a, b in zip(cs, k, n)], fontsize=7, rotation=30)
        ax[0].set_ylim(0, 1.05)
        ax[0].set_ylabel("closed-loop success")
        ax[0].set_title("Closed loop (all reps pooled), Wilson 95 % CI")
    tf = [r for r in recs if r["mode"] == "tf"]
    if tf:
        conds = sorted({c for r in tf for s in r["steps"] for c in s["preds"]}, key=order)
        conds = [c for c in conds if c != "none"]
        data = []
        for c in conds:
            data.append([1000 * np.linalg.norm(np.asarray(s["preds"][c]["pred"][:3]) - np.asarray(s["preds"]["none"]["pred"][:3]))
                         for r in tf for s in r["steps"]])
        ax[1].boxplot(data, whis=(5, 95), showfliers=False)
        ax[1].set_yscale("symlog", linthresh=1)
        ax[1].set_xticks(range(1, len(conds) + 1))
        ax[1].set_xticklabels(conds, fontsize=8, rotation=30)
        ax[1].set_ylabel("|pred − pred(none)| (mm), whiskers p5–p95")
        ax[1].set_title(f"Teacher-forced keyframes (n = {len(data[0])})")
        # rotation change at keyframe 0 (grasp approach), modulo the 90 deg symmetry about z
        sk = SYM_K.get(tf[0]["task"], 1)
        k0 = [[sym_deg(r["steps"][0]["preds"][c]["pred"][3:7], r["steps"][0]["preds"]["none"]["pred"][3:7], sk)
               for r in tf] for c in conds]
        frac = [np.mean(np.asarray(d) > 5) for d in k0]
        lo_hi = np.array([wilson(int(np.sum(np.asarray(d) > 5)), len(d)) for d in k0])
        ax[2].bar(range(len(conds)), frac, color=["#c44e52" if c.startswith("coarse") or c == "drop" else "#8c8c8c" for c in conds])
        ax[2].errorbar(range(len(conds)), frac, yerr=[np.asarray(frac) - lo_hi[:, 0], lo_hi[:, 1] - np.asarray(frac)],
                       fmt="none", ecolor="k", capsize=3)
        ax[2].set_xticks(range(len(conds)))
        ax[2].set_xticklabels(conds, fontsize=8, rotation=30)
        ax[2].set_ylim(0, 1.05)
        ax[2].set_ylabel("fraction with rotation change > 5°")
        ax[2].set_title(f"Keyframe 0 (grasp approach), vs none" + (", mod 90°" if sk == 4 else "") + f" (n = {len(tf)})")
    fig.tight_layout()
    os.makedirs(os.path.join(HERE, "figs"), exist_ok=True)
    out = os.path.join(HERE, "figs", f"{prefix}_summary.png")
    fig.savefig(out, dpi=120)
    print(out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "peg")
