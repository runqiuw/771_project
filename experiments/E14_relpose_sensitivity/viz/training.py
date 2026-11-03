"""Training statistics and the train-vs-held-out gap (reads logs only).

  tr_loss.png   per-epoch train loss (linear + log), epoch time, schedule implied by the config, GPU monitor
  tr_gap.png    strict success on training inits vs held-out inits (default + no-agg diagnostics), expert for
                reference; entry-plane error CDF on training vs held-out inits
Writes training_stats.json.
"""
import json
import os
import re
import sys
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *  # noqa: E402,F401
from overview import wilson  # noqa: E402


def parse(path):
    txt = open(path).read()
    ep = [(int(a), float(b), float(c)) for a, b, c in
          re.findall(r"Epoch\s+(\d+) \| train loss: ([\d.]+) \| time: ([\d.]+) min", txt)]
    return np.array(ep)


def gpu(path):
    if not os.path.exists(path):
        return None
    rows = [l.strip().split(", ") for l in open(path) if l.strip()]
    t = np.array([datetime.strptime(r[0], "%Y/%m/%d %H:%M:%S.%f").timestamp() for r in rows])
    mem = np.array([float(r[1].split()[0]) for r in rows])
    ut = np.array([float(r[2].split()[0]) for r in rows])
    return (t - t[0]) / 60, mem, ut


def lr_at(step, warm=1000, total=34800, base=1e-4, end=0.01):
    # config: cosine, warmup 1000 steps, end_factor 0.01 (schematic; the scheduler code was not re-read)
    s = np.asarray(step, float)
    prog = np.clip((s - warm) / max(total - warm, 1), 0, 1)
    cos = end + (1 - end) * 0.5 * (1 + np.cos(np.pi * prog))
    return base * np.where(s < warm, s / warm, cos)


def main():
    out = {}
    c3 = parse(os.path.join(RUNS, "logs/train_demo_c3/train.log"))
    c1 = parse(os.path.join(RUNS, "logs/train_demo_c1/train.log"))
    c1c = parse(os.path.join(RUNS, "logs/train_demo_c1_crashed/train.log"))
    g = gpu(os.path.join(RUNS, "logs/train_demo_c3/gpu.csv"))
    fig, axs = plt.subplots(2, 3, figsize=(17, 9))
    ax = axs[0, 0]
    ax.plot(c3[:, 0], c3[:, 1], color="tab:blue", label=f"demo_c3 (3 mm), {len(c3)} epochs")
    ax.set_xlabel("epoch")
    ax.set_ylabel("mean train loss (noise-prediction MSE)")
    ax.set_ylim(0, 0.3)
    ax.set_title("train loss, linear (clipped at 0.3)", fontsize=9)
    ax.legend()
    ax = axs[0, 1]
    ax.semilogy(c3[:, 0], c3[:, 1], color="tab:blue", label="demo_c3 (3 mm)")
    if len(c1):
        ax.semilogy(c1[:, 0], c1[:, 1], color="tab:green", label=f"demo_c1 (1 mm), resumed run, {len(c1)} epochs so far (read-only)")
    if len(c1c):
        ax.semilogy(c1c[:, 0], c1c[:, 1], color="0.6", ls="--", label=f"demo_c1 crashed run ({len(c1c)} epochs)")
    ax.set_xlabel("epoch")
    ax.set_title("train loss, log", fontsize=9)
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3, which="both")
    ax = axs[0, 2]
    ax.plot(c3[:, 0], c3[:, 2] * 60, color="tab:blue")
    ax.set_xlabel("epoch")
    ax.set_ylabel("s / epoch")
    ax.set_title("epoch wall time (demo_c3); total 4142 s", fontsize=9)
    ax = axs[1, 0]
    steps = np.arange(0, 34800, 50)
    ax.plot(steps / 137, lr_at(steps), color="tab:purple", label="LR (1e-4, cosine, 1000 warmup, end 0.01)")
    ax.set_xlabel("epoch (about 137 steps per epoch)")
    ax.set_ylabel("learning rate (schematic)")
    ax2 = ax.twinx()
    ax2.plot(steps / 137, 1 - 0.9999 ** steps, color="tab:orange", label="share of EMA not on the initial weights")
    ax2.set_ylabel("1 - 0.9999^n")
    ax.legend(fontsize=7, loc="lower left")
    ax2.legend(fontsize=7, loc="lower right")
    ax.set_title("schedule implied by config.yaml (not logged); eval EMA decay 0.9999, no warmup", fontsize=8)
    ax = axs[1, 1]
    if g is not None:
        ax.plot(g[0], g[1] / 1024, color="tab:red")
        ax.set_ylabel("GPU memory used (GiB, whole GPU)")
        ax3 = ax.twinx()
        ax3.plot(g[0], g[2], color="0.5", lw=0.5)
        ax3.set_ylabel("GPU util (%)")
        ax.set_xlabel("minutes since monitor start")
        ax.set_title("gpu.csv during demo_c3 training", fontsize=9)
    ax = axs[1, 2]
    ax.plot(c3[1:, 0], np.abs(np.diff(c3[:, 1])), color="tab:blue", lw=0.7)
    ax.set_yscale("log")
    ax.set_xlabel("epoch")
    ax.set_title("|epoch-to-epoch change of the loss|", fontsize=9)
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "tr_loss.png"), dpi=85)
    plt.close(fig)
    ep = {int(e): l for e, l, _ in c3}
    out["loss_c3"] = {str(k): round(ep[k], 5) for k in (0, 1, 5, 10, 25, 50, 100, 150, 200, 253) if k in ep}
    out["loss_c3_last10_mean"] = float(c3[-10:, 1].mean())
    out["loss_c3_min"] = [int(c3[c3[:, 1].argmin(), 0]), float(c3[:, 1].min())]
    out["n_epochs"] = len(c3)
    out["c1_epochs_so_far"] = len(c1)
    out["c1_last"] = None if not len(c1) else [int(c1[-1, 0]), float(c1[-1, 1])]
    out["c1_loss_at_30"] = float(c1[c1[:, 0] == 30][0][1]) if len(c1) and (c1[:, 0] == 30).any() else None
    out["c3_loss_at_30"] = float(c3[c3[:, 0] == 30][0][1])

    pol, tri, na = load("eval/pol_c3"), load("eval/pol_c3_traininits"), load("eval/pol_c3_noagg1")
    exp_t = load("expert/test_c3")
    import h5py
    with h5py.File(os.path.join(RUNS, "data/mimicgen/demo_c3/threading_d1.hdf5"), "r") as f:
        train_seeds = {int(f["data"][k].attrs["seed"]) for k in f["data"]}
    tr = {k: v for k, v in tri.items() if k in train_seeds}
    nt = {k: v for k, v in tri.items() if k not in train_seeds}
    bars = [("policy,\ntraining inits\n(default)", sum(v["through"] for v in tr.values()), len(tr)),
            ("policy,\nheld-out test\n(default)", sum(v["through"] for v in pol.values()), len(pol)),
            ("policy, held-out,\nno temporal ens.\n(first 34)", sum(v["through"] for v in na.values()), len(na)),
            ("policy, same 34\ninits, default", sum(pol[k]["through"] for k in na), len(na)),
            ("expert, held-out\ntest", sum(v["through"] for k, v in exp_t.items() if k in pol), len(pol))]
    fig, axs = plt.subplots(1, 2, figsize=(15, 5))
    ax = axs[0]
    for i, (lab, k, n) in enumerate(bars):
        lo, hi = wilson(k, n)
        ax.bar(i, k / n, yerr=[[k / n - lo], [hi - k / n]], capsize=5, color="tab:blue" if "policy" in lab else "0.6", alpha=0.8)
        ax.text(i, 0.03, f"{k}/{n}", ha="center", fontsize=9, color="w" if k / n > 0.2 else "k")
    ax.set_xticks(range(len(bars)))
    ax.set_xticklabels([b[0] for b in bars], fontsize=8)
    ax.set_ylabel("strict success (Wilson 95 %)")
    ax.set_ylim(0, 1.05)
    ax.set_title("training vs held-out start states, 3 mm clearance", fontsize=9)

    def worst(rows):
        v = []
        for r in rows.values():
            e = entry(r["z"])
            if e["reached"]:
                v.append(max(abs(e["du"]), abs(e["dv"])) * 1e3)
        return np.array(v)

    ax = axs[1]
    for lab, rows, c in (("policy, training inits", tr, "tab:green"), ("policy, held-out inits", pol, "tab:red"),
                         ("expert, held-out", exp_t, "0.5")):
        xs = np.sort(worst(rows))
        ax.plot(xs, np.arange(1, len(xs) + 1) / len(rows), label=f"{lab} (reach {len(xs)}/{len(rows)})", color=c)
    ax.axvline(CLEAR_MM, color="g", ls="--")
    ax.set_xscale("log")
    ax.set_xlabel("worst-axis offset at the entry plane (mm)")
    ax.set_ylabel("cumulative share of rollouts")
    ax.set_title("entry-plane error CDF; green = clearance", fontsize=9)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "tr_gap.png"), dpi=90)
    plt.close(fig)
    out["train_inits"] = dict(n=len(tr), ok=int(sum(v["through"] for v in tr.values())),
                              failed_seeds=sorted(k for k, v in tr.items() if not v["through"]),
                              not_in_training=sorted(nt))
    out["train_worst_mm_p50"] = float(np.median(worst(tr)))
    out["test_worst_mm_p50"] = float(np.median(worst(pol)))
    out["expert_worst_mm_p50"] = float(np.median(worst(exp_t)))
    out["train_contact_frac"] = float(np.mean([v["z"]["contact"].any() for v in tr.values()]))
    out["test_contact_frac"] = float(np.mean([v["z"]["contact"].any() for v in pol.values()]))
    json.dump(out, open(os.path.join(HERE, "training_stats.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
