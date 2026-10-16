"""Summarize experiments/E02_mimicgen_audit/counts_*.csv into markdown tables (mean over demos) and a figure."""
import sys, pandas as pd, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = sys.argv[1]
out = []
for task, parts in [("threading", ["needle", "needle_tip", "ring_rim", "needle_handle", "robot"]),
                    ("square", ["nut_rim", "peg_square", "nut_handle", "robot"])]:
    df = pd.read_csv(f"{R}/counts_{task}.csv")
    ndemo = df.demo.nunique()
    raw = df[df.stage == "raw"]
    for col, lab in [("n", "raw"), ("n_crop", "after Adapt3R world+hand crop")]:
        t = raw[raw.part.isin(parts)].pivot_table(index=["phase", "res", "cam"], columns="part", values=col, aggfunc="mean")
        t = t[parts].reindex(["reach", "align", "insert"], level=0).round(1)
        out.append(f"\n### {task}: {lab} (full-res pixels, mean over {ndemo} demos)\n\n" + t.to_markdown())
    g = df[df.stage == "adapt3r_grid32"]
    t = g[g.part.isin(parts)].pivot_table(index=["phase", "cam"], columns="part", values=["n", "n_crop"], aggfunc="mean").round(1)
    out.append(f"\n### {task}: Adapt3R effective 32x32 grid per camera (n = before crop, n_crop = after crop)\n\n" + t.to_markdown())
    f = df[df.stage == "adapt3r_grid32_xyzfps512"]
    t = f[f.part.isin(parts + ["background", "tripod"])].pivot_table(index="phase", columns="part", values=["n", "n_crop"], aggfunc="mean").round(1)
    out.append(f"\n### {task}: both cameras, after crop (n) and after uniform xyz-FPS 512 (n_crop)\n\n" + t.to_markdown())
    e = df[df.stage == "fp16_err_mm"]
    out.append(f"\n{task}: fp16 back-projection error (mm): median of per-frame medians {e.n.median():.3f}, max {e.n_crop.max():.3f}\n")
    # total visible points per camera (all parts) at each res, for density context
    tot = raw.groupby(["res", "cam", "demo", "phase"]).n.sum().groupby(["res", "cam"]).mean().round(0)
    out.append(f"\n{task}: total valid points per camera\n\n" + tot.to_frame().to_markdown())
    if task == "threading":
        fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
        for k, ph in enumerate(["reach", "align", "insert"]):
            sub = raw[(raw.phase == ph) & (raw.cam == "agentview")]
            for p in ["needle", "needle_tip", "ring_rim"]:
                s = sub[sub.part == p].groupby("res")[["n", "n_crop"]].mean()
                l, = ax[k].plot(s.index, s.n, "o-", label=f"{p} raw")
                ax[k].plot(s.index, s.n_crop, "x--", color=l.get_color(), label=f"{p} after crop")
            ax[k].set_xscale("log", base=2); ax[k].set_yscale("symlog", linthresh=1); ax[k].set_ylim(0, 400); ax[k].grid(alpha=.3); ax[k].set_title(f"agentview, {ph}")
            ax[k].set_xlabel("render resolution"); ax[k].set_xticks([84, 128, 256]); ax[k].set_xticklabels([84, 128, 256])
        ax[0].set_ylabel("points on part"); ax[2].legend(fontsize=7)
        plt.tight_layout(); plt.savefig(f"{R}/threading_counts_vs_res.png", dpi=110)
open(f"{R}/tables.md", "w").write("\n".join(out))
print("\n".join(out))
