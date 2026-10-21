"""E11 offline analysis: success + Wilson CI, failure stage, entry-plane metric (eps = 0, -2 mm),
needle-tip offset at first needle-ring contact; the same quantities on the E09 demo geometry.

Inputs:  runs/E11_baseline_training/eval_<variant>/rollout_*.npz  (eval_states.py)
         runs/E09_demo_audit/raw/threading_*.npz                    (E09 extract.py)
         runs/E11_baseline_training/logs/train_<variant>/train.log   (loss curves)
Outputs: experiments/E11_baseline_training/tables.md, figs/*.png,
         runs/E11_baseline_training/<variant>_events.csv
Run (WSL, Adapt3R venv): python experiments/E11_baseline_training/analyze.py dp3_ln adapt3r_xyz
"""
import csv
import glob
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(PROJ, "src"))
from lodsampling.entry_plane import THREADING, entry_crossing, in_box  # noqa: E402

RUNS = os.path.join(PROJ, "runs", "E11_baseline_training")
DEMO = os.path.join(PROJ, "runs", "E09_demo_audit", "raw")
FIG = os.path.join(HERE, "figs")
DT = 0.05
WINDOW = 0.03            # as E09 analyze.py
EPSS = {"eps0": 0.0, "eps-2": -0.002, "eps+1": 0.001}
LIFT = 0.02              # needle centre rises >= 2 cm (E09 slip definition)
C = THREADING


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def lateral(z):
    rel = z["tip"].astype(np.float64) - z["center"]
    R = z["R"].astype(np.float64)
    return np.sum(rel * R[:, :, 0], -1), np.sum(rel * R[:, :, 1], -1), np.sum(rel * R[:, :, 2], -1)


def events(z):
    r = {}
    for name, e in EPSS.items():
        ev = entry_crossing(z["tip"], z["axis"], z["side"], z["center"], z["R"], face=C["face"],
                            eps=e, dt=DT, window=WINDOW, hole_half=C["hole_half"])
        r[f"{name}_reached"] = ev["reached"]
        r[f"{name}_du"], r[f"{name}_dv"] = ev["du"], ev["dv"]
        r[f"{name}_frame"] = ev["frame"]
        r[f"{name}_through"] = ev["through"]
        r[f"{name}_tilt"], r[f"{name}_roll"] = ev["tilt"], ev["roll"]
    s, du, dv = lateral(z)
    cf = np.nonzero(z["contact"])[0]
    t_c = int(cf[0]) if len(cf) else -1
    r["t_contact"] = t_c
    r["c_s"], r["c_du"], r["c_dv"] = (float(s[t_c]), float(du[t_c]), float(dv[t_c])) if t_c >= 0 else (np.nan,) * 3
    pc = z["part_center"]
    lifted = pc[:, 2] >= pc[0, 2] + LIFT
    r["lifted"] = bool(lifted.any())
    r["t_lift"] = int(np.argmax(lifted)) if lifted.any() else -1
    if "grasp" in z:
        r["grasp_any"] = bool(z["grasp"].any())
        r["grasped_lift"] = bool((lifted & z["grasp"]).any())
    else:
        r["grasp_any"] = r["grasped_lift"] = r["lifted"]
    r["min_dist"] = float(np.min(np.linalg.norm(z["tip"] - z["center"], axis=1)))
    r["reached_ring"] = bool(t_c >= 0 or r["eps+1_reached"])
    r["n_frames"] = len(pc)
    return r


def stage(r, success):
    if success:
        return "success"
    if not r["grasped_lift"]:
        return "no_grasp"
    if not r["reached_ring"]:
        return "grasped_not_reached"
    return "reached_not_threaded"


def load_rollouts(var):
    rows = []
    for p in sorted(glob.glob(os.path.join(RUNS, f"eval_{var}", "rollout_*.npz"))):
        z = dict(np.load(p))
        r = events(z)
        r["idx"] = int(p[-7:-4])
        r["success"] = bool(z["success"])
        r["n_steps"] = int(z["n_steps"])
        r["stage"] = stage(r, r["success"])
        rows.append(r)
    return rows


def load_demos(n=None):
    files = sorted(glob.glob(os.path.join(DEMO, "threading_*.npz")), key=lambda p: int(p.rsplit("_", 1)[1][:-4]))
    rows = []
    for p in files:
        di = int(p.rsplit("_", 1)[1][:-4])
        if n is not None and di >= n:
            continue
        r = events(dict(np.load(p)))
        r["idx"] = di
        r["success"] = True
        rows.append(r)
    return rows


def pct(x, q=(10, 50, 90)):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return " / ".join(f"{np.percentile(x, k):.1f}" for k in q) if len(x) else "-"


def ep_rows(rows, label):
    out = []
    for name in ("eps0", "eps-2"):
        R = [r for r in rows if r[f"{name}_reached"]]
        n = len(rows)
        off = np.array([[r[f"{name}_du"], r[f"{name}_dv"]] for r in R]).reshape(-1, 2)
        worst = np.max(np.abs(off), 1) * 1e3 if len(off) else np.array([])
        ins = [np.mean(in_box(off, rr * 1e-3)) if len(off) else np.nan for rr in (3.0, 1.0)]
        bias = off.mean(0) * 1e3 if len(off) else (np.nan, np.nan)
        thr = np.mean([r[f"{name}_through"] for r in R]) if R else np.nan
        out.append(f"| {label} | {name.replace('eps', 'ε = ').replace('-2', '−2 mm').replace('= 0', '= 0')} | "
                   f"{len(R)}/{n} = {len(R) / max(n, 1):.2f} | {ins[0]:.2f} / {ins[1]:.2f} | {pct(worst)} | "
                   f"({bias[0]:+.1f}, {bias[1]:+.1f}) | {pct([r[f'{name}_tilt'] for r in R])} | {thr:.2f} |")
    return out


def contact_row(rows, label):
    R = [r for r in rows if r["t_contact"] >= 0]
    lat = np.array([[r["c_du"], r["c_dv"]] for r in R]).reshape(-1, 2) * 1e3
    worst = np.max(np.abs(lat), 1) if len(lat) else []
    rad = np.linalg.norm(lat, axis=1) if len(lat) else []
    s = [abs(r["c_s"]) * 1e3 for r in R]
    return (f"| {label} | {len(R)}/{len(rows)} | {pct(worst)} | {pct(rad)} | {pct(s)} | "
            f"{np.mean(np.array(worst) <= 8.0) if len(R) else float('nan'):.2f} |")


def loss_curve(var):
    p = os.path.join(RUNS, "logs", f"train_{var}", "train.log")
    if not os.path.exists(p):
        return [], []
    ep, ls, tm = [], [], []
    for line in open(p, errors="ignore"):
        m = re.search(r"Epoch\s+(\d+) \| train loss: ([\d.]+) \| time: ([\d.]+) min", line)
        if m:
            ep.append(int(m.group(1))); ls.append(float(m.group(2))); tm.append(float(m.group(3)))
    return ep, ls, tm


def main():
    variants = sys.argv[1:] or ["dp3_ln", "adapt3r_xyz"]
    os.makedirs(FIG, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    demos_all = load_demos()
    demos_100 = [r for r in demos_all if r["idx"] < 100]
    res = {v: load_rollouts(v) for v in variants}
    for v, rows in res.items():
        if rows:
            keys = list(rows[0].keys())
            with open(os.path.join(RUNS, f"{v}_events.csv"), "w", newline="") as fh:
                w = csv.DictWriter(fh, keys)
                w.writeheader()
                w.writerows(rows)

    T = ["# E11 tables (generated by analyze.py)\n"]
    T.append("## Training\n\n| variant | epochs run | loss first / last | mean min/epoch (excl. ep 0) |\n|---|---|---|---|")
    fig, ax = plt.subplots(figsize=(6, 3.5))
    for v in variants:
        ep, ls, tm = loss_curve(v)
        if ep:
            T.append(f"| {v} | {len(ep)} | {ls[0]:.4f} / {ls[-1]:.4f} | {np.mean(tm[1:]) if len(tm) > 1 else tm[0]:.2f} |")
            ax.plot(ep, ls, label=v)
    ax.set_yscale("log"); ax.set_xlabel("epoch"); ax.set_ylabel("train loss (DP noise MSE)"); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "loss.png"), dpi=130); plt.close(fig)

    T.append("\n## Success (Wilson 95 % CI)\n\n| variant | rollouts | successes | rate | 95 % CI | steps to success p50 |\n|---|---|---|---|---|---|")
    for v, rows in res.items():
        n, k = len(rows), sum(r["success"] for r in rows)
        lo, hi = wilson(k, n)
        st = [r["n_steps"] for r in rows if r["success"]]
        T.append(f"| {v} | {n} | {k} | {k / max(n, 1):.3f} | [{lo:.3f}, {hi:.3f}] | {np.median(st) if st else '-'} |")

    T.append("\n## Failure stage\n\nno_grasp = needle never lifted ≥ 2 cm while both finger pads touch it; "
             "grasped_not_reached = lifted but no needle–ring contact and no entry-plane crossing at ε = +1 mm "
             "(30 mm window); reached_not_threaded = otherwise, not success.\n\n"
             "| variant | n | success | no_grasp | grasped_not_reached | reached_not_threaded | grasp_any (pads touch, any time) |\n|---|---|---|---|---|---|---|")
    for v, rows in res.items():
        n = len(rows)
        cnt = {s: sum(r["stage"] == s for r in rows) for s in ("success", "no_grasp", "grasped_not_reached", "reached_not_threaded")}
        T.append(f"| {v} | {n} | " + " | ".join(f"{cnt[s]} ({cnt[s] / max(n, 1):.2f})" for s in cnt)
                 + f" | {sum(r['grasp_any'] for r in rows)} |")

    T.append("\n## Entry-plane metric at the first inward crossing (E09 definition, window 30 mm)\n\n"
             "Offsets in mm in the ring frame; hole half-width 8 mm, needle half-width 5 mm → 3 mm clearance. "
             "Rate = rollouts/demos with a qualifying crossing (all episodes in the denominator).\n\n"
             "| source | plane | reach | inside 3 / 1 mm box | worst-axis offset mm p10/p50/p90 | bias (du, dv) mm | tilt ° p10/p50/p90 | goes through |\n|---|---|---|---|---|---|---|---|")
    T += ep_rows(demos_all, "demos (E09, 1000)")
    T += ep_rows(demos_100, "demos 0–99 (training set)")
    for v, rows in res.items():
        T += ep_rows(rows, v)
        T += ep_rows([r for r in rows if r["success"]], f"{v} · successes")
        T += ep_rows([r for r in rows if not r["success"]], f"{v} · failures")

    T.append("\n## Needle-tip offset at first needle–ring contact\n\n"
             "| source | episodes with contact | worst-axis lateral mm p10/p50/p90 | radial mm p10/p50/p90 | |axial s| mm p10/p50/p90 (face at 5) | share worst-axis ≤ 8 mm (tip over the opening) |\n|---|---|---|---|---|---|")
    T.append(contact_row(demos_all, "demos (E09, 1000)"))
    T.append(contact_row(demos_100, "demos 0–99"))
    for v, rows in res.items():
        T.append(contact_row(rows, v))
        T.append(contact_row([r for r in rows if not r["success"]], f"{v} · failures"))

    T.append("\n## Closest tip approach to the ring centre (all episodes)\n\n| source | min |tip − ring centre| mm p10/p50/p90 |\n|---|---|")
    T.append(f"| demos (1000) | {pct([r['min_dist'] * 1e3 for r in demos_all])} |")
    for v, rows in res.items():
        T.append(f"| {v} | {pct([r['min_dist'] * 1e3 for r in rows])} |")
    open(os.path.join(HERE, "tables.md"), "w").write("\n".join(T) + "\n")

    # scatter of entry offsets vs demos
    fig, axs = plt.subplots(1, 2, figsize=(9, 4.3))
    for a, name in zip(axs, ("eps0", "eps-2")):
        d = np.array([[r[f"{name}_du"], r[f"{name}_dv"]] for r in demos_all if r[f"{name}_reached"]]) * 1e3
        a.scatter(d[:, 0], d[:, 1], s=4, c="#bbbbbb", label="demos (1000)")
        for v, col in zip(res, ("#d62728", "#1f77b4")):
            pts = np.array([[r[f"{name}_du"], r[f"{name}_dv"], r["success"]] for r in res[v] if r[f"{name}_reached"]]).reshape(-1, 3)
            if len(pts):
                a.scatter(pts[:, 0] * 1e3, pts[:, 1] * 1e3, s=18, c=col, marker="o", label=v, alpha=0.8,
                          edgecolors=np.where(pts[:, 2] > 0, "k", "none"))
        a.add_patch(plt.Rectangle((-8, -8), 16, 16, fill=False, ec="g"))
        a.add_patch(plt.Rectangle((-3, -3), 6, 6, fill=False, ec="g", ls="--"))
        a.set_title(f"first crossing, {name}"); a.set_xlabel("du mm"); a.set_ylabel("dv mm"); a.set_aspect("equal")
        a.set_xlim(-30, 30); a.set_ylim(-30, 30)
    axs[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "entry_offsets.png"), dpi=130); plt.close(fig)
    print("\n".join(T))


if __name__ == "__main__":
    main()
