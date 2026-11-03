"""Overview figures across the 100 held-out test inits (policy `pol_c3` vs expert `test_c3`, 3 mm clearance).

  ov_entry.png   entry-plane crossing (u, v), policy vs expert, split by approach side and outcome
  ov_funnel.png  tip offset / tilt at successive entry planes (100 ... 0 mm before the face), policy vs expert
  ov_init.png    outcome vs start-state randomization (in-hand shift / pitch, ring pose, approach side)
  ov_nn.png      outcome vs nearest-training-init distance (all features / ring-only / in-hand-only)
  ov_bias.png    the constant entry-plane bias (du about -3 mm): by side, vs ring yaw, vs world frame
  ov_ring.png    ring displacement (the policy drags / topples the tripod) and contact statistics
Writes overview_stats.json (numbers quoted in the index).
"""
import json
import os
import sys

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *  # noqa: E402,F401
from lodsampling.entry_plane import entry_crossing  # noqa: E402

CLR = CLEAR_MM
STAGE_COL = {"success": "tab:blue", "contact": "tab:red", "not_reached": "tab:orange", "no_contact": "tab:green",
             "dropped": "k"}


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def load_all():
    pol, exp = load("eval/pol_c3"), load("expert/test_c3")
    st = start_info("test")
    seeds = sorted(pol)[:100]
    rows = []
    for sd in seeds:
        p, e, s = pol[sd], exp[sd], st[sd]
        ev, ee = entry(p["z"]), entry(e["z"])
        S = ring_series(p["z"], int(s["side"]))
        disp = np.linalg.norm(p["z"]["center"] - p["z"]["center"][0], axis=1) * 1e3
        end = p["through_step"] if p["through"] else len(disp) - 1
        a = s["ring_R"][:, 0]
        c = p["z"]["contact"]
        rows.append(dict(
            seed=sd, side=int(s["side"]), stage=stage(p, ev), ok=bool(p["through"]), exp_ok=bool(e["through"]),
            n_steps=p["n_steps"], n_contact=int(c.sum()), first_contact=int(np.argmax(c)) if c.any() else -1,
            du=ev["du"] * 1e3, dv=ev["dv"] * 1e3, tilt=ev["tilt"], reached=bool(ev["reached"]),
            du_e=ee["du"] * 1e3, dv_e=ee["dv"] * 1e3, reached_e=bool(ee["reached"]),
            disp_max=float(disp.max()), disp_at_end=float(disp[min(end, len(disp) - 1)]),
            dy=s["dy"] * 1e3, dz=s["dz"] * 1e3, theta=np.degrees(s["theta"]),
            cx=s["center"][0] * 1e3, cy=s["center"][1] * 1e3, yaw=float(np.degrees(np.arctan2(a[1], a[0])) % 180),
            tip_x=s["tip"][0] * 1e3, tip_y=s["tip"][1] * 1e3, tip_z=s["tip"][2] * 1e3,
            d0=S["dist"][0], u0=S["u"][0], v0=S["v"][0],
            world_off=(ev["du"] * p["z"]["R"][ev["frame"], :, 1] + ev["dv"] * p["z"]["R"][ev["frame"], :, 2]) * 1e3
            if ev["reached"] else np.full(3, np.nan),
            frame=ev["frame"]))
    return rows


def col(rows, k):
    return np.array([r[k] for r in rows])


def fig_entry(rows):
    fig, axs = plt.subplots(1, 3, figsize=(17, 5.6))
    hh = CLR
    for ax, lim, title in ((axs[0], 32, "all (±32 mm)"), (axs[1], 9, "zoom (±9 mm)")):
        ax.add_patch(plt.Rectangle((-hh, -hh), 2 * hh, 2 * hh, fill=False, ls="--", color="k", lw=1))
        e = np.array([[r["du_e"], r["dv_e"]] for r in rows if r["reached_e"]])
        ax.scatter(e[:, 0], e[:, 1], s=14, c="0.65", label=f"expert ({len(e)})")
        for stg in ("success", "contact", "not_reached"):
            for sd_, mk in ((1, "o"), (-1, "^")):
                m = [r for r in rows if r["reached"] and r["stage"] == stg and r["side"] == sd_]
                if m:
                    ax.scatter([r["du"] for r in m], [r["dv"] for r in m], s=26, marker=mk, c=STAGE_COL[stg],
                               label=f"policy {stg}, side {sd_:+d} ({len(m)})")
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect("equal")
        ax.set_xlabel("du at entry plane (mm)")
        ax.set_ylabel("dv (mm, + up)")
        ax.set_title(f"entry-plane crossing, {title}; dashed box = ±{CLR:.0f} mm clearance", fontsize=9)
        ax.grid(alpha=0.3)
    axs[0].legend(fontsize=6.5, loc="lower right")
    ax = axs[2]
    w = np.array([max(abs(r["du"]), abs(r["dv"])) for r in rows if r["reached"]])
    we = np.array([max(abs(r["du_e"]), abs(r["dv_e"])) for r in rows if r["reached_e"]])
    bins = np.logspace(-1, 1.6, 26)
    ax.hist(we, bins=bins, color="0.65", alpha=0.8, label="expert")
    ax.hist(w, bins=bins, color="tab:red", alpha=0.6, label="policy")
    ax.axvline(CLR, color="g", ls="--")
    ax.set_xscale("log")
    ax.set_xlabel("worst-axis offset at entry plane max(|du|,|dv|) (mm, log)")
    ax.set_ylabel("rollouts")
    ax.legend()
    ax.set_title("size of the entry-plane error", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "ov_entry.png"), dpi=90)
    plt.close(fig)


def funnel_stats():
    """offset / tilt at successive planes eps mm before the entry face (first inward crossing, side = approach side)"""
    pol, exp, st = load("eval/pol_c3"), load("expert/test_c3"), start_info("test")
    seeds = sorted(pol)[:100]
    eps_list = [150, 100, 60, 40, 25, 15, 8, 3, 0]
    out = {}
    for name, run in (("policy", pol), ("expert", exp)):
        res = {e: [] for e in eps_list}
        for sd in seeds:
            z = run[sd]["z"]
            sg = int(st[sd]["side"])
            for e in eps_list:
                ev = entry_crossing(z["tip"], z["axis"], z["side"], z["center"], z["R"], face=FACE, eps=e * 1e-3,
                                    dt=0.05, window=0.2, sides=(sg,))
                if ev["reached"]:
                    res[e].append((ev["du"] * 1e3, ev["dv"] * 1e3, ev["tilt"], pol[sd]["through"], sd))
        out[name] = res
    return eps_list, out


def fig_funnel():
    eps_list, F = funnel_stats()
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.6))
    stats_out = {}
    for ax_i, (key, title) in enumerate((("w", "worst-axis offset max(|du|,|dv|) (mm)"), ("t", "tilt (deg)"))):
        ax = axs[ax_i]
        for name, colr in (("policy", "tab:red"), ("expert", "0.4")):
            rows_by_eps = F[name]
            xs, p50, p90 = [], [], []
            for e in eps_list:
                arr = np.array([(max(abs(a), abs(b)), t) for a, b, t, _, _ in rows_by_eps[e]])
                if not len(arr):
                    continue
                v = arr[:, 0] if key == "w" else arr[:, 1]
                xs.append(e)
                p50.append(np.percentile(v, 50))
                p90.append(np.percentile(v, 90))
            ax.plot(xs, p50, "-o", color=colr, label=f"{name} p50")
            ax.plot(xs, p90, "--s", color=colr, label=f"{name} p90", ms=4)
            stats_out[(name, key)] = dict(zip(xs, zip(p50, p90)))
        ax.set_xscale("symlog", linthresh=5)
        ax.invert_xaxis()
        ax.set_yscale("log")
        ax.set_xlabel("distance of the plane in front of the entry face (mm)")
        ax.set_title(title, fontsize=9)
        ax.grid(alpha=0.3)
        if key == "w":
            ax.axhline(CLR, color="g", ls="--")
        ax.legend(fontsize=7)
    ax = axs[2]
    for name, colr in (("policy", "tab:red"), ("expert", "0.4")):
        ax.plot(eps_list, [len(F[name][e]) for e in eps_list], "-o", color=colr, label=name)
    ax.set_xscale("symlog", linthresh=5)
    ax.invert_xaxis()
    ax.set_title("rollouts with a crossing of that plane (of 100)", fontsize=9)
    ax.set_xlabel("distance of the plane in front of the entry face (mm)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "ov_funnel.png"), dpi=90)
    plt.close(fig)
    return {f"{k[0]}_{k[1]}": {str(e): [round(x, 2) for x in v] for e, v in d.items()} for k, d in stats_out.items()}


def rate_str(k, n):
    lo, hi = wilson(k, n)
    return f"{k}/{n} = {k / max(n, 1):.2f} [{lo:.2f}, {hi:.2f}]"


def train_info():
    with h5py.File(os.path.join(RUNS, "data/mimicgen/demo_c3/threading_d1.hdf5"), "r") as f:
        seeds = sorted(int(f["data"][k].attrs["seed"]) for k in f["data"])
    dst = start_info("demo")
    D = []
    for sd in seeds:
        s = dst[sd]
        a = s["ring_R"][:, 0]
        D.append(dict(seed=sd, side=int(s["side"]), dy=s["dy"] * 1e3, dz=s["dz"] * 1e3, theta=np.degrees(s["theta"]),
                      cx=s["center"][0] * 1e3, cy=s["center"][1] * 1e3,
                      yaw=float(np.degrees(np.arctan2(a[1], a[0])) % 180), tip=s["tip"], ring_a=a,
                      u0=float((s["tip"] - s["center"]) @ s["ring_R"][:, 1] * 1e3),
                      v0=float((s["tip"] - s["center"]) @ s["ring_R"][:, 2] * 1e3)))
    return D


def fig_init(rows, D):
    ok = col(rows, "ok")
    vars_ = [("dy", "in-hand shift along needle axis (mm)"), ("dz", "in-hand vertical shift (mm)"),
             ("theta", "in-hand pitch (deg)"), ("cx", "ring centre x (mm)"), ("cy", "ring centre y (mm)"),
             ("yaw", "ring yaw (deg, mod 180; side +1 = 74-149, side -1 = 32-76)"),
             ("u0", "start tip offset u from the hole axis (mm)"), ("v0", "start tip offset v (mm)")]
    fig, axs = plt.subplots(3, 4, figsize=(18, 12))
    out = {}
    for ax, (k, lab) in zip(axs.ravel()[:8], vars_):
        x = col(rows, k)
        xt = np.array([d[k] for d in D])
        q = np.quantile(x, [0, 1 / 3, 2 / 3, 1])
        ax.plot(xt, np.full(len(xt), -0.12), "|", color="0.5", ms=8, label="100 training demos")
        rng = np.random.default_rng(0)
        for stg, yb in (("success", 1.08), ("contact", 1.0), ("not_reached", 0.92)):
            m = np.array([r["stage"] == stg for r in rows])
            ax.scatter(x[m], yb + 0.03 * rng.standard_normal(m.sum()) * 0 + 0.0, s=18, c=STAGE_COL[stg], alpha=0.7)
        cs, rs, lo, hi = [], [], [], []
        for j in range(3):
            sel = (x >= q[j]) & ((x < q[j + 1]) if j < 2 else (x <= q[j + 1]))
            kk, n = int(ok[sel].sum()), int(sel.sum())
            l, h = wilson(kk, n)
            cs.append(x[sel].mean())
            rs.append(kk / n)
            lo.append(kk / n - l)
            hi.append(h - kk / n)
            out.setdefault(k, []).append((float(q[j]), float(q[j + 1]), rate_str(kk, n)))
        ax.errorbar(cs, rs, yerr=[lo, hi], fmt="ks-", capsize=4, label="success rate per tercile")
        ax.set_ylim(-0.2, 1.2)
        ax.set_yticks([0, 0.5, 1])
        ax.set_xlabel(lab)
        ax.set_ylabel("success rate (squares)", fontsize=8)
        ax.grid(alpha=0.3)
    ax = axs[2, 0]
    # side
    for j, sd_ in enumerate((1, -1)):
        m = col(rows, "side") == sd_
        kk, n = int(ok[m].sum()), int(m.sum())
        l, h = wilson(kk, n)
        ax.bar(j, kk / n, yerr=[[kk / n - l], [h - kk / n]], capsize=5, color="tab:blue", alpha=0.7)
        ax.text(j, 0.02, f"{kk}/{n}\n(train share {np.mean([d['side'] == sd_ for d in D]):.2f})", ha="center", fontsize=8)
        out.setdefault("side", []).append(rate_str(kk, n))
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["approach side +1", "approach side -1"])
    ax.set_ylabel("success rate")
    ax.set_ylim(0, 1)
    ax = axs[2, 1]
    xt = np.array([[d["cx"], d["cy"]] for d in D])
    ax.scatter(xt[:, 0], xt[:, 1], c="0.7", s=22, label="training demos")
    for stg in ("success", "contact", "not_reached"):
        m = np.array([r["stage"] == stg for r in rows])
        ax.scatter(col(rows, "cx")[m], col(rows, "cy")[m], c=STAGE_COL[stg], s=22, label=f"test {stg}")
    ax.set_xlabel("ring centre x (mm)")
    ax.set_ylabel("ring centre y (mm)")
    ax.set_aspect("equal")
    ax.legend(fontsize=7)
    ax.set_title("ring placement: coverage by the 100 demos", fontsize=9)
    axs[2, 2].axis("off")
    axs[2, 3].axis("off")
    axs[2, 2].text(0, 0.5, "grey ticks (y=-0.12): the 100 training demos\nsquares: success rate per tercile of the test inits\n(error bars: Wilson 95 %)\n\n"
                           "dots: each of the 100 test inits,\nblue = success (top row),\nred = contact failure (middle),\norange = not reached (bottom)",
                   fontsize=9, va="center")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "ov_init.png"), dpi=85)
    plt.close(fig)
    return out


def nn_features(d_rows, kind):
    """standardized features per start state; kind: all (as analyze.py) | ring | hand."""
    out = []
    for r in d_rows:
        ay = np.arctan2(r["side"] * r["ring_a"][1], r["side"] * r["ring_a"][0])
        if kind == "all":
            f = [r["cx"] * 1e-3, r["cy"] * 1e-3, np.cos(ay) * 0.1, np.sin(ay) * 0.1, *r["tip"], r["theta"] * 1e-2]
        elif kind == "ring":
            f = [r["cx"] * 1e-3, r["cy"] * 1e-3, np.cos(ay) * 0.1, np.sin(ay) * 0.1]
        else:
            f = [r["dy"] * 1e-3, r["dz"] * 1e-3, r["theta"] * 1e-2]
        out.append(f)
    return np.array(out)


def fig_nn(rows, D):
    tz = start_info("test")
    T = []
    for r in rows:
        s = tz[r["seed"]]
        T.append(dict(seed=r["seed"], side=int(s["side"]), dy=s["dy"] * 1e3, dz=s["dz"] * 1e3, theta=np.degrees(s["theta"]),
                      cx=s["center"][0] * 1e3, cy=s["center"][1] * 1e3, tip=s["tip"], ring_a=s["ring_R"][:, 0]))
    ok = col(rows, "ok")
    fig, axs = plt.subplots(1, 3, figsize=(17, 4.8))
    out = {}
    for ax, (kind, title) in zip(axs, (("all", "all features (as tables.md)"), ("ring", "ring pose only (x, y, approach direction)"),
                                       ("hand", "in-hand only (dy, dz, pitch)"))):
        Fd, Ft = nn_features(D, kind), nn_features(T, kind)
        sc = Fd.std(0)
        sd_ = np.array([d["side"] for d in D])
        nn = []
        for i, t in enumerate(T):
            Dist = np.linalg.norm((Fd - Ft[i]) / sc, axis=1) + (1e3 * (sd_ != t["side"]) if kind != "hand" else 0)
            nn.append(Dist.min())
        nn = np.array(nn)
        rho, p = stats.spearmanr(nn, ok)
        q = np.quantile(nn, [0, 1 / 3, 2 / 3, 1])
        rng = np.random.default_rng(1)
        for stg in ("success", "contact", "not_reached"):
            m = np.array([r["stage"] == stg for r in rows])
            ax.scatter(nn[m], {"success": 1.0, "contact": 0.5, "not_reached": 0.0}[stg] + 0.06 * rng.standard_normal(m.sum()),
                       c=STAGE_COL[stg], s=22, alpha=0.8, label=stg)
        txt = []
        for j in range(3):
            sel = (nn >= q[j]) & ((nn < q[j + 1]) if j < 2 else (nn <= q[j + 1]))
            txt.append(rate_str(int(ok[sel].sum()), int(sel.sum())))
            ax.axvline(q[j], color="0.7", lw=0.6)
            ax.text((q[j] + q[j + 1]) / 2, 1.25, f"{int(ok[sel].sum())}/{int(sel.sum())}", ha="center", fontsize=9)
        ax.set_ylim(-0.3, 1.4)
        ax.set_yticks([0, 0.5, 1])
        ax.set_yticklabels(["not reached", "contact", "success"])
        ax.set_xlabel("standardized distance to the nearest training start state")
        ax.set_title(f"{title}; Spearman rho(success) = {rho:+.2f} (p={p:.2f})", fontsize=9)
        ax.grid(alpha=0.3)
        out[kind] = dict(spearman=float(rho), p=float(p), terciles=txt, edges=[float(v) for v in q])
    axs[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "ov_nn.png"), dpi=90)
    plt.close(fig)
    return out


def fig_bias(rows):
    R = [r for r in rows if r["reached"]]
    du, dv = col(R, "du"), col(R, "dv")
    side = col(R, "side")
    fig, axs = plt.subplots(2, 3, figsize=(16, 9))
    ax = axs[0, 0]
    bins = np.linspace(-30, 30, 31)
    ax.hist([du[side == 1], du[side == -1]], bins=bins, stacked=True, color=["tab:blue", "tab:orange"], label=["side +1", "side -1"])
    ax.axvline(0, color="k")
    ax.axvline(du.mean(), color="r", ls="--", label=f"mean {du.mean():+.1f}")
    ax.axvline(np.median(du), color="m", ls=":", label=f"median {np.median(du):+.1f}")
    ax.set_title("du at entry plane (mm), policy, all that reached", fontsize=9)
    ax.legend(fontsize=7)
    ax = axs[0, 1]
    ax.hist([dv[side == 1], dv[side == -1]], bins=bins, stacked=True, color=["tab:blue", "tab:orange"])
    ax.axvline(0, color="k")
    ax.axvline(dv.mean(), color="r", ls="--", label=f"mean {dv.mean():+.1f}")
    ax.axvline(np.median(dv), color="m", ls=":", label=f"median {np.median(dv):+.1f}")
    ax.set_title("dv at entry plane (mm)", fontsize=9)
    ax.legend(fontsize=7)
    out = {}
    for nm, v in (("du", du), ("dv", dv)):
        for sd_ in (1, -1):
            x = v[side == sd_]
            out[f"{nm}_side{sd_:+d}"] = dict(n=int(len(x)), mean=float(x.mean()), median=float(np.median(x)),
                                              frac_neg=float(np.mean(x < 0)), p50_abs=float(np.median(np.abs(x))))
        out[nm] = dict(mean=float(v.mean()), median=float(np.median(v)), frac_neg=float(np.mean(v < 0)),
                       ttest_p=float(stats.ttest_1samp(v, 0).pvalue), wilcoxon_p=float(stats.wilcoxon(v).pvalue),
                       sign_p=float(stats.binomtest(int((v < 0).sum()), len(v), 0.5).pvalue))
        # robust: 20 % trimmed mean
        out[nm]["trimmed_mean_20"] = float(stats.trim_mean(v, 0.2))
        out[nm]["bootstrap_95_mean"] = [float(x) for x in np.percentile(
            [np.random.default_rng(i).choice(v, len(v)).mean() for i in range(2000)], [2.5, 97.5])]
    ax = axs[0, 2]
    yaw = col(R, "yaw")
    for sd_, c in ((1, "tab:blue"), (-1, "tab:orange")):
        m = side == sd_
        ax.scatter(yaw[m], du[m], c=c, s=22, label=f"du side {sd_:+d}")
        ax.scatter(yaw[m], dv[m], c=c, s=22, marker="x", label=f"dv side {sd_:+d}")
    ax.axhline(0, color="k")
    ax.set_ylim(-32, 32)
    ax.set_xlabel("ring yaw (deg mod 180)")
    ax.set_title("entry offsets vs ring yaw", fontsize=9)
    ax.legend(fontsize=7)
    # world-frame offset vector at entry
    W = np.array([r["world_off"] for r in R])
    ax = axs[1, 0]
    ax.scatter(W[:, 0], W[:, 1], c=np.where(side == 1, "tab:blue", "tab:orange"), s=22)
    ax.axhline(0, color="k", lw=0.6)
    ax.axvline(0, color="k", lw=0.6)
    ax.set_xlim(-32, 32)
    ax.set_ylim(-32, 32)
    ax.set_aspect("equal")
    ax.set_xlabel("world x offset at entry (mm)")
    ax.set_ylabel("world y offset (mm)")
    ax.set_title(f"entry offset in the WORLD frame (xy); mean ({W[:, 0].mean():+.1f}, {W[:, 1].mean():+.1f}, z {W[:, 2].mean():+.1f}) mm", fontsize=9)
    out["world_mean_xyz"] = [float(x) for x in W.mean(0)]
    out["world_std_xyz"] = [float(x) for x in W.std(0)]
    ax = axs[1, 1]
    kind_ok = np.array([r["ok"] for r in R])
    ax.scatter(du[kind_ok], dv[kind_ok], c="tab:blue", s=24, label="success")
    ax.scatter(du[~kind_ok], dv[~kind_ok], c="tab:red", s=24, label="failure")
    ax.set_xlim(-9, 9)
    ax.set_ylim(-9, 9)
    ax.set_aspect("equal")
    ax.add_patch(plt.Rectangle((-CLR, -CLR), 2 * CLR, 2 * CLR, fill=False, ls="--", color="k"))
    ax.axvline(du.mean(), color="r", ls="--")
    ax.set_title("zoom ±9 mm; red dashed = mean du", fontsize=9)
    ax.legend(fontsize=7)
    ax.set_xlabel("du (mm)")
    ax.set_ylabel("dv (mm)")
    ax = axs[1, 2]
    pe = [r for r in rows if r["reached_e"]]
    ax.hist([col(pe, "du_e")], bins=np.linspace(-3, 3, 25), color="0.5")
    ax.set_title(f"expert du at the plane (mm): mean {col(pe, 'du_e').mean():+.2f}", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "ov_bias.png"), dpi=85)
    plt.close(fig)
    return out


def fig_ring(rows):
    ok = col(rows, "ok")
    dm = col(rows, "disp_max")
    de = col(rows, "disp_at_end")
    fig, axs = plt.subplots(1, 3, figsize=(17, 4.8))
    ax = axs[0]
    bins = np.logspace(-1, 3.2, 28)
    ax.hist([dm[ok], dm[~ok]], bins=bins, color=["tab:blue", "tab:red"], label=["success", "failure"], stacked=True)
    ax.set_xscale("log")
    ax.axvline(1, color="k", ls=":")
    ax.set_xlabel("max ring displacement during the rollout (mm, log)")
    ax.set_ylabel("rollouts")
    ax.set_title("ring (tripod) displacement; expert: 0.0 mm in 99 of 100 test runs", fontsize=9)
    ax.legend()
    ax = axs[1]
    nc = col(rows, "n_contact")
    for stg in ("success", "contact", "not_reached"):
        m = np.array([r["stage"] == stg for r in rows])
        ax.scatter(nc[m], dm[m] + 0.05, c=STAGE_COL[stg], s=22, label=stg, alpha=0.8)
    ax.set_xscale("symlog", linthresh=1)
    ax.set_yscale("log")
    ax.set_xlabel("ring-contact steps")
    ax.set_ylabel("max ring displacement (mm) + 0.05")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    ax = axs[2]
    bins2 = np.arange(0, 205, 10)
    ax.hist([col([r for r in rows if r["ok"]], "n_steps"), col([r for r in rows if not r["ok"]], "n_steps")], bins=bins2,
            color=["tab:blue", "tab:red"], stacked=True, label=["success (stops at success)", "failure (200 = horizon)"])
    ax.set_xlabel("episode length (steps)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "ov_ring.png"), dpi=90)
    plt.close(fig)
    S = [r for r in rows if r["ok"]]
    F = [r for r in rows if not r["ok"]]
    return dict(
        moved_gt1_all=int((dm > 1).sum()), moved_gt10_all=int((dm > 10).sum()), moved_gt100_all=int((dm > 100).sum()),
        moved_gt1_success=int(sum(r["disp_max"] > 1 for r in S)), moved_gt10_success=int(sum(r["disp_max"] > 10 for r in S)),
        moved_gt10_success_at_end=int(sum(r["disp_at_end"] > 10 for r in S)),
        moved_gt1_fail=int(sum(r["disp_max"] > 1 for r in F)), moved_gt10_fail=int(sum(r["disp_max"] > 10 for r in F)),
        moved_gt100_fail=int(sum(r["disp_max"] > 100 for r in F)), n_success=len(S), n_fail=len(F),
        median_contact_steps_fail=float(np.median([r["n_contact"] for r in F])),
        success_rows=[(r["seed"], round(r["disp_max"], 1), round(r["disp_at_end"], 1), r["n_contact"]) for r in S if r["disp_max"] > 1])


if __name__ == "__main__":
    rows = load_all()
    D = train_info()
    out = {}
    fig_entry(rows)
    out["funnel"] = fig_funnel()
    out["init"] = fig_init(rows, D)
    out["nn"] = fig_nn(rows, D)
    out["bias"] = fig_bias(rows)
    out["ring"] = fig_ring(rows)
    json.dump(out, open(os.path.join(HERE, "overview_stats.json"), "w"), indent=1)
    json.dump([{k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in r.items()} for r in rows],
              open(os.path.join(HERE, "test_rows.json"), "w"))
    print(json.dumps(out, indent=1)[:6000])
