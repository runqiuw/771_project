"""E09: entry-plane metric + in-grasp slip on the replayed demo geometry (extract.py output).

Windows (envs/win-p1) or WSL; numpy + matplotlib only:
    PYTHONPATH=src "$PY" experiments/E09_demo_audit/analyze.py
Writes runs/E09_demo_audit/{task}_events.csv, experiments/E09_demo_audit/tables.md and figs/.
"""
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(PROJ, "src"))
from lodsampling.entry_plane import (RINGS_MM, SQUARE, THREADING, all_crossings,  # noqa: E402
                                     entry_crossing, fit_margins, in_box)

RAW = os.path.join(PROJ, "runs", "E09_demo_audit", "raw")
FIG = os.path.join(HERE, "figs")
DT = 0.05                      # 20 Hz control, one recorded state per control step
EPS = 1e-3
WINDOW = 0.03                  # crossing must be within +-30 mm of the hole axis (ring outer half 12 mm)
GATES = (np.inf, 0.2, 0.1, 0.05, 0.03, 0.02, 0.01)
WINDOWS = (0.012, 0.02, 0.03, np.inf)
EPSS = (-0.002, 0.0, 0.0005, 0.001, 0.002, 0.005)   # < 0: plane inside the opening
CFG = {"threading": dict(THREADING, sides=None, rot=False),
       "square": dict(SQUARE, sides=(1,), rot=True)}


def load(task):
    files = sorted(glob.glob(f"{RAW}/{task}_*.npz"), key=lambda p: int(p.rsplit("_", 1)[1][:-4]))
    return [(int(p.rsplit("_", 1)[1][:-4]), dict(np.load(p))) for p in files]


def event(z, c, **kw):
    kw.setdefault("eps", EPS)
    kw.setdefault("window", WINDOW)
    fn = kw.pop("fn", entry_crossing)
    return fn(z["tip"], z["axis"], z["side"], z["center"], z["R"], face=c["face"],
              dt=DT, sides=c["sides"], hole_half=c["hole_half"], **kw)


def lateral(z):
    rel = z["tip"] - z["center"]
    return (np.sum(rel * z["R"][:, :, 0], -1), np.sum(rel * z["R"][:, :, 1], -1),
            np.sum(rel * z["R"][:, :, 2], -1))


def slip(z, t_end):
    """Pose of the inserted part in the gripper0_grip_site frame, relative to the lift frame."""
    G, gp = z["grip_mat"].astype(np.float64), z["grip_pos"].astype(np.float64)
    tip_g = np.einsum("tji,tj->ti", G, z["tip"] - gp)
    ax_g = np.einsum("tji,tj->ti", G, z["axis"])
    pc = z["part_center"]
    up = np.nonzero(pc[:, 2] >= pc[0, 2] + 0.02)[0]
    if len(up) == 0:
        return None
    tl = int(up[0])
    t_end = max(t_end, tl + 1)
    seg = slice(tl, t_end + 1)
    d = np.linalg.norm(tip_g[seg] - tip_g[tl], axis=1)
    ang = np.degrees(np.arccos(np.clip(np.sum(ax_g[seg] * ax_g[tl], 1), -1, 1)))
    fin = tip_g[t_end]
    far = np.nonzero(np.linalg.norm(tip_g[seg] - fin, axis=1) > 1e-3)[0]
    settle = int(far[-1] + 1) if len(far) else 0          # frames after lift until within 1 mm of final
    return dict(t_lift=tl, drift_end=float(d[-1]), drift_max=float(d.max()), ang_end=float(ang[-1]),
                settle=settle, drift=d, tip_g_end=fin, tip_g_lift=tip_g[tl],
                post=float(np.linalg.norm(tip_g[-1] - fin)), open_min=float(z["open"][tl:].min()))


def pct(x, q=(50, 90, 99)):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return "/".join(f"{np.percentile(x, k):.2f}" for k in q) if len(x) else "-"


def analyse(task):
    c = CFG[task]
    demos = load(task)
    rows, slips = [], []
    for di, z in demos:
        ev = event(z, c)
        s, du, dv = lateral(z)
        cf = np.nonzero(z["contact"])[0]
        t_c = int(cf[0]) if len(cf) else -1
        r = dict(demo=di, T=len(s), **{k: ev[k] for k in ("reached", "t", "frame", "sign", "du", "dv", "speed",
                                                           "roll", "tilt", "through")})
        r["t_contact"] = t_c
        a0 = z["R"][0][:, 1]          # in-plane axis u (horizontal for both tasks)
        r["target_yaw"] = float(np.degrees(np.arctan2(a0[1], a0[0])))
        r["target_x"], r["target_y"] = float(z["center"][0][0]), float(z["center"][0][1])
        # every inward crossing; the "final entry" is the last one before the tip is first
        # beyond the far face inside the opening (the attempt that actually goes in)
        cr = event(z, c, fn=all_crossings)
        r["n_cross"] = len(cr)
        t_thr = ev["t_through"] if ev["reached"] else -1
        r["t_through"] = t_thr
        fin = [e for e in cr if 0 <= t_thr and e["frame"] <= t_thr]
        if fin:
            f_ = fin[-1]
            r["f_du"], r["f_dv"], r["f_frame"] = f_["du"], f_["dv"], f_["frame"]
            r["f_roll"], r["f_tilt"], r["f_speed"] = f_["roll"], f_["tilt"], f_["speed"]
            r["f_contact_during"] = bool(z["contact"][max(f_["frame"] - 1, 0)])
            r["f_contact_free_since_first"] = bool(t_c < 0 or t_c >= f_["frame"])
        else:
            r["f_du"] = r["f_dv"] = np.nan
            r["f_frame"] = -1
        r["contact_any_first"] = int(np.argmax(z["contact_any"])) if z["contact_any"].any() else -1
        if ev["reached"]:
            m_roll, m_tilt = fit_margins(ev, c["part_half"], c["hole_half"], c["depth"], c["rot"])
            r["fit_roll"], r["fit_tilt"] = float(m_roll.min()), float(m_tilt.min())
            # contact strictly before the crossing interval / inside it / after
            r["pre_contact"] = bool(t_c < 0 or t_c >= ev["frame"])
            r["contact_before"] = bool(0 <= t_c <= ev["frame"] - 1)
        else:
            r["fit_roll"] = r["fit_tilt"] = np.nan
            r["pre_contact"] = r["contact_before"] = False
        # last contact-free frame on the approach: lateral offset there
        if t_c > 0:
            r["s_pre"], r["du_pre"], r["dv_pre"] = float(s[t_c - 1]), float(du[t_c - 1]), float(dv[t_c - 1])
        else:
            r["s_pre"] = r["du_pre"] = r["dv_pre"] = np.nan
        sl = slip(z, ev["frame"] if ev["reached"] else len(s) - 1)
        if sl:
            r.update({k: sl[k] for k in ("t_lift", "drift_end", "drift_max", "ang_end", "settle", "post", "open_min")})
            r["tip_g_end"] = sl["tip_g_end"].tolist()
            slips.append(sl)
        if ev["reached"]:
            t = ev["frame"]
            r["_hand"] = (z["grip_pos"][t].astype(float), z["grip_mat"][t].astype(float),
                          z["center"][t].astype(float), z["R"][t].astype(float),
                          z["tip"][t].astype(float))
        r["sens_gate"] = []
        for g in GATES:
            e = event(z, c, speed_gate=g)
            r["sens_gate"].append((e["reached"], e["du"], e["dv"]))
        r["sens_win"] = [(lambda e: (e["reached"], e["du"], e["dv"]))(event(z, c, window=w)) for w in WINDOWS]
        r["sens_eps"] = [(lambda e: (e["reached"], e["du"], e["dv"]))(event(z, c, eps=e_)) for e_ in EPSS]
        rows.append(r)
    # Hand-implied offset: where the tip would be if every demo held the part at the MEAN
    # in-grasp tip position (removes grasp variability / slip, keeps the EE trajectory).
    H = [r for r in rows if "_hand" in r and "tip_g_end" in r]
    mg = np.mean([r["tip_g_end"] for r in H], 0)
    for r in H:
        gp, G, cen, Rf, tip = r["_hand"]
        rel = gp + G @ mg - cen
        r["h_du"], r["h_dv"] = float(rel @ Rf[:, 1]), float(rel @ Rf[:, 2])
        dg = G @ (np.asarray(r["tip_g_end"]) - mg)              # grasp deviation in world
        r["g_du"], r["g_dv"] = float(dg @ Rf[:, 1]), float(dg @ Rf[:, 2])
    return rows, slips


def shares(du, dv):
    off = np.c_[du, dv]
    return [float(np.mean(in_box(off, r * 1e-3))) for r in RINGS_MM]


def table(task, rows):
    n = len(rows)
    R = [r for r in rows if r["reached"]]
    du = np.array([r["du"] for r in R]) * 1e3
    dv = np.array([r["dv"] for r in R]) * 1e3
    out = [f"## {task} D1 ({n} demos)\n"]
    out.append("| quantity | value |\n|---|---|")
    out.append(f"| reach rate (eps 1 mm, window 30 mm, no gate) | {len(R)}/{n} = {len(R)/n:.3f} |")
    sh = shares(du * 1e-3, dv * 1e-3)
    out.append(f"| inside 3 / 1 / 0.5 mm box (of reached) | {sh[0]:.3f} / {sh[1]:.3f} / {sh[2]:.3f} |")
    out.append(f"| inside 3 / 1 / 0.5 mm box (of all demos) | " + " / ".join(f"{s*len(R)/n:.3f}" for s in sh) + " |")
    out.append(f"| abs du, abs dv mm p50/p90/p99 | {pct(np.abs(du))} ; {pct(np.abs(dv))} |")
    out.append(f"| max(abs du, abs dv) mm p50/p90/p99 | {pct(np.maximum(abs(du), abs(dv)))} |")
    out.append(f"| mean du, dv mm (bias) | {du.mean():.2f}, {dv.mean():.2f} (sd {du.std():.2f}, {dv.std():.2f}) |")
    out.append(f"| abs roll deg p50/p90/p99 | {pct([abs(r['roll']) for r in R])} |")
    out.append(f"| tilt deg p50/p90/p99 | {pct([r['tilt'] for r in R])} |")
    out.append(f"| tip speed at crossing m/s p50/p90/p99 | {pct([r['speed'] for r in R])} |")
    fr = np.array([r["fit_roll"] for r in R]) * 1e3
    ft = np.array([r["fit_tilt"] for r in R]) * 1e3
    out.append(f"| cross-section fits (offset + roll) | {np.mean(fr > 0):.3f} (min margin mm p50 {np.median(fr):.2f}) |")
    out.append(f"| fits incl. tilt over full depth | {np.mean(ft > 0):.3f} (p50 {np.median(ft):.2f}) |")
    out.append(f"| goes on through the opening | {np.mean([r['through'] for r in R]):.3f} |")
    out.append(f"| contact (part vs target) before the crossing interval | {np.mean([r['contact_before'] for r in R]):.3f} |")
    out.append(f"| contact inside the crossing interval (frame-1, frame] | {np.mean([r['t_contact'] == r['frame'] for r in R]):.3f} |")
    out.append(f"| crossing is pre-contact (first contact at/after crossing frame) | {np.mean([r['pre_contact'] for r in R]):.3f} |")
    tc = np.array([r["t_contact"] - r["t"] for r in R if r["t_contact"] >= 0])
    out.append(f"| first contact minus crossing, frames p10/p50/p90 | {pct(tc, (10, 50, 90))} |")
    F = [r for r in rows if r["f_frame"] >= 0]
    fdu, fdv = np.array([r["f_du"] for r in F]) * 1e3, np.array([r["f_dv"] for r in F]) * 1e3
    out.append(f"| tip ends up beyond the far face inside the opening | {len(F)}/{n} |")
    out.append(f"| inward crossings per demo p50/p90/max | {pct([r['n_cross'] for r in rows], (50, 90, 100))} |")
    out.append(f"| first crossing is the one that goes in | {np.mean([r['f_frame'] == r['frame'] for r in F]):.3f} |")
    shf = shares(fdu * 1e-3, fdv * 1e-3)
    out.append(f"| FINAL entry crossing: inside 3 / 1 / 0.5 mm box | {shf[0]:.3f} / {shf[1]:.3f} / {shf[2]:.3f} |")
    out.append(f"| FINAL entry: max(abs du, abs dv) mm p50/p90/p99 | {pct(np.maximum(abs(fdu), abs(fdv)))} |")
    out.append(f"| FINAL entry: abs roll / tilt deg p50 | {np.median([abs(r['f_roll']) for r in F]):.2f} / {np.median([r['f_tilt'] for r in F]):.2f} |")
    out.append(f"| FINAL entry: part-target contact in the frame before | {np.mean([r['f_contact_during'] for r in F]):.3f} |")
    out.append(f"| FINAL entry with no contact at all before it | {np.mean([r['f_contact_free_since_first'] for r in F]):.3f} |")
    srch = [r["t_through"] - r["t_contact"] for r in F if r["t_contact"] >= 0]
    out.append(f"| first contact -> tip through, frames p10/p50/p90 | {pct(srch, (10, 50, 90))} |")
    out.append(f"| contact-free until tip is through (first contact >= t_through) | {np.mean([r['t_contact'] < 0 or r['t_contact'] >= r['t_through'] for r in F]):.3f} |")
    Hh = [r for r in R if "h_du" in r]
    hdu, hdv = np.array([r["h_du"] for r in Hh]) * 1e3, np.array([r["h_dv"] for r in Hh]) * 1e3
    gdu, gdv = np.array([r["g_du"] for r in Hh]) * 1e3, np.array([r["g_dv"] for r in Hh]) * 1e3
    a_du, a_dv = np.array([r["du"] for r in Hh]) * 1e3, np.array([r["dv"] for r in Hh]) * 1e3
    shh = shares(hdu * 1e-3, hdv * 1e-3)
    out.append(f"| first crossing, hand-implied offset (mean grasp): inside 3 / 1 / 0.5 mm | {shh[0]:.3f} / {shh[1]:.3f} / {shh[2]:.3f} |")
    out.append(f"| hand-implied max(abs du,dv) mm p50/p90/p99 | {pct(np.maximum(abs(hdu), abs(hdv)))} |")
    out.append(f"| sd of offset: actual du,dv / hand-implied / grasp deviation (mm) | "
               f"{a_du.std():.1f},{a_dv.std():.1f} / {hdu.std():.1f},{hdv.std():.1f} / {gdu.std():.1f},{gdv.std():.1f} |")
    out.append(f"| corr(actual, grasp deviation) du ; dv | {np.corrcoef(a_du, gdu)[0, 1]:.2f} ; {np.corrcoef(a_dv, gdv)[0, 1]:.2f} |")
    for k in ("target_yaw", "target_x", "target_y"):
        x = np.array([r[k] for r in R])
        out.append(f"| corr({k}, du) ; corr({k}, dv) | {np.corrcoef(x, du)[0, 1]:.2f} ; {np.corrcoef(x, dv)[0, 1]:.2f} |")
    out.append(f"| demos with any part-target contact | {np.mean([r['t_contact'] >= 0 for r in rows]):.3f} |")
    pre = [r for r in rows if np.isfinite(r["s_pre"])]
    out.append(f"| last contact-free frame: axial s mm p50 ; max(abs du,dv) mm p50/p90 | "
               f"{np.median([r['s_pre'] for r in pre])*1e3:.1f} ; "
               f"{pct([max(abs(r['du_pre']), abs(r['dv_pre']))*1e3 for r in pre], (50, 90))} |")
    out.append("")
    out.append("**Speed gate** (event = first crossing with tip speed <= gate):\n")
    out.append("| gate m/s | reach rate | in 3 mm (of reached) | in 1 mm | p50 max-abs offset mm |\n|---|---|---|---|---|")
    for i, g in enumerate(GATES):
        S = [r["sens_gate"][i] for r in rows if r["sens_gate"][i][0]]
        if not S:
            out.append(f"| {g} | 0 | - | - | - |")
            continue
        a = np.array([[x[1], x[2]] for x in S])
        sh = shares(a[:, 0], a[:, 1])
        out.append(f"| {g} | {len(S)/n:.3f} | {sh[0]:.3f} | {sh[1]:.3f} | {np.median(np.abs(a).max(1))*1e3:.2f} |")
    out.append("")
    for name, key, vals, unit in (("Window", "sens_win", WINDOWS, "mm"), ("Plane margin eps", "sens_eps", EPSS, "mm")):
        out.append(f"**{name}**:\n")
        out.append(f"| {name} {unit} | reach rate | in 3 mm | in 1 mm | p50 max-abs offset mm |\n|---|---|---|---|---|")
        for i, w in enumerate(vals):
            S = [r[key][i] for r in rows if r[key][i][0]]
            a = np.array([[x[1], x[2]] for x in S])
            sh = shares(a[:, 0], a[:, 1])
            out.append(f"| {w*1e3:g} | {len(S)/n:.3f} | {sh[0]:.3f} | {sh[1]:.3f} | {np.median(np.abs(a).max(1))*1e3:.2f} |")
        out.append("")
    S = [r for r in rows if "drift_end" in r]
    if S:
        out.append("**In-grasp pose (tip in gripper0_grip_site frame, from lift = part 2 cm above start, to crossing):**\n")
        out.append("| quantity | p50/p90/p99 or share |\n|---|---|")
        out.append(f"| tip drift lift->crossing mm | {pct([r['drift_end']*1e3 for r in S])} |")
        out.append(f"| max tip drift after lift mm | {pct([r['drift_max']*1e3 for r in S])} |")
        out.append(f"| axis rotation lift->crossing deg | {pct([r['ang_end'] for r in S])} |")
        out.append(f"| share drift > 2 / 5 / 10 mm | " + " / ".join(f"{np.mean([r['drift_end']*1e3 > k for r in S]):.3f}" for k in (2, 5, 10)) + " |")
        out.append(f"| settle: frames after lift until within 1 mm of crossing pose | {pct([r['settle'] for r in S], (10, 50, 90))} |")
        out.append(f"| lift frame / crossing frame p50 | {np.median([r['t_lift'] for r in S]):.0f} / {np.nanmedian([r['frame'] for r in S if r['reached']]):.0f} |")
        out.append(f"| tip move in grasp crossing->end mm | {pct([r['post']*1e3 for r in S])} |")
        tg = np.array([r["tip_g_end"] for r in S]) * 1e3
        out.append(f"| tip in grasp frame at crossing, sd over demos x/y/z mm | {tg.std(0).round(1).tolist()} |")
        out.append(f"| min finger opening after lift m p50 (0 = closed, never released if >0 sustained) | {np.median([r['open_min'] for r in S]):.4f} |")
        out.append("")
    return "\n".join(out)


def figures(task, rows, slips):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(FIG, exist_ok=True)
    c = CFG[task]
    R = [r for r in rows if r["reached"]]
    du = np.array([r["du"] for r in R]) * 1e3
    dv = np.array([r["dv"] for r in R]) * 1e3
    pre = np.array([r["pre_contact"] for r in R])
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.3))
    ax[0].scatter(du[pre], dv[pre], s=5, c="#1f77b4", label="pre-contact")
    ax[0].scatter(du[~pre], dv[~pre], s=5, c="#d62728", label="contact before crossing")
    clr = (c["hole_half"] - c["part_half"]) * 1e3
    for half, ls, lab in ((clr, "-", f"aligned clearance +-{clr:.2f} mm"), (1, ":", "1 mm"), (c["hole_half"] * 1e3, "--", "hole half-width")):
        ax[0].add_patch(plt.Rectangle((-half, -half), 2 * half, 2 * half, fill=False, ls=ls, color="k", label=lab))
    ax[0].set_aspect("equal"); ax[0].set_xlabel("du (mm)"); ax[0].set_ylabel("dv (mm)")
    ax[0].set_title(f"{task}: tip offset at entry-plane crossing"); ax[0].legend(fontsize=7)
    ax[1].hist([abs(r["roll"]) for r in R], 30, alpha=.6, label="|roll| deg")
    ax[1].hist([r["tilt"] for r in R], 30, alpha=.6, label="tilt deg")
    ax[1].legend(); ax[1].set_title("orientation at crossing")
    if slips:
        L = max(len(s["drift"]) for s in slips)
        D = np.full((len(slips), L), np.nan)
        for i, s in enumerate(slips):
            D[i, :len(s["drift"])] = s["drift"] * 1e3
        tt = np.arange(L) * DT
        ok = np.sum(np.isfinite(D), 0) >= 20
        for q, ls in ((50, "-"), (90, "--"), (10, ":")):
            ax[2].plot(tt[ok], np.nanpercentile(D[:, ok], q, 0), ls, color="k", label=f"p{q}")
        ax[2].set_xlabel("s after lift"); ax[2].set_ylabel("tip drift in grasp frame (mm)")
        ax[2].set_title("in-grasp slip after lift"); ax[2].legend()
    fig.tight_layout()
    fig.savefig(f"{FIG}/{task}_entry_plane.png", dpi=110)
    plt.close(fig)


def trace_figure(task, demo_ids=(0, 1, 2)):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    c = CFG[task]
    fig, axs = plt.subplots(len(demo_ids), 1, figsize=(9, 2.6 * len(demo_ids)), sharex=False)
    for ax, di in zip(np.atleast_1d(axs), demo_ids):
        p = f"{RAW}/{task}_{di}.npz"
        if not os.path.exists(p):
            continue
        z = dict(np.load(p))
        s, du, dv = (x * 1e3 for x in lateral(z))
        sg = int(np.sign(s[0]) or 1) if c["sides"] is None else c["sides"][0]
        cf = np.nonzero(z["contact"])[0]
        t0 = max(int(np.argmax(sg * s < 60)) - 5, 0)
        tt = np.arange(len(s))
        ax.plot(tt[t0:], sg * s[t0:], "k", label="axial s (mm, + = approach side)")
        ax.plot(tt[t0:], du[t0:], label="du"); ax.plot(tt[t0:], dv[t0:], label="dv")
        ax.axhline(c["face"] * 1e3 + 1, color="gray", ls=":", lw=1)
        ax.axhspan(-c["hole_half"] * 1e3, c["hole_half"] * 1e3, color="g", alpha=0.07)
        for t in cf[cf >= t0]:
            ax.axvspan(t - 0.5, t + 0.5, color="r", alpha=0.12, lw=0)
        ax.set_ylim(-30, 40); ax.set_title(f"{task} demo {di} (red = part-target contact, green = opening)", fontsize=9)
    np.atleast_1d(axs)[0].legend(fontsize=7, ncol=4); np.atleast_1d(axs)[-1].set_xlabel("frame (20 Hz)")
    fig.tight_layout(); fig.savefig(f"{FIG}/{task}_traces.png", dpi=110); plt.close(fig)


def main():
    md = ["# E09 tables (generated by analyze.py)\n"]
    summary = {}
    for task in ("threading", "square"):
        if not glob.glob(f"{RAW}/{task}_*.npz"):
            continue
        rows, slips = analyse(task)
        md.append(table(task, rows))
        figures(task, rows, slips)
        trace_figure(task)
        keys = sorted({k for r in rows for k in r if not k.startswith(("sens", "_")) and k != "tip_g_end"})
        with open(os.path.join(PROJ, "runs", "E09_demo_audit", f"{task}_events.csv"), "w") as fh:
            fh.write(",".join(keys) + "\n")
            for r in rows:
                fh.write(",".join(str(r.get(k, "")) for k in keys) + "\n")
        summary[task] = len(rows)
    with open(os.path.join(HERE, "tables.md"), "w", encoding="utf8") as fh:
        fh.write("\n".join(md))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
