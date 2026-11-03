"""Summarise E15 runs into tables.md (success with Wilson CIs, per-keyframe errors).

usage: python analyze.py [tag ...]   (default: every runs/E15_sam2act_local_coarsening/* dir)
"""
import glob
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "..", "..", "runs", "E15_sam2act_local_coarsening")
COND_ORDER = ["none", "coarse2", "coarse5", "coarse10", "coarse20", "ctrl5", "ctrl10", "ctrl20", "ctrlbig5", "ctrlbig10", "ctrlbig20", "drop"]


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def load(tags):
    recs = []
    for t in tags:
        f = os.path.join(RUNS, t, "episodes.jsonl")
        if os.path.exists(f):
            for line in open(f, encoding="utf-8"):
                r = json.loads(line)
                r["tag"] = t
                recs.append(r)
    return recs


def order(c):
    return COND_ORDER.index(c) if c in COND_ORDER else 99


def ring_offset_mm(r):
    s = r.get("final_sim", {})
    if "ring_pos" not in s:
        return float("nan")
    return 1000 * float(np.linalg.norm(np.asarray(s["ring_pos"][:2]) - np.asarray(s["pillar_pos"][:2])))


def peg_release(r):
    """Insert peg: (phase, ring-pillar xy offset at the first release over the pillar, mm).
    The ring offset after the release move is estimated as ring_xy(s) + pred_xy(s) - pred_xy(s-1),
    i.e. the ring moves rigidly with the gripper during that move."""
    st = r["steps"]
    lifted = any(s["sim"]["ring_pos"][2] > 0.8 for s in st)
    if not lifted:
        return "no_lift", float("nan")
    for i in range(1, len(st)):
        held = st[i]["sim"]["ring_pos"][2] > 0.8
        if held and round(st[i]["pred"][7]) == 1 and round(st[i - 1]["pred"][7]) == 0:
            ring = np.asarray(st[i]["sim"]["ring_pos"][:2]) + np.asarray(st[i]["pred"][:2]) - np.asarray(st[i - 1]["pred"][:2])
            off = 1000 * float(np.linalg.norm(ring - np.asarray(st[i]["sim"]["pillar_pos"][:2])))
            return ("success" if r["success"] else "released_fail"), off
    return ("success" if r["success"] else "lifted_no_release"), float("nan")


SYM_K = {"insert_onto_square_peg": 4}  # yaw symmetry used for rotation errors (1 = none)


def sym_deg(q1, q2, k=4):
    """Rotation error (deg) modulo a k-fold symmetry about world z (square ring / peg: k = 4)."""
    from scipy.spatial.transform import Rotation as R
    a, b = R.from_quat(q1), R.from_quat(q2)
    return min(float(np.degrees((R.from_euler("z", 360 / k * i, degrees=True) * a).inv().__mul__(b).magnitude()))
               for i in range(k))


def closed_table(recs):
    out = ["| task | cond | reps | success | rate | Wilson 95 % | per rep | mean steps (succ.) | step-0 err mm / deg, peg mod 90° (median) | peg: no lift / lifted, no release / released + fail | peg: release offset mm, succ. median (max) / fail median | crit pts step 0 (median, before → after) |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    g = defaultdict(list)
    for r in recs:
        if r["mode"] == "closed":
            g[(r["task"], r["cond"])].append(r)
    for (task, cond) in sorted(g, key=lambda k: (k[0], order(k[1]))):
        rs = g[(task, cond)]
        k, n = sum(r["success"] for r in rs), len(rs)
        lo, hi = wilson(k, n)
        st = [r["n_steps"] for r in rs if r["success"]]
        e0 = [r["steps"][0].get("err_mm", np.nan) for r in rs]
        d0 = [sym_deg(r["steps"][0]["pred"][3:7], r["gt_keyposes"][0][3:7], SYM_K.get(task, 1)) for r in rs]
        nb = [r["steps"][0]["info"]["n_crit"] for r in rs]
        na = [r["steps"][0]["info"]["n_after"] for r in rs]
        reps = sorted(set(r["rep"] for r in rs))
        per = " / ".join(f"{sum(r['success'] for r in rs if r['rep'] == p)}" for p in reps)
        if task == "insert_onto_square_peg":
            rel = [peg_release(r) for r in rs]
            ph = {p: sum(x[0] == p for x in rel) for p in ["no_lift", "lifted_no_release", "released_fail"]}
            so = [o for p, o in rel if p == "success" and np.isfinite(o)]
            fo = [o for p, o in rel if p == "released_fail" and np.isfinite(o)]
            phs = f"{ph['no_lift']} / {ph['lifted_no_release']} / {ph['released_fail']}"
            offs = (f"{np.median(so):.1f} ({np.max(so):.1f}) / " if so else "– / ") + (f"{np.median(fo):.1f}" if fo else "–")
        else:
            phs, offs = "–", "–"
        out.append(f"| {task} | {cond} | {len(reps)} | {k}/{n} | {k / n:.2f} | [{lo:.2f}, {hi:.2f}] | {per} | "
                   f"{np.mean(st) if st else float('nan'):.1f} | {np.nanmedian(e0):.1f} / {np.nanmedian(d0):.1f} | "
                   f"{phs} | {offs} | {np.median(nb):.0f} → {np.median(na):.0f} |")
    return out


def shape_split(recs):
    """Sort shape: success by variation group (precise: cube / cylinder / prism; loose: star / moon)."""
    out = ["\n## Sort shape by variation group\n",
           "| cond | precise (cube, cylinder, prism) | loose (star, moon) |", "|---|---|---|"]
    g = defaultdict(list)
    for r in recs:
        if r["mode"] == "closed" and r["task"] == "place_shape_in_shape_sorter":
            g[r["cond"]].append(r)
    for c in sorted(g, key=order):
        cells = []
        for grp in [(0, 1, 2), (3, 4)]:
            rs = [r for r in g[c] if r["variation"] in grp]
            k, n = sum(r["success"] for r in rs), len(rs)
            lo, hi = wilson(k, n)
            cells.append(f"{k}/{n} [{lo:.2f}, {hi:.2f}]")
        out.append(f"| {c} | " + " | ".join(cells) + " |")
    return out


def tf_table(recs):
    """Teacher-forced: per keyframe index, median translation / rotation error per condition,
    and paired difference vs none."""
    out = []
    by_task = defaultdict(list)
    for r in recs:
        if r["mode"] == "tf":
            by_task[(r["task"], r["tag"])].append(r)  # each tf run has its own condition set
    for (task, tag), rs in by_task.items():
        conds = sorted(set.intersection(*[set(s["preds"]) for r in rs for s in r["steps"]]), key=order)
        nk = max(len(r["steps"]) for r in rs)
        out += [f"\n### {task} — teacher-forced, run {tag} ({len(rs)} episodes)\n",
                "Median translation error (mm) of the predicted next keypose vs the demo keypose, per keyframe index k; "
                "in brackets: median paired change vs `none` and the fraction of episodes where the change exceeds 5 mm.\n",
                "| k | n | " + " | ".join(conds) + " |", "|---|---|" + "---|" * len(conds)]
        for k in range(nk):
            rows = [r["steps"][k] for r in rs if len(r["steps"]) > k]
            cells = []
            for c in conds:
                e = np.array([s["preds"][c]["err_mm"] for s in rows])
                if c == "none":
                    cells.append(f"{np.median(e):.1f}")
                else:
                    e0 = np.array([s["preds"]["none"]["err_mm"] for s in rows])
                    dpos = np.array([1000 * np.linalg.norm(np.asarray(s["preds"][c]["pred"][:3]) -
                                                           np.asarray(s["preds"]["none"]["pred"][:3])) for s in rows])
                    cells.append(f"{np.median(e):.1f} ({np.median(e - e0):+.1f}; {np.mean(dpos > 5):.2f})")
            out.append(f"| {k} | {len(rows)} | " + " | ".join(cells) + " |")
        out += ["", "Rotation error (deg, median) and gripper agreement per condition, all keyframes pooled:\n",
                "| cond | rot err deg (peg: mod 90° about z) | grip agree | pred moved > 5 mm vs none | pred moved (mm, median / p90) | crit pts before → after (median) | ctrl pts (median) |",
                "|---|---|---|---|---|---|---|"]
        for c in conds:
            S = [s for r in rs for s in r["steps"]]
            rot = [sym_deg(s["preds"][c]["pred"][3:7], r["gt_keyposes"][s["step"]][3:7], SYM_K.get(task, 1))
                   for r in rs for s in r["steps"]]
            ga = [s["preds"][c]["grip_ok"] for s in S]
            mv = np.array([1000 * np.linalg.norm(np.asarray(s["preds"][c]["pred"][:3]) -
                                                 np.asarray(s["preds"]["none"]["pred"][:3])) for s in S])
            nb = [s["preds"][c]["info"]["n_crit"] for s in S]
            na = [s["preds"][c]["info"]["n_after"] for s in S]
            nc = [s["preds"][c]["info"]["n_ctrl"] for s in S]
            out.append(f"| {c} | {np.median(rot):.1f} | {np.mean(ga):.2f} | {np.mean(mv > 5):.2f} | "
                       f"{np.median(mv):.1f} / {np.percentile(mv, 90):.1f} | {np.median(nb):.0f} → {np.median(na):.0f} | {np.median(nc):.0f} |")
    return out


def main():
    tags = sys.argv[1:] or sorted(os.path.basename(d) for d in glob.glob(os.path.join(RUNS, "*")) if os.path.isdir(d))
    recs = load(tags)
    lines = ["# E15 tables (generated by analyze.py)\n", f"Runs: {', '.join(tags)}\n", "## Closed-loop success\n"]
    lines += closed_table(recs)
    if any(r["task"] == "place_shape_in_shape_sorter" for r in recs):
        lines += shape_split(recs)
    lines += ["\n## Teacher-forced keypose errors"]
    lines += tf_table(recs)
    txt = "\n".join(lines) + "\n"
    open(os.path.join(HERE, "tables.md"), "w", encoding="utf-8").write(txt)
    print(txt)


if __name__ == "__main__":
    main()
