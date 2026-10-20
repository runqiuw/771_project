"""Aggregate E07 csvs into markdown tables (tables.md). Plain csv + numpy, no pandas.

    python experiments/E07_temporal_anchor/summarize.py <csv dir> [<out dir>]
"""
from __future__ import annotations

import csv
import sys
from collections import defaultdict

import numpy as np

PHASES = ["reach", "transport", "align", "insert"]
TASKS = ["threading", "square"]
CRIT = {"threading": ["needle", "needle_tip", "ring_rim"], "square": ["nut_rim", "peg_square"]}


def read(path):
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for k, v in r.items():
            try:
                r[k] = float(v)
            except (TypeError, ValueError):
                pass
    return rows


def mean(rows, key, by_demo=False):
    """Mean over frames (nan-aware). With by_demo, mean of per-demo means."""
    if by_demo:
        g = defaultdict(list)
        for r in rows:
            g[r["demo"]].append(r)
        v = [mean(x, key) for x in g.values()]
        v = [x for x in v if np.isfinite(x)]
        return float(np.mean(v)) if v else np.nan
    v = np.array([r[key] for r in rows if r.get(key) not in ("", None)], float)
    v = v[np.isfinite(v)]
    return float(v.mean()) if len(v) else np.nan


def sel(rows, **kw):
    return [r for r in rows if all(r.get(k) == v for k, v in kw.items())]


def fmt(x, d=2):
    return "–" if not np.isfinite(x) else f"{x:.{d}f}"


def table(header, body):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(map(str, b)) + " |" for b in body]
    return "\n".join(out)


def anchor_tables(A):
    out = []
    anchors = ["now", "fut4", "fut8", "fut16", "path16", "goal", "centroid"]
    for task in TASKS:
        rows = sel(A, task=task, variant="r128")
        body = []
        for ph in PHASES:
            R = sel(rows, phase=ph)
            if not R:
                continue
            nf = len(sel(R, anchor="now"))
            line = [ph, nf]
            for an in anchors[:-1]:
                line.append(" / ".join(fmt(100 * mean(sel(R, anchor=an), f"d_{p}"), 1) for p in ["all"] + CRIT[task]))
            body.append(line)
        out.append(f"#### {task}: anchor → nearest critical point, cm (all / " + " / ".join(CRIT[task]) + ")\n")
        out.append(table(["phase", "frames"] + anchors[:-1], body))
        out.append("")
    return "\n".join(out)


SAMPLER_COLS = ["fps", "now_r08", "fut4_r08", "fut8_r08", "fut16_r08", "path16_r08", "goal_r08", "now+goal_r08",
                "centroid_r08", "now_r04", "fut16_r04", "centroid_r04", "mask_fps", "oracle"]


def sampler_tables(S, metric, variant, d=1):
    out = []
    for task in TASKS:
        rows = sel(S, task=task, variant=variant)
        body = []
        for N in (256, 512, 1024):
            for ph in PHASES:
                R = sel(rows, phase=ph, N=float(N))
                if not R:
                    continue
                nf = len(sel(R, sampler="fps"))
                ncrit = mean(sel(R, sampler="fps"), "n_crit")
                body.append([N, ph, nf, fmt(ncrit, 0)] + [fmt(mean(sel(R, sampler=s), metric), d) for s in SAMPLER_COLS])
        out.append(f"#### {task} · {variant} · {metric}\n")
        out.append(table(["N", "phase", "frames", "crit pts"] + SAMPLER_COLS, body))
        out.append("")
    return "\n".join(out)


def ratio_table(S, variant="r128"):
    """fut / now ratios of on-target counts and coverage per phase (N=512), r=8 cm."""
    out = []
    for task in TASKS:
        body = []
        for ph in PHASES:
            R = sel(S, task=task, variant=variant, phase=ph, N=512.0)
            if not R:
                continue
            line = [ph]
            for metric in ("on_target", "coverage"):
                now = mean(sel(R, sampler="now_r08"), metric)
                line.append(fmt(now, 2 if metric == "coverage" else 1))
                for s in ("fut4_r08", "fut8_r08", "fut16_r08", "path16_r08", "goal_r08", "now+goal_r08", "centroid_r08"):
                    v = mean(sel(R, sampler=s), metric)
                    line.append(f"{fmt(v, 2 if metric == 'coverage' else 1)} (×{fmt(v / now if now > 0 else np.nan, 2)})")
            body.append(line)
        hdr = ["phase"] + [f"{m}: {s}" for m in ("on-target", "coverage")
                           for s in ("now", "fut4", "fut8", "fut16", "path16", "goal", "now+goal", "centroid")]
        out.append(f"#### {task} · {variant} · N=512 · ball r=8 cm (ratio vs now)\n")
        out.append(table(hdr, body))
        out.append("")
    return "\n".join(out)


def part_cov_table(S, variant="r128", N=512.0):
    out = []
    samplers = ["fps", "now_r08", "fut8_r08", "fut16_r08", "path16_r08", "goal_r08", "now+goal_r08", "centroid_r08",
                "mask_fps", "oracle"]
    for task in TASKS:
        body = []
        for ph in PHASES:
            R = sel(S, task=task, variant=variant, phase=ph, N=N)
            if not R:
                continue
            for p in CRIT[task]:
                body.append([ph, p] + [fmt(mean(sel(R, sampler=s), f"cov_{p}"), 2) for s in samplers])
        out.append(f"#### {task} · {variant} · N={int(N)} · coverage per critical part\n")
        out.append(table(["phase", "part"] + samplers, body))
        out.append("")
    return "\n".join(out)


DIST_BINS = [(0.0, 0.02), (0.02, 0.06), (0.06, 0.12), (0.12, 9.0)]


def dist_binned_table(S, variant="r128", N=512.0):
    """Phase-free view: frames binned by tip-to-target distance (Threading needle tip -> ring centre,
    Square nut centre -> square peg). Cell = on-target · coverage · per-part coverage."""
    out = []
    samplers = ["fps", "now_r08", "fut8_r08", "fut16_r08", "path16_r08", "goal_r08", "now+goal_r08",
                "centroid_r08", "oracle"]
    for task in TASKS:
        body = []
        for lo, hi in DIST_BINS:
            R = [r for r in sel(S, task=task, variant=variant, N=N) if lo <= r["tip_target_dist"] < hi]
            if not R:
                continue
            nf = len(sel(R, sampler="fps"))
            label = f"{int(lo * 100)}–{int(hi * 100)} cm" if hi < 1 else f"≥{int(lo * 100)} cm"
            body.append([label, nf, "on-target"] + [fmt(mean(sel(R, sampler=s), "on_target"), 1) for s in samplers])
            body.append(["", "", "coverage"] + [fmt(mean(sel(R, sampler=s), "coverage")) for s in samplers])
            for p in CRIT[task]:
                body.append(["", "", f"cov {p}"] + [fmt(mean(sel(R, sampler=s), f"cov_{p}")) for s in samplers])
        out.append(f"#### {task} · {variant} · N={int(N)} · by tip-to-target distance\n")
        out.append(table(["distance", "frames", "metric"] + samplers, body))
        out.append("")
    return "\n".join(out)


def memory_tables(Mrows):
    out = []
    modes = ["mem_identity", "mem_ee_rigid", "mem_gt_pose"]
    for task in TASKS:
        rows = sel(Mrows, task=task)
        for sampler, Ns in (("mem_quota", (256, 512, 1024)), ("now_r08", (512,)), ("fps", (512,))):
            body = []
            for N in Ns:
                for ph in PHASES:
                    R = sel(rows, phase=ph, N=float(N), sampler=sampler)
                    if not R:
                        continue
                    vis, occ = mean(sel(R, cond="visible"), "coverage"), mean(sel(R, cond="occluded"), "coverage")
                    for g in (2, 4, 8, 16):
                        for tau in (8.0, float("inf")):
                            Rg = [r for r in R if r.get("gap") == g and r.get("tau") == tau]
                            if not Rg:
                                continue
                            nf = len(sel(Rg, cond="mem_gt_pose"))
                            body.append([N, ph, g, "∞" if tau == float("inf") else int(tau), nf, fmt(vis), fmt(occ)]
                                        + [fmt(mean(sel(Rg, cond=m), "coverage")) for m in modes]
                                        + [fmt(mean(sel(Rg, cond=m), "mem_ceiling")) for m in modes]
                                        + [fmt(1000 * mean(sel(Rg, cond=m), "carry_err_med"), 1) for m in modes[:2]])
            out.append(f"#### {task} · memory · sampler {sampler} · coverage of the true current critical surface\n")
            out.append(table(["N", "phase", "gap", "τ", "frames", "visible", "occluded",
                              "mem id", "mem ee", "mem gt", "ceil id", "ceil ee", "ceil gt",
                              "carry err id mm", "carry err ee mm"], body))
            out.append("")
    return "\n".join(out)


def main(d, out_dir=None):
    A, S = read(f"{d}/anchor_dist.csv"), read(f"{d}/samplers.csv")
    parts = ["# E07 tables (generated by summarize.py)\n",
             "Means over eval frames pooled across demos. Coverage = fraction of the frame's critical points with a "
             "sample within 5 mm; on-target = number of samples within 5 mm of a critical point. "
             "Sampler names: `<anchor>_r<radius cm>` = anchor_balls with 50 % local / 50 % global quota.\n",
             "## 1. Anchor distance\n", anchor_tables(A),
             "## 2. Future vs current anchor (ratios)\n", ratio_table(S, "r128"), ratio_table(S, "adapt3r"),
             "## 3. Points-on-target\n", sampler_tables(S, "on_target", "r128"), sampler_tables(S, "on_target", "adapt3r"),
             "## 4. Coverage\n", sampler_tables(S, "coverage", "r128", 2), sampler_tables(S, "coverage", "adapt3r", 2),
             "## 5. Coverage per critical part\n", part_cov_table(S),
             "## 5b. By tip-to-target distance (phase-free)\n", dist_binned_table(S)]
    try:
        Mrows = read(f"{d}/memory.csv")
        parts += ["## 6. Occlusion + memory (r128)\n",
                  "gap g: the last unoccluded frame is t−g; memory = critical points of frames t−g, t−g−2, t−g−4 "
                  "carried to t (id = assume static, ee = move with the end effector, gt = ground-truth part motion), "
                  "thinned with exp(−age/τ). ceil = coverage by the memory points themselves (before sampling); "
                  "carry err = median distance between a memory point and the same point carried with the ground-truth "
                  "part motion. mem_quota gives the memory points the 50 % local quota (falls back to global FPS when "
                  "there is no memory); in `visible` it is oracle_critical on the true critical points.\n",
                  memory_tables(Mrows)]
    except FileNotFoundError:
        pass
    with open(f"{out_dir or d}/tables.md", "w", encoding="utf-8") as fh:
        fh.write("\n".join(parts))
    print("wrote", f"{out_dir or d}/tables.md")


if __name__ == "__main__":
    main(*sys.argv[1:3])
