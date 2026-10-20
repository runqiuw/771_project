"""Aggregate E08 csvs into tables.md (plain csv + numpy; table helpers from E07's summarize.py).

    python experiments/E08_tool_tip_anchor/summarize.py <csv dir> [<out dir>]
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "E07_temporal_anchor"))
from summarize import CRIT, TASKS, fmt, mean, read, sel, table  # noqa: E402

PHASES = ["transport", "align", "insert", "released"]
SAMPLERS = ["fps", "now_r08", "goal_r08", "now+goal_r08", "centroid_r08", "tip_r08", "tip+goal_r08",
            "tip_n10_r08", "tip+goal_n10_r08", "tip_true_r08", "tip_r04", "tip_r02", "oracle"]
LEVELS = ["", "_n2", "_n5", "_n10", "_n20"]
TOOL = {"threading": "needle_tip", "square": "nut_rim"}


def pct(v, q):
    v = np.asarray(v, float)
    return float(np.percentile(v, q)) if len(v) else np.nan


def carry_table(C):
    body = []
    for task in TASKS:
        for ph in PHASES:
            R = sel(C, task=task, phase2=ph)
            if not R:
                continue
            e = [r["tip_carry_err"] for r in R]
            line = [task, ph, len(R), fmt(1000 * np.median(e), 1), fmt(1000 * pct(e, 90), 1), fmt(1000 * max(e), 1),
                    fmt(np.mean([r["slip"] for r in R]))]
            for lvl in ("n2", "n5", "n10", "n20"):
                v = [r[f"err_tip_{lvl}_s{s}"] for r in R for s in (0, 1, 2)]
                line.append(fmt(1000 * np.median(v), 1))
            body.append(line)
    return table(["task", "phase", "frames (all t ≥ t_grasp)", "exact: median mm", "p90", "max", "slip > 1 cm",
                  "n2 median mm", "n5", "n10", "n20"], body)


def anchor_table(A):
    out = []
    anchors = ["now", "tip", "tip_n10", "tip_n20", "tip_true", "goal"]
    for task in TASKS:
        body = []
        for ph in PHASES:
            R = sel(A, task=task, variant="r128", phase2=ph)
            if not R:
                continue
            line = [ph, len(sel(R, anchor="now"))]
            for an in anchors:
                Ra = [r for r in R if r["anchor"] == an or r["anchor"].startswith(an + "_s")]
                line.append(" / ".join(fmt(100 * mean(Ra, f"d_{p}"), 1) for p in ["all"] + CRIT[task]))
            body.append(line)
        out.append(f"#### {task}: anchor → nearest critical point, cm (all / " + " / ".join(CRIT[task]) + ")\n")
        out.append(table(["phase", "frames"] + anchors, body))
        out.append("")
    return "\n".join(out)


def sampler_table(S, metric, variant, d):
    out = []
    for task in TASKS:
        body = []
        for N in (256, 512, 1024):
            for ph in PHASES:
                R = sel(S, task=task, variant=variant, phase2=ph, N=float(N))
                if not R:
                    continue
                F = sel(R, sampler="fps")
                body.append([N, ph, len(F), fmt(mean(F, "n_crit"), 0)] +
                            [fmt(mean(sel(R, sampler=s), metric), d) for s in SAMPLERS])
        out.append(f"#### {task} · {variant} · {metric}\n")
        out.append(table(["N", "phase", "frames", "crit pts"] + SAMPLERS, body))
        out.append("")
    return "\n".join(out)


def noise_table(S, variant="r128", N=512.0):
    """Sensitivity to the grasp-time estimate: coverage (all critical / tool part) for the tip anchor at
    radius 8 / 4 / 2 cm and tip+goal at 8 cm, exact and noisy (3 draws pooled)."""
    out = []
    cols = [(b, r) for b, r in (("tip", "08"), ("tip", "04"), ("tip", "02"), ("tip+goal", "08"))]
    for task in TASKS:
        body = []
        for ph in PHASES:
            R = sel(S, task=task, variant=variant, phase2=ph, N=N)
            if not R:
                continue
            for b, r in cols:
                line = [ph, f"{b}_r{r}"]
                for lv in LEVELS:
                    Rs = sel(R, sampler=f"{b}{lv}_r{r}")
                    line.append(f"{fmt(mean(Rs, 'coverage'))} / {fmt(mean(Rs, 'cov_' + TOOL[task]))}")
                body.append(line)
        out.append(f"#### {task} · {variant} · N={int(N)} · coverage all / {TOOL[task]} vs grasp-time noise\n")
        out.append(table(["phase", "anchor", "exact", "2 mm·1°", "5 mm·3°", "10 mm·5°", "20 mm·10°"], body))
        out.append("")
    return "\n".join(out)


def slip_table(S, variant="r128", N=512.0):
    """Frames where the object moved in the grasp after t_grasp (carried tip > 1 cm off) vs not."""
    out = []
    cols = ["now_r08", "tip_r08", "tip_r04", "tip_r02", "tip_true_r08"]
    for task in TASKS:
        body = []
        for ph in PHASES:
            for sl in (0.0, 1.0):
                R = sel(S, task=task, variant=variant, phase2=ph, N=N, slip=sl)
                if not R:
                    continue
                body.append([ph, "slip > 1 cm" if sl else "≤ 1 cm", len(sel(R, sampler="fps")),
                             fmt(1000 * mean(sel(R, sampler="fps"), "tip_carry_err"), 1)] +
                            [fmt(mean(sel(R, sampler=c), "coverage")) for c in cols])
        out.append(f"#### {task} · {variant} · N={int(N)} · coverage split by grasp slip\n")
        out.append(table(["phase", "carry", "frames", "carry err mm"] + cols, body))
        out.append("")
    return "\n".join(out)


def part_table(S, variant="r128", N=512.0):
    out = []
    cols = ["fps", "now_r08", "goal_r08", "now+goal_r08", "centroid_r08", "tip_r08", "tip+goal_r08",
            "tip_n20_r08", "tip_true_r08", "tip_r02", "oracle"]
    for task in TASKS:
        body = []
        for ph in PHASES:
            R = sel(S, task=task, variant=variant, phase2=ph, N=N)
            if not R:
                continue
            for p in CRIT[task]:
                body.append([ph, p] + [fmt(mean(sel(R, sampler=s), f"cov_{p}")) for s in cols])
        out.append(f"#### {task} · {variant} · N={int(N)} · coverage per critical part\n")
        out.append(table(["phase", "part"] + cols, body))
        out.append("")
    return "\n".join(out)


def main(d, out_dir=None):
    A, S, C = read(f"{d}/anchor_dist.csv"), read(f"{d}/samplers.csv"), read(f"{d}/carry.csv")
    parts = ["# E08 tables (generated by summarize.py)\n",
             "Frames from the grasp frame t_grasp (E07 t_lift) on, E07 frame selection, plus the Square frames after "
             "closest approach. `released` = after the gripper opens (Square only; those frames are left out of the "
             "other phase rows). `slip` = exactly carried tip > 1 cm from the true tip. Noisy rows pool 3 grasp-time "
             "draws per demo. Coverage / on-target as in E07 (5 mm).\n",
             "## 1. Tool-tip carry error (carried − true tip)\n", carry_table(C), "",
             "## 2. Anchor distance\n", anchor_table(A),
             "## 3. Coverage\n", sampler_table(S, "coverage", "r128", 2), sampler_table(S, "coverage", "adapt3r", 2),
             "## 4. Points-on-target\n", sampler_table(S, "on_target", "r128", 1),
             sampler_table(S, "on_target", "adapt3r", 1),
             "## 5. Coverage per critical part\n", part_table(S),
             "## 6. Sensitivity to the grasp-time pose estimate\n", noise_table(S),
             "## 7. Grasp slip after t_grasp\n", slip_table(S)]
    out = f"{out_dir or d}/tables.md"
    with open(out, "w", encoding="utf-8") as fh:
        fh.write("\n".join(parts))
    print("wrote", out)


if __name__ == "__main__":
    main(*sys.argv[1:3])
