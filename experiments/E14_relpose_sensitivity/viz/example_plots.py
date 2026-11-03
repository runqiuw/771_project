"""Per-example time-series figures: policy (colour) vs expert (grey) on the same start state.

Panels: tip distance to the entry face (symlog), tip offsets u / v in the ring frame (clearance band ±3 mm),
tilt, 'funnel' (u, v against distance in the last 60 mm before the face, red dots = ring contact),
executed actions (delta position xyz, delta rotation xyz, gripper), ring contact / grasp flags and
ring displacement from its start position.  -> figs/ex_<seed>.png
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *  # noqa: E402,F401
from examples import EXAMPLES  # noqa: E402

CLR = CLEAR_MM
POL, EXP = "tab:red", "0.35"


def one(ax, x, y, col, lw=1.4, **kw):
    ax.plot(x, y, color=col, lw=lw, **kw)


def run_series(run, side):
    z = run["z"]
    S = ring_series(z, side)
    S["disp"] = np.linalg.norm(z["center"] - z["center"][0], axis=1) * 1e3
    return S


def make(seed, split, cat, why):
    if split == "test":
        pol, exp, st = load("eval/pol_c3")[seed], load("expert/test_c3")[seed], start_info("test")[seed]
    else:
        pol, exp, st = load("eval/pol_c3_traininits")[seed], load("expert/demo_c3")[seed], start_info("demo")[seed]
    sg = int(st["side"])
    P, E = run_series(pol, sg), run_series(exp, sg)
    pz, ez = pol["z"], exp["z"]
    fig, axs = plt.subplots(5, 3, figsize=(15, 15))
    fig.suptitle(f"seed {seed} ({split} init, approach side {sg:+d}) — {cat}\n{why}", fontsize=10, x=0.01, ha="left")

    def vlines(ax):
        if pol["through"]:
            ax.axvline(pol["through_step"], color=POL, ls=":", lw=1)
        if exp["through"]:
            ax.axvline(exp["through_step"], color=EXP, ls=":", lw=1)

    ax = axs[0, 0]
    one(ax, range(len(P["dist"])), P["dist"], POL, label="policy")
    one(ax, range(len(E["dist"])), E["dist"], EXP, label="expert")
    ax.set_yscale("symlog", linthresh=30)
    ax.axhline(0, color="k", lw=0.6)
    ax.axhline(-2 * FACE * 1e3, color="k", lw=0.6, ls="--")
    ax.set_title("tip distance to entry face (mm, symlog; 0 = face, -10 = far face)", fontsize=9)
    ax.legend(fontsize=8)
    for k, nm in ((1, "u"), (2, "v")):
        ax = axs[0, k]
        one(ax, range(len(P[nm])), P[nm], POL)
        one(ax, range(len(E[nm])), E[nm], EXP)
        ax.set_yscale("symlog", linthresh=10)
        ax.axhspan(-CLR, CLR, color="g", alpha=0.18)
        ax.set_title(f"tip offset {nm} in ring frame (mm, symlog; green = ±{CLR:.0f} mm clearance)", fontsize=9)
    ax = axs[1, 0]
    one(ax, range(len(P["tilt"])), P["tilt"], POL)
    one(ax, range(len(E["tilt"])), E["tilt"], EXP)
    ax.set_yscale("symlog", linthresh=5)
    ax.set_title("needle axis tilt vs hole axis (deg, symlog)", fontsize=9)
    for k, nm in ((1, "u"), (2, "v")):
        ax = axs[1, k]
        for S, z, col in ((E, ez, EXP), (P, pz, POL)):
            m = (S["dist"] < 60) & (S["dist"] > -25) & (np.abs(S["u"]) < 30) & (np.abs(S["v"]) < 30)
            d, y = S["dist"][m], S[nm][m]
            ax.plot(d, y, color=col, lw=1.2, marker=".", ms=3)
            c = z["contact"][m]
            ax.plot(d[c], y[c], "o", color="k", ms=4, mfc="none")
        ax.axhspan(-CLR, CLR, color="g", alpha=0.18)
        ax.axvline(0, color="k", lw=0.6)
        ax.axvline(-2 * FACE * 1e3, color="k", lw=0.6, ls="--")
        ax.set_xlim(60, -25)
        ax.set_title(f"funnel: {nm} vs distance to face (o = ring contact)", fontsize=9)
        ax.set_xlabel("distance to entry face (mm)")
    for j, (nm, sl) in enumerate((("x", 0), ("y", 1), ("z", 2))):
        ax = axs[2, j]
        one(ax, range(len(pz["actions"])), pz["actions"][:, sl], POL)
        one(ax, range(len(ez["actions"])), ez["actions"][:, sl], EXP)
        ax.set_title(f"action d{nm} (position, normalized)", fontsize=9)
        ax.set_ylim(-1.05, 1.05)
        ax = axs[3, j]
        one(ax, range(len(pz["actions"])), pz["actions"][:, 3 + sl], POL)
        one(ax, range(len(ez["actions"])), ez["actions"][:, 3 + sl], EXP)
        ax.set_title(f"action r{nm} (rotation, normalized)", fontsize=9)
        ax.set_ylim(-1.05, 1.05)
    ax = axs[4, 0]
    one(ax, range(len(pz["actions"])), pz["actions"][:, 6], POL, label="policy grip cmd")
    one(ax, range(len(ez["actions"])), ez["actions"][:, 6], EXP, label="expert grip cmd")
    one(ax, range(len(pz["open"])), pz["open"] * 20, POL, ls="--", lw=1, label="policy finger opening x20")
    one(ax, range(len(ez["open"])), ez["open"] * 20, EXP, ls="--", lw=1, label="expert finger opening x20")
    ax.set_title("gripper command (+1 closed) and finger opening", fontsize=9)
    ax.legend(fontsize=7)
    ax = axs[4, 1]
    ax.step(range(len(pz["contact"])), pz["contact"] * 1.0 + 2.2, color=POL, where="post")
    ax.step(range(len(ez["contact"])), ez["contact"] * 1.0 + 1.1, color=EXP, where="post")
    ax.step(range(len(pz["grasp"])), pz["grasp"] * 1.0, color=POL, ls="--", where="post")
    ax.step(range(len(ez["grasp"])), ez["grasp"] * 1.0 - 1.1, color=EXP, ls="--", where="post")
    ax.set_yticks([-1.1 + 1, 1, 1.1 + 1, 2.2 + 1])
    ax.set_yticklabels(["expert grasp", "policy grasp", "expert contact", "policy contact"], fontsize=7)
    ax.set_title("needle-ring contact and grasp flags", fontsize=9)
    ax = axs[4, 2]
    one(ax, range(len(P["disp"])), P["disp"], POL)
    one(ax, range(len(E["disp"])), E["disp"], EXP)
    ax.set_title("ring centre displacement from its start position (mm)", fontsize=9)
    for a in axs.ravel():
        a.grid(alpha=0.3)
        if a not in (axs[1, 1], axs[1, 2]):
            a.set_xlabel("step", fontsize=8)
            vlines(a)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = os.path.join(FIGS, f"ex_{seed}.png")
    fig.savefig(out, dpi=80)
    plt.close(fig)
    return dict(seed=seed, max_disp_pol=float(P["disp"].max()), max_disp_exp=float(E["disp"].max()))


if __name__ == "__main__":
    for ex in EXAMPLES:
        print(make(*ex))
