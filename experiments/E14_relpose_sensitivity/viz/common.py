"""Shared loaders for the E14 Step 0 visualizations (read-only on runs/E14_relpose_sensitivity/).

Everything is derived from data that already exists: per-step logs (tip, axis, centre, ring frame
R = [a, u, v], contact, grasp) and the executed actions of the policy rollouts (eval/pol_c3*, 3 mm
clearance) and of the E13 expert runs (expert/test_c3, expert/demo_c3), plus the saved post-grasp
start states (states/{demo,test}.npz). Run with the Adapt3R venv (numpy, scipy, matplotlib).
"""
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
E14 = os.path.dirname(HERE)
PROJ = os.path.dirname(os.path.dirname(E14))
sys.path.insert(0, os.path.join(PROJ, "src"))
from lodsampling.entry_plane import THREADING, entry_crossing, tilt_angle  # noqa: E402

RUNS = os.path.join(PROJ, "runs", "E14_relpose_sensitivity")
VIZ_RUNS = os.path.join(RUNS, "viz")
FIGS = os.path.join(HERE, "figs")
os.makedirs(VIZ_RUNS, exist_ok=True)
os.makedirs(FIGS, exist_ok=True)

FACE = THREADING["face"]                   # ring half depth: entry face is FACE from the centre
HOLE_HALF = THREADING["hole_half"]         # 3 mm clearance (shrink 0)
PART_HALF = THREADING["part_half"]
CLEAR_MM = (HOLE_HALF - PART_HALF) * 1e3   # per-side clearance


def load(sub):
    """{seed: summary dict + 'z': arrays} for runs/E14.../<sub>/rollout_*.npz."""
    rows = {}
    for p in glob.glob(os.path.join(RUNS, sub, "rollout_*.npz")):
        z = dict(np.load(p))
        s = json.loads(str(z.pop("summary")))
        s["z"] = z
        rows[int(s["seed"])] = s
    return rows


def entry(z, shrink=0.0):
    return entry_crossing(z["tip"], z["axis"], z["side"], z["center"], z["R"], face=FACE, eps=0.0, dt=0.05,
                          window=0.03, hole_half=HOLE_HALF - shrink, sides=(1, -1))


def stage(s, ev):
    if s["through"]:
        return "success"
    if s.get("dropped") or not s["z"]["grasp"][-1]:
        return "dropped"
    if not ev["reached"]:
        return "not_reached"
    return "contact" if s["z"]["contact"].any() else "no_contact"


def ring_series(z, side=None):
    """Per-step tip position in the ring frame and derived quantities.

    s    signed tip distance along the hole axis from the ring centre, multiplied by the approach side
         (so s > 0 before entering from that side); `dist` = s - FACE = distance to the entry face
         (negative: the tip is inside / through)
    u, v tip offsets from the hole axis (mm), v is the vertical in-plane axis
    tilt needle axis vs hole axis (deg)
    """
    tip, c, R = z["tip"].astype(np.float64), z["center"].astype(np.float64), z["R"].astype(np.float64)
    rel = tip - c
    a, u, v = R[:, :, 0], R[:, :, 1], R[:, :, 2]
    s = np.sum(rel * a, -1)
    sg = side if side is not None else (1 if s[0] >= 0 else -1)
    out = dict(sg=sg, s=sg * s, dist=(sg * s - FACE) * 1e3, u=np.sum(rel * u, -1) * 1e3,
               v=np.sum(rel * v, -1) * 1e3, tilt=tilt_angle(z["axis"], a))
    # lateral error as seen by the opening: |u|,|v| vs the half clearance
    return out


def start_info(split):
    z = np.load(os.path.join(RUNS, "states", f"{split}.npz"))
    return {int(s): {k: z[k][i] for k in z.files if k != "state"} | {"state": z["state"][i]}
            for i, s in enumerate(z["seed"])}
