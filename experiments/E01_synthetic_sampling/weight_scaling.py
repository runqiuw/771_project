"""Empirical check of the weighted-FPS density law (ANALYSIS 4.4):
sample density ~ w^2 on a surface and ~ w on a curve.

Two setups, each on a surface (0.5 x 0.5 m grid, 2 mm spacing) and a curve
(1 m line, 0.05 mm spacing):
  step   : w = 1 on one half, w = k on the other; exponent = log(ratio)/log(k)
  ramp   : w rises linearly from 1 to k along x; exponent = slope of
           log(local density) vs log(w) over 10 bins (edge bins dropped)
Writes experiments/E01_synthetic_sampling/weight_scaling.csv and weight_scaling_ramp.csv.
"""
from __future__ import annotations

import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(PROJ, "src"))
from lodsampling import weighted_fps  # noqa: E402

OUT = HERE


def surface():
    g = np.arange(0, 0.5, 0.002)
    X, Y = np.meshgrid(g, g)
    return np.c_[X.ravel(), Y.ravel(), np.zeros(X.size)].astype(np.float32), 0.5


def curve():
    x = np.arange(0, 1.0, 0.00005)
    return np.c_[x, np.zeros_like(x), np.zeros_like(x)].astype(np.float32), 1.0


def main():
    os.makedirs(OUT, exist_ok=True)
    step_rows, ramp_rows = [], []
    for geom, (P, L), Ns in (("surface", surface(), (256, 1024)), ("curve", curve(), (64, 256))):
        x = P[:, 0] / L
        for N in Ns:
            for k in (1.5, 2.0, 3.0, 4.0, 6.0):
                for seed in range(3):
                    w = np.where(x > 0.5, k, 1.0).astype(np.float32)
                    idx = weighted_fps(P, w, N, rng=seed)
                    hi, lo = (x[idx] > 0.5).sum(), (x[idx] <= 0.5).sum()
                    ratio = hi / lo
                    step_rows.append(dict(geometry=geom, N=N, k=k, seed=seed, n_high=int(hi), n_low=int(lo),
                                          ratio=round(float(ratio), 4),
                                          exponent=round(float(np.log(ratio) / np.log(k)), 4),
                                          expected_exponent=2 if geom == "surface" else 1))
                    w = (1.0 + (k - 1.0) * x).astype(np.float32)
                    idx = weighted_fps(P, w, N, rng=seed)
                    bins = np.linspace(0, 1, 11)
                    cnt, _ = np.histogram(x[idx], bins)
                    wc = 1.0 + (k - 1.0) * 0.5 * (bins[1:] + bins[:-1])
                    sl = slice(1, -1)
                    ok = cnt[sl] > 0
                    slope = np.polyfit(np.log(wc[sl][ok]), np.log(cnt[sl][ok]), 1)[0]
                    ramp_rows.append(dict(geometry=geom, N=N, k=k, seed=seed,
                                          exponent=round(float(slope), 4),
                                          expected_exponent=2 if geom == "surface" else 1))
            print(geom, N, "done", flush=True)
    for name, rows in (("weight_scaling.csv", step_rows), ("weight_scaling_ramp.csv", ramp_rows)):
        with open(os.path.join(OUT, name), "w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)


if __name__ == "__main__":
    main()
