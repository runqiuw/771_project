"""Build the data files for the local visualisation site (viz/site/data/).

Run from the project root:
    PYTHONPATH=src envs/win-p1/venv/Scripts/python.exe viz/build_data.py [--only e01,e04] [--charts-only]

Reads experiments/E0x/*.csv and the gitignored runs/ + data/ trees, writes JSON (charts) and zlib-compressed
binary packs (point clouds, depth crops) that the page lazy-loads.  Nothing under experiments/, src/, runs/,
data/ is modified.  E01 calls lodsampling.sample to precompute the sampler indices; E05 case crops are exported
by a subprocess on envs/robo3r (CPU only).
"""
import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "build"))

import common  # noqa: E402
import e01, e02, e03, e04, e05, e06  # noqa: E402

MODULES = {"e01": e01, "e02": e02, "e03": e03, "e04": e04, "e05": e05, "e06": e06}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="comma list, e.g. e01,e04 (default: all)")
    ap.add_argument("--charts-only", action="store_true", help="skip point clouds / depth crops / case images")
    a = ap.parse_args()
    todo = [x for x in a.only.split(",") if x] or list(MODULES)
    for name in todo:
        t0 = time.time()
        print(f"[{name}] building ...", flush=True)
        MODULES[name].build(only_charts=a.charts_only) if name != "e03" else MODULES[name].build()
        print(f"[{name}] done in {time.time() - t0:.1f}s", flush=True)
    tot = {}
    for root, _, files in os.walk(common.OUT):
        sub = os.path.relpath(root, common.OUT).split(os.sep)[0]
        tot[sub] = tot.get(sub, 0) + sum(os.path.getsize(os.path.join(root, f)) for f in files)
    print("\nsite/data size by folder (MB):")
    for k, v in sorted(tot.items()):
        print(f"  {k:10s} {v / 1e6:7.2f}")
    print(f"  {'TOTAL':10s} {sum(tot.values()) / 1e6:7.2f}")


if __name__ == "__main__":
    main()
