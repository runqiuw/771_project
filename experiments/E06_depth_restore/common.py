"""Shared I/O for the r4 model runners."""
import json
import os
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.abspath(os.path.join(HERE, "..", ".."))
RES = HERE
RUNS = os.path.join(PROJ, "runs", "E06_depth_restore")
DATA = os.path.join(RUNS, "data")
PRED = os.path.join(RUNS, "preds")


def frames(filter_str=""):
    with open(os.path.join(DATA, "index.json")) as fh:
        names = json.load(fh)
    keys = [k for k in filter_str.split(",") if k]
    return [n for n in names if not keys or any(k in n for k in keys)]


def load(name):
    z = np.load(os.path.join(DATA, name + ".npz"), allow_pickle=False)
    d = {k: z[k] for k in z.files}
    d["meta"] = json.loads(str(d["meta"]))
    return d


def save_pred(method, name, depth, seconds):
    out = os.path.join(PRED, method)
    os.makedirs(out, exist_ok=True)
    np.savez_compressed(os.path.join(out, name + ".npz"), depth=depth.astype(np.float32), seconds=seconds)


def done(method, name):
    return os.path.exists(os.path.join(PRED, method, name + ".npz"))


class Timer:
    def __enter__(self):
        self.t = time.perf_counter()
        return self

    def __exit__(self, *a):
        self.s = time.perf_counter() - self.t
