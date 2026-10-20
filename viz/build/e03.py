"""E03: training cost logs -> loss points, per-iteration speed traces, GPU util / memory series."""
import os
import re
from datetime import datetime

import numpy as np

from common import RUNS, write_json

LOGS = os.path.join(RUNS, "E03_train_cost", "logs")
RUNS_TRAIN = {
    "p3_adapt3r_dp_n100": "默认（feat FPS，N=512）· 2 epoch",
    "p3_speed_pos_N128": "pos FPS · N=128 · 每 epoch 150 batch",
    "p3_speed_pos_N512": "pos FPS · N=512 · 每 epoch 150 batch",
    "p3_speed_pos_N2048": "pos FPS · N=2048 · 每 epoch 150 batch",
}
LOSS = re.compile(r"Epoch\s+(\d+) \| train loss: ([\d.]+) \| time: ([\d.]+) min")
BAR = re.compile(r"\s(\d+)/(\d+) \[(?:(\d+):)?(\d+):(\d+)<")
TS = re.compile(r"^(\d{4})/(\d\d)/(\d\d) (\d\d):(\d\d):(\d\d)\.(\d+), (\d+) MiB, (\d+) %")


def read_text(p):
    with open(p, encoding="utf-8", errors="replace") as f:
        return f.read()


def train_log(name):
    txt = read_text(os.path.join(LOGS, name, "train.log")).replace("\r", "\n")
    losses = [dict(epoch=int(m[1]), loss=float(m[2]), minutes=float(m[3])) for m in LOSS.finditer(txt)]
    # progress-bar iterations: (epoch, iter, elapsed seconds); a drop of the iteration counter starts a new epoch
    its, epoch, last = [], 0, 0
    for line in txt.split("\n"):
        m = BAR.search(line)
        if not m:
            continue
        i, tot = int(m[1]), int(m[2])
        if i < last:
            epoch += 1
        last = i
        sec = int(m[5]) + 60 * int(m[4]) + (3600 * int(m[3]) if m[3] else 0)
        its.append([epoch, i, sec])
    # dedupe (the bar prints the final state twice)
    seen, uniq = set(), []
    for e, i, s in its:
        if (e, i) not in seen:
            seen.add((e, i))
            uniq.append([e, i, s])
    return losses, uniq


def gpu_log(name):
    p = os.path.join(LOGS, name, "gpu.csv")
    if not os.path.exists(p):
        return None
    t0, ts, mem, util = None, [], [], []
    for line in read_text(p).splitlines():
        m = TS.match(line.strip())
        if not m:
            continue
        y, mo, d, h, mi, s, ms = (int(m[k]) for k in range(1, 8))
        t = datetime(y, mo, d, h, mi, s).timestamp() + ms / 1000
        if t0 is None:
            t0 = t
        ts.append(round(t - t0, 1))
        mem.append(int(m[8]))
        util.append(int(m[9]))
    return dict(t=ts, mem_mib=mem, util=util)


def build(only_charts=False):
    out = dict(runs=[], gpu={})
    for name, label in RUNS_TRAIN.items():
        losses, its = train_log(name)
        # steady-state s/batch: median over iterations after the first 30 of epoch >=1 (or of epoch 0 if single)
        ep = [x for x in its if x[0] >= 1] or its
        # per-iteration times are 1-s resolution; use slope between iter 30 and last of the last epoch
        last_e = max(x[0] for x in its)
        seg = [x for x in its if x[0] == last_e and x[1] >= 30]
        sb = None
        if len(seg) >= 2 and seg[-1][2] > seg[0][2]:
            sb = (seg[-1][2] - seg[0][2]) / (seg[-1][1] - seg[0][1])
        out["runs"].append(dict(name=name, label=label, losses=losses, iters=its[::2], s_per_batch_from_log=sb))
        g = gpu_log(name)
        if g:
            out["gpu"][name] = g
    ge = gpu_log("p3_eval_n100ep2")
    if ge:
        out["gpu"]["p3_eval_n100ep2"] = ge
    write_json("e03/logs.json", out)
