"""E07 evaluation: does a temporal anchor help point sampling reach task-critical geometry? (no training)

Two studies on the consecutive-frame clouds written by export.py:

1. anchors  -- per eval frame t, cloud variant (full 128 px `r128`, Adapt3R encoder input `adapt3r`),
   sampler and N: points-on-target (samples within r of a critical point), coverage of the visible
   critical surface (all critical parts and per part), and the anchor -> critical distance.
   Samplers: fps (uniform xyz-FPS); anchor_balls with 50 % local / 50 % global quota anchored at
   now (current EE, free at time t), fut{k} (demo EE at t+k, privileged: it is the action label),
   path16 (EE at t, t+4, ..., t+16, union of balls, privileged), centroid (centroid of the current
   critical points, privileged: best a single ball can do); mask_fps and oracle_critical (privileged).
2. memory   -- r128 only. Occlude the critical parts at t (drop their points) and add cached critical
   points from frames t-g, t-g-2, t-g-4 carried to t (identity / with the EE motion / with the
   ground-truth part motion), thinned with exp(-age/tau). Metrics against the true current critical
   points.

    python experiments/E07_temporal_anchor/evaluate.py --clouds runs/E07_temporal_anchor/clouds \
        --out experiments/E07_temporal_anchor
Run with the win-p1 venv (numpy/scipy, CPU); work is split over demos with multiprocessing.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from lodsampling.io import load_cloud  # noqa: E402
from lodsampling.metrics import nearest_dist  # noqa: E402
from lodsampling.samplers import SAMPLERS  # noqa: E402
from lodsampling.temporal import carry, decayed_memory  # noqa: E402

WORLD = ((-1.0, -1.0, 0.0), (1.0, 1.0, 2.0))      # Adapt3R/DP3 MimicGen world box
CRIT_PARTS = ["needle", "needle_tip", "ring_rim", "nut_rim", "peg_square"]
FUT_K = (4, 8, 16)
RADII = (0.04, 0.08)
NS = (256, 512, 1024)
R_HIT = 0.005
GAPS = (2, 4, 8, 16)
MEM_OFFSETS = (0, 2, 4)        # cached frames t-g-o
TAUS = (8.0, np.inf)             # exponential forgetting time constant (frames); inf = no decay


def anchors_for(t, ee, crit_xyz, goal):
    T = len(ee)
    a = {"now": ee[t][None]}
    for k in FUT_K:
        a[f"fut{k}"] = ee[min(t + k, T - 1)][None]
    a["path16"] = ee[[min(t + j, T - 1) for j in range(0, 17, 4)]]
    a["goal"] = goal[None]
    a["now+goal"] = np.stack([ee[t], goal])
    if len(crit_xyz):
        a["centroid"] = crit_xyz.mean(0, keepdims=True)
    return a


def metrics(sx, crit_xyz, part_xyz):
    out = {}
    if len(crit_xyz) == 0:
        out.update(on_target=0, coverage=np.nan)
    else:
        out["on_target"] = int((nearest_dist(sx, crit_xyz) <= R_HIT).sum())
        out["coverage"] = float((nearest_dist(crit_xyz, sx) <= R_HIT).mean())
    for p in CRIT_PARTS:
        P = part_xyz.get(p)
        out[f"cov_{p}"] = np.nan if P is None or len(P) == 0 else float((nearest_dist(P, sx) <= R_HIT).mean())
    return out


def part_points(d, xyz, keep):
    names = list(d["part_names"])
    return {p: xyz[keep & (d["part_id"] == names.index(p))] for p in CRIT_PARTS if p in names}


def eval_anchor_frame(path, ee, goal, info):
    d = load_cloud(path)
    xyz = d["points"].astype(np.float32)
    elig = np.all((xyz >= WORLD[0]) & (xyz <= WORLD[1]), axis=1)
    crit = d["critical"] & elig
    crit_xyz = xyz[crit]
    parts = part_points(d, xyz, elig)
    anc = anchors_for(info["t"], ee, crit_xyz, goal)
    arows = []
    for name, A in anc.items():
        r = dict(info, anchor=name, d_all=float(nearest_dist(A, crit_xyz).min()) if len(crit_xyz) else np.nan)
        for p, P in parts.items():
            r[f"d_{p}"] = float(nearest_dist(A, P).min()) if len(P) else np.nan
        arows.append(r)
    configs = [("fps", "fps_xyz", {})]
    for name, A in anc.items():
        for R in RADII:
            configs.append((f"{name}_r{int(R * 100):02d}", "anchor_balls", dict(anchors=A, radius=R)))
    seg = (d["part_id"] >= 2)
    configs.append(("mask_fps", "mask_fps", {}))
    if crit.any():
        configs.append(("oracle", "oracle_critical", dict(critical=crit)))
    srows = []
    for cname, sname, kw in configs:
        for N in NS:
            idx = SAMPLERS[sname](xyz, d["cam_id"], d["ee_pos"], seg, N, seed=0, valid=elig,
                                  self_mask=d["self_mask"], **kw)
            srows.append(dict(info, sampler=cname, N=N, M=int(elig.sum()), n_crit=int(crit.sum()),
                              n_unique=int(len(np.unique(idx))), **metrics(xyz[idx], crit_xyz, parts)))
    return arows, srows


def eval_memory_frame(cdir, stem, t, traj, info):
    """Occlusion + memory study for frame t (r128 cloud)."""
    load = lambda s: load_cloud(f"{cdir}/{stem}_t{s:03d}_r128.npz")
    d = load(t)
    xyz = d["points"].astype(np.float32)
    elig = np.all((xyz >= WORLD[0]) & (xyz <= WORLD[1]), axis=1)
    crit = d["critical"] & elig
    if not crit.any():
        return []
    crit_xyz = xyz[crit]
    parts = part_points(d, xyz, elig)
    ee_mat, part_pose = traj["ee_mat"], traj["part_pose"]
    ee_t = ee_mat[t][:3, 3]
    seg = d["part_id"] >= 2
    occ = elig & ~crit                    # occluded: every critical point of frame t is gone
    rows = []

    def run(cond, P, cam, selfm, segm, memflag, extra=None):
        Pm = np.asarray(P, np.float32)
        for N in NS:
            for cname, sname, kw in (("mem_quota", "oracle_critical", dict(critical=memflag)),
                                     ("now_r08", "anchor_balls", dict(anchors=ee_t, radius=0.08)),
                                     ("fps", "fps_xyz", {})):
                if cname == "fps" and N != 512:
                    continue
                if sname == "oracle_critical" and not memflag.any():
                    sname, kw = "fps_xyz", {}       # no memory: the memory quota falls back to global FPS
                idx = SAMPLERS[sname](Pm, cam, ee_t, segm, N, seed=0, self_mask=selfm, **kw)
                rows.append(dict(info, cond=cond, sampler=cname, N=N, n_crit=int(crit.sum()),
                                 **(extra or {}), **metrics(Pm[idx], crit_xyz, parts)))

    # reference: nothing occluded (mem_quota = oracle_critical on the true critical points)
    run("visible", xyz[elig], d["cam_id"][elig], d["self_mask"][elig], seg[elig], crit[elig])
    nomem = np.zeros(occ.sum(), bool)
    run("occluded", xyz[occ], d["cam_id"][occ], d["self_mask"][occ], seg[occ], nomem)
    t0 = traj["frames"][0]
    for g in GAPS:
        src = [t - g - o for o in MEM_OFFSETS if t - g - o >= t0]
        if not src:
            continue
        carried = {m: [] for m in ("identity", "ee_rigid", "gt_pose")}
        for s in src:
            ds = load(s)
            xs = ds["points"].astype(np.float32)
            cs = ds["critical"] & np.all((xs >= WORLD[0]) & (xs <= WORLD[1]), axis=1)
            P, pid = xs[cs], ds["part_id"][cs]
            Q = np.empty_like(P)
            for u in np.unique(pid):
                m = pid == u
                Q[m] = carry(P[m], part_pose[s][u], part_pose[t][u])
            carried["identity"].append((P, t - s))
            carried["ee_rigid"].append((carry(P, ee_mat[s], ee_mat[t]), t - s))
            carried["gt_pose"].append((Q, t - s))
        for tau in TAUS:
            for mode, frames in carried.items():
                # same seed for every mode: identical thinning, only the carry differs
                mem, _ = decayed_memory(frames, tau, rng=np.random.default_rng(1000 * t + g))
                ref, _ = decayed_memory(carried["gt_pose"], tau, rng=np.random.default_rng(1000 * t + g))
                extra = dict(gap=g, tau=tau, n_mem=len(mem), n_src=len(src))
                if len(mem):
                    extra["mem_ceiling"] = float((nearest_dist(crit_xyz, mem) <= R_HIT).mean())
                    extra["carry_err_med"] = float(np.median(np.linalg.norm(mem - ref, axis=1)))
                else:
                    extra.update(mem_ceiling=0.0, carry_err_med=np.nan)
                P = np.concatenate([xyz[occ], mem])
                cam = np.concatenate([d["cam_id"][occ], np.full(len(mem), -1, np.int8)])
                selfm = np.concatenate([d["self_mask"][occ], np.zeros(len(mem), bool)])
                segm = np.concatenate([seg[occ], np.ones(len(mem), bool)])
                memflag = np.concatenate([nomem, np.ones(len(mem), bool)])
                run(f"mem_{mode}", P, cam, selfm, segm, memflag, extra)
    return rows


def target_centroid(cdir, stem, frames, task):
    """Static task target (Threading ring rim, Square square peg): centroid of its points over the window."""
    target = {"threading": "ring_rim", "square": "peg_square"}[task]
    pts = []
    for t in frames[::8]:
        d = load_cloud(f"{cdir}/{stem}_t{t:03d}_r128.npz")
        pid = list(d["part_names"]).index(target)
        pts.append(d["points"][d["part_id"] == pid])
    return np.concatenate(pts).mean(0).astype(np.float32)


def eval_demo(job):
    cdir, stem, eval_stride, mem_stride, do_anchor, do_memory = job
    tz = np.load(f"{cdir}/{stem}_traj.npz", allow_pickle=False)
    traj = {k: tz[k] for k in tz.files}
    meta = json.loads(str(traj["meta"]))
    ee = traj["ee_pos"]
    task = meta["task"].split("_")[0]
    goal = target_centroid(cdir, stem, traj["frames"], task)
    arows, srows, mrows = [], [], []
    t_start = time.time()
    for i, t in enumerate(traj["frames"]):
        phase = str(traj["phase"][t])
        dense = phase in ("align", "insert")          # short phases: evaluate every frame
        info = dict(task=task, demo=meta["demo"], t=int(t), phase=phase,
                    tip_target_dist=round(float(traj["tip_target_dist"][t]), 4))
        if do_anchor and (dense or i % eval_stride == 0):
            for var in ("r128", "adapt3r"):
                a, s = eval_anchor_frame(f"{cdir}/{stem}_t{t:03d}_{var}.npz", ee, goal, dict(info, variant=var))
                arows += a
                srows += s
        if do_memory and (dense or i % mem_stride == 0):
            mrows += eval_memory_frame(cdir, stem, int(t), traj, info)
    print(f"{stem}: done in {time.time() - t_start:.0f} s", flush=True)
    return arows, srows, mrows


def write_csv(path, rows):
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print("wrote", path, len(rows))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clouds", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--eval_stride", type=int, default=2, help="anchor study: every k-th exported frame in reach/transport (align/insert: every frame)")
    ap.add_argument("--mem_stride", type=int, default=4, help="memory study: every k-th exported frame in reach/transport (align/insert: every frame)")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--only", choices=["anchor", "memory"], default=None)
    ap.add_argument("--stems", nargs="*", default=None, help="e.g. threading_d0 (default: all)")
    a = ap.parse_args()
    stems = a.stems or sorted(os.path.basename(p)[:-9] for p in glob.glob(f"{a.clouds}/*_traj.npz"))
    jobs = [(a.clouds, s, a.eval_stride, a.mem_stride, a.only != "memory", a.only != "anchor") for s in stems]
    with Pool(min(a.workers, len(jobs))) as pool:
        res = pool.map(eval_demo, jobs)
    os.makedirs(a.out, exist_ok=True)
    A = [r for x in res for r in x[0]]
    S = [r for x in res for r in x[1]]
    M = [r for x in res for r in x[2]]
    if A:
        write_csv(f"{a.out}/anchor_dist.csv", A)
        write_csv(f"{a.out}/samplers.csv", S)
    if M:
        write_csv(f"{a.out}/memory.csv", M)


if __name__ == "__main__":
    main()
