"""E08: tool-tip anchor carried with the end effector (offline, no training; follow-up of E07 REPORT section 6.2).

At the grasp frame t_g (E07's t_lift: object lifted by 2 cm, i.e. held) take ONE estimate of the held
object's pose relative to the EE, T_rel = inv(EE(t_g)) @ P_obj(t_g). For every later frame the anchor is
    tip(t) = EE(t) @ T_rel @ p_tool
with p_tool the tool point in the object frame (tool_points.json: needle free end / nut rim centre).
Versions: exact grasp-time pose (`tip`), noisy grasp-time estimate (`tip_n{2,5,10,20}`: 2/5/10/20 mm
translation + 1/3/5/10 deg rotation about a random axis, 3 draws per demo), and per-frame ground-truth tool
tip (`tip_true`, privileged tracking). Ball radius 8 cm (as E07) plus 4 and 2 cm for the tip anchor alone.
Frames after the gripper opens (gripper_state.py; only Square releases) get phase `released`. Frames where
the exactly carried tip is > 1 cm from the true tip (the object moved in the grasp) are flagged `slip`.

Clouds and trajectories are E07's (runs/E07_temporal_anchor/clouds) plus the Square frames after closest
approach (export_tail.py). Frames: t >= t_g, every 2nd frame in transport, every frame in align / insert
and after the window (E07's selection). Metrics and goal anchor reuse E07's code.

    python experiments/E08_tool_tip_anchor/evaluate.py --clouds runs/E07_temporal_anchor/clouds --out runs/E08_tool_tip_anchor
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "E07_temporal_anchor"))
import evaluate as E7  # noqa: E402  (E07: metrics, part_points, target_centroid, write_csv, WORLD, NS)
from lodsampling.io import load_cloud  # noqa: E402
from lodsampling.metrics import nearest_dist  # noqa: E402
from lodsampling.samplers import SAMPLERS  # noqa: E402

TOOL_PART = {"threading": "needle", "square": "nut_rim"}
NOISE = {"n2": (0.002, 1.0), "n5": (0.005, 3.0), "n10": (0.010, 5.0), "n20": (0.020, 10.0)}  # (m, deg)
NOISE_SEEDS = (0, 1, 2)
SLIP_TOL = 0.01          # carried tip this far from the true tip = the grasp-time estimate went stale
RELEASE_OPEN = 0.005     # gripper finger opening this much above its value at t_g = released


def rot(axis, deg):
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    th = np.deg2rad(deg)
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def noisy_pose(P, trans, deg, rng):
    """Perturb a 4x4 object pose: rotate by `deg` about a random axis through the object origin and
    shift by `trans` metres in a random direction."""
    Q = P.copy()
    Q[:3, :3] = rot(rng.normal(size=3), deg) @ P[:3, :3]
    d = rng.normal(size=3)
    Q[:3, 3] = P[:3, 3] + trans * d / np.linalg.norm(d)
    return Q


def tip_tracks(traj, task, p_tool):
    """Carried tool tip for every frame (exact and noisy grasp-time estimates) and the true tool tip."""
    meta = json.loads(str(traj["meta"]))
    names = list(traj["part_names"])
    ee, pp = traj["ee_mat"].astype(np.float64), traj["part_pose"].astype(np.float64)
    obj = pp[:, names.index(TOOL_PART[task])]
    tg = meta["t_lift"]
    ph = np.r_[p_tool, 1.0]
    true = (obj @ ph)[:, :3]
    tracks = {"tip": (ee @ (np.linalg.inv(ee[tg]) @ obj[tg]) @ ph)[:, :3], "tip_true": true}
    for lvl, (tr, deg) in NOISE.items():
        for s in NOISE_SEEDS:
            rng = np.random.default_rng(1000 * meta["demo"] + 10 * s + len(lvl))
            Pe = noisy_pose(obj[tg], tr, deg, rng)
            tracks[f"tip_{lvl}_s{s}"] = (ee @ (np.linalg.inv(ee[tg]) @ Pe) @ ph)[:, :3]
    return tracks, tg


def eval_frame(path, t, ee_pos, goal, tracks, info):
    d = load_cloud(path)
    xyz = d["points"].astype(np.float32)
    elig = np.all((xyz >= E7.WORLD[0]) & (xyz <= E7.WORLD[1]), axis=1)
    crit = d["critical"] & elig
    crit_xyz = xyz[crit]
    parts = E7.part_points(d, xyz, elig)
    anc = {"now": ee_pos[t][None], "goal": goal[None], "now+goal": np.stack([ee_pos[t], goal])}
    if len(crit_xyz):
        anc["centroid"] = crit_xyz.mean(0, keepdims=True)
    for k, tr in tracks.items():
        anc[k] = tr[t][None]
        anc[k.replace("tip", "tip+goal", 1)] = np.stack([tr[t], goal])
    arows = []
    for name in ["now", "goal", "centroid", "tip", "tip_true"] + [k for k in tracks if k.startswith("tip_n")]:
        if name not in anc:
            continue
        A = anc[name]
        r = dict(info, anchor=name, d_all=float(nearest_dist(A, crit_xyz).min()) if len(crit_xyz) else np.nan)
        for p, P in parts.items():
            r[f"d_{p}"] = float(nearest_dist(A, P).min()) if len(P) else np.nan
        arows.append(r)
    configs = [("fps", "fps_xyz", {})]
    for name in ("now", "goal", "now+goal", "centroid", "tip", "tip+goal", "tip_true", "tip+goal_true"):
        if name in anc:
            configs.append((f"{name}_r08", "anchor_balls", dict(anchors=anc[name], radius=0.08)))
    for R in (0.04, 0.02):
        configs.append((f"tip_r{int(R * 100):02d}", "anchor_balls", dict(anchors=anc["tip"], radius=R)))
    for k in tracks:
        if k.startswith("tip_n"):
            lvl, s = k[4:].split("_s")
            for base, R in (("tip", 0.08), ("tip+goal", 0.08), ("tip", 0.04), ("tip", 0.02)):
                configs.append((f"{base}_{lvl}_r{int(R * 100):02d}", "anchor_balls",
                                dict(anchors=anc[k.replace("tip", base, 1)], radius=R), int(s)))
    if crit.any():
        configs.append(("oracle", "oracle_critical", dict(critical=crit)))
    seg = d["part_id"] >= 2
    srows = []
    for c in configs:
        cname, sname, kw = c[:3]
        nseed = c[3] if len(c) > 3 else -1
        for N in E7.NS:
            idx = SAMPLERS[sname](xyz, d["cam_id"], d["ee_pos"], seg, N, seed=0, valid=elig,
                                  self_mask=d["self_mask"], **kw)
            srows.append(dict(info, sampler=cname, noise_seed=nseed, N=N, n_crit=int(crit.sum()),
                              **E7.metrics(xyz[idx], crit_xyz, parts)))
    return arows, srows


def eval_demo(job):
    cdir, tdir, gdir, stem, eval_stride, p_tool = job
    tz = np.load(f"{cdir}/{stem}_traj.npz", allow_pickle=False)
    traj = {k: tz[k] for k in tz.files}
    meta = json.loads(str(traj["meta"]))
    task = meta["task"].split("_")[0]
    tracks, tg = tip_tracks(traj, task, np.asarray(p_tool[task]))
    carry_err = np.linalg.norm(tracks["tip"] - tracks["tip_true"], axis=1)
    goal = E7.target_centroid(cdir, stem, traj["frames"], task)
    opening = np.load(f"{gdir}/gripper_{stem}.npy")
    opened = np.nonzero(opening[tg:] > opening[tg] + RELEASE_OPEN)[0]
    t_rel = tg + int(opened[0]) if len(opened) else 10 ** 6
    tail = [t for t in range(int(traj["frames"][-1]) + 1, len(opening))
            if os.path.exists(f"{tdir}/{stem}_t{t:03d}_r128.npz")]
    arows, srows, crows = [], [], []
    t0 = time.time()
    for i, t in enumerate(list(traj["frames"]) + tail):
        if t < tg:
            continue
        in_window = i < len(traj["frames"])
        phase = str(traj["phase"][t]) if in_window else "post"
        phase2 = "released" if t >= t_rel else phase
        slip = bool(carry_err[t] > SLIP_TOL)
        crows.append(dict(task=task, demo=meta["demo"], t=int(t), t_grasp=tg, t_release=t_rel if t_rel < 10 ** 6 else -1,
                          phase=phase, phase2=phase2, slip=int(slip), tip_carry_err=float(carry_err[t]),
                          gripper_open=float(opening[t]),
                          **{f"err_{k}": float(np.linalg.norm(v[t] - tracks["tip_true"][t]))
                             for k, v in tracks.items() if k.startswith("tip_n")}))
        if not (phase in ("align", "insert", "post") or i % eval_stride == 0):
            continue
        info = dict(task=task, demo=meta["demo"], t=int(t), phase=phase, phase2=phase2, slip=int(slip),
                    tip_target_dist=round(float(traj["tip_target_dist"][t]), 4),
                    tip_carry_err=round(float(carry_err[t]), 5))
        for var in ("r128", "adapt3r"):
            src = cdir if in_window else tdir
            a, s = eval_frame(f"{src}/{stem}_t{t:03d}_{var}.npz", int(t), traj["ee_pos"], goal, tracks,
                              dict(info, variant=var))
            arows += a
            srows += s
    print(f"{stem}: grasp t={tg}, release t={t_rel if t_rel < 10 ** 6 else None}, {len(tail)} tail frames, "
          f"done in {time.time() - t0:.0f} s", flush=True)
    return arows, srows, crows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clouds", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tail", default="runs/E08_tool_tip_anchor/clouds_tail", help="export_tail.py output")
    ap.add_argument("--gripper", default="runs/E08_tool_tip_anchor", help="gripper_state.py output")
    ap.add_argument("--eval_stride", type=int, default=2)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--stems", nargs="*", default=None)
    a = ap.parse_args()
    with open(os.path.join(HERE, "tool_points.json")) as fh:
        p_tool = json.load(fh)
    stems = a.stems or sorted(os.path.basename(p)[:-9] for p in glob.glob(f"{a.clouds}/*_traj.npz"))
    with Pool(min(a.workers, len(stems))) as pool:
        res = pool.map(eval_demo, [(a.clouds, a.tail, a.gripper, s, a.eval_stride, p_tool) for s in stems])
    os.makedirs(a.out, exist_ok=True)
    E7.write_csv(f"{a.out}/anchor_dist.csv", [r for x in res for r in x[0]])
    E7.write_csv(f"{a.out}/samplers.csv", [r for x in res for r in x[1]])
    E7.write_csv(f"{a.out}/carry.csv", [r for x in res for r in x[2]])


if __name__ == "__main__":
    main()
