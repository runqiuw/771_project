"""E10: does the critical geometry survive the baselines' default preprocessing, and which allocation of a
fixed budget keeps it, under ideal and degraded depth? (offline, no training)

Frames: E07's anchor-study frames (MimicGen threading_d1 / square_d1, demos 0-4; every 2nd reach/transport
frame, every align/insert frame), full 128 px clouds of both cameras (runs/E07_temporal_anchor/clouds/*_r128).

Depth conditions
  ideal    E07's rendered depth.
  sgm      object pixels (part id >= 2) are lost with prob 1 - pkeep (render_degrade.py: E04/E06 raw-SGM
           S-curve on the local width at D415 angular pitch, fx 920); a lost pixel moves to the surface behind
           the objects (rendered with the objects hidden). Labels are unchanged.
  sgm848   same with widths scaled by 0.663 (848x480 depth stream); sgm640: 0.5 (640x360).

Samplers (all on the condition's cloud; metrics against the TRUE critical points of the ideal cloud inside
the Adapt3R/DP3 world box):
  part 1  dp3_default   (Adapt3R encoder=dp3: box crop by zeroing + FPS from index 0; N 512, 1024)
          idp3_default  (iDP3: no crop, 5 mm voxel first-point + uniform with replacement; N 4096; also 1024)
          idp3_box      (same inside the world box; N 4096)
          input / input_voxel: the whole box-cropped cloud / all voxel representatives (sensor + crop ceiling)
  part 2  N 512, 1024, all inside the world box:
          fps (= dp3_default), vox_uniform, mask_fps (90 % in the object mask), hier_q{90,40}_thin / _nothin
          (weighted_fps_hier with the same object mask and the same object quota, beta 3 vs 0, no EE tier),
          tipgoal_r08 (E08 tool tip carried from the grasp-time pose + goal ball, 8 cm, 50 % local; before the
          grasp and after release the tip ball is replaced by the current-EE ball), ee_r08 (EE ball 8 cm, 50 %
          local) and ee_only_r08 (all points in the EE ball; FlowRAM-like stand-in), oracle (50 % on the
          condition's critical labels).

    python experiments/E10_baseline_survival/survival.py --out runs/E10_baseline_survival
Run with envs/win-p1 (CPU, multiprocessing over demos x conditions).
"""
from __future__ import annotations

import argparse
import glob
import importlib.util
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "experiments", "E07_temporal_anchor"))   # E08 imports E07 as `evaluate`


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


E7 = _load("e07_evaluate", os.path.join(ROOT, "experiments", "E07_temporal_anchor", "evaluate.py"))
E8 = _load("e08_evaluate", os.path.join(ROOT, "experiments", "E08_tool_tip_anchor", "evaluate.py"))

from lodsampling.baselines import dp3_adapt3r_fps, idp3_voxel_uniform, in_box, voxel_first  # noqa: E402
from lodsampling.degrade import degrade_points  # noqa: E402
from lodsampling.io import load_cloud  # noqa: E402
from lodsampling.metrics import nearest_dist  # noqa: E402
from lodsampling.samplers import SAMPLERS  # noqa: E402
from lodsampling.weights import knn_linearity  # noqa: E402

R_HIT = 0.005
NS = (512, 1024)
CONDS = {"ideal": None, "sgm": "pkeep_s1.0", "sgm848": "pkeep_s0.663", "sgm640": "pkeep_s0.5"}
CRIT_PARTS = E7.CRIT_PARTS


def metrics(sx, crit_xyz, parts):
    out = E7.metrics(sx, crit_xyz, parts)
    for p, P in parts.items():
        out[f"on_{p}"] = int((nearest_dist(sx, P) <= R_HIT).sum()) if len(P) else 0
    return out


def frame_rows(d, xyz_c, info, anchors_tg, ee):
    """All samplers on one condition's cloud xyz_c (pixel order == d['points'])."""
    xyz0 = d["points"].astype(np.float32)
    box0 = in_box(xyz0)
    crit_xyz = xyz0[d["critical"] & box0]                 # truth: ideal geometry inside the world box
    parts = E7.part_points(d, xyz0, box0)
    elig = in_box(xyz_c)
    seg = d["part_id"] >= 2
    crit_c = d["critical"] & elig
    rows = []

    def add(name, N, idx, **extra):
        idx = np.asarray(idx)
        good = idx[idx >= 0]
        rows.append(dict(info, sampler=name, N=N, n_crit=len(crit_xyz), n_unique=int(len(np.unique(good))),
                         n_pad=int((idx < 0).sum()), **extra, **metrics(xyz_c[good], crit_xyz, parts)))

    # sensor + crop ceilings
    add("input", int(elig.sum()), np.flatnonzero(elig))
    vox = voxel_first(xyz_c)
    add("input_voxel", len(vox), vox, n_vox_box=int(elig[vox].sum()))
    # part 1: baseline defaults
    for N in NS:
        idx, wasted = dp3_adapt3r_fps(xyz_c, N)
        add("dp3_default", N, idx, n_wasted=int(wasted.sum()))
    for N in (1024, 4096):
        idx = idp3_voxel_uniform(xyz_c, N, seed=0)
        add("idp3_default", N, idx, n_outbox=int((~elig[idx[idx >= 0]]).sum()))
    add("idp3_box", 4096, idp3_voxel_uniform(xyz_c, 4096, valid=elig, seed=0))
    # part 2: fixed budget, world box
    obj = elig & seg
    thin = np.zeros(len(xyz_c), np.float32)
    if obj.sum() >= 4:
        thin[obj] = knn_linearity(xyz_c[obj], 16, 0.02)
    common = dict(seed=0, valid=elig, self_mask=d["self_mask"])
    for N in NS:
        add("vox_uniform", N, idp3_voxel_uniform(xyz_c, N, valid=elig, seed=0))
        add("mask_fps", N, SAMPLERS["mask_fps"](xyz_c, d["cam_id"], ee, seg, N, frac_global=0.1, **common))
        for q in (0.9, 0.4):
            for beta, tag in ((3.0, "thin"), (0.0, "nothin")):
                idx = SAMPLERS["weighted_fps_hier"](xyz_c, d["cam_id"], ee, seg, N, frac_object=q, frac_ee=0.0,
                                                    beta=beta, thin=thin, **common)
                add(f"hier_q{int(q * 100)}_{tag}", N, idx)
        add("tipgoal_r08", N, SAMPLERS["anchor_balls"](xyz_c, d["cam_id"], ee, seg, N, anchors=anchors_tg,
                                                        radius=0.08, frac_local=0.5, **common))
        add("ee_r08", N, SAMPLERS["anchor_balls"](xyz_c, d["cam_id"], ee, seg, N, anchors=ee, radius=0.08,
                                                   frac_local=0.5, **common))
        add("ee_only_r08", N, SAMPLERS["anchor_balls"](xyz_c, d["cam_id"], ee, seg, N, anchors=ee, radius=0.08,
                                                        frac_local=1.0, **common))
        if crit_c.any():
            add("oracle", N, SAMPLERS["oracle_critical"](xyz_c, d["cam_id"], ee, seg, N, critical=crit_c, **common))
    return rows


def eval_job(job):
    cdir, ddir, gdir, stem, cond, stride, p_tool = job
    tz = np.load(f"{cdir}/{stem}_traj.npz", allow_pickle=False)
    traj = {k: tz[k] for k in tz.files}
    meta = json.loads(str(traj["meta"]))
    task = meta["task"].split("_")[0]
    goal = E7.target_centroid(cdir, stem, traj["frames"], task)
    tracks, tg = E8.tip_tracks(traj, task, np.asarray(p_tool[task]))
    opening = np.load(f"{gdir}/gripper_{stem}.npy")
    opened = np.nonzero(opening[tg:] > opening[tg] + E8.RELEASE_OPEN)[0]
    t_rel = tg + int(opened[0]) if len(opened) else 10 ** 6
    rows, t0, n_skip = [], time.time(), 0
    for i, t in enumerate(traj["frames"]):
        phase = str(traj["phase"][t])
        if not (phase in ("align", "insert") or i % stride == 0):
            continue
        d = load_cloud(f"{cdir}/{stem}_t{t:03d}_r128.npz")
        ee = d["ee_pos"].astype(np.float32)
        held = tg <= t < t_rel
        anchors_tg = np.stack([tracks["tip"][t] if held else ee, goal]).astype(np.float32)
        info = dict(task=task, demo=meta["demo"], t=int(t), phase=phase, cond=cond, tip_anchor=int(held))
        xyz = d["points"].astype(np.float32)
        if CONDS[cond] is not None:
            dp = f"{ddir}/{stem}_t{t:03d}.npz"
            if len(xyz) != 2 * 128 * 128 or not os.path.exists(dp):
                n_skip += 1
                continue
            z = np.load(dp)
            aff = d["part_id"] >= 2
            pk = z[CONDS[cond]].reshape(-1).astype(np.float64)
            xyz, lost = degrade_points(xyz, aff, pk, z["bg_points"].reshape(-1, 3), rng=1000 * meta["demo"] + int(t))
            crit = d["critical"]
            info.update(n_obj_px=int(aff.sum()), n_obj_lost=int(lost.sum()), n_crit_px=int(crit.sum()),
                        n_crit_lost=int((lost & crit).sum()),
                        **{f"lost_{p}": float(lost[d["part_id"] == list(d["part_names"]).index(p)].mean())
                           for p in CRIT_PARTS if p in list(d["part_names"])
                           and (d["part_id"] == list(d["part_names"]).index(p)).any()})
        rows += frame_rows(d, xyz, info, anchors_tg, ee)
    print(f"{stem} {cond}: {len(rows)} rows, {n_skip} skipped, {time.time() - t0:.0f} s", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clouds", default=os.path.join(ROOT, "runs", "E07_temporal_anchor", "clouds"))
    ap.add_argument("--degrade", default=os.path.join(ROOT, "runs", "E10_baseline_survival", "degrade"))
    ap.add_argument("--gripper", default=os.path.join(ROOT, "runs", "E08_tool_tip_anchor"))
    ap.add_argument("--out", default=os.path.join(ROOT, "runs", "E10_baseline_survival"))
    ap.add_argument("--conds", nargs="*", default=list(CONDS))
    ap.add_argument("--stems", nargs="*", default=None)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    with open(os.path.join(ROOT, "experiments", "E08_tool_tip_anchor", "tool_points.json")) as fh:
        p_tool = json.load(fh)
    stems = a.stems or sorted(os.path.basename(p)[:-9] for p in glob.glob(f"{a.clouds}/*_traj.npz"))
    jobs = [(a.clouds, a.degrade, a.gripper, s, c, a.stride, p_tool) for c in a.conds for s in stems]
    t0 = time.time()
    with Pool(min(a.workers, len(jobs))) as pool:
        res = pool.map(eval_job, jobs, chunksize=1)
    os.makedirs(a.out, exist_ok=True)
    E7.write_csv(os.path.join(a.out, "survival.csv"), [r for x in res for r in x])
    print(f"total {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
