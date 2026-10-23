"""E13: roll out the scripted expert (expert.py) on Threading D1 init states, with optional lateral
offset at the pre-contact pose and a shrunk ring opening. No rendering (no cameras).

Per rollout -> runs/E13_scripted_expert/<tag>/rollout_XXX.npz (per-step tip, axis, side, center,
R, part_center, grip_pos, grip_mat, open (finger opening), contact, grasp, lax, through, phase id) and a summary row in
<tag>/summary.json:
  lax          MimicGen _check_success at any step (needle centre within 12 mm of the ring centre;
               mimicgen/envs/robosuite/threading.py:456-474); lax_step = first such step
  through      strict "threaded through": at some step the needle axis crosses the ring mid-plane
               inside the opening (|du|, |dv| < current hole half-width) between the tip and the
               handle end of the shaft, with the tip at least 10 mm beyond the far face
  *_300        the same, counted only within the first 300 steps (E11/E12 horizon)
Episode: env.reset(); set the init state; 5 zero-action steps (as MimicGenWrapper.reset); then the
expert for up to `horizon` steps. Unlike E11 the episode does not stop at the first lax success, so
both criteria are measured on the same run; it stops 15 steps after the insertion target is
reached.

Run (WSL, Adapt3R venv, from the project root):
  python experiments/E13_scripted_expert/run.py --tag base --n 300
  python experiments/E13_scripted_expert/run.py --tag off_u+3 --n 100 --du 0.003
  python experiments/E13_scripted_expert/run.py --tag shrink2 --n 100 --shrink 0.002
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(PROJ, "src"))
sys.path.insert(0, HERE)
INIT = os.path.join(PROJ, "third_party/Adapt3R/adapt3r/envs/mimicgen/init_states/threading_d1.init")
RUNS = os.path.join(PROJ, "runs", "E13_scripted_expert")
PHASES = ("pre", "descend", "close", "lift", "stage", "align", "insert")
HALF_LEN = 0.06          # needle half length (needle.py: size 0.005 x 0.06 x 0.005)
_env = None


def make_env():
    from robosuite import load_controller_config
    from mimicgen.envs.robosuite.threading import Threading_D1
    cc = load_controller_config(default_controller="OSC_POSE")
    return Threading_D1(robots="Panda", gripper_types="PandaGripper", controller_configs=cc,
                        has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False,
                        hard_reset=False)


def through_now(S, hole_half, face):
    """Strict criterion for one frame (see module doc)."""
    a, u, v = S["R"][:, 0], S["R"][:, 1], S["R"][:, 2]
    s_tip = np.dot(S["tip"] - S["center"], a)
    ca = np.dot(S["axis"], a)
    if abs(ca) < 1e-3:
        return False
    lam = s_tip / ca                                   # tip - lam*axis lies on the mid-plane
    if not (0.0 <= lam <= 2 * HALF_LEN):
        return False
    x = S["tip"] - lam * S["axis"] - S["center"]
    inside = max(abs(np.dot(x, u)), abs(np.dot(x, v))) < hole_half
    # tip beyond the far face: on the side opposite to where the shaft enters
    return bool(inside and np.sign(s_tip) == np.sign(ca) and abs(s_tip) >= face + 0.010)


def rollout(job):
    global _env
    import torch
    from expert import Expert, RingShrink
    from lodsampling.entry_plane import THREADING, threading_state
    i, cfg = job
    out = os.path.join(RUNS, cfg["tag"], f"rollout_{i:03d}.npz")
    if os.path.exists(out):
        z = np.load(out)
        return i, json.loads(str(z["summary"]))
    if _env is None:
        _env = make_env()
        _env._shrink = RingShrink(_env.sim)
        _env._inits = torch.load(INIT, weights_only=False)
    env = _env
    t0 = time.time()
    np.random.seed(10000 + i)
    env.reset()
    env.sim.set_state_from_flattened(env._inits[i])
    env.sim.forward()
    env._shrink.apply(env.sim, cfg["shrink"])
    for _ in range(5):
        env.step(np.zeros(7))
    hole_half = THREADING["hole_half"] - cfg["shrink"]
    ex = Expert(env, offset=(cfg["du"], cfg["dv"]), standoff=cfg["standoff"])
    m = env.sim.model
    part = {m.geom_name2id(n) for n in ("needle_obj_needle", "needle_obj_handle")}
    ring = {g for g in env._shrink.ids if not m.geom_id2name(g).endswith("_vis")}
    gs = m.site_name2id("gripper0_grip_site")
    keys = ("tip", "axis", "side", "center", "R", "part_center")
    rec = {k: [] for k in keys + ("grip_pos", "grip_mat", "open", "contact", "grasp", "lax", "through", "phase")}
    fj = [m.jnt_qposadr[m.joint_name2id(n)] for n in m.joint_names if n.startswith("gripper0_finger_joint")]

    def log():
        S = threading_state(env.sim)
        for k in keys:
            rec[k].append(S[k])
        d = env.sim.data
        rec["grip_pos"].append(d.site_xpos[gs].copy())
        rec["grip_mat"].append(d.site_xmat[gs].reshape(3, 3).copy())
        rec["open"].append(sum(abs(d.qpos[q]) for q in fj))
        c = any((d.contact[j].geom1 in part and d.contact[j].geom2 in ring) or
                (d.contact[j].geom2 in part and d.contact[j].geom1 in ring) for j in range(d.ncon))
        rec["contact"].append(c)
        rec["grasp"].append(bool(env._check_grasp(gripper=env.robots[0].gripper, object_geoms=env.needle)))
        rec["lax"].append(bool(env._check_success()))
        rec["through"].append(through_now(S, hole_half, THREADING["face"]))
        rec["phase"].append(PHASES.index(ex.phase))

    log()
    done_at = None
    for step in range(1, cfg["horizon"] + 1):
        a = ex.act(step)
        env.step(a)
        log()
        if ex.phase == "insert" and ex.s_insert <= -0.07 and done_at is None:
            done_at = step
        if done_at is not None and step >= done_at + 15:
            break
    arr = {k: np.asarray(v, bool if k in ("contact", "grasp", "lax", "through") else
                         np.int8 if k == "phase" else np.float32) for k, v in rec.items()}

    def first(x, lim=None):
        idx = np.nonzero(x[: (lim + 1) if lim else None])[0]
        return int(idx[0]) if len(idx) else -1
    s = dict(i=i, n_steps=step, lax=bool(arr["lax"].any()), lax_step=first(arr["lax"]),
             through=bool(arr["through"].any()), through_step=first(arr["through"]),
             lax_300=first(arr["lax"], 300) >= 0, through_300=first(arr["through"], 300) >= 0,
             grasp_any=bool(arr["grasp"].any()), phase_log=ex.log, side=ex.side,
             sec=time.time() - t0, **{k: cfg[k] for k in ("du", "dv", "shrink", "standoff")})
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez_compressed(out, summary=json.dumps(s), **arr)
    return i, s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--du", type=float, default=0.0)
    ap.add_argument("--dv", type=float, default=0.0)
    ap.add_argument("--shrink", type=float, default=0.0)
    ap.add_argument("--standoff", type=float, default=0.020)
    ap.add_argument("--horizon", type=int, default=400)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    cfg = dict(tag=a.tag, du=a.du, dv=a.dv, shrink=a.shrink, standoff=a.standoff, horizon=a.horizon)
    jobs = [(i, cfg) for i in range(a.start, a.start + a.n)]
    t0 = time.time()
    res = {}
    with Pool(a.workers) as pool:
        for i, s in pool.imap_unordered(rollout, jobs):
            res[i] = s
    os.makedirs(os.path.join(RUNS, a.tag), exist_ok=True)
    path = os.path.join(RUNS, a.tag, "summary.json")
    old = json.load(open(path)) if os.path.exists(path) else {}
    old.update({str(k): v for k, v in res.items()})
    json.dump(old, open(path, "w"))
    n = len(res)
    print(f"{a.tag}: n={n} lax={sum(s['lax'] for s in res.values())} "
          f"through={sum(s['through'] for s in res.values())} "
          f"lax_300={sum(s['lax_300'] for s in res.values())} "
          f"through_300={sum(s['through_300'] for s in res.values())} "
          f"grasp={sum(s['grasp_any'] for s in res.values())} wall={time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
