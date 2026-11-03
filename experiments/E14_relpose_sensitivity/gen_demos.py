"""E14 Step 0: run E13's expert from post-grasp start states (make_states.py) at one hole clearance.

Per start state: postgrasp.reset_to, then the expert from its `stage` phase until 10 steps after the
first strict threaded-through frame, or `horizon` steps. Every rollout writes the E13-style per-step
log to runs/E14_relpose_sensitivity/expert/<tag>/rollout_<seed>.npz and a row in summary.json.

With --hdf5 the first `--keep` strict successes (in seed order) are also written as a training
dataset in the processed MimicGen layout read by Adapt3R (data/demo_k/{actions, obs/*, states,
rewards, dones}, attrs num_samples; data attrs env_args / total), at
runs/E14_relpose_sensitivity/data/mimicgen/<tag>/threading_d1.hdf5. obs at step t is the observation
before action t: robot0_eef_pos/quat, robot0_gripper_qpos, object (= robosuite object-state, 28-d),
hand_mat / hand_mat_inv. No images.

Run (WSL, Adapt3R venv, from this directory):
  python gen_demos.py --split demo --tag demo_c3 --shrink 0 --hdf5
  python gen_demos.py --split test --tag test_c1 --shrink 0.002
"""
import argparse
import json
import os
import time
from multiprocessing import Pool

import h5py
import numpy as np

import postgrasp as PG

_env = None
SRC_HDF5 = os.path.join(PG.PROJ, "data", "mimicgen", "core_depth_n100", "threading_d1.hdf5")


def rollout(job):
    global _env
    seed, state, cfg = job
    if _env is None:
        _env = PG.new_env()
    env = _env
    t0 = time.time()
    raw = PG.reset_to(env, seed, state, cfg["shrink"])
    ex = PG.expert_from_state(env)
    log = PG.Log(env, cfg["shrink"])
    log()
    obs, acts, states = [PG.lowdim_obs(env, raw)], [], [env.sim.get_state().flatten().copy()]
    first = None
    step = 0
    for step in range(1, cfg["horizon"] + 1):
        a = ex.act(step)
        raw, _, _, _ = env.step(a)
        acts.append(a)
        th = log()
        if th and first is None:
            first = step
        if first is not None and step >= first + 10:
            break
        obs.append(PG.lowdim_obs(env, raw))
        states.append(env.sim.get_state().flatten().copy())
    arr = log.arrays()
    s = dict(seed=int(seed), n_steps=step, through=first is not None, through_step=first if first else -1,
             lax=bool(arr["lax"].any()), grasp_end=bool(arr["grasp"][-1]),
             contact_before=bool(arr["contact"][: (first if first else len(arr["contact"]))].any()),
             phase_log=ex.log, side=ex.side, sec=time.time() - t0, shrink=cfg["shrink"])
    out = os.path.join(PG.RUNS, "expert", cfg["tag"], f"rollout_{seed}.npz")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez_compressed(out, summary=json.dumps(s), actions=np.asarray(acts, np.float32), **arr)
    demo = None
    if cfg["hdf5"] and first is not None:
        demo = dict(actions=np.asarray(acts, np.float64), states=np.asarray(states),
                    obs={k: np.asarray([o[k] for o in obs]) for k in obs[0]})
    return s, demo


def write_hdf5(path, demos):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with h5py.File(SRC_HDF5, "r") as src:
        env_args = src["data"].attrs["env_args"]
    with h5py.File(path, "w") as f:
        g = f.create_group("data")
        total = 0
        for k, (seed, d) in enumerate(demos):
            T = len(d["actions"])
            assert all(len(v) == T for v in d["obs"].values()) and len(d["states"]) == T
            e = g.create_group(f"demo_{k}")
            e.attrs["num_samples"] = T
            e.attrs["seed"] = seed
            e.create_dataset("actions", data=d["actions"])
            e.create_dataset("states", data=d["states"])
            r = np.zeros(T)
            r[-1] = 1
            e.create_dataset("rewards", data=r)
            e.create_dataset("dones", data=r.astype(np.int64))
            for key, v in d["obs"].items():
                e.create_dataset(f"obs/{key}", data=v)
            total += T
        g.attrs["env_args"] = env_args
        g.attrs["total"] = total
    return total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--shrink", type=float, default=0.0)
    ap.add_argument("--horizon", type=int, default=300)
    ap.add_argument("--hdf5", action="store_true")
    ap.add_argument("--keep", type=int, default=100)
    ap.add_argument("--n", type=int, default=None, help="first n start states only")
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    z = np.load(os.path.join(PG.RUNS, "states", f"{a.split}.npz"))
    n = len(z["seed"]) if a.n is None else a.n
    cfg = dict(tag=a.tag, shrink=a.shrink, horizon=a.horizon, hdf5=a.hdf5)
    t0 = time.time()
    jobs = [(int(z["seed"][k]), z["state"][k], cfg) for k in range(n)]
    with Pool(a.workers) as pool:
        res = pool.map(rollout, jobs, chunksize=1)
    summ = {str(s["seed"]): s for s, _ in res}
    json.dump(summ, open(os.path.join(PG.RUNS, "expert", a.tag, "summary.json"), "w"))
    k = sum(s["through"] for s in summ.values())
    msg = f"{a.tag}: strict {k}/{n}, lax {sum(s['lax'] for s in summ.values())}, " \
          f"steps-to-through p50 {np.median([s['through_step'] for s in summ.values() if s['through']]):.0f}"
    if a.hdf5:
        demos = [(s["seed"], d) for s, d in res if d is not None][: a.keep]
        path = os.path.join(PG.RUNS, "data", "mimicgen", a.tag, "threading_d1.hdf5")
        total = write_hdf5(path, demos)
        msg += f" | hdf5 {len(demos)} demos, {total} frames, last seed {demos[-1][0]} -> {path}"
    print(msg + f" | wall {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
