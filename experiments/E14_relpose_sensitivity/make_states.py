"""E14 Step 0: build post-grasp start states (postgrasp.build_state) for one seed block.

Seeds SEEDS[split] + k, k = 0..n-1 (rejected seeds are logged and skipped, not replaced).
Output runs/E14_relpose_sensitivity/states/<split>.npz: seed, state (flattened sim state), the drawn
perturbation (dy, dz, theta), the realized needle-in-grip pose before / after it, approach side,
tip / ring centre / ring frame / grip position at the start; plus <split>_rejected.json.

Run (WSL, Adapt3R venv, project root): python experiments/E14_relpose_sensitivity/make_states.py --split demo --n 260
"""
import argparse
import json
import os
import time
from multiprocessing import Pool

import numpy as np

import postgrasp as PG

_env = None


def job(seed):
    global _env
    if _env is None:
        _env = PG.new_env()
    return PG.build_state(_env, seed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=list(PG.SEEDS))
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    t0 = time.time()
    seeds = [PG.SEEDS[a.split] + k for k in range(a.n)]
    with Pool(a.workers) as pool:
        res = pool.map(job, seeds, chunksize=1)
    ok = [r for r in res if r["ok"]]
    bad = [dict(seed=r["seed"], reason=r["reason"]) for r in res if not r["ok"]]
    out = os.path.join(PG.RUNS, "states")
    os.makedirs(out, exist_ok=True)
    keys = ("seed", "state", "dy", "dz", "theta", "pos_pre", "rv_pre", "pos_post", "rv_post", "side", "tip",
            "center", "ring_R", "grip_pos", "lift_steps")
    np.savez_compressed(os.path.join(out, f"{a.split}.npz"), **{k: np.asarray([r[k] for r in ok]) for k in keys})
    json.dump(bad, open(os.path.join(out, f"{a.split}_rejected.json"), "w"))
    print(f"{a.split}: {len(ok)}/{len(res)} ok, rejected {[(b['seed'], b['reason']) for b in bad]} "
          f"wall {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
