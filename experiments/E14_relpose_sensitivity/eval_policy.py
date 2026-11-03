"""E14 Step 0: roll out a GT-state DP checkpoint (E12 encoder, trained on gen_demos.py data) from
held-out post-grasp start states, with the E13-style per-step log, no cameras.

Model loading as E12 eval_states.py: load_state_dict first, then eval(), so the trained EMA weights
are used (E11 found Adapt3R's evaluate.py never applies them); normalizer from the checkpoint's
norm_stats. Episode: postgrasp.reset_to (seed, start state, ring shrink), then the policy for up to
`horizon` steps; stops at the first strict threaded-through frame (E13 criterion at the current
hole half-width) or when the needle leaves the grasp for 20 consecutive steps. Rollout i uses
torch / numpy seed 10000 + i for the diffusion sampling, as E11/E12.

Out: runs/E14_relpose_sensitivity/eval/<tag>/rollout_<seed>.npz (+ actions) and summary.json.

Run (WSL, Adapt3R venv, from this directory):
  python eval_policy.py --ckpt <.../multitask_model_latest.pth> --tag pol_c3 --shrink 0 --n 100
  diagnostic, same checkpoint, no temporal ensembling, replan every step: add --no-agg 1
"""
import argparse
import json
import os
import sys
import time

import gymnasium
import numpy as np
import torch

import postgrasp as PG

sys.path.insert(0, os.path.join(PG.PROJ, "experiments", "E12_gt_state_policy"))      # lowdim_encoder
from hydra.utils import instantiate  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402
import adapt3r.utils.utils as utils  # noqa: E402
from adapt3r.envs.mimicgen.wrappers import MimicGenFrameStack  # noqa: E402

OmegaConf.register_new_resolver("eval", eval, replace=True)


class PostGraspEnv(gymnasium.Env):
    """Camera-free Threading D1 started from a post-grasp state; obs = the policy's low-dim keys +
    hand_mat / hand_mat_inv (postprocess_actions reads hand_mat), built as in the demo data."""

    def __init__(self, lowdim, shrink):
        self.env = PG.new_env()
        self.shrink = shrink
        self.keys = dict(lowdim)
        space = {k: gymnasium.spaces.Box(-np.inf, np.inf, shape=(d,), dtype=np.float32) for k, d in self.keys.items()}
        for k in ("hand_mat", "hand_mat_inv"):
            space[k] = gymnasium.spaces.Box(-np.inf, np.inf, shape=(4, 4), dtype=np.float32)
        self.observation_space = gymnasium.spaces.Dict(space)
        self.action_space = gymnasium.spaces.Box(low=-1, high=1, shape=(7,), dtype=np.float32)

    def make_obs(self, raw):
        o = PG.lowdim_obs(self.env, raw)
        return {k: np.asarray(o[k], np.float32) for k in list(self.keys) + ["hand_mat", "hand_mat_inv"]}

    def reset(self, init_state=None, **kwargs):
        seed, state = init_state
        return self.make_obs(PG.reset_to(self.env, seed, state, self.shrink)), {}

    def step(self, action):
        raw, reward, truncated, info = self.env.step(action)
        return self.make_obs(raw), reward, False, truncated, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--shrink", type=float, default=0.0)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--horizon", type=int, default=200)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--no-agg", type=int, default=0, metavar="H",
                    help="diagnostic: disable temporal ensembling and execute the first H actions of each chunk")
    a = ap.parse_args()
    out_dir = os.path.join(PG.RUNS, "eval", a.tag)
    os.makedirs(out_dir, exist_ok=True)
    state_dict = utils.load_checkpoint(a.ckpt)
    train_cfg = state_dict["config"]
    policy_cfg = train_cfg["algo"]["policy"]
    model = instantiate(policy_cfg)
    model.to(a.device)
    model.load_state_dict(state_dict["model"])     # load first, then eval(): trained EMA (see E11)
    model.eval()
    model.normalizer.fit(state_dict["norm_stats"])
    if a.no_agg:
        # default (as E12): temporal_agg=True, the executed action is the uniform mean of every chunk
        # prediction that covers the current step (up to chunk_size = 16), adapt3r/algos/base.py:317-347
        model.temporal_agg, model.action_horizon = False, a.no_agg
    print("temporal_agg", model.temporal_agg, "action_horizon", model.action_horizon, flush=True)
    lowdim = train_cfg["task"]["shape_meta"]["observation"]["lowdim"]
    print("policy lowdim keys:", dict(lowdim), "data", train_cfg["task"]["data_subfolder"], flush=True)
    wrapper = PostGraspEnv(lowdim, a.shrink)
    env = MimicGenFrameStack(wrapper, int(train_cfg["algo"]["frame_stack"]))
    z = np.load(os.path.join(PG.RUNS, "states", f"{a.split}.npz"))
    summary_path = os.path.join(out_dir, "summary.json")
    summary = json.load(open(summary_path)) if os.path.exists(summary_path) else {}
    for i in range(a.n):
        seed = int(z["seed"][i])
        path = os.path.join(out_dir, f"rollout_{seed}.npz")
        if os.path.exists(path):
            continue
        torch.manual_seed(10000 + i)
        np.random.seed(10000 + i)
        t0 = time.time()
        obs, _ = env.reset(init_state=(seed, z["state"][i]))
        log = PG.Log(wrapper.env, a.shrink)
        log()
        model.reset()
        first, actions, steps, lost = None, [], 0, 0
        for steps in range(1, a.horizon + 1):
            for k in obs.keys():
                obs[k] = obs[k][np.newaxis, :]
            action = model.get_action(obs, 0).squeeze()
            obs, _, _, _, _ = env.step(action)
            actions.append(action)
            if log():
                first = steps
                break
            lost = 0 if log.rec["grasp"][-1] else lost + 1
            if lost >= 20:
                break
        arr = log.arrays()
        s = dict(seed=seed, i=i, through=first is not None, through_step=first if first else -1,
                 lax=bool(arr["lax"].any()), n_steps=steps, dropped=lost >= 20, sec=time.time() - t0)
        np.savez_compressed(path, summary=json.dumps(s), actions=np.asarray(actions, np.float32), **arr)
        summary[str(seed)] = s
        json.dump(summary, open(summary_path, "w"))
        print(f"rollout {i} seed {seed}: through={s['through']} steps={steps} {s['sec']:.1f}s | running "
              f"{sum(v['through'] for v in summary.values())}/{len(summary)}", flush=True)
    print("EVAL_DONE", sum(v["through"] for v in summary.values()), "/", len(summary), flush=True)


if __name__ == "__main__":
    main()
