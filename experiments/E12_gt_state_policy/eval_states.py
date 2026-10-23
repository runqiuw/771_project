"""E12: roll out the GT-state DP policy on Threading D1 with E11's evaluation protocol and per-step
state log, without any camera rendering.

Same as experiments/E11_baseline_training/eval_states.py (init states threading_d1.init, rollout i
uses init state i and seed cfg.seed + i, horizon = task.horizon = 300, stop at the first
info['success'], EMA weights loaded before eval(), same Recorder), except the environment:
LowdimWrapper builds Threading_D1 with use_camera_obs=False / no offscreen renderer and returns only
the policy's low-dim keys plus hand_mat / hand_mat_inv. `object` is robosuite's concatenated `object-state`, the vector the
processed hdf5 stores as obs/object (checked against demo 0 at startup, see check_object_obs).
The episode mechanics follow MimicGenWrapper (adapt3r/envs/mimicgen/wrappers.py): reset(), set the
flattened init state, forward, 5 zero-action steps; step() reports info['success'] =
env._check_success().

Run (WSL; hydra overrides as evaluate.py): see eval.sh
"""
import json
import os
import sys
import time

import gymnasium
import h5py
import hydra
import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

PROJ = "/mnt/d/scripts/771 project"
sys.path.insert(0, f"{PROJ}/src")
sys.path.insert(0, f"{PROJ}/third_party/Adapt3R")
sys.path.insert(0, f"{PROJ}/experiments/E12_gt_state_policy")      # lowdim_encoder
import importlib.util  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "e11_eval_states", f"{PROJ}/experiments/E11_baseline_training/eval_states.py")
_e11 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_e11)
Recorder = _e11.Recorder                                               # E11's per-step state log

import adapt3r.utils.utils as utils  # noqa: E402
from adapt3r.utils.geometry import posRotMat2Mat, quat2mat  # noqa: E402
from adapt3r.envs.mimicgen.wrappers import MimicGenFrameStack  # noqa: E402
from robosuite import load_controller_config  # noqa: E402
from mimicgen.envs.robosuite.threading import Threading_D1  # noqa: E402

OmegaConf.register_new_resolver("eval", eval, replace=True)
RAW_KEY = {"object": "object-state"}


class LowdimWrapper(gymnasium.Env):
    def __init__(self, lowdim, abs_action=False):
        cc = load_controller_config(default_controller="OSC_POSE")
        cc["control_delta"] = not abs_action
        assert not abs_action
        self.env = Threading_D1(robots="Panda", gripper_types="PandaGripper", controller_configs=cc,
                                has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False)
        self.keys = dict(lowdim)
        space = {k: gymnasium.spaces.Box(-np.inf, np.inf, shape=(d,), dtype=np.float32) for k, d in self.keys.items()}
        for k in ("hand_mat", "hand_mat_inv"):
            space[k] = gymnasium.spaces.Box(-np.inf, np.inf, shape=(4, 4), dtype=np.float32)
        self.observation_space = gymnasium.spaces.Dict(space)
        self.action_space = gymnasium.spaces.Box(low=-1, high=1, shape=(7,), dtype=np.float32)

    def make_obs(self, raw):
        obs = {k: np.asarray(raw[RAW_KEY.get(k, k)], np.float32) for k in self.keys}
        # hand_mat / hand_mat_inv as MimicGenWrapper.make_obs (postprocess_actions reads hand_mat)
        eef = self.env.sim.data.body("gripper0_eef")
        hand_mat = posRotMat2Mat(eef.xpos, quat2mat(eef.xquat))
        obs["hand_mat"] = hand_mat.astype(np.float32)
        obs["hand_mat_inv"] = np.linalg.inv(hand_mat).astype(np.float32)
        return obs

    def reset(self, init_state=None, **kwargs):
        self.env.reset()
        if init_state is not None:
            self.env.sim.set_state_from_flattened(init_state)
            self.env.sim.forward()
        for _ in range(5):
            raw, _, _, _ = self.env.step(np.zeros(7))
        return self.make_obs(raw), {}

    def step(self, action):
        raw, reward, truncated, info = self.env.step(action)
        info["success"] = self.env._check_success()
        return self.make_obs(raw), reward, info["success"], truncated, info


def check_object_obs(wrapper, data_prefix, subfolder):
    """obs/object of demo 0, frame 0 vs the env's object-state after setting the same sim state."""
    with h5py.File(os.path.join(data_prefix, "mimicgen", subfolder, "threading_d1.hdf5"), "r") as f:
        st, ob = f["data/demo_0/states"][0], f["data/demo_0/obs/object"][0]
    env = wrapper.env
    env.reset()
    env.sim.set_state_from_flattened(st)
    env.sim.forward()
    got = env._get_observations(force_update=True)["object-state"]
    err = float(np.max(np.abs(got - ob)))
    print("object-state vs hdf5 obs/object (demo 0, frame 0): max abs diff", err, flush=True)
    return err


@hydra.main(config_path=f"{PROJ}/third_party/Adapt3R/config", config_name="evaluate", version_base=None)
def main(cfg):
    out_dir = cfg.e12_out
    n_roll = int(cfg.rollout.rollouts_per_env)
    os.makedirs(out_dir, exist_ok=True)
    OmegaConf.resolve(cfg)
    state_dict = utils.load_checkpoint(cfg.checkpoint_path)
    train_cfg = state_dict["config"]
    policy_cfg = train_cfg["algo"]["policy"]
    model = instantiate(policy_cfg)
    model.to(cfg.device)
    model.load_state_dict(state_dict["model"])     # load first, then eval(): trained EMA (see E11)
    model.eval()
    model.normalizer.fit(state_dict["norm_stats"])
    lowdim = train_cfg["task"]["shape_meta"]["observation"]["lowdim"]
    print("policy lowdim keys:", dict(lowdim), flush=True)
    wrapper = LowdimWrapper(lowdim, abs_action=policy_cfg["abs_action"])
    check_object_obs(wrapper, cfg.data_prefix, train_cfg["task"]["data_subfolder"])
    runner = instantiate(cfg.task.env_runner, env_factory={"abs_action": False})
    init_states = runner.get_init_states(env_name="threading_d1")
    print("init states available:", len(init_states), "horizon", runner.max_episode_length, flush=True)
    summary_path = os.path.join(out_dir, "summary.json")
    summary = json.load(open(summary_path)) if os.path.exists(summary_path) else {}
    for i in range(n_roll):
        path = os.path.join(out_dir, f"rollout_{i:03d}.npz")
        if os.path.exists(path):
            continue
        torch.manual_seed(cfg.seed + i)
        np.random.seed(cfg.seed + i)
        t0 = time.time()
        env = MimicGenFrameStack(wrapper, runner.frame_stack)
        obs, _ = env.reset(init_state=init_states[i])
        renv = wrapper.env
        rec = Recorder(renv)
        rec()
        model.reset()
        success, actions, steps = False, [], 0
        for steps in range(1, runner.max_episode_length + 1):
            for k in obs.keys():
                obs[k] = obs[k][np.newaxis, :]
            action = model.get_action(obs, 0).squeeze()
            obs, reward, terminated, truncated, info = env.step(action)
            rec()
            actions.append(action)
            success = success or bool(info["success"])
            if success or terminated or truncated:
                break
        arr = rec.arrays()
        np.savez_compressed(path, actions=np.asarray(actions, np.float32), success=success,
                            n_steps=steps, **arr)
        summary[str(i)] = dict(success=success, n_steps=steps, sec=time.time() - t0)
        json.dump(summary, open(summary_path, "w"))
        print(f"rollout {i}: success={success} steps={steps} {time.time() - t0:.1f}s | "
              f"running {sum(v['success'] for v in summary.values())}/{len(summary)}", flush=True)
    print("EVAL_DONE", sum(v["success"] for v in summary.values()), "/", len(summary), flush=True)


if __name__ == "__main__":
    main()
