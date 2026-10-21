"""E11: roll out a trained Adapt3R-repo policy on Threading D1 and log per-step simulator state.

Same model loading / env construction / init states / episode loop as Adapt3R's
scripts/evaluate.py + adapt3r/envs/mimicgen/runner.py (run_episode, runner.py:230-298), with a
per-step dump of the geometry used by the E09 entry-plane metric (lodsampling.entry_plane).

Per rollout -> <out>/rollout_XXX.npz:
  tip, axis, side, center, R, part_center   threading_state(sim) (src/lodsampling/entry_plane.py)
  grip_pos, grip_mat, open                  as E09 extract.py
  contact      needle/handle vs tripod_obj_ring_* contact this step (E09 definition)
  contact_any  needle vs any non-robot, non-table, non-needle geom
  grasp        robosuite _check_grasp(gripper, needle) (both finger pads touch the needle)
  states       sim.get_state().flatten() (for later replay)
  actions, success, n_steps
Frame 0 is the state after env.reset() (incl. its 5 dummy steps); frame k after policy step k.

Run (WSL; hydra overrides as evaluate.py):  see eval.sh
"""
import json
import os
import sys
import time

import hydra
import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

PROJ = "/mnt/d/scripts/771 project"
sys.path.insert(0, f"{PROJ}/src")
sys.path.insert(0, f"{PROJ}/third_party/Adapt3R")
from lodsampling.entry_plane import threading_state  # noqa: E402

import adapt3r.utils.utils as utils  # noqa: E402
from adapt3r.envs.mimicgen.wrappers import MimicGenFrameStack  # noqa: E402

OmegaConf.register_new_resolver("eval", eval, replace=True)


class Recorder:
    def __init__(self, renv):
        self.renv = renv
        sim = renv.sim
        m = sim.model
        names = [m.geom_id2name(g) or "" for g in range(m.ngeom)]
        self.part = {g for g, n in enumerate(names) if n in ("needle_obj_needle", "needle_obj_handle")}
        self.target = {g for g, n in enumerate(names) if n.startswith("tripod_obj_ring_")}
        self.robot = {g for g in range(m.ngeom)
                      if (m.body_id2name(m.geom_bodyid[g]) or "").startswith(("robot0_", "gripper0_", "mount0_"))}
        self.table = {g for g, n in enumerate(names) if n.startswith("table")}
        self.fj = [m.jnt_qposadr[m.joint_name2id(n)] for n in m.joint_names if n.startswith("gripper0_finger_joint")]
        self.gs = m.site_name2id("gripper0_grip_site")
        self.rec = {k: [] for k in ("tip", "axis", "side", "center", "R", "part_center", "grip_pos",
                                    "grip_mat", "open", "contact", "contact_any", "grasp", "states")}

    def __call__(self):
        sim, d = self.renv.sim, self.renv.sim.data
        S = threading_state(sim)
        for k in ("tip", "axis", "side", "center", "R", "part_center"):
            self.rec[k].append(S[k])
        self.rec["grip_pos"].append(d.site_xpos[self.gs].copy())
        self.rec["grip_mat"].append(d.site_xmat[self.gs].reshape(3, 3).copy())
        self.rec["open"].append(sum(abs(d.qpos[a]) for a in self.fj))
        c1 = c2 = False
        for i in range(d.ncon):
            c = d.contact[i]
            g1, g2 = c.geom1, c.geom2
            if (g1 in self.part and g2 in self.target) or (g2 in self.part and g1 in self.target):
                c1 = True
            o = g2 if g1 in self.part else g1 if g2 in self.part else None
            if o is not None and o not in self.robot and o not in self.table and o not in self.part:
                c2 = True
        self.rec["contact"].append(c1)
        self.rec["contact_any"].append(c2)
        self.rec["grasp"].append(bool(self.renv._check_grasp(gripper=self.renv.robots[0].gripper,
                                                             object_geoms=self.renv.needle)))
        self.rec["states"].append(sim.get_state().flatten())

    def arrays(self):
        out = {}
        for k, v in self.rec.items():
            out[k] = np.asarray(v, bool if k in ("contact", "contact_any", "grasp")
                                else np.float64 if k == "states" else np.float32)
        return out


@hydra.main(config_path=f"{PROJ}/third_party/Adapt3R/config", config_name="evaluate", version_base=None)
def main(cfg):
    out_dir = cfg.e11_out
    n_roll = int(cfg.rollout.rollouts_per_env)
    os.makedirs(out_dir, exist_ok=True)
    OmegaConf.resolve(cfg)
    state_dict = utils.load_checkpoint(cfg.checkpoint_path)
    policy_cfg = state_dict["config"]["algo"]["policy"]
    abs_action = policy_cfg["abs_action"]
    model = instantiate(policy_cfg)
    model.to(cfg.device)
    # NB: Adapt3R's scripts/evaluate.py:59-62 calls model.eval() BEFORE load_state_dict. eval()
    # (diffusion_policy.py:55-69) copies the EMA shadow weights into the networks only on the
    # train->eval switch, so in that order the random-init EMA is copied, then overwritten by the
    # raw trained weights, and the trained EMA is never used. Here: load first, then eval(), so the
    # policy runs with the trained EMA weights as the class intends. --raw keeps the repo's order.
    if cfg.get("e11_raw", False):
        model.eval()
        model.load_state_dict(state_dict["model"])
    else:
        model.load_state_dict(state_dict["model"])
        model.eval()
    print("using EMA weights:", not cfg.get("e11_raw", False), flush=True)
    model.normalizer.fit(state_dict["norm_stats"])
    runner = instantiate(cfg.task.env_runner, env_factory={"abs_action": abs_action})
    init_states = runner.get_init_states(env_name="threading_d1")
    print("init states available:", len(init_states), flush=True)
    summary_path = os.path.join(out_dir, "summary.json")
    summary = json.load(open(summary_path)) if os.path.exists(summary_path) else {}
    for i in range(n_roll):
        path = os.path.join(out_dir, f"rollout_{i:03d}.npz")
        if os.path.exists(path):
            continue
        torch.manual_seed(cfg.seed + i)
        np.random.seed(cfg.seed + i)
        t0 = time.time()
        env = MimicGenFrameStack(runner.env_factory(env_name="threading_d1"), runner.frame_stack)
        obs, _ = env.reset(init_state=init_states[i])
        renv = env.env.env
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
        try:
            renv.close()
        except Exception as e:  # noqa: BLE001
            print("close failed:", e)
        print(f"rollout {i}: success={success} steps={steps} {time.time() - t0:.1f}s | "
              f"running {sum(v['success'] for v in summary.values())}/{len(summary)}", flush=True)
    print("EVAL_DONE", sum(v["success"] for v in summary.values()), "/", len(summary), flush=True)


if __name__ == "__main__":
    main()
