"""E15: SAM2Act (released RLBench-18 checkpoint) under local point-cloud coarsening.

Modes
- closed: closed-loop eval, one condition (as the official eval.py: reset to the
  test demo, act on keyframes through the planner, 25 steps max).
- tf:     teacher-forced replay. At every demo keyframe state, query the policy
  under ALL conditions on the same observation, log the predicted next keypose
  vs the demo keypose, then execute the demo keypose. Same states for all
  conditions, so planner variance does not enter the comparison.

Run from WSL (see README.md). Writes runs/E15_sam2act_local_coarsening/<tag>/.
"""
import argparse
import json
import os
import random
import sys
import time
import types

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
SAM = os.path.join(ROOT, "third_party", "sam2act", "sam2act")

import torch.utils.tensorboard  # noqa: F401  (resolve tensorboard's own TF stub before ours)

# eval.py imports tensorflow only for a TensorBoard summary reader we never use.
_tf = types.ModuleType("tensorflow")
for _n in ["tensorflow.python", "tensorflow.python.summary", "tensorflow.python.summary.summary_iterator"]:
    sys.modules[_n] = types.ModuleType(_n)
sys.modules["tensorflow.python.summary.summary_iterator"].summary_iterator = None
sys.modules["tensorflow"] = _tf
# pytorch3d.transforms is used only by training-time SE(3) augmentation; not needed to act.
_p3d = types.ModuleType("pytorch3d")
_p3d.transforms = types.ModuleType("pytorch3d.transforms")
sys.modules["pytorch3d"], sys.modules["pytorch3d.transforms"] = _p3d, _p3d.transforms
import importlib.machinery as _im
for _n in ["tensorflow", "tensorflow.python", "tensorflow.python.summary",
           "tensorflow.python.summary.summary_iterator", "pytorch3d", "pytorch3d.transforms"]:
    sys.modules[_n].__spec__ = _im.ModuleSpec(_n, None)

import numpy as np
import torch

sys.path.insert(0, HERE)
os.chdir(SAM)
sys.path.append(SAM)  # point_renderer imports "mvt.utils" relative to the sam2act package dir

import sam2act.mvt.mvt_sam2 as mvt_sam2
import sam2act.utils.rvt_utils as rvt_utils
from sam2act import eval as sam_eval
for _n in [n for n in sys.modules if n == "tensorflow" or n.startswith("tensorflow.")]:
    del sys.modules[_n]  # the stub must not be visible to einops etc.
from sam2act.libs.peract.helpers import utils as peract_helpers
from sam2act.libs.peract.helpers.demo_loading_utils import keypoint_discovery
from rlbench.action_modes.action_mode import MoveArmThenGripper
from rlbench.action_modes.gripper_action_modes import Discrete
from rlbench.backend.utils import task_file_to_task_class
from yarr.agents.agent import ActResult

import intervene
import regions

# The SAM2 init checkpoint is overwritten by model_89.pth (strict load checked below).
_orig_build = mvt_sam2.build_sam2_custom_select
mvt_sam2.build_sam2_custom_select = lambda cfg, ckpt=None, **kw: _orig_build(cfg, None, **kw)


def seed_all(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


def quat_angle_deg(q1, q2):
    q1 = np.asarray(q1) / np.linalg.norm(q1)
    q2 = np.asarray(q2) / np.linalg.norm(q2)
    d = min(1.0, abs(float(np.dot(q1, q2))))
    return float(np.degrees(2 * np.arccos(d)))


def gt_keypose_actions(demo):
    kps = keypoint_discovery(demo)
    acts = []
    for kp in kps:
        o = demo[kp]
        q = np.asarray(o.gripper_pose[3:]) / np.linalg.norm(o.gripper_pose[3:])
        if q[-1] < 0:
            q = -q
        coll = int(demo[max(0, kp - 1)].ignore_collisions)
        acts.append(np.concatenate([o.gripper_pose[:3], q, [float(o.gripper_open)], [coll]]))
    return kps, acts


def prep(obs):
    out = {}
    for k, v in obs.items():
        v = np.array(v)
        if v.dtype == np.float64:
            v = v.astype(np.float32)
        out[k] = torch.tensor(np.array([[v]]), device=DEVICE)
    return out


def query(agent, obs, cond, crit, ctrl, big, keep=False):
    intervene.STATE.update(cond=cond, crit=crit, ctrl=ctrl, ctrlbig=big, keep=keep)
    agent._network.mvt1.reset_memory_bank()
    agent._network.mvt2.reset_memory_bank()
    a = agent.act(0, prep(obs), deterministic=True).action
    return np.asarray(a, dtype=np.float64), dict(intervene.STATE["log"])


def box_list(boxes):
    return [[np.asarray(R).tolist(), np.asarray(t).tolist(), np.asarray(h).tolist()] for R, t, h in boxes]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="insert_onto_square_peg")
    ap.add_argument("--mode", choices=["closed", "tf"], default="closed")
    ap.add_argument("--conds", default="none", help="comma list; closed mode uses each in turn per episode block")
    ap.add_argument("--episodes", default="0-24")
    ap.add_argument("--rep", type=int, default=0, help="repeat index (seed offset)")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--save-clouds", type=int, default=1, help="episodes for which to save example clouds")
    args = ap.parse_args()

    a, b = args.episodes.split("-")
    episodes = list(range(int(a), int(b) + 1))
    conds = args.conds.split(",")
    out_dir = os.path.join(ROOT, "runs", "E15_sam2act_local_coarsening", args.tag)
    os.makedirs(out_dir, exist_ok=True)

    model_path = os.path.join(SAM, "runs", "sam2act_rlbench", "model_89.pth")
    agent = sam_eval.load_agent(model_path=model_path, eval_log_dir=out_dir, device=0)
    sd = torch.load(model_path, map_location="cpu")["model_state"]
    agent._network.load_state_dict(sd, strict=True)  # raises unless every weight comes from the checkpoint
    del sd
    agent.eval()
    agent.load_clip()
    intervene.install(rvt_utils)

    obs_config = peract_helpers.create_obs_config(sam_eval.CAMERAS, [sam_eval.IMAGE_SIZE] * 2, method_name="",
                                                  use_mask_from_replay=False)
    action_mode = MoveArmThenGripper(sam_eval.EndEffectorPoseViaPlanning(), Discrete())
    env = sam_eval.CustomMultiTaskRLBenchEnv(
        task_classes=[task_file_to_task_class(args.task)], observation_config=obs_config,
        action_mode=action_mode, dataset_root=os.path.join(SAM, "data", "test"), episode_length=25,
        headless=True, swap_task_every=10 ** 6, include_lang_goal_in_obs=True, time_in_state=True,
        record_every_n=-1)
    env.eval = True
    env.launch()

    # keep the loaded demo (reset_to_demo discards it)
    task_env = env._task
    _orig_get = task_env.get_demos

    def get_demos(*a, **k):
        d = _orig_get(*a, **k)
        env._e15_demo = d[0]
        return d

    task_env.get_demos = get_demos

    fout = open(os.path.join(out_dir, "episodes.jsonl"), "a")
    with open(os.path.join(out_dir, "args.json"), "w") as f:
        json.dump(vars(args), f, indent=1)

    run_conds = conds if args.mode == "closed" else [None]
    for cond in run_conds:
        for ep in episodes:
            seed_all(1000 * args.rep + ep)
            t0 = time.time()
            obs = env.reset_to_demo(ep)
            demo = env._e15_demo
            reg = regions.make(args.task, demo.variation_number)
            kps, gt = gt_keypose_actions(demo)
            agent.reset()
            rec = {"task": args.task, "ep": ep, "rep": args.rep, "mode": args.mode, "cond": cond,
                   "variation": int(demo.variation_number), "lang": env._lang_goal,
                   "gt_keyposes": [g.tolist() for g in gt], "steps": []}
            crit0, ctrl0, _ = reg.boxes()
            rec["crit_boxes0"], rec["ctrl_boxes0"] = box_list(crit0), box_list(ctrl0)
            success, err = False, None
            n_steps = 25 if args.mode == "closed" else len(gt)
            for step in range(n_steps):
                crit, ctrl, big = reg.boxes()
                srec = {"step": step, "sim": reg.state()}
                keep = ep in episodes[: args.save_clouds] and step <= 3
                if args.mode == "closed":
                    act, info = query(agent, obs, cond, crit, ctrl, big, keep=keep)
                    srec.update(pred=act.tolist(), info=info)
                    if keep:
                        np.savez_compressed(os.path.join(out_dir, f"cloud_ep{ep}_s{step}_{cond}.npz"),
                                            pc=intervene.STATE["kept"][0], rgb=intervene.STATE["kept"][1])
                    if step < len(gt):
                        srec["err_mm"] = 1000 * float(np.linalg.norm(act[:3] - gt[step][:3]))
                        srec["err_deg"] = quat_angle_deg(act[3:7], gt[step][3:7])
                    exec_act = act
                else:
                    srec["preds"] = {}
                    for c in conds:
                        act, info = query(agent, obs, c, crit, ctrl, big, keep=keep)
                        if keep:
                            np.savez_compressed(os.path.join(out_dir, f"cloud_ep{ep}_s{step}_{c}.npz"),
                                                pc=intervene.STATE["kept"][0], rgb=intervene.STATE["kept"][1])
                        srec["preds"][c] = {
                            "pred": act.tolist(), "info": info,
                            "err_mm": 1000 * float(np.linalg.norm(act[:3] - gt[step][:3])),
                            "err_deg": quat_angle_deg(act[3:7], gt[step][3:7]),
                            "grip_ok": bool(round(act[7]) == round(gt[step][7])),
                        }
                    exec_act = gt[step]
                tr = env.step(ActResult(exec_act))
                srec["reward"] = float(tr.reward)
                srec["terminal"] = bool(tr.terminal)
                rec["steps"].append(srec)
                obs = tr.observation
                if tr.reward > 0:
                    success = True
                if tr.terminal:
                    break
            if getattr(env, "_last_exception", None) is not None:
                err = type(env._last_exception).__name__
                env._last_exception = None
            rec.update(success=success, n_steps=len(rec["steps"]), error=err, final_sim=reg.state(),
                       wall_s=time.time() - t0)
            fout.write(json.dumps(rec) + "\n")
            fout.flush()
            print(f"[E15] {args.mode} cond={cond} ep={ep} success={success} steps={len(rec['steps'])} "
                  f"err={err} wall={rec['wall_s']:.1f}s", flush=True)
    env.shutdown()


DEVICE = "cuda:0"
if __name__ == "__main__":
    main()
