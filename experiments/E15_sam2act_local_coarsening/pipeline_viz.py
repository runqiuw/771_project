"""Visualize SAM2Act's perception pipeline along one closed-loop rollout.

For every keyframe the policy acts on, capture:
  1. the four raw RLBench camera images (128 x 128 RGB) it receives,
  2. the fused world-frame point cloud after the E15 intervention (what is rendered),
  3. the three stage-1 virtual orthographic views it renders from that cloud (RGB channels),
     with the predicted translation heatmap overlaid,
  4. the three stage-2 views (cloud re-centred on the stage-1 estimate, zoom x4) + heatmap.
Writes one npz per keyframe and composes an mp4 per condition, plus a side-by-side mp4.

usage (WSL env): python pipeline_viz.py --ep 1 --conds none,coarse20 --tag pipeline
outputs: runs/E15_sam2act_local_coarsening/<tag>/
"""
import argparse
import json
import os
import time

import run_e15 as R  # same paths, stubs and imports as the main runner

import cv2
import imageio
import numpy as np
import torch

CAP = {}


def capture_forward(net):
    """Keep the network's last output (heatmaps) next to the renders it stores in mvt1/mvt2.img."""
    orig = net.forward

    def fwd(*a, **k):
        out = orig(*a, **k)
        CAP["trans1"] = out["trans"].detach().float().cpu()
        CAP["trans2"] = out["mvt2"]["trans"].detach().float().cpu()
        return out

    net.forward = fwd


def views(mvt_img, trans):
    """(1, 3 views, C, H, W) render + (1, 3*H*W) heatmap logits -> list of (rgb uint8, depth, heat) per view."""
    img = mvt_img[0].float().cpu().numpy()
    nv, c, h, w = img.shape
    heat = torch.softmax(trans.view(nv, h * w), dim=1).view(nv, h, w).numpy()
    res = []
    for v in range(nv):
        rgb = np.clip(img[v, 0:3].transpose(1, 2, 0), 0, 1)
        dep = img[v, 3] if c > 3 else None
        res.append(((rgb * 255).astype(np.uint8), dep, heat[v]))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="insert_onto_square_peg")
    ap.add_argument("--ep", type=int, default=1)
    ap.add_argument("--conds", default="none,coarse20")
    ap.add_argument("--rep", type=int, default=2)
    ap.add_argument("--max-steps", type=int, default=8)
    ap.add_argument("--tag", default="pipeline")
    args = ap.parse_args()
    out_dir = os.path.join(R.ROOT, "runs", "E15_sam2act_local_coarsening", args.tag)
    os.makedirs(out_dir, exist_ok=True)

    model_path = os.path.join(R.SAM, "runs", "sam2act_rlbench", "model_89.pth")
    agent = R.sam_eval.load_agent(model_path=model_path, eval_log_dir=out_dir, device=0)
    agent._network.load_state_dict(torch.load(model_path, map_location="cpu")["model_state"], strict=True)
    agent.eval()
    agent.load_clip()
    R.intervene.install(R.rvt_utils)
    capture_forward(agent._network)

    from record_cases import make_env
    env = make_env(args.task)
    task_env = env._task
    orig_get = task_env.get_demos

    def get_demos(*a, **k):
        d = orig_get(*a, **k)
        env._e15_demo = d[0]
        return d

    task_env.get_demos = get_demos
    net = agent._network
    summary = []
    for cond in args.conds.split(","):
        R.seed_all(1000 * args.rep + args.ep)
        obs = env.reset_to_demo(args.ep)
        demo = env._e15_demo
        reg = R.regions.make(args.task, demo.variation_number)
        agent.reset()
        success, t0 = False, time.time()
        cdir = os.path.join(out_dir, cond)
        os.makedirs(cdir, exist_ok=True)
        for step in range(args.max_steps):
            crit, ctrl, big = reg.boxes()
            sim = reg.state()
            raw = {k[:-4]: np.asarray(obs[k]) for k in obs if k.endswith("_rgb")}
            act, info = R.query(agent, obs, cond, crit, ctrl, big, keep=True)
            pc, rgb = R.intervene.STATE["kept"]
            v1 = views(net.mvt1.img, CAP["trans1"])
            v2 = views(net.mvt2.img, CAP["trans2"])
            np.savez_compressed(
                os.path.join(cdir, f"kf{step}.npz"),
                **{f"raw_{k}": v for k, v in raw.items()},
                pc=pc.astype(np.float32), pc_rgb=(np.clip(rgb, 0, 1) * 255).astype(np.uint8),
                s1_rgb=np.stack([x[0] for x in v1]), s1_dep=np.stack([x[1] for x in v1]), s1_heat=np.stack([x[2] for x in v1]).astype(np.float16),
                s2_rgb=np.stack([x[0] for x in v2]), s2_dep=np.stack([x[1] for x in v2]), s2_heat=np.stack([x[2] for x in v2]).astype(np.float16),
                act=act, crit_boxes=np.array([np.concatenate([np.ravel(b[0]), b[1], b[2]]) for b in crit]),
                ring=np.asarray(sim["ring_pos"]), pillar=np.asarray(sim["pillar_pos"]))
            tr = env.step(R.ActResult(act))
            obs = tr.observation
            print(f"[PIPE] {cond} kf{step} pts={pc.shape[0]} crit {info['n_crit']}->{info['n_after']} "
                  f"pred={np.round(act[:3], 3).tolist()} grip={int(round(act[7]))} reward={tr.reward}", flush=True)
            if tr.reward > 0:
                success = True
            if tr.terminal:
                break
        rec = {"cond": cond, "ep": args.ep, "success": success, "n_kf": step + 1, "lang": env._lang_goal,
               "wall_s": time.time() - t0}
        summary.append(rec)
        print("[PIPE]", json.dumps(rec), flush=True)
    json.dump(summary, open(os.path.join(out_dir, "summary.json"), "w"), indent=1)
    env.shutdown()


if __name__ == "__main__":
    main()
