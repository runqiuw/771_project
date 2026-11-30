"""Re-run a few insert-peg episodes closed-loop and record videos (the main runs saved none).

Two extra cameras: a wide view (the RLBench cinematic placeholder pose) and a top-down
close-up above the ring's start and the target pillar, so the ring's yaw relative to the
pillar is visible. Frames are captured every --every simulation steps. The closed loop is
not seeded inside the planner, so a re-run can end differently from the logged run; each
video is labelled with its own outcome and the run's own log is written next to it.

usage (WSL env): python record_cases.py --cases 2:none,2:coarse20 --tag videos
writes runs/E15_sam2act_local_coarsening/<tag>/<task>_ep<N>_<cond>.mp4 + episodes.jsonl
"""
import argparse
import json
import os
import time

import run_e15 as R  # sets up paths, stubs and imports exactly like the main runner

import cv2
import imageio
import numpy as np
import torch
from pyrep.const import RenderMode
from pyrep.objects.dummy import Dummy
from pyrep.objects.vision_sensor import VisionSensor
from scipy.spatial.transform import Rotation

WIDE = (480, 270)
TOP = 270


def make_env(task):
    obs_config = R.peract_helpers.create_obs_config(R.sam_eval.CAMERAS, [R.sam_eval.IMAGE_SIZE] * 2, method_name="",
                                                    use_mask_from_replay=False)
    action_mode = R.MoveArmThenGripper(R.sam_eval.EndEffectorPoseViaPlanning(), R.Discrete())
    env = R.sam_eval.CustomMultiTaskRLBenchEnv(
        task_classes=[R.task_file_to_task_class(task)], observation_config=obs_config,
        action_mode=action_mode, dataset_root=os.path.join(R.SAM, "data", "test"), episode_length=25,
        headless=True, swap_task_every=10 ** 6, include_lang_goal_in_obs=True, time_in_state=True,
        record_every_n=-1)
    env.eval = True
    env.launch()
    return env


def cam(res, pose=None, view_angle=60.0):
    c = VisionSensor.create(list(res), explicit_handling=True, view_angle=view_angle)
    c.set_render_mode(RenderMode.OPENGL)
    if pose is not None:
        c.set_pose(pose)
    return c


def look_at(c, eye, target):
    """Point a vision sensor (looks along its +z, image up = +y) from eye at target."""
    z = np.asarray(target, float) - np.asarray(eye, float)
    z /= np.linalg.norm(z)
    x = np.cross([0, 0, 1.0], z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    c.set_position(list(eye))
    c.set_quaternion(list(Rotation.from_matrix(np.stack([x, y, z], 1)).as_quat()))


def grab(c):
    c.handle_explicitly()
    return (c.capture_rgb() * 255).astype(np.uint8)


def label(img, lines):
    img = img.copy()
    for i, t in enumerate(lines):
        cv2.putText(img, t, (8, 20 + 20 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, t, (8, 20 + 20 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def yaw_ring_vs_pillar(ring_q, pillar_q):
    y = (Rotation.from_quat(ring_q) * Rotation.from_quat(pillar_q).inv()).as_euler("xyz", degrees=True)[2] % 90
    return float(min(y, 90 - y))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="insert_onto_square_peg")
    ap.add_argument("--cases", required=True, help="comma list of ep:cond")
    ap.add_argument("--tag", default="videos")
    ap.add_argument("--rep", type=int, default=2)
    ap.add_argument("--max-steps", type=int, default=8)
    ap.add_argument("--every", type=int, default=2)
    args = ap.parse_args()
    out_dir = os.path.join(R.ROOT, "runs", "E15_sam2act_local_coarsening", args.tag)
    os.makedirs(out_dir, exist_ok=True)

    model_path = os.path.join(R.SAM, "runs", "sam2act_rlbench", "model_89.pth")
    agent = R.sam_eval.load_agent(model_path=model_path, eval_log_dir=out_dir, device=0)
    agent._network.load_state_dict(torch.load(model_path, map_location="cpu")["model_state"], strict=True)
    agent.eval()
    agent.load_clip()
    R.intervene.install(R.rvt_utils)
    env = make_env(args.task)
    task_env = env._task
    orig_get = task_env.get_demos

    def get_demos(*a, **k):
        d = orig_get(*a, **k)
        env._e15_demo = d[0]
        return d

    task_env.get_demos = get_demos

    wide = cam(WIDE, Dummy("cam_cinematic_placeholder").get_pose())
    # close-up placed outside SCENE_BOUNDS, so it can never enter the policy's cropped cloud
    top = cam((TOP, TOP), view_angle=14.0)
    rec = {"on": False, "n": 0, "frames": [], "hdr": []}

    def cb():
        if not rec["on"]:
            return
        rec["n"] += 1
        if rec["n"] % args.every:
            return
        f = np.concatenate([grab(wide), cv2.resize(grab(top), (TOP, TOP))], 1)
        rec["frames"].append(label(f, rec["hdr"]))

    env.register_callback(cb)
    fout = open(os.path.join(out_dir, "episodes.jsonl"), "a")
    for case in args.cases.split(","):
        ep, cond = case.split(":")
        ep = int(ep)
        R.seed_all(1000 * args.rep + ep)
        t0 = time.time()
        obs = env.reset_to_demo(ep)
        demo = env._e15_demo
        reg = R.regions.make(args.task, demo.variation_number)
        st = reg.state()
        # close-up: side view (~30 deg elevation) of the target pillar top, from the side away from the robot
        tgt = np.asarray(st["pillar_pos"]) + [0, 0, 0.06]
        look_at(top, tgt + [0.8, 0.35, 0.5], tgt)  # x > 0.7 m: outside SCENE_BOUNDS
        agent.reset()
        steps, success = [], False
        rec.update(on=True, n=0, frames=[])
        for step in range(args.max_steps):
            crit, ctrl, big = reg.boxes()
            s = reg.state()
            act, info = R.query(agent, obs, cond, crit, ctrl, big)
            rec["hdr"] = [f"ep {ep} | {cond} | keyframe {step}", f"grip {'open' if round(act[7]) else 'close'}"]
            tr = env.step(R.ActResult(act))
            steps.append({"step": step, "sim": s, "pred": act.tolist(), "info": info, "reward": float(tr.reward)})
            obs = tr.observation
            if tr.reward > 0:
                success = True
            if tr.terminal:
                break
        rec["on"] = False
        final = reg.state()
        y = yaw_ring_vs_pillar(final["ring_quat"], final["pillar_quat"])
        verdict = "SUCCESS" if success else "FAIL"
        last = rec["frames"][-1] if rec["frames"] else np.zeros((TOP, WIDE[0] + TOP, 3), np.uint8)
        end = label(last, [f"ep {ep} | {cond} | {verdict}", f"final ring-pillar yaw {y:.0f} deg"])
        frames = rec["frames"] + [end] * 30
        name = f"peg_ep{ep}_{cond}.mp4"
        imageio.mimwrite(os.path.join(out_dir, name), frames, fps=30, codec="libx264", quality=6,
                         macro_block_size=2, pixelformat="yuv420p")
        r = {"task": args.task, "ep": ep, "cond": cond, "rep": args.rep, "mode": "closed", "video": name,
             "success": success, "n_steps": len(steps), "final_sim": final, "final_yaw_deg": y,
             "variation": int(demo.variation_number), "lang": env._lang_goal, "steps": steps,
             "wall_s": time.time() - t0}
        fout.write(json.dumps(r) + "\n")
        fout.flush()
        print(f"[REC] ep={ep} cond={cond} success={success} steps={len(steps)} yaw={y:.1f} "
              f"frames={len(frames)} wall={r['wall_s']:.0f}s", flush=True)
    env.shutdown()


if __name__ == "__main__":
    main()
