"""Build E16 single-task 256x256 RGB+PCD training & validation dataset with exact
simulator ROI boxes (regions.InsertPeg) at every keyframe.

Re-renders the exact PerAct train (100 eps) and val (25 eps) episodes from
data/e16_raw_seeds/<split>/insert_onto_square_peg/ using 3DDA's official
CustomizedEnvironment (256x256, 4 cameras, RenderMode.OPENGL), attaching exact
(crit, ctrl, ctrlbig) boxes to every Observation inside decorate_observation()
so zero off-by-one alignment error is possible.

Also extracts a compact single-task instructions_insert_peg.pkl (~15 MB vs 317 MB).
"""
import argparse
import glob
import json
import os
import pickle
import sys
import time
from pathlib import Path

import blosc
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
DDA_DIR = os.path.join(ROOT, "third_party", "3d_diffuser_actor")
E15_DIR = os.path.join(ROOT, "experiments", "E15_sam2act_local_coarsening")

sys.path.insert(0, HERE)
sys.path.insert(0, DDA_DIR)
sys.path.insert(0, E15_DIR)

from pyrep.const import RenderMode
from rlbench.action_modes.action_mode import MoveArmThenGripper
from rlbench.action_modes.arm_action_modes import JointVelocity
from rlbench.action_modes.gripper_action_modes import Discrete
from rlbench.backend.const import LOW_DIM_PICKLE, VARIATION_NUMBER
from rlbench.backend.utils import task_file_to_task_class
from rlbench.environment import Environment
from rlbench.observation_config import CameraConfig, ObservationConfig
from rlbench.task_environment import TaskEnvironment, _MAX_DEMO_ATTEMPTS

from utils.utils_with_rlbench import keypoint_discovery

import regions
import token_budget


class SeededTaskEnvironment(TaskEnvironment):
    """TaskEnvironment that restores a saved numpy random_seed_state before live demo collection."""

    def get_live_demo_with_seed(self, random_seed_state=None, max_attempts=_MAX_DEMO_ATTEMPTS):
        ctr_loop = self._robot.arm.joints[0].is_control_loop_enabled()
        self._robot.arm.set_control_loop_enabled(True)
        try:
            attempts = max_attempts
            while attempts > 0:
                if random_seed_state is not None:
                    np.random.set_state(random_seed_state)
                    random_seed = random_seed_state
                else:
                    random_seed = np.random.get_state()
                self.reset()
                try:
                    demo = self._scene.get_demo()
                    demo.random_seed = random_seed
                    return demo
                except Exception:
                    attempts -= 1
            raise RuntimeError("Could not collect live demo after max attempts.")
        finally:
            self._robot.arm.set_control_loop_enabled(ctr_loop)


class SeededEnvironment(Environment):
    def get_task(self, task_class):
        if self._pyrep is None:
            self.launch()
        self._scene.unload()
        task = task_class(self._pyrep, self._robot)
        self._prev_task = task
        return SeededTaskEnvironment(
            self._pyrep, self._robot, self._scene, task,
            self._action_mode, self._dataset_root, self._obs_config,
            self._static_positions, self._attach_grasped_objects,
        )


CAMERAS = ("left_shoulder", "right_shoulder", "wrist", "front")


def make_obs_config(image_size=(256, 256)):
    unused = CameraConfig()
    unused.set_all(False)
    used = CameraConfig(
        rgb=True,
        depth=False,
        point_cloud=True,
        mask=False,
        image_size=image_size,
        render_mode=RenderMode.OPENGL,
    )
    return ObservationConfig(
        front_camera=used,
        left_shoulder_camera=used,
        right_shoulder_camera=used,
        wrist_camera=used,
        overhead_camera=unused,
        joint_forces=False,
        joint_positions=False,
        joint_velocities=True,
        task_low_dim_state=False,
        gripper_touch_forces=False,
        gripper_pose=True,
        gripper_open=True,
        gripper_matrix=True,
        gripper_joint_positions=True,
    )


def pack_boxes(boxes):
    return [(np.asarray(R, dtype=np.float32), np.asarray(t, dtype=np.float32), np.asarray(h, dtype=np.float32))
            for R, t, h in boxes]


def extract_keyframe_sample(obs):
    rgbs = np.stack([getattr(obs, f"{c}_rgb") for c in CAMERAS], axis=0)  # (4, H, W, 3) uint8
    pcds = np.stack([getattr(obs, f"{c}_point_cloud") for c in CAMERAS], axis=0)  # (4, H, W, 3) float32
    rgbs = np.transpose(rgbs, (0, 3, 1, 2)).astype(np.uint8)  # (4, 3, 256, 256)
    pcds = np.transpose(pcds, (0, 3, 1, 2)).astype(np.float32)
    act = np.concatenate([obs.gripper_pose, [float(obs.gripper_open)]]).astype(np.float32)  # (8,)
    crit, ctrl, big = obs.misc["e16_roi"]
    return rgbs, pcds, act, crit, ctrl, big


def check_roi_32(pcds_np, crit, ctrl):
    pcd_t = torch.from_numpy(pcds_np)  # (4, 3, 256, 256)
    p32 = F.interpolate(pcd_t, (32, 32), mode="bilinear").permute(0, 2, 3, 1).reshape(-1, 3)
    nc = int(token_budget.in_boxes(p32, crit).sum().item())
    nk = int(token_budget.in_boxes(p32, ctrl).sum().item())
    return nc, nk


def build_split(env, task_cls, task_name: str, seeds_split_dir: str, out_split_dir: str, max_eps: int = -1, shard_idx: int = 0, num_shards: int = 1):
    ep_root = os.path.join(seeds_split_dir, task_name, "all_variations", "episodes")
    ep_dirs = sorted(
        glob.glob(os.path.join(ep_root, "episode*")),
        key=lambda p: int(os.path.basename(p).replace("episode", "")),
    )
    if max_eps > 0:
        ep_dirs = ep_dirs[:max_eps]
    if num_shards > 1:
        ep_dirs = [p for i, p in enumerate(ep_dirs) if i % num_shards == shard_idx]
    os.makedirs(out_split_dir, exist_ok=True)
    print(f"[BUILD] split={os.path.basename(out_split_dir)} shard={shard_idx}/{num_shards} episodes={len(ep_dirs)}", flush=True)

    summary = []
    for ep_dir in ep_dirs:
        ep_idx = int(os.path.basename(ep_dir).replace("episode", ""))
        out_file = os.path.join(out_split_dir, f"ep{ep_idx:03d}.dat")
        if os.path.exists(out_file):
            continue

        t0 = time.time()
        with open(os.path.join(ep_dir, VARIATION_NUMBER), "rb") as f:
            variation = int(pickle.load(f))
        with open(os.path.join(ep_dir, LOW_DIM_PICKLE), "rb") as f:
            seed_demo = pickle.load(f)
        random_seed_state = seed_demo.random_seed

        demo = None
        for attempt in range(10):
            try:
                task_env = env.get_task(task_cls)
                task_env.set_variation(variation)
                # Attach ROI boxes inside decorate_observation so step 0 and every step are exact
                reg = regions.make(task_name, variation)
                orig_decorate = task_env._task.decorate_observation

                def decorated(obs, _orig=orig_decorate, _reg=reg):
                    obs = _orig(obs)
                    crit, ctrl, big = _reg.boxes()
                    obs.misc["e16_roi"] = (pack_boxes(crit), pack_boxes(ctrl), pack_boxes(big))
                    return obs

                task_env._task.decorate_observation = decorated
                demo = task_env.get_live_demo_with_seed(random_seed_state=random_seed_state)
                break
            except Exception as e:
                print(f"  [WARN] ep={ep_idx} attempt={attempt} failed: {e}", flush=True)
                # On retry after attempt 0, let numpy advance naturally if the exact seed fails OMPL
                if attempt >= 2:
                    random_seed_state = None

        if demo is None:
            raise RuntimeError(f"Failed to collect ep={ep_idx} var={variation}")

        kps = keypoint_discovery(demo)
        frame_idxs = [0] + list(kps)

        rgbs_ls, pcds_ls, acts_ls = [], [], []
        crit_ls, ctrl_ls, big_ls = [], [], []
        crit32_counts = []
        for fi in frame_idxs:
            r, p, a, cr, ct, bg = extract_keyframe_sample(demo[fi])
            rgbs_ls.append(r)
            pcds_ls.append(p)
            acts_ls.append(a)
            crit_ls.append(cr)
            ctrl_ls.append(ct)
            big_ls.append(bg)
            nc, _ = check_roi_32(p, cr, ct)
            crit32_counts.append(nc)

        # Build keyframe transitions: input frame i -> target action i+1, for i in 0..len-2
        n_trans = len(frame_idxs) - 1
        assert n_trans >= 1
        payload = {
            "task": task_name,
            "episode": ep_idx,
            "variation": variation,
            "cameras": list(CAMERAS),
            "rgbs": np.stack(rgbs_ls[:-1], axis=0),             # (T, 4, 3, 256, 256) uint8
            "pcds": np.stack(pcds_ls[:-1], axis=0),             # (T, 4, 3, 256, 256) float32
            "curr_grippers": np.stack(acts_ls[:-1], axis=0),    # (T, 8) float32
            "target_actions": np.stack(acts_ls[1:], axis=0),    # (T, 8) float32
            "crit_boxes": crit_ls[:-1],
            "ctrl_boxes": ctrl_ls[:-1],
            "ctrlbig_boxes": big_ls[:-1],
        }
        raw_bytes = blosc.compress(pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL))
        with open(out_file, "wb") as f:
            f.write(raw_bytes)

        wall = time.time() - t0
        rec = {
            "ep": ep_idx,
            "variation": variation,
            "n_trans": n_trans,
            "crit32_min": int(min(crit32_counts[:-1])),
            "crit32_med": float(np.median(crit32_counts[:-1])),
            "size_mb": round(len(raw_bytes) / 1e6, 2),
            "wall_s": round(wall, 2),
        }
        summary.append(rec)
        print(
            f"  [BUILD] ep={ep_idx:03d} var={variation:02d} T={n_trans} "
            f"crit32_min={rec['crit32_min']} med={rec['crit32_med']:.1f} "
            f"size={rec['size_mb']:.2f}MB wall={wall:.1f}s",
            flush=True,
        )
    return summary


def export_single_task_instructions(full_instr_path: str, task_name: str, out_path: str):
    with open(full_instr_path, "rb") as f:
        data = pickle.load(f)
    sub = {task_name: data[task_name]}
    with open(out_path, "wb") as f:
        pickle.dump(sub, f, protocol=pickle.HIGHEST_PROTOCOL)
    sz = os.path.getsize(out_path) / 1e6
    print(f"[INSTR] Exported {task_name} ({len(sub[task_name])} variations, {sz:.2f} MB) -> {out_path}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="insert_onto_square_peg")
    ap.add_argument("--seeds-dir", default=os.path.join(ROOT, "data", "e16_raw_seeds"))
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "data", "e16_insert_peg_256"))
    ap.add_argument("--instructions", default=os.path.join(DDA_DIR, "instructions", "peract", "instructions.pkl"))
    ap.add_argument("--splits", default="train,val")
    ap.add_argument("--max-eps", type=int, default=-1)
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    if args.shard_idx == 0:
        export_single_task_instructions(
            args.instructions,
            args.task,
            os.path.join(args.out_dir, f"instructions_{args.task}.pkl"),
        )

    obs_config = make_obs_config((256, 256))
    env = SeededEnvironment(
        action_mode=MoveArmThenGripper(JointVelocity(), Discrete()),
        obs_config=obs_config,
        headless=True,
    )
    env.launch()
    task_cls = task_file_to_task_class(args.task)
    meta = {}
    try:
        for split in [s.strip() for s in args.splits.split(",") if s.strip()]:
            meta[split] = build_split(
                env=env,
                task_cls=task_cls,
                task_name=args.task,
                seeds_split_dir=os.path.join(args.seeds_dir, split),
                out_split_dir=os.path.join(args.out_dir, split),
                max_eps=args.max_eps,
                shard_idx=args.shard_idx,
                num_shards=args.num_shards,
            )
    finally:
        env.shutdown()

    sum_name = f"build_summary_s{args.shard_idx}.json" if args.num_shards > 1 else "build_summary.json"
    with open(os.path.join(args.out_dir, sum_name), "w") as f:
        json.dump(meta, f, indent=2)
    print("[BUILD] Done!", flush=True)


if __name__ == "__main__":
    main()
