"""E16: 3D Diffuser Actor Gate G1 local WSL evaluator (smoke / closed / offline_cov).

Reuses ~/e15 CoppeliaSim 4.1 (read-only) inside an isolated ~/e16/env conda env,
loads the official diffuser_actor_peract.pth (168 MB, wxyz) with strict=True,
and evaluates insert_onto_square_peg (or place_shape_in_shape_sorter) on the 25
PerAct test episodes with paired seeds.

Modes:
  smoke       - Verify DGL vs GPU FPS bit-for-bit match, ROI alignment at 256^2 vs
                32^2 context XYZ, checkpoint strict load, and 1 closed-loop episode.
  closed      - Closed-loop rollout over episodes x reps for each --conds entry.
                Resumable: skips (cond, rep, ep) already written to episodes.jsonl.
  offline_cov - Replay GT demo keyframes once across all 25 episodes and record
                offline critical/control token survival (pre- & post-FPS) and
                optional teacher-forced action deltas for all --conds.
"""
import argparse
import json
import os
import pickle
import random
import sys
import time
from pathlib import Path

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

from diffuser_actor.trajectory_optimization.diffuser_actor import DiffuserActor
from utils.common_utils import get_gripper_loc_bounds, load_instructions
from utils.utils_with_rlbench import (
    Actioner,
    Mover,
    RLBenchEnv,
    keypoint_discovery,
    task_file_to_task_class,
)
from pyrep.errors import ConfigurationPathError, IKError
from rlbench.backend.exceptions import InvalidActionError

import regions
import token_budget
import vlm_tracker


DEFAULT_DATA_DIR = "/mnt/d/scripts/771 project/third_party/sam2act/sam2act/data/test"
DEFAULT_CKPT = os.path.join(DDA_DIR, "train_logs", "diffuser_actor_peract.pth")
DEFAULT_INSTR = os.path.join(DDA_DIR, "instructions", "peract", "instructions.pkl")
DEFAULT_BOUNDS = os.path.join(DDA_DIR, "tasks", "18_peract_tasks_location_bounds.json")
CAMERAS = ("left_shoulder", "right_shoulder", "wrist", "front")


def seed_all(s: int):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def quat_angle_deg(q1, q2) -> float:
    q1 = np.asarray(q1, dtype=np.float64)
    q2 = np.asarray(q2, dtype=np.float64)
    q1 = q1 / max(np.linalg.norm(q1), 1e-12)
    q2 = q2 / max(np.linalg.norm(q2), 1e-12)
    d = min(1.0, abs(float(np.dot(q1, q2))))
    return float(np.degrees(2.0 * np.arccos(d)))


def load_3dda_model(
    ckpt_path: str,
    bounds_file: str,
    fps_subsampling_factor: int = 5,
    quaternion_format: str = "wxyz",
    device: str = "cuda",
):
    gripper_loc_bounds = get_gripper_loc_bounds(
        bounds_file, task=None, buffer=0.04
    )
    model = DiffuserActor(
        backbone="clip",
        image_size=(256, 256),
        embedding_dim=120,
        num_vis_ins_attn_layers=2,
        use_instruction=True,
        fps_subsampling_factor=fps_subsampling_factor,
        gripper_loc_bounds=gripper_loc_bounds,
        rotation_parametrization="6D",
        quaternion_format=quaternion_format,
        diffusion_timesteps=100,
        nhist=3,
        relative=False,
        lang_enhanced=False,
    )
    ckpt = torch.load(ckpt_path, map_location="cpu")
    sd = {}
    for k, v in ckpt["weight"].items():
        sd[k[7:] if k.startswith("module.") else k] = v
    missing, unexpected = model.load_state_dict(sd, strict=True)
    assert not missing and not unexpected, (missing, unexpected)
    model.to(device)
    model.eval()
    token_budget.install(model)
    return model


def verify_fps_against_dgl(device: str):
    """Cross-check our float64 GPU FPS against PyPI DGL CPU FPS bit-for-bit."""
    import dgl.geometry as dgl_geo

    torch.manual_seed(1234)
    x = torch.randn(1, 4096, 120, dtype=torch.float64)
    k = 819
    t0 = time.time()
    dgl_inds = dgl_geo.farthest_point_sampler(x, k, 0).long()
    t_dgl = (time.time() - t0) * 1000.0

    x_gpu = x.to(device)
    torch.cuda.synchronize()
    t0 = time.time()
    gpu_inds = token_budget.gpu_farthest_point_sampler(x_gpu, k, 0)
    torch.cuda.synchronize()
    t_gpu = (time.time() - t0) * 1000.0

    exact = bool(torch.equal(dgl_inds, gpu_inds.cpu()))
    print(
        f"[E16-FPS-CHECK] N=4096->819, C=120: exact_match={exact}, "
        f"dgl_cpu={t_dgl:.1f}ms, pytorch_gpu={t_gpu:.1f}ms",
        flush=True,
    )
    assert exact, "GPU FPS indices did not match dgl.geometry.farthest_point_sampler!"


def load_all_variations_demo(env: RLBenchEnv, task_name: str, ep: int, data_dir: str | None = None):
    """Load episode{ep} from <data_dir>/<task>/all_variations/episodes without reading PNGs.

    Falls back to reading low_dim_obs.pkl + variation_number.pkl directly when image directories
    are absent (e.g. e16_raw_seeds/val, which stores only seed pickles).
    """
    if data_dir is not None:
        ep_dir = os.path.join(data_dir, task_name, "all_variations", "episodes", f"episode{ep}")
        pkl_obs = os.path.join(ep_dir, "low_dim_obs.pkl")
        pkl_var = os.path.join(ep_dir, "variation_number.pkl")
        has_img_dir = os.path.isdir(os.path.join(ep_dir, "front_rgb"))
        if os.path.isfile(pkl_obs) and os.path.isfile(pkl_var) and not has_img_dir:
            with open(pkl_obs, "rb") as f:
                demo = pickle.load(f)
            with open(pkl_var, "rb") as f:
                demo.variation_number = int(pickle.load(f))
            return demo
    demos = env.env.get_demos(
        task_name=task_name,
        variation_number=-1,
        amount=1,
        from_episode_number=ep,
        random_selection=False,
        image_paths=True,
    )
    return demos[0]


def make_history_inputs(rgbs, pcds, grippers, num_history: int = 3):
    rgbs_input = rgbs[:, -1:][:, :, :, :3]
    pcds_input = pcds[:, -1:]
    gripper_input = grippers[:, -num_history:]
    npad = num_history - gripper_input.shape[1]
    if npad > 0:
        gripper_input = F.pad(gripper_input, (0, 0, npad, 0), mode="replicate")
    return rgbs_input, pcds_input, gripper_input


def check_roi_alignment(env: RLBenchEnv, obs, reg, model, device: str):
    """Verify 32x32 context XYZ matches bilinear(256^2 world PCD) and hits ROI boxes."""
    rgb, pcd, _ = env.get_rgb_pcd_gripper_from_obs(obs)
    # pcd: (1, 4, 3, 256, 256) in world frame
    pcd_world_flat = pcd[0].permute(0, 2, 3, 1).reshape(-1, 3).to(device)
    crit, ctrl, _ = reg.boxes()
    n_crit_256 = int(token_budget.in_boxes(pcd_world_flat, crit).sum().item())
    n_ctrl_256 = int(token_budget.in_boxes(pcd_world_flat, ctrl).sum().item())

    # Bilinear downsample world pcd to 32x32 directly
    pcd_32_direct = F.interpolate(pcd[0].to(device), (32, 32), mode="bilinear")
    pcd_32_direct = pcd_32_direct.permute(0, 2, 3, 1).reshape(-1, 3)

    # Compare against model's normalize -> bilinear -> unnormalize path
    pcd_norm = torch.permute(
        model.normalize_pos(torch.permute(pcd.to(device), [0, 1, 3, 4, 2])),
        [0, 1, 4, 2, 3],
    )
    _, pcd_pyr = model.encoder.encode_images(
        (rgb[:, :, :3].to(device) / 2.0 + 0.5), pcd_norm
    )
    pcd_32_model = model.unnormalize_pos(pcd_pyr[0])[0]  # (4096, 3)
    max_diff = float((pcd_32_direct - pcd_32_model).abs().max().item())
    n_crit_32 = int(token_budget.in_boxes(pcd_32_model, crit).sum().item())
    n_ctrl_32 = int(token_budget.in_boxes(pcd_32_model, ctrl).sum().item())
    return {
        "n_crit_256": n_crit_256,
        "n_ctrl_256": n_ctrl_256,
        "n_crit_32": n_crit_32,
        "n_ctrl_32": n_ctrl_32,
        "max_unnorm_diff_m": max_diff,
    }


@torch.no_grad()
def run_closed_episode(
    env: RLBenchEnv,
    task,
    task_str: str,
    actioner: Actioner,
    ep: int,
    rep: int,
    cond: str,
    max_steps: int,
    max_tries: int,
    interpolation_length: int,
    num_history: int,
    crit_cap: float,
    bypass_fps: bool,
    device: str,
    vlm_cache_data: dict | None = None,
    vlm_cache_sha256: str | None = None,
    vlm_split: str = "test",
    data_dir: str | None = None,
):
    seed_all(1000 * rep + ep)
    t0 = time.time()
    demo = load_all_variations_demo(env, task_str, ep, data_dir=data_dir)
    var = int(demo.variation_number)
    task.set_variation(var)
    descriptions, obs = task.reset_to_demo(demo)

    # Seed instruction choice deterministically per (rep, ep)
    seed_all(1000 * rep + ep)
    actioner.load_episode(task_str, var)
    reg = regions.make(task_str, var)

    kind, _ = token_budget.parse_cond(cond)
    is_v2 = token_budget.is_v2_cond(cond)
    uses_vlm = token_budget.needs_vlm_cond(cond)
    tracker = None
    if uses_vlm:
        assert vlm_cache_data is not None, f"{cond} requires --vlm-cache!"
        s0_ring, s0_pil, _ = vlm_tracker.get_vlm_scene_boxes(
            vlm_cache_data,
            vlm_split,
            ep,
            expected_variation=var,
            expected_descriptions=descriptions,
        )
        tracker = vlm_tracker.StatefulVlmRingTracker(s0_ring, s0_pil, grasp_radius_m=0.10)

    rgbs = torch.empty(0, device=device)
    pcds = torch.empty(0, device=device)
    grippers = torch.empty(0, device=device)
    move = Mover(task, max_tries=max_tries)

    steps_log = []
    success = False
    err_name = None

    for step_id in range(max_steps):
        crit, ctrl, big = reg.boxes()
        raw_g_pose = np.asarray(obs.gripper_pose, dtype=np.float32).copy()
        raw_g_open = float(obs.gripper_open)
        if tracker is not None:
            vlm_ring_b, vlm_pil_b, stage_flag, vlm_held = tracker.update(raw_g_pose, raw_g_open)
        else:
            vlm_ring_b, vlm_pil_b = [], []
            stage_flag = 0 if raw_g_open >= 0.5 else 1
            vlm_held = False

        rgb, pcd, gripper = env.get_rgb_pcd_gripper_from_obs(obs)
        rgb = rgb.to(device)
        pcd = pcd.to(device)
        gripper = gripper.to(device)

        rgbs = torch.cat([rgbs, rgb.unsqueeze(1)], dim=1)
        pcds = torch.cat([pcds, pcd.unsqueeze(1)], dim=1)
        grippers = torch.cat([grippers, gripper.unsqueeze(1)], dim=1)

        rgbs_in, pcds_in, gripper_in = make_history_inputs(
            rgbs, pcds, grippers, num_history=num_history
        )

        # Deterministic per-(rep, ep, step) sampler seed & diffusion seed
        step_seed = 100000 * rep + 1000 * ep + step_id
        seed_all(step_seed)
        token_budget.STATE.update(
            cond=cond,
            crit=crit,
            ctrl=[] if (is_v2 or uses_vlm) else ctrl,
            ctrlbig=[] if (is_v2 or uses_vlm) else big,
            vlm_ring=vlm_ring_b if uses_vlm else [],
            vlm_pillar=vlm_pil_b if uses_vlm else [],
            stage_flags=[stage_flag] if (is_v2 or uses_vlm) else None,
            crit_cap=crit_cap,
            bypass_fps=bypass_fps,
            seed=step_seed,
        )

        output = actioner.predict(
            rgbs_in,
            pcds_in,
            gripper_in,
            interpolation_length=interpolation_length,
        )
        info = dict(token_budget.STATE["log"])
        trajectory = output["trajectory"][-1].cpu().numpy()
        trajectory[:, -1] = trajectory[:, -1].round()

        step_rec = {
            "step": step_id,
            "pred": trajectory[-1].tolist(),
            "info": info,
            "sim": reg.state(),
            "raw_gripper_open": raw_g_open,
            "raw_gripper_pose": raw_g_pose.tolist(),
            "stage_flag": int(stage_flag),
            "vlm_held": bool(vlm_held),
        }

        reward = 0.0
        terminate = False
        try:
            for act in trajectory:
                obs, reward, terminate, _ = move(act, collision_checking=False)
                if reward == 1.0:
                    break
        except (IKError, ConfigurationPathError, InvalidActionError) as e:
            err_name = type(e).__name__
            reward = 0.0
            step_rec["exception"] = f"{err_name}: {e}"

        step_rec["reward"] = float(reward)
        step_rec["terminate"] = bool(terminate)
        steps_log.append(step_rec)

        if reward == 1.0:
            success = True
            break

    return {
        "task": task_str,
        "mode": "closed",
        "cond": cond,
        "hook": "H2" if is_v2 else "H1",
        "bypass_fps": bool(bypass_fps),
        "vlm_split": vlm_split,
        "data_dir": data_dir,
        "vlm_cache_sha256": vlm_cache_sha256 if uses_vlm else None,
        "rep": int(rep),
        "ep": int(ep),
        "variation": var,
        "success": bool(success),
        "n_steps": len(steps_log),
        "error": err_name,
        "wall_s": round(time.time() - t0, 2),
        "final_sim": reg.state(),
        "steps": steps_log,
    }


@torch.no_grad()
def run_offline_coverage(
    env: RLBenchEnv,
    task,
    task_str: str,
    actioner: Actioner,
    model,
    episodes,
    conds,
    crit_cap: float,
    bypass_fps: bool,
    with_tf: bool,
    out_path: str,
    device: str,
):
    """Replay GT demo keyframes once per episode and audit ROI coverage & optional TF deltas."""
    fout = open(out_path, "w")
    for ep in episodes:
        t0 = time.time()
        demo = load_all_variations_demo(env, task_str, ep)
        var = int(demo.variation_number)
        task.set_variation(var)
        _, obs = task.reset_to_demo(demo)
        seed_all(ep)
        actioner.load_episode(task_str, var)
        reg = regions.make(task_str, var)

        kps = keypoint_discovery(demo)
        gt_acts = []
        for kp in kps:
            o = demo[kp]
            gt_acts.append(np.concatenate([o.gripper_pose, [float(o.gripper_open)]]))

        rgbs = torch.empty(0, device=device)
        pcds = torch.empty(0, device=device)
        grippers = torch.empty(0, device=device)
        move = Mover(task, max_tries=2)

        ep_rec = {
            "task": task_str,
            "ep": int(ep),
            "variation": var,
            "n_keyframes": len(gt_acts),
            "keyframes": [],
        }

        for step_id, gt_act in enumerate(gt_acts):
            crit, ctrl, big = reg.boxes()
            align = check_roi_alignment(env, obs, reg, model, device)
            rgb, pcd, gripper = env.get_rgb_pcd_gripper_from_obs(obs)
            rgb, pcd, gripper = rgb.to(device), pcd.to(device), gripper.to(device)
            rgbs = torch.cat([rgbs, rgb.unsqueeze(1)], dim=1)
            pcds = torch.cat([pcds, pcd.unsqueeze(1)], dim=1)
            grippers = torch.cat([grippers, gripper.unsqueeze(1)], dim=1)
            rgbs_in, pcds_in, gripper_in = make_history_inputs(rgbs, pcds, grippers, num_history=3)

            kf_rec = {"step": step_id, "align": align, "conds": {}}
            for cond in conds:
                step_seed = 1000 * ep + step_id
                seed_all(step_seed)
                token_budget.STATE.update(
                    cond=cond,
                    crit=crit,
                    ctrl=ctrl,
                    ctrlbig=big,
                    crit_cap=crit_cap,
                    bypass_fps=bypass_fps,
                    seed=step_seed,
                )
                if with_tf:
                    out = actioner.predict(rgbs_in, pcds_in, gripper_in, interpolation_length=2)
                    pred = out["trajectory"][-1, -1].cpu().numpy()
                    pred[-1] = round(float(pred[-1]))
                    cinfo = dict(token_budget.STATE["log"])
                    cinfo["err_mm"] = round(1000.0 * float(np.linalg.norm(pred[:3] - gt_act[:3])), 2)
                    cinfo["err_deg"] = round(quat_angle_deg(pred[3:7], gt_act[3:7]), 2)
                    cinfo["grip_ok"] = bool(int(pred[7]) == int(round(gt_act[7])))
                else:
                    # Run encode_inputs only (fast, no 100-step diffusion)
                    rgbs_01 = rgbs_in[:, -1] / 2.0 + 0.5
                    pcd_norm = torch.permute(
                        model.normalize_pos(torch.permute(pcds_in[:, -1], [0, 1, 3, 4, 2])),
                        [0, 1, 4, 2, 3],
                    )
                    cg = gripper_in[..., :7].clone()
                    cg[..., :3] = model.normalize_pos(cg[..., :3])
                    cg = model.convert_rot(cg)
                    model.encode_inputs(rgbs_01, pcd_norm, actioner._instr.to(device), cg)
                    cinfo = dict(token_budget.STATE["log"])
                kf_rec["conds"][cond] = cinfo

            ep_rec["keyframes"].append(kf_rec)
            try:
                obs, reward, terminate, _ = move(gt_act.copy(), collision_checking=False)
                if reward == 1.0:
                    break
            except (IKError, ConfigurationPathError, InvalidActionError) as e:
                ep_rec["replay_error"] = f"{type(e).__name__}: {e}"
                break

        ep_rec["wall_s"] = round(time.time() - t0, 2)
        fout.write(json.dumps(ep_rec) + "\n")
        fout.flush()
        print(
            f"[E16-COV] ep={ep:02d} var={var:02d} kfs={len(ep_rec['keyframes'])} "
            f"crit32_s0={ep_rec['keyframes'][0]['align']['n_crit_32']} "
            f"ctrl32_s0={ep_rec['keyframes'][0]['align']['n_ctrl_32']} "
            f"wall={ep_rec['wall_s']:.1f}s",
            flush=True,
        )
    fout.close()


def parse_range(spec: str):
    if "-" in spec:
        a, b = spec.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(x) for x in spec.split(",") if x.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["smoke", "closed", "offline_cov"], default="closed")
    ap.add_argument("--task", default="insert_onto_square_peg")
    ap.add_argument("--conds", default="dense")
    ap.add_argument("--episodes", default="0-24")
    ap.add_argument("--reps", default="0")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    ap.add_argument("--checkpoint", default=DEFAULT_CKPT)
    ap.add_argument("--instructions", default=DEFAULT_INSTR)
    ap.add_argument("--bounds-file", default=DEFAULT_BOUNDS)
    ap.add_argument("--vlm-cache", default=os.path.join(HERE, "vlm_grounding_cache.json"))
    ap.add_argument("--vlm-split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--allow-cond-mismatch", action="store_true")
    ap.add_argument("--fps-factor", type=int, default=5)
    ap.add_argument("--bypass-fps", action="store_true")
    ap.add_argument("--crit-cap", type=float, default=0.5)
    ap.add_argument("--max-steps", type=int, default=25)
    ap.add_argument("--max-tries", type=int, default=2)
    ap.add_argument("--with-tf", action="store_true", help="also run teacher-forced inference in offline_cov")
    ap.add_argument("--headless", type=int, default=1)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    out_dir = os.path.join(ROOT, "runs", "E16_3dda_token_budget", args.tag)
    os.makedirs(out_dir, exist_ok=True)
    ckpt_name = os.path.basename(args.checkpoint)
    default_ckpt_name = os.path.basename(DEFAULT_CKPT)

    # P1-5: Refuse to mix records from different checkpoints in the same --tag dir
    jsonl_path = os.path.join(out_dir, "episodes.jsonl")
    done = set()
    if args.mode == "closed" and os.path.exists(jsonl_path):
        with open(jsonl_path) as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                existing_ckpt = r.get("checkpoint")
                if existing_ckpt is not None:
                    if existing_ckpt != ckpt_name:
                        raise ValueError(
                            f"Checkpoint mismatch in {jsonl_path}: existing records belong to "
                            f"{existing_ckpt!r}, but CLI passed {ckpt_name!r}. "
                            f"Use a separate --tag per checkpoint (e.g., ft_n1024_step10k_<cond>)!"
                        )
                elif ckpt_name != default_ckpt_name:
                    raise ValueError(
                        f"Legacy {jsonl_path} lacks 'checkpoint' metadata (assumed {default_ckpt_name!r}); "
                        f"refusing to mix with {ckpt_name!r}. Use a separate --tag per checkpoint!"
                    )
                done.add((
                    r["cond"],
                    bool(r.get("bypass_fps", False)),
                    r.get("vlm_split", "test"),
                    int(r["rep"]),
                    int(r["ep"]),
                ))

    with open(os.path.join(out_dir, "args.json"), "w") as f:
        json.dump(vars(args), f, indent=2)
    with open(os.path.join(out_dir, "args_history.jsonl"), "a") as f:
        f.write(json.dumps({"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "checkpoint_name": ckpt_name, **vars(args)}) + "\n")

    if args.mode == "smoke":
        verify_fps_against_dgl(args.device)

    conds = [c.strip() for c in args.conds.split(",") if c.strip()]
    any_v2 = any(token_budget.is_v2_cond(c) for c in conds)
    needs_vlm = any(token_budget.needs_vlm_cond(c) for c in conds)
    if any_v2:
        assert args.bypass_fps, f"v2 conds {conds} require --bypass-fps!"

    vlm_cache_data = None
    vlm_cache_sha256 = None
    if needs_vlm:
        assert args.vlm_cache and os.path.isfile(args.vlm_cache), f"Missing --vlm-cache: {args.vlm_cache}"
        vlm_cache_data, vlm_cache_sha256 = vlm_tracker.load_vlm_cache(args.vlm_cache)
        print(f"[E16-VLM] Loaded {args.vlm_cache} (sha256={vlm_cache_sha256})", flush=True)

    # Checkpoint condition provenance guard
    ckpt_hdr = torch.load(args.checkpoint, map_location="cpu")
    ckpt_cond_meta = ckpt_hdr.get("cond")
    ckpt_sha_meta = ckpt_hdr.get("vlm_cache_sha256")
    del ckpt_hdr
    if ckpt_cond_meta is not None and not args.allow_cond_mismatch:
        for c in conds:
            assert c == ckpt_cond_meta, (
                f"Checkpoint cond mismatch! {args.checkpoint} was trained with cond={ckpt_cond_meta!r}, "
                f"but CLI requested cond={c!r}. Pass --allow-cond-mismatch to override intentionally."
            )
    if ckpt_sha_meta is not None and vlm_cache_sha256 is not None:
        assert ckpt_sha_meta == vlm_cache_sha256, (
            f"VLM cache SHA256 mismatch! ckpt={ckpt_sha_meta} vs runtime={vlm_cache_sha256}"
        )

    model = load_3dda_model(
        ckpt_path=args.checkpoint,
        bounds_file=args.bounds_file,
        fps_subsampling_factor=args.fps_factor,
        quaternion_format="wxyz",
        device=args.device,
    )
    instructions = load_instructions(Path(args.instructions))
    assert instructions is not None and args.task in instructions

    actioner = Actioner(
        policy=model,
        instructions=instructions,
        apply_cameras=CAMERAS,
        action_dim=8,
        predict_trajectory=True,
    )

    env = RLBenchEnv(
        data_path=args.data_dir,
        image_size=[256, 256],
        apply_rgb=True,
        apply_pc=True,
        headless=bool(args.headless),
        apply_cameras=CAMERAS,
        collision_checking=False,
    )
    env.env.launch()
    task_type = task_file_to_task_class(args.task)
    task = env.env.get_task(task_type)

    episodes = parse_range(args.episodes)
    reps = parse_range(args.reps)

    try:
        if args.mode == "smoke":
            ep = episodes[0]
            demo = load_all_variations_demo(env, args.task, ep, data_dir=args.data_dir)
            task.set_variation(int(demo.variation_number))
            _, obs = task.reset_to_demo(demo)
            reg = regions.make(args.task, int(demo.variation_number))
            align = check_roi_alignment(env, obs, reg, model, args.device)
            print(f"[E16-ROI-CHECK] ep={ep} var={demo.variation_number} {align}", flush=True)
            assert align["max_unnorm_diff_m"] < 1e-4, align
            assert align["n_crit_32"] > 0 and align["n_ctrl_32"] > 0, align

            for cond in conds:
                rec = run_closed_episode(
                    env=env, task=task, task_str=args.task, actioner=actioner,
                    ep=ep, rep=0, cond=cond, max_steps=args.max_steps,
                    max_tries=args.max_tries, interpolation_length=2,
                    num_history=3, crit_cap=args.crit_cap,
                    bypass_fps=args.bypass_fps, device=args.device,
                    vlm_cache_data=vlm_cache_data, vlm_cache_sha256=vlm_cache_sha256,
                    vlm_split=args.vlm_split, data_dir=args.data_dir,
                )
                with open(os.path.join(out_dir, f"smoke_{cond}.json"), "w") as f:
                    json.dump(rec, f, indent=2)
                s0_info = rec["steps"][0]["info"] if rec["steps"] else {}
                print(
                    f"[E16-SMOKE] cond={cond} ep={ep} success={rec['success']} "
                    f"steps={rec['n_steps']} wall={rec['wall_s']:.1f}s info0={s0_info}",
                    flush=True,
                )

        elif args.mode == "offline_cov":
            run_offline_coverage(
                env=env, task=task, task_str=args.task, actioner=actioner,
                model=model, episodes=episodes, conds=conds,
                crit_cap=args.crit_cap, bypass_fps=args.bypass_fps,
                with_tf=args.with_tf,
                out_path=os.path.join(out_dir, "offline_cov.jsonl"),
                device=args.device,
            )

        elif args.mode == "closed":
            fout = open(jsonl_path, "a")
            for cond in conds:
                for rep in reps:
                    succ_cnt = 0
                    ep_cnt = 0
                    for ep in episodes:
                        key = (cond, bool(args.bypass_fps), args.vlm_split, int(rep), int(ep))
                        if key in done:
                            continue
                        rec = run_closed_episode(
                            env=env, task=task, task_str=args.task, actioner=actioner,
                            ep=ep, rep=rep, cond=cond, max_steps=args.max_steps,
                            max_tries=args.max_tries, interpolation_length=2,
                            num_history=3, crit_cap=args.crit_cap,
                            bypass_fps=args.bypass_fps, device=args.device,
                            vlm_cache_data=vlm_cache_data, vlm_cache_sha256=vlm_cache_sha256,
                            vlm_split=args.vlm_split, data_dir=args.data_dir,
                        )
                        rec["checkpoint"] = ckpt_name
                        fout.write(json.dumps(rec) + "\n")
                        fout.flush()
                        succ_cnt += int(rec["success"])
                        ep_cnt += 1
                        s0 = rec["steps"][0]["info"] if rec["steps"] else {}
                        print(
                            f"[E16] cond={cond} bypass={args.bypass_fps} rep={rep} ep={ep:02d} "
                            f"var={rec['variation']:02d} success={int(rec['success'])} "
                            f"steps={rec['n_steps']:02d} err={rec['error']} "
                            f"crit={s0.get('n_crit_kept','-')}/{s0.get('n_crit_raw','-')} "
                            f"postfps={s0.get('n_crit_post_fps','-')}/{s0.get('n_post_fps','-')} "
                            f"wall={rec['wall_s']:.1f}s",
                            flush=True,
                        )
                    if ep_cnt > 0:
                        print(
                            f"[E16-SUMMARY] cond={cond} rep={rep}: {succ_cnt}/{ep_cnt} "
                            f"({100.0 * succ_cnt / ep_cnt:.1f}%)",
                            flush=True,
                        )
            fout.close()
    finally:
        env.env.shutdown()


if __name__ == "__main__":
    main()
