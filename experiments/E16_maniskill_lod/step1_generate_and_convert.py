"""Gate G2-a Step 1 (CPU-only, 0 GPU compute units):
Generate 2 mm PegInsertionSide motion-planning demos, convert pd_joint_pos ->
pd_ee_delta_pose on CPU, and strictly verify pure action-only closed-loop replay.

Usage:
  python experiments/E16_maniskill_lod/step1_generate_and_convert.py \
      --env-id PegInsertionSide2mm-v1 \
      --num-traj 50 \
      --num-procs 4 \
      --out-dir /content/drive/MyDrive/771_plan23/g2a
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import gymnasium as gym
import h5py
import numpy as np

# Ensure sibling imports work regardless of CWD
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import envs_ms  # noqa: E402, F401  (registers PegInsertionSide{2mm,1mm,0p5mm}-v1)
from mani_skill.examples.motionplanning.panda.solutions import solvePegInsertionSide  # noqa: E402
from mani_skill.trajectory.utils.actions import conversion as action_conversion  # noqa: E402
from mani_skill.utils import common  # noqa: E402


def _to_np(x) -> np.ndarray:
    if hasattr(x, "detach"):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _save_nested_dict_h5(group: h5py.Group, data: Dict[str, Any]) -> None:
    for k, v in data.items():
        if isinstance(v, dict):
            sub = group.create_group(str(k))
            _save_nested_dict_h5(sub, v)
        else:
            arr = _to_np(v)
            group.create_dataset(str(k), data=arr)


def load_nested_dict_h5(group: h5py.Group) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in group.items():
        if isinstance(v, h5py.Group):
            out[k] = load_nested_dict_h5(v)
        else:
            out[k] = v[()]
    return out


class _ActionRecorderWrapper(gym.Wrapper):
    """Lightweight wrapper that records executed actions without rendering overhead."""

    def __init__(self, env: gym.Env) -> None:
        super().__init__(env)
        self.recorded_actions: List[np.ndarray] = []
        self.recorded_agent_pos: List[np.ndarray] = []
        self.last_info: Dict[str, Any] = {}

    def reset(self, **kwargs):
        self.recorded_actions = []
        self.recorded_agent_pos = []
        self.last_info = {}
        return self.env.reset(**kwargs)

    def step(self, action):
        self.recorded_agent_pos.append(envs_ms.extract_agent_pos(self.env)[0].copy())
        act_np = _to_np(action).astype(np.float32).reshape(-1)
        self.recorded_actions.append(act_np.copy())
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.last_info = info
        return obs, reward, terminated, truncated, info


def _worker_run(worker_args: Tuple[int, str, int, int, int, str]) -> str:
    proc_id, env_id, target_n, start_seed, max_attempts, tmp_dir = worker_args
    os.makedirs(tmp_dir, exist_ok=True)
    shard_h5_path = os.path.join(tmp_dir, f"shard_{proc_id:02d}.h5")
    shard_meta_path = os.path.join(tmp_dir, f"shard_{proc_id:02d}.json")

    # CPU physics only, no rendering -> 0 GPU usage, no Vulkan needed
    mp_env_raw = gym.make(
        env_id,
        obs_mode="none",
        control_mode="pd_joint_pos",
        render_mode=None,
        sim_backend="physx_cpu",
        render_backend="none",
        reconfiguration_freq=1,
    )
    mp_env = _ActionRecorderWrapper(mp_env_raw)

    ori_env = gym.make(
        env_id,
        obs_mode="none",
        control_mode="pd_joint_pos",
        render_mode=None,
        sim_backend="physx_cpu",
        render_backend="none",
        reconfiguration_freq=1,
    )
    tgt_env_raw = gym.make(
        env_id,
        obs_mode="none",
        control_mode="pd_ee_delta_pose",
        render_mode=None,
        sim_backend="physx_cpu",
        render_backend="none",
        reconfiguration_freq=1,
    )
    tgt_env = _ActionRecorderWrapper(tgt_env_raw)

    verify_env = gym.make(
        env_id,
        obs_mode="none",
        control_mode="pd_ee_delta_pose",
        render_mode=None,
        sim_backend="physx_cpu",
        render_backend="none",
        reconfiguration_freq=1,
    )

    stats = {
        "proc_id": proc_id,
        "env_id": env_id,
        "start_seed": start_seed,
        "mp_attempts": 0,
        "mp_successes": 0,
        "conv_attempts": 0,
        "conv_successes": 0,
        "verify_attempts": 0,
        "verify_successes": 0,
        "t_mp_sec": 0.0,
        "t_conv_sec": 0.0,
        "t_verify_sec": 0.0,
        "episodes": [],
    }

    seed = start_seed
    saved = 0

    with h5py.File(shard_h5_path, "w") as f:
        while saved < target_n and stats["mp_attempts"] < max_attempts:
            stats["mp_attempts"] += 1
            t0 = time.perf_counter()
            try:
                res = solvePegInsertionSide(mp_env, seed=seed, debug=False, vis=False)
            except Exception as e:
                res = -1
                if proc_id == 0 and stats["mp_attempts"] <= 5:
                    print(f"[proc {proc_id}] seed={seed} MP exception: {e}", flush=True)
            stats["t_mp_sec"] += time.perf_counter() - t0

            mp_ok = False
            if res != -1 and isinstance(res, (tuple, list)) and len(res) >= 5:
                info_mp = res[-1]
                mp_ok = bool(_to_np(info_mp.get("success", False)).item())
            if not mp_ok:
                seed += 1
                continue

            stats["mp_successes"] += 1
            ori_actions = np.stack(mp_env.recorded_actions, axis=0)  # (T_mp, D_joint)

            # Reset both ori_env and tgt_env to the exact same seed, capture init state
            t1 = time.perf_counter()
            stats["conv_attempts"] += 1
            ori_env.reset(seed=seed)
            tgt_env.reset(seed=seed)
            init_state = common.to_numpy(ori_env.unwrapped.get_state_dict())
            tgt_env.unwrapped.set_state_dict(init_state)

            try:
                conv_info = action_conversion.from_pd_joint_pos(
                    "pd_ee_delta_pose",
                    ori_actions,
                    ori_env,
                    tgt_env,
                    render=False,
                    pbar=None,
                    verbose=False,
                )
                conv_ok = bool(_to_np(conv_info.get("success", False)).item())
            except Exception as e:
                conv_ok = False
                if proc_id == 0:
                    print(f"[proc {proc_id}] seed={seed} conv exception: {e}", flush=True)
            stats["t_conv_sec"] += time.perf_counter() - t1

            if not conv_ok or len(tgt_env.recorded_actions) == 0:
                seed += 1
                continue
            stats["conv_successes"] += 1

            ee_actions = np.stack(tgt_env.recorded_actions, axis=0).astype(np.float32)
            agent_pos = np.stack(tgt_env.recorded_agent_pos, axis=0).astype(np.float32)

            # Strict action-only closed-loop replay verification (NO per-step state restore!)
            t2 = time.perf_counter()
            stats["verify_attempts"] += 1
            verify_env.reset(seed=seed)
            verify_env.unwrapped.set_state_dict(init_state)

            verify_success = False
            ever_success = False
            first_success_step = -1
            truncated_any = False
            max_steps_limit = getattr(verify_env.spec, "max_episode_steps", 300) or 300

            for step_i, act in enumerate(ee_actions):
                if step_i >= max_steps_limit:
                    truncated_any = True
                    break
                _, _, _, trunc, v_info = verify_env.step(act)
                step_ok = bool(_to_np(v_info.get("success", False)).item())
                if step_ok and not ever_success:
                    ever_success = True
                    first_success_step = step_i + 1
                verify_success = step_ok
                if bool(_to_np(trunc).item()):
                    truncated_any = True
                    break

            final_metrics = envs_ms.compute_peg_stage_metrics(verify_env, env_idx=0)
            stats["t_verify_sec"] += time.perf_counter() - t2

            # Strict criterion: final state (or within budget <= max_steps_limit) is inserted
            strict_ok = bool(final_metrics["success"]) and (len(ee_actions) <= max_steps_limit)
            if strict_ok:
                stats["verify_successes"] += 1

            sat_per_dim = np.mean(np.abs(ee_actions) >= 0.99, axis=0).tolist()
            sat_any_arm = float(np.mean(np.any(np.abs(ee_actions[:, :6]) >= 0.99, axis=1)))

            ep_rec = {
                "seed": int(seed),
                "mp_steps": int(len(ori_actions)),
                "ee_steps": int(len(ee_actions)),
                "conv_success": bool(conv_ok),
                "verify_strict_success": bool(strict_ok),
                "verify_ever_success": bool(ever_success),
                "first_success_step": int(first_success_step),
                "truncated": bool(truncated_any),
                "arm_action_sat_frac": sat_any_arm,
                "action_sat_per_dim": [round(float(x), 4) for x in sat_per_dim],
                "final_insertion_depth_mm": round(final_metrics["insertion_depth_m"] * 1000.0, 3),
                "final_lateral_err_mm": round(final_metrics["lateral_err_m"] * 1000.0, 3),
                "final_ang_err_deg": round(float(np.degrees(final_metrics["ang_err_rad"])), 3),
            }
            stats["episodes"].append(ep_rec)

            # Save ONLY trajectories that pass strict action-only closed-loop replay
            if strict_ok:
                grp = f.create_group(f"traj_{saved}")
                grp.attrs["seed"] = int(seed)
                grp.attrs["env_id"] = env_id
                grp.attrs["control_mode"] = "pd_ee_delta_pose"
                grp.attrs["mp_steps"] = int(len(ori_actions))
                grp.attrs["ee_steps"] = int(len(ee_actions))
                grp.create_dataset("actions", data=ee_actions, compression="gzip", compression_opts=4)
                grp.create_dataset("agent_pos", data=agent_pos, compression="gzip", compression_opts=4)
                st_grp = grp.create_group("init_state")
                _save_nested_dict_h5(st_grp, init_state)
                saved += 1
                if saved % 5 == 0 or saved == target_n:
                    print(
                        f"[proc {proc_id}] saved {saved}/{target_n} "
                        f"(mp={stats['mp_successes']}/{stats['mp_attempts']}, "
                        f"verify={stats['verify_successes']}/{stats['verify_attempts']}, "
                        f"ee_len={len(ee_actions)}, sat={sat_any_arm:.2%})",
                        flush=True,
                    )

            seed += 1

    mp_env.close()
    ori_env.close()
    tgt_env.close()
    verify_env.close()

    with open(shard_meta_path, "w", encoding="utf-8") as jf:
        json.dump(stats, jf, indent=2)
    return shard_h5_path


def _merge_shards(shard_h5_paths: List[str], out_h5_path: str, env_id: str) -> Tuple[int, List[Dict[str, Any]], Dict[str, Any]]:
    all_episodes: List[Dict[str, Any]] = []
    totals = {
        "mp_attempts": 0,
        "mp_successes": 0,
        "conv_attempts": 0,
        "conv_successes": 0,
        "verify_attempts": 0,
        "verify_successes": 0,
        "t_mp_sec": 0.0,
        "t_conv_sec": 0.0,
        "t_verify_sec": 0.0,
    }
    saved_total = 0
    saved_meta: List[Dict[str, Any]] = []

    with h5py.File(out_h5_path, "w") as out_f:
        out_f.attrs["env_id"] = env_id
        out_f.attrs["control_mode"] = "pd_ee_delta_pose"
        out_f.attrs["max_episode_steps"] = 300
        for sp in shard_h5_paths:
            jp = sp.replace(".h5", ".json")
            with open(jp, "r", encoding="utf-8") as jf:
                st = json.load(jf)
            for k in totals:
                totals[k] += st[k]
            all_episodes.extend(st["episodes"])

            with h5py.File(sp, "r") as in_f:
                keys = sorted(in_f.keys(), key=lambda s: int(s.split("_")[1]))
                for k in keys:
                    dst_name = f"traj_{saved_total}"
                    in_f.copy(k, out_f, name=dst_name)
                    grp = out_f[dst_name]
                    saved_meta.append({
                        "traj_id": dst_name,
                        "seed": int(grp.attrs["seed"]),
                        "ee_steps": int(grp.attrs["ee_steps"]),
                        "mp_steps": int(grp.attrs["mp_steps"]),
                    })
                    saved_total += 1
            os.remove(sp)
            os.remove(jp)

    return saved_total, saved_meta, {"totals": totals, "all_episodes": all_episodes}


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Gate G2-a Step 1: CPU MP generation & pd_ee_delta_pose conversion")
    p.add_argument("--env-id", type=str, default="PegInsertionSide2mm-v1")
    p.add_argument("--num-traj", type=int, default=50, help="Number of verified trajectories to save")
    p.add_argument("--start-seed", type=int, default=0)
    p.add_argument("--seed-stride", type=int, default=1000, help="Seed offset between worker processes")
    p.add_argument("--max-attempts-per-proc", type=int, default=400)
    p.add_argument("--num-procs", type=int, default=2)
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--out-name", type=str, default="peg2mm_pd_ee_delta_pose.h5")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_dir / "_tmp_shards"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    t_wall0 = time.perf_counter()
    num_procs = max(1, min(args.num_procs, args.num_traj))
    base_n = args.num_traj // num_procs
    rem = args.num_traj % num_procs

    worker_jobs = []
    for i in range(num_procs):
        n_i = base_n + (1 if i < rem else 0)
        seed_i = args.start_seed + i * args.seed_stride
        worker_jobs.append((i, args.env_id, n_i, seed_i, args.max_attempts_per_proc, str(tmp_dir)))

    print(
        f"=== Gate G2-a Step 1 (CPU) ===\n"
        f"env_id={args.env_id}, target_traj={args.num_traj}, num_procs={num_procs}, out_dir={out_dir}",
        flush=True,
    )

    if num_procs == 1:
        shard_paths = [_worker_run(worker_jobs[0])]
    else:
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=num_procs) as pool:
            shard_paths = pool.map(_worker_run, worker_jobs)

    out_h5 = str(out_dir / args.out_name)
    saved_total, saved_meta, merged = _merge_shards(shard_paths, out_h5, args.env_id)
    try:
        tmp_dir.rmdir()
    except OSError:
        pass

    t_wall = time.perf_counter() - t_wall0
    tot = merged["totals"]
    eps = merged["all_episodes"]

    ee_lens = [e["ee_steps"] for e in eps]
    mp_lens = [e["mp_steps"] for e in eps]
    sat_rates = [e["arm_action_sat_frac"] for e in eps]

    mp_rate = tot["mp_successes"] / max(1, tot["mp_attempts"])
    conv_rate = tot["conv_successes"] / max(1, tot["conv_attempts"])
    verify_rate = tot["verify_successes"] / max(1, tot["verify_attempts"])
    # End-to-end conversion+replay fidelity over MP-successful demos:
    e2e_replay_rate = tot["verify_successes"] / max(1, tot["mp_successes"])

    g2a_step1_pass = (saved_total >= min(30, args.num_traj)) and (verify_rate >= 0.90) and (e2e_replay_rate >= 0.90)

    report = {
        "env_id": args.env_id,
        "control_mode": "pd_ee_delta_pose",
        "max_episode_steps": 300,
        "num_procs": num_procs,
        "wall_time_sec": round(t_wall, 2),
        "saved_verified_trajs": saved_total,
        "h5_path": out_h5,
        "h5_size_mb": round(os.path.getsize(out_h5) / (1024 * 1024), 3),
        "counts": {
            "mp_attempts": tot["mp_attempts"],
            "mp_successes": tot["mp_successes"],
            "conv_attempts": tot["conv_attempts"],
            "conv_successes": tot["conv_successes"],
            "verify_attempts": tot["verify_attempts"],
            "verify_successes": tot["verify_successes"],
        },
        "rates": {
            "mp_success_rate": round(mp_rate, 4),
            "conv_success_rate": round(conv_rate, 4),
            "verify_strict_replay_rate": round(verify_rate, 4),
            "e2e_conv_and_replay_rate": round(e2e_replay_rate, 4),
        },
        "episode_lengths": {
            "ee_min": int(min(ee_lens)) if ee_lens else 0,
            "ee_median": float(np.median(ee_lens)) if ee_lens else 0.0,
            "ee_p95": float(np.percentile(ee_lens, 95)) if ee_lens else 0.0,
            "ee_max": int(max(ee_lens)) if ee_lens else 0,
            "mp_median": float(np.median(mp_lens)) if mp_lens else 0.0,
        },
        "action_saturation": {
            "mean_arm_sat_frac": round(float(np.mean(sat_rates)), 4) if sat_rates else 0.0,
            "p95_arm_sat_frac": round(float(np.percentile(sat_rates, 95)), 4) if sat_rates else 0.0,
        },
        "throughput": {
            "sec_per_verified_traj_wall": round(t_wall / max(1, saved_total), 3),
            "extrapolated_500_traj_min": round((t_wall / max(1, saved_total)) * 500 / 60.0, 1),
            "extrapolated_1000_traj_min": round((t_wall / max(1, saved_total)) * 1000 / 60.0, 1),
        },
        "gate_g2a_criterion1_pass": bool(g2a_step1_pass),
        "saved_trajectories": saved_meta,
        "all_attempted_conversions": eps,
    }

    report_path = out_dir / "g2a_step1_report.json"
    with open(report_path, "w", encoding="utf-8") as rf:
        json.dump(report, rf, indent=2)

    print("\n=== Gate G2-a Step 1 Summary ===", flush=True)
    print(f"Saved verified trajectories : {saved_total}/{args.num_traj} ({report['h5_size_mb']} MB)", flush=True)
    print(f"MP success rate             : {tot['mp_successes']}/{tot['mp_attempts']} = {mp_rate:.1%}", flush=True)
    print(f"Conversion success rate     : {tot['conv_successes']}/{tot['conv_attempts']} = {conv_rate:.1%}", flush=True)
    print(f"Strict action replay rate   : {tot['verify_successes']}/{tot['verify_attempts']} = {verify_rate:.1%} (e2e={e2e_replay_rate:.1%}, threshold >=90%)", flush=True)
    print(f"EE episode len (min/p50/p95/max): {report['episode_lengths']['ee_min']} / {report['episode_lengths']['ee_median']:.1f} / {report['episode_lengths']['ee_p95']:.1f} / {report['episode_lengths']['ee_max']} (limit 300)", flush=True)
    print(f"Arm action saturation (mean/p95): {report['action_saturation']['mean_arm_sat_frac']:.2%} / {report['action_saturation']['p95_arm_sat_frac']:.2%}", flush=True)
    print(f"Wall time                   : {t_wall:.1f}s ({report['throughput']['sec_per_verified_traj_wall']:.2f} s/traj; 1000 trajs ~ {report['throughput']['extrapolated_1000_traj_min']:.1f} min)", flush=True)
    print(f"Gate G2-a Criterion 1       : {'PASS' if g2a_step1_pass else 'FAIL'}", flush=True)
    print(f"Report written to           : {report_path}", flush=True)


if __name__ == "__main__":
    main()
