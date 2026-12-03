"""Joint 15-min Colab G4 (RTX PRO 6000) Smoke & Diagnostic Suite (Section 五 of G2A_AUDIT_FIX_LIST.md).

Verifies all GPU-runtime-dependent audit items in a single structured run using
the existing 50 verified Step-1 demos (`peg2mm_pd_ee_delta_pose.h5`):
  1. p04_gpu_replay   : Replay all 50 CPU demos on physx_cuda (B=1 & B=8); compare
                        strict final success, TCP/peg-head drift (mm), per_scene_id,
                        agent_pos shape, and batched float32 surface residual.
  2. p12_p11_diag     : Single GPU-rendered pass over the 50 demos measuring:
                        - P1-2: Per-camera occlusion audit at seed=6 step=70..74
                                + tip_zero / rim_zero / both_zero rates across demos.
                        - P1-1: Table actor share & z_min in {-0.005, +0.003, +0.005}
                                ablation (raw counts, FPS@1024 & LoD@1024 coverage).
                        - P0-5: Equal-volume box_ctrl + peg_tail counts & shortfall.
  3. p02_init_manifest: Freeze 100-ep held-out manifest (seeds 100000..100999) and
                        verify exact fingerprint restoration on physx_cuda across
                        B=1, B=2, B=16, and shuffled B=16 ordering.
  4. p01_dp3_roundtrip: Run Step 2 (10 eps, fps+lod) -> Step 3 (real official DP3
                        @47385d9, 4 steps + interrupt + 4 steps --resume) -> Step 4
                        (two runs on frozen manifest verifying determinism, normalizer
                        keys, ~4x render savings) + P0-7 mismatch rejection tests.

Usage:
  python experiments/E16_maniskill_lod/step2b_g4_smoke_and_diag.py \
      --traj-path /content/drive/MyDrive/771_plan23/g2a/peg2mm_pd_ee_delta_pose.h5 \
      --dp3-repo /content/3D-Diffusion-Policy \
      --work-dir /content/g4_smoke \
      --out-dir /content/drive/MyDrive/771_plan23/g2a/g4_smoke_report
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

try:
    import gymnasium as gym
    import h5py
except ImportError:
    gym = None  # type: ignore[assignment]
    h5py = None  # type: ignore[assignment]

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import envs_ms  # noqa: E402
import samplers_ms  # noqa: E402


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, path)


def _summ(vals: Sequence[float]) -> Dict[str, Optional[float]]:
    arr = np.asarray(vals, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return {"n": 0, "p10": None, "p50": None, "p90": None, "p95": None, "mean": None}
    return {
        "n": int(len(arr)),
        "p10": round(float(np.percentile(arr, 10)), 4),
        "p50": round(float(np.percentile(arr, 50)), 4),
        "p90": round(float(np.percentile(arr, 90)), 4),
        "p95": round(float(np.percentile(arr, 95)), 4),
        "mean": round(float(np.mean(arr)), 4),
    }


def _load_h5_trajs(traj_path: str, max_eps: int = 0) -> Tuple[str, List[Dict[str, Any]]]:
    trajs: List[Dict[str, Any]] = []
    with h5py.File(traj_path, "r") as hf:
        env_id = str(hf.attrs.get("env_id", "PegInsertionSide2mm-v1"))
        keys = sorted(hf.keys(), key=lambda s: int(s.split("_")[1]))
        if max_eps > 0:
            keys = keys[:max_eps]
        for k in keys:
            grp = hf[k]
            trajs.append(
                {
                    "key": k,
                    "seed": int(grp.attrs["seed"]),
                    "actions": grp["actions"][...].astype(np.float32),
                }
            )
    return env_id, trajs


# ---------------------------------------------------------------------------
# Check 1: P0-4 CPU vs physx_cuda (B=1 and B=8) replay fidelity
# Split across fresh processes because SAPIEN 3 forbids enabling GPU PhysX
# after CPU PhysX has already been initialized in the same process.
# ---------------------------------------------------------------------------

def run_check_p04_cpu_collect(
    env_id: str,
    trajs: List[Dict[str, Any]],
    cache_pt: Path,
) -> None:
    print(f"\n=== [Check 1a / P0-4] physx_cpu Reference Replay ({len(trajs)} eps) ===", flush=True)
    t0 = time.perf_counter()
    cpu_env = gym.make(
        env_id,
        num_envs=1,
        obs_mode="none",
        reward_mode="none",
        control_mode="pd_ee_delta_pose",
        render_mode=None,
        sim_backend="physx_cpu",
        render_backend="none",
        reconfiguration_freq=1,
    )
    cpu_refs: List[Dict[str, Any]] = []
    try:
        for tr in trajs:
            cpu_env.reset(seed=tr["seed"], options={"reconfigure": True})
            init_fp = envs_ms.extract_init_fingerprint(cpu_env, env_idx=0)
            init_sd = envs_ms._state_dict_to_numpy(cpu_env.unwrapped.get_state_dict())
            tcp_trace = []
            head_trace = []
            for act in tr["actions"]:
                cpu_env.step(act)
                tcp_p = envs_ms._to_numpy(cpu_env.unwrapped.agent.tcp.pose.p)[0].astype(np.float32)
                head_p = envs_ms._to_numpy(cpu_env.unwrapped.peg_head_pose.p)[0].astype(np.float32)
                tcp_trace.append(tcp_p)
                head_trace.append(head_p)
            end_m = envs_ms.compute_peg_stage_metrics(cpu_env, env_idx=0)
            cpu_refs.append(
                {
                    "seed": tr["seed"],
                    "actions": tr["actions"],
                    "fingerprint": init_fp,
                    "env_state": init_sd,
                    "tcp_trace": np.stack(tcp_trace, axis=0),
                    "head_trace": np.stack(head_trace, axis=0),
                    "success_final": bool(end_m["success"]),
                    "final_depth_mm": round(float(end_m["insertion_depth_m"]) * 1000.0, 3),
                    "final_lateral_mm": round(float(end_m["lateral_err_m"]) * 1000.0, 3),
                }
            )
    finally:
        cpu_env.close()

    cpu_ok = sum(1 for r in cpu_refs if r["success_final"])
    print(f"  [CPU B=1] strict final success: {cpu_ok}/{len(cpu_refs)} ({time.perf_counter()-t0:.1f}s)", flush=True)
    torch.save({"cpu_wall_sec": time.perf_counter() - t0, "cpu_refs": cpu_refs}, cache_pt)


def run_check_p04_gpu_verify(
    env_id: str,
    cache_pt: Path,
    batch_b: int = 8,
    batch_max_eps: int = 16,
) -> Dict[str, Any]:
    blob = torch.load(cache_pt, map_location="cpu", weights_only=False)
    cpu_refs: List[Dict[str, Any]] = blob["cpu_refs"]
    cpu_wall = float(blob.get("cpu_wall_sec", 0.0))
    cpu_ok = sum(1 for r in cpu_refs if r["success_final"])

    print(f"\n=== [Check 1b / P0-4] physx_cuda Replay (B=1 x {len(cpu_refs)}, B={batch_b} x {min(batch_max_eps, len(cpu_refs))}) ===", flush=True)
    t0 = time.perf_counter()

    # 1b. physx_cuda B=1 replay restoring exact frozen CPU initial state
    gpu1_env = gym.make(
        env_id,
        num_envs=1,
        obs_mode="none",
        reward_mode="none",
        control_mode="pd_ee_delta_pose",
        render_mode=None,
        sim_backend="physx_cuda",
        render_backend="gpu",
        reconfiguration_freq=1,
    )
    gpu1_records: List[Dict[str, Any]] = []
    tcp_drifts_mm: List[float] = []
    head_drifts_mm: List[float] = []
    try:
        for ref in cpu_refs:
            envs_ms.reset_env_from_manifest_batch(gpu1_env, [ref], atol=1e-4)
            ever_grasp = False
            ever_near = False
            ever_strict = False
            ever_ok = False
            tcp_g = []
            head_g = []
            for act in ref["actions"]:
                act_t = torch.from_numpy(act[None, :]).to(device=gpu1_env.unwrapped.device, dtype=torch.float32)
                gpu1_env.step(act_t)
                m = envs_ms.compute_peg_stage_metrics(gpu1_env, env_idx=0)
                ever_grasp = ever_grasp or bool(m["is_grasped"])
                ever_near = ever_near or bool(m["is_near_hole"])
                ever_strict = ever_strict or bool(m["is_aligned_strict"])
                ever_ok = ever_ok or bool(m["success"])
                tcp_g.append(envs_ms._to_numpy(gpu1_env.unwrapped.agent.tcp.pose.p)[0].astype(np.float32))
                head_g.append(envs_ms._to_numpy(gpu1_env.unwrapped.peg_head_pose.p)[0].astype(np.float32))
            end_m = envs_ms.compute_peg_stage_metrics(gpu1_env, env_idx=0)
            tcp_err = np.linalg.norm(np.stack(tcp_g, axis=0) - ref["tcp_trace"], axis=-1) * 1000.0
            head_err = np.linalg.norm(np.stack(head_g, axis=0) - ref["head_trace"], axis=-1) * 1000.0
            tcp_drifts_mm.extend(tcp_err.tolist())
            head_drifts_mm.extend(head_err.tolist())
            gpu1_records.append(
                {
                    "seed": ref["seed"],
                    "cpu_final_ok": ref["success_final"],
                    "gpu1_final_ok": bool(end_m["success"]),
                    "gpu1_ever_ok": ever_ok,
                    "ever_grasped": ever_grasp,
                    "ever_near_hole": ever_near,
                    "ever_aligned_strict": ever_strict,
                    "tcp_drift_mean_mm": round(float(np.mean(tcp_err)), 3),
                    "tcp_drift_max_mm": round(float(np.max(tcp_err)), 3),
                    "head_drift_mean_mm": round(float(np.mean(head_err)), 3),
                    "head_drift_max_mm": round(float(np.max(head_err)), 3),
                    "final_depth_mm": round(float(end_m["insertion_depth_m"]) * 1000.0, 3),
                    "final_lateral_mm": round(float(end_m["lateral_err_m"]) * 1000.0, 3),
                }
            )
    finally:
        gpu1_env.close()

    gpu1_ok = sum(1 for r in gpu1_records if r["gpu1_final_ok"])
    gpu1_ever = sum(1 for r in gpu1_records if r["gpu1_ever_ok"])
    gpu1_fails = [r for r in gpu1_records if not r["gpu1_final_ok"]]
    print(
        f"  [GPU B=1] strict final={gpu1_ok}/{len(gpu1_records)} | ever={gpu1_ever}/{len(gpu1_records)} | "
        f"TCP drift p50/p95={np.percentile(tcp_drifts_mm, 50):.2f}/{np.percentile(tcp_drifts_mm, 95):.2f} mm | "
        f"PegHead drift p50/p95={np.percentile(head_drifts_mm, 50):.2f}/{np.percentile(head_drifts_mm, 95):.2f} mm",
        flush=True,
    )

    # 1c. physx_cuda B=batch_b batched replay + render/ID/agent_pos check
    n_b_test = min(batch_max_eps, len(cpu_refs))
    eff_b = min(batch_b, n_b_test)
    gpu_b_env = gym.make(
        env_id,
        num_envs=eff_b,
        obs_mode="none",
        reward_mode="none",
        control_mode="pd_ee_delta_pose",
        render_mode=None,
        sim_backend="physx_cuda",
        render_backend="gpu",
        reconfiguration_freq=1,
        sensor_configs=envs_ms.make_peg_sensor_configs(width=512, height=512, shader_pack="default"),
    )
    gpub_records: List[Dict[str, Any]] = []
    batched_surface_errs_mm: List[float] = []
    agent_pos_shape_ok = True
    per_scene_id_ok = True
    try:
        for start in range(0, n_b_test, eff_b):
            chunk = cpu_refs[start : start + eff_b]
            valid_b = len(chunk)
            padded = list(chunk) + [chunk[-1]] * (eff_b - valid_b)
            envs_ms.reset_env_from_manifest_batch(gpu_b_env, padded, atol=1e-4)

            st = envs_ms.extract_agent_pos(gpu_b_env)
            if st.shape != (eff_b, 16):
                agent_pos_shape_ok = False

            # Verify batched float32 rendering & per_scene_id segmentation across all slots
            pcs = envs_ms.extract_float_pointclouds_batched(gpu_b_env, need_rgb=False)
            for i in range(valid_b):
                peg_id, box_id = envs_ms.get_peg_actor_ids(gpu_b_env, env_idx=i)
                seg_i = pcs[i]["seg"]
                xyz_i = pcs[i]["xyz"]
                if not ((seg_i == peg_id).any() and (seg_i == box_id).any()):
                    per_scene_id_ok = False
                R_peg, t_peg = envs_ms._pose_to_rt(gpu_b_env.unwrapped.peg.pose, env_idx=i)
                hs = envs_ms._to_numpy(gpu_b_env.unwrapped.peg_half_sizes)[i]
                peg_pts = xyz_i[seg_i == peg_id]
                if len(peg_pts) > 10:
                    p_loc = envs_ms._world_to_local(peg_pts, R_peg, t_peg)
                    top = p_loc[p_loc[:, 2] > hs[2] - 0.002]
                    if len(top) > 5:
                        batched_surface_errs_mm.extend((np.abs(top[:, 2] - hs[2]) * 1000.0).tolist())

            # Step lockstep up to max action length in batch; evaluate each slot at its own exact T_i
            lens = [len(e["actions"]) for e in padded]
            max_t = max(lens)
            slot_done_metrics: Dict[int, Dict[str, Any]] = {}
            for t in range(max_t):
                act_mat = np.zeros((eff_b, 7), dtype=np.float32)
                for i in range(eff_b):
                    if t < lens[i]:
                        act_mat[i] = padded[i]["actions"][t]
                gpu_b_env.step(torch.from_numpy(act_mat).to(device=gpu_b_env.unwrapped.device, dtype=torch.float32))
                cur_m = envs_ms.compute_peg_stage_metrics_batched(gpu_b_env)
                for i in range(valid_b):
                    if t + 1 == lens[i]:
                        slot_done_metrics[i] = cur_m[i]

            for i in range(valid_b):
                m_end = slot_done_metrics[i]
                gpub_records.append(
                    {
                        "seed": chunk[i]["seed"],
                        "gpu_b_final_ok": bool(m_end["success"]),
                        "final_depth_mm": round(float(m_end["insertion_depth_m"]) * 1000.0, 3),
                        "final_lateral_mm": round(float(m_end["lateral_err_m"]) * 1000.0, 3),
                    }
                )
    finally:
        gpu_b_env.close()

    gpub_ok = sum(1 for r in gpub_records if r["gpu_b_final_ok"])
    surf_summ = _summ(batched_surface_errs_mm)
    print(
        f"  [GPU B={eff_b}] strict final={gpub_ok}/{len(gpub_records)} | "
        f"agent_pos_ok={agent_pos_shape_ok} | per_scene_id_ok={per_scene_id_ok} | "
        f"batched_float32_surf_p50/p95={surf_summ['p50']}/{surf_summ['p95']} mm",
        flush=True,
    )

    gpu1_rate = gpu1_ok / max(1, len(gpu1_records))
    gpub_rate = gpub_ok / max(1, len(gpub_records))
    recommendation = (
        "physx_cuda_verified_for_eval"
        if (gpu1_rate >= 0.90 and gpub_rate >= 0.90 and agent_pos_shape_ok and per_scene_id_ok)
        else "WARNING_physx_cuda_replay_diverged_use_physx_cpu_or_recollect_on_gpu"
    )
    return {
        "wall_sec": round(cpu_wall + (time.perf_counter() - t0), 2),
        "n_episodes_cpu_and_gpu1": len(cpu_refs),
        "cpu_b1_final_success": f"{cpu_ok}/{len(cpu_refs)}",
        "cpu_b1_rate": round(cpu_ok / max(1, len(cpu_refs)), 4),
        "gpu_b1_final_success": f"{gpu1_ok}/{len(gpu1_records)}",
        "gpu_b1_rate": round(gpu1_rate, 4),
        "gpu_b1_ever_success": f"{gpu1_ever}/{len(gpu1_records)}",
        "tcp_drift_mm": _summ(tcp_drifts_mm),
        "peg_head_drift_mm": _summ(head_drifts_mm),
        "gpu_b1_failures": gpu1_fails,
        "gpu_batched_B": eff_b,
        "gpu_batched_final_success": f"{gpub_ok}/{len(gpub_records)}",
        "gpu_batched_rate": round(gpub_rate, 4),
        "agent_pos_shape_ok": agent_pos_shape_ok,
        "per_scene_id_ok": per_scene_id_ok,
        "batched_float32_surface_err_mm": surf_summ,
        "recommendation": recommendation,
        "per_episode_gpu1": gpu1_records,
        "per_episode_gpub": gpub_records,
    }


# ---------------------------------------------------------------------------
# Check 2 & 3: P1-2 Per-camera Occlusion Audit + P1-1 Table Crop Ablation + P0-5 Control Check
# ---------------------------------------------------------------------------

def run_check_p12_and_p11(
    env_id: str,
    trajs: List[Dict[str, Any]],
    z_min_grid: Sequence[float] = (-0.005, 0.003, 0.005),
    focus_seed: int = 6,
    focus_steps: Sequence[int] = (70, 71, 72, 73, 74),
    ablation_stride: int = 8,
    n_points: int = 1024,
    lod_frac: float = 0.5,
) -> Dict[str, Any]:
    print(f"\n=== [Check 2 & 3 / P1-2, P1-1, P0-5] Occlusion Audit & Table Crop Ablation ({len(trajs)} eps) ===", flush=True)
    t0 = time.perf_counter()

    env = gym.make(
        env_id,
        num_envs=1,
        obs_mode="none",
        reward_mode="none",
        control_mode="pd_ee_delta_pose",
        render_mode=None,
        sim_backend="physx_cpu",
        render_backend="gpu",
        reconfiguration_freq=1,
        sensor_configs=envs_ms.make_peg_sensor_configs(width=512, height=512, shader_pack="default"),
    )

    focus_audits: List[Dict[str, Any]] = []
    # Aggregate zero-visibility & equal-volume control stats on ALL alignment frames at default z_min=-0.005
    align_counts = defaultdict(list)
    per_ep_both_zero: List[Dict[str, Any]] = []

    # z_min ablation metrics (collected on strided alignment frames for speed)
    z_stats: Dict[str, Dict[str, List[float]]] = {f"{z:+.3f}": defaultdict(list) for z in z_min_grid}
    broad_crop = envs_ms.make_crop_bounds(z_min=min(z_min_grid))
    align_frame_counter = 0

    try:
        for ep_i, tr in enumerate(trajs):
            seed = tr["seed"]
            env.reset(seed=seed, options={"reconfigure": True})
            ep_cache = envs_ms.build_peg_episode_cache(env, env_idx=0)
            table_id = envs_ms.get_table_actor_id(env, env_idx=0)
            ep_align = 0
            ep_both_zero = 0

            for step_i, act in enumerate(tr["actions"]):
                stage = envs_ms.compute_peg_stage_metrics(env, env_idx=0)
                is_align = bool(stage["is_near_hole"])
                is_focus = (seed == focus_seed) and (step_i in focus_steps)

                if is_focus:
                    per_cam = envs_ms.audit_frame_per_camera(
                        env,
                        env_idx=0,
                        crop_bounds=envs_ms.DEFAULT_PEG_CROP_BOUNDS,
                    )
                    focus_audits.append(
                        {
                            "seed": seed,
                            "step": step_i,
                            "stage": {
                                "is_grasped": stage["is_grasped"],
                                "is_near_hole": stage["is_near_hole"],
                                "insertion_depth_mm": round(float(stage["insertion_depth_m"]) * 1000.0, 2),
                                "lateral_err_mm": round(float(stage["lateral_err_m"]) * 1000.0, 2),
                                "ang_err_deg": round(float(np.degrees(stage["ang_err_rad"])), 2),
                            },
                            "cameras": per_cam,
                        }
                    )

                if is_align:
                    ep_align += 1
                    pc = envs_ms.extract_float_pointclouds_batched(
                        env, crop_bounds=broad_crop, need_rgb=False
                    )[0]
                    xyz_all = pc["xyz"]
                    seg_all = pc["seg"]
                    masks_all = envs_ms.compute_peg_part_masks(env, xyz_all, seg_all, env_idx=0, cache=ep_cache)

                    # Full alignment stats at default z_min=-0.005
                    keep_def = xyz_all[:, 2] >= -0.005
                    n_tip = int(masks_all["peg_tip"][keep_def].sum())
                    n_rim = int(masks_all["hole_rim"][keep_def].sum())
                    n_crit = int(masks_all["critical"][keep_def].sum())
                    n_ctrl = int(masks_all["control"][keep_def].sum())
                    n_tail = int(masks_all["peg_tail"][keep_def].sum())
                    n_bctrl = int(masks_all["box_ctrl"][keep_def].sum())
                    n_tot = int(keep_def.sum())
                    n_tbl = int((seg_all[keep_def] == table_id).sum()) if table_id is not None else 0

                    align_counts["raw_total"].append(n_tot)
                    align_counts["raw_table_frac"].append(n_tbl / max(1, n_tot))
                    align_counts["raw_peg_tip"].append(n_tip)
                    align_counts["raw_hole_rim"].append(n_rim)
                    align_counts["raw_crit"].append(n_crit)
                    align_counts["raw_ctrl"].append(n_ctrl)
                    align_counts["raw_peg_tail"].append(n_tail)
                    align_counts["raw_box_ctrl"].append(n_bctrl)
                    align_counts["peg_tip_zero"].append(1.0 if n_tip == 0 else 0.0)
                    align_counts["hole_rim_zero"].append(1.0 if n_rim == 0 else 0.0)
                    align_counts["both_zero"].append(1.0 if n_crit == 0 else 0.0)
                    align_counts["ctrl_shortfall"].append(1.0 if (n_crit > 0 and n_ctrl < min(int(round(n_points * lod_frac)), n_crit)) else 0.0)
                    if n_crit == 0:
                        ep_both_zero += 1

                    # Strided z_min crop ablation with actual FPS / LoD / LoD-ctrl sampling
                    if align_frame_counter % ablation_stride == 0:
                        frame_seed = seed * 1000 + step_i
                        for z_min in z_min_grid:
                            zk = f"{z_min:+.3f}"
                            keep = xyz_all[:, 2] >= z_min
                            xyz_z = xyz_all[keep]
                            seg_z = seg_all[keep]
                            crit_z = masks_all["critical"][keep]
                            ctrl_z = masks_all["control"][keep]
                            tip_z = masks_all["peg_tip"][keep]
                            rim_z = masks_all["hole_rim"][keep]
                            tbl_z = (seg_z == table_id) if table_id is not None else np.zeros(len(xyz_z), dtype=bool)

                            if len(xyz_z) == 0:
                                continue
                            res_idx = samplers_ms.sample_all_methods(
                                xyz_z,
                                n_budget=n_points,
                                critical_mask=crit_z,
                                control_mask=ctrl_z,
                                lod_frac=lod_frac,
                                seed=frame_seed,
                                methods=("fps", "lod", "lod_ctrl"),
                            )
                            z_stats[zk]["raw_total"].append(len(xyz_z))
                            z_stats[zk]["raw_table_frac"].append(float(tbl_z.mean()) if len(xyz_z) else 0.0)
                            z_stats[zk]["raw_peg_tip"].append(int(tip_z.sum()))
                            z_stats[zk]["raw_hole_rim"].append(int(rim_z.sum()))
                            z_stats[zk]["raw_crit"].append(int(crit_z.sum()))
                            z_stats[zk]["raw_ctrl"].append(int(ctrl_z.sum()))
                            z_stats[zk]["both_zero"].append(1.0 if not crit_z.any() else 0.0)

                            for m in ("fps", "lod", "lod_ctrl"):
                                idx_m = res_idx[m]
                                z_stats[zk][f"{m}_crit_pts"].append(int(crit_z[idx_m].sum()))
                                z_stats[zk][f"{m}_table_frac"].append(float(tbl_z[idx_m].mean()))
                                if crit_z.any():
                                    cov = samplers_ms.critical_coverage(xyz_z, idx_m, crit_z, taus_m=(0.002, 0.005))
                                    z_stats[zk][f"{m}_cov_2mm"].append(cov["cov_2mm"])
                                    z_stats[zk][f"{m}_cov_5mm"].append(cov["cov_5mm"])
                    align_frame_counter += 1

                env.step(act)

            per_ep_both_zero.append(
                {
                    "ep_idx": ep_i,
                    "seed": seed,
                    "align_frames": ep_align,
                    "both_zero_frames": ep_both_zero,
                    "both_zero_frac": round(ep_both_zero / max(1, ep_align), 4),
                }
            )
            if (ep_i + 1) % 10 == 0 or (ep_i + 1) == len(trajs):
                print(
                    f"  [Diag] ep {ep_i+1}/{len(trajs)} | align_frames={align_frame_counter} | elapsed={time.perf_counter()-t0:.1f}s",
                    flush=True,
                )
    finally:
        env.close()

    z_ablation_summary = {zk: {k: _summ(v) for k, v in d.items()} for zk, d in z_stats.items()}
    align_all_summary = {k: _summ(v) for k, v in align_counts.items()}

    print("  [P1-1 Table Crop Ablation Summary]", flush=True)
    for zk, d in z_ablation_summary.items():
        print(
            f"    z_min={zk}m | raw_tot={d['raw_total']['p50']} (tbl={d['raw_table_frac']['p50']}) | "
            f"raw_crit={d['raw_crit']['p50']} (zero={d['both_zero']['mean']}) | "
            f"FPS crit={d['fps_crit_pts']['p50']} cov2={d['fps_cov_2mm']['p50']} tbl={d['fps_table_frac']['p50']} | "
            f"LoD crit={d['lod_crit_pts']['p50']} cov2={d['lod_cov_2mm']['p50']}",
            flush=True,
        )

    return {
        "wall_sec": round(time.perf_counter() - t0, 2),
        "total_alignment_frames": align_frame_counter,
        "default_zmin_all_alignment_stats": align_all_summary,
        "p12_focus_seed_audits": focus_audits,
        "p12_per_episode_both_zero": per_ep_both_zero,
        "p11_z_min_crop_ablation": z_ablation_summary,
    }


# ---------------------------------------------------------------------------
# Check 4: P0-2 Frozen Held-out Init Manifest across B=1, B=2, B=16, Shuffled
# Split into CPU freeze subprocess + GPU verify subprocess for SAPIEN isolation.
# ---------------------------------------------------------------------------

def run_check_p02_freeze_cpu(
    env_id: str,
    manifest_h5_path: str,
    start_seed: int = 100_000,
    num_episodes: int = 100,
) -> None:
    print(f"\n=== [Check 4a / P0-2] Freezing Held-out Manifest on physx_cpu ({num_episodes} eps) ===", flush=True)
    t0 = time.perf_counter()
    seeds = [start_seed + i for i in range(num_episodes)]
    envs_ms.save_init_manifest(env_id, seeds, manifest_h5_path, sim_backend="physx_cpu")
    print(f"  Frozen {len(seeds)} episodes -> {manifest_h5_path} ({time.perf_counter()-t0:.1f}s)", flush=True)


def run_check_p02_verify_gpu(
    env_id: str,
    manifest_h5_path: str,
) -> Dict[str, Any]:
    print(f"\n=== [Check 4b / P0-2] Verifying Manifest Restore on physx_cuda (B=1/2/16/shuffled) ===", flush=True)
    t0 = time.perf_counter()
    mdata = envs_ms.load_init_manifest(manifest_h5_path)
    eps = mdata["episodes"]
    seeds = [int(e["seed"]) for e in eps]

    checks: Dict[str, Any] = {}
    configs = [
        ("gpu_B1", 1, eps[:4]),
        ("gpu_B2", 2, eps[:4]),
        ("gpu_B16_ordered", 16, eps[:16]),
        ("gpu_B16_shuffled", 16, [eps[i] for i in [15, 3, 12, 0, 9, 6, 14, 1, 11, 4, 8, 2, 13, 5, 10, 7]]),
    ]
    all_ok = True
    for label, b_sz, subset in configs:
        env = gym.make(
            env_id,
            num_envs=b_sz,
            obs_mode="none",
            reward_mode="none",
            control_mode="pd_ee_delta_pose",
            render_mode=None,
            sim_backend="physx_cuda",
            render_backend="gpu",
            reconfiguration_freq=1,
        )
        max_d = 0.0
        ok_flag = True
        err_msg = None
        try:
            for start in range(0, len(subset), b_sz):
                batch = subset[start : start + b_sz]
                diffs = envs_ms.reset_env_from_manifest_batch(env, batch, atol=1e-4)
                for d in diffs:
                    if d:
                        max_d = max(max_d, max(d.values()))
        except Exception as e:
            ok_flag = False
            err_msg = repr(e)
            all_ok = False
        finally:
            env.close()
        checks[label] = {"pass": ok_flag, "max_fingerprint_diff": round(max_d, 7), "error": err_msg}
        print(f"  [{label}] pass={ok_flag} max_diff={max_d:.2e}", flush=True)

    return {
        "wall_sec": round(time.perf_counter() - t0, 2),
        "manifest_path": manifest_h5_path,
        "num_episodes": len(eps),
        "seed_range": [seeds[0], seeds[-1]],
        "all_pass": all_ok,
        "batch_restore_checks": checks,
    }


# ---------------------------------------------------------------------------
# Check 5: P0-1 / P0-7 / P1-4 / P1-7 / P1-9 / P1-10 Real Official DP3 Roundtrip
# ---------------------------------------------------------------------------

def _run_subproc(cmd: List[str], expect_success: bool = True) -> Dict[str, Any]:
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    dt = round(time.perf_counter() - t0, 2)
    ok = (proc.returncode == 0) if expect_success else (proc.returncode != 0)
    if not ok:
        print(f"  [SUBPROC FAILED] rc={proc.returncode} cmd={' '.join(cmd)}", flush=True)
        print("  STDOUT tail:", proc.stdout[-1200:], flush=True)
        print("  STDERR tail:", proc.stderr[-1200:], flush=True)
    return {
        "ok": ok,
        "returncode": proc.returncode,
        "wall_sec": dt,
        "stdout_tail": proc.stdout[-600:],
        "stderr_tail": proc.stderr[-600:],
    }


def run_check_p01_dp3_roundtrip(
    traj_path: str,
    dp3_repo: str,
    manifest_h5_path: str,
    work_dir: Path,
    eval_sim_backend: str = "physx_cuda",
) -> Dict[str, Any]:
    print("\n=== [Check 5 / P0-1, P0-7, P1-4, P1-7, P1-10] Real Official DP3 Roundtrip ===", flush=True)
    t0 = time.perf_counter()
    py = sys.executable

    zarr_dir = work_dir / "dp3_smoke_zarr"
    s2_out = work_dir / "dp3_smoke_s2_out"
    train_dir = work_dir / "dp3_smoke_train"
    eval_json_1 = work_dir / "dp3_smoke_eval_run1.json"
    eval_json_2 = work_dir / "dp3_smoke_eval_run2.json"
    lod_zarr = zarr_dir / "PegInsertionSide2mm-v1_lod_n1024.zarr"
    shared_norm = zarr_dir / "PegInsertionSide2mm-v1_shared_normalizer.npz"

    reuse_zarr = (
        os.environ.get("REUSE_SMOKE_ZARR") == "1"
        and lod_zarr.exists()
        and shared_norm.exists()
        and (zarr_dir / "PegInsertionSide2mm-v1_dataset_manifest.json").exists()
    )
    if train_dir.exists():
        shutil.rmtree(train_dir)
    train_dir.mkdir(parents=True, exist_ok=True)

    if reuse_zarr:
        s2_res = {"ok": True, "returncode": 0, "wall_sec": 0.0, "reused_existing_zarr": True}
        print("  [Step 2 10-ep zarr] reused existing verified zarr (REUSE_SMOKE_ZARR=1)", flush=True)
    else:
        for d in (zarr_dir, s2_out):
            if d.exists():
                shutil.rmtree(d)
            d.mkdir(parents=True, exist_ok=True)
        # 5a. Build verified 10-ep Zarr (fps + lod) with new Step 2
        s2_res = _run_subproc(
            [
                py,
                str(_THIS_DIR / "step2_render_and_audit_g2a.py"),
                "--traj-path",
                traj_path,
                "--out-dir",
                str(s2_out),
                "--zarr-dir",
                str(zarr_dir),
                "--mode",
                "pilot",
                "--max-traj",
                "10",
                "--min-episodes",
                "10",
                "--methods",
                "fps,lod",
                "--sample-workers",
                "8",
                "--diag-plots",
                "1",
                "--overwrite",
            ]
        )
        print(f"  [Step 2 10-ep zarr] ok={s2_res['ok']} ({s2_res['wall_sec']}s)", flush=True)

    # 5b. Step 3 real official DP3: run 4 steps of 8-step cosine schedule, stop early, then --resume to 8!
    s3_part1 = _run_subproc(
        [
            py,
            str(_THIS_DIR / "step3_train_dp3_g2b.py"),
            "--dp3-repo",
            dp3_repo,
            "--zarr-path",
            str(lod_zarr),
            "--shared-norm",
            str(shared_norm),
            "--sampler",
            "lod",
            "--seed",
            "42",
            "--batch-size",
            "32",
            "--num-workers",
            "2",
            "--max-steps",
            "8",
            "--stop-after-steps",
            "4",
            "--log-every-steps",
            "2",
            "--val-every-steps",
            "4",
            "--out-dir",
            str(train_dir),
        ]
    )
    print(f"  [Step 3 part1 (0->4)] ok={s3_part1['ok']} ({s3_part1['wall_sec']}s)", flush=True)

    resume_ckpt_path = train_dir / "resume_latest.pt"
    resume_meta = {}
    if resume_ckpt_path.exists():
        rck = torch.load(resume_ckpt_path, map_location="cpu", weights_only=False)
        resume_meta = {
            "global_step": int(rck.get("global_step", -1)),
            "ema_optimization_step": int(rck.get("ema_optimization_step", -1)),
            "has_optimizer": "optimizer_state_dict" in rck,
            "has_scheduler": "lr_scheduler_state_dict" in rck,
            "has_rng_state": "rng_state" in rck,
        }

    s3_part2 = _run_subproc(
        [
            py,
            str(_THIS_DIR / "step3_train_dp3_g2b.py"),
            "--dp3-repo",
            dp3_repo,
            "--zarr-path",
            str(lod_zarr),
            "--shared-norm",
            str(shared_norm),
            "--sampler",
            "lod",
            "--seed",
            "42",
            "--batch-size",
            "32",
            "--num-workers",
            "2",
            "--max-steps",
            "8",
            "--log-every-steps",
            "2",
            "--val-every-steps",
            "4",
            "--resume",
            str(resume_ckpt_path),
            "--out-dir",
            str(train_dir),
        ]
    )
    print(f"  [Step 3 part2 (resume 4->8)] ok={s3_part2['ok']} ({s3_part2['wall_sec']}s)", flush=True)

    final_ckpt_path = train_dir / "ckpt_final.pt"
    final_meta = {}
    if final_ckpt_path.exists():
        fck = torch.load(final_ckpt_path, map_location="cpu", weights_only=False)
        final_meta = {
            "global_step": int(fck.get("global_step", -1)),
            "ema_optimization_step": int(fck.get("ema_optimization_step", -1)),
            "dp3_git_commit": fck.get("config", {}).get("dp3_git_commit"),
            "normalizer_sha256": fck.get("config", {}).get("normalizer_sha256"),
        }

    # 5c. Step 4 fresh process reload + 2x run determinism check + render-savings check
    s4_cmd_base = [
        py,
        str(_THIS_DIR / "step4_eval_dp3_g2b.py"),
        "--dp3-repo",
        dp3_repo,
        "--ckpt",
        str(final_ckpt_path),
        "--init-manifest",
        manifest_h5_path,
        "--sim-backend",
        eval_sim_backend,
        "--num-episodes",
        "4",
        "--num-envs",
        "4" if eval_sim_backend == "physx_cuda" else "1",
        "--max-steps",
        "24",
    ]
    s4_run1 = _run_subproc(s4_cmd_base + ["--out-json", str(eval_json_1)])
    s4_run2 = _run_subproc(s4_cmd_base + ["--out-json", str(eval_json_2)])
    print(f"  [Step 4 run1/run2] ok={s4_run1['ok']}/{s4_run2['ok']} ({s4_run1['wall_sec']}s / {s4_run2['wall_sec']}s)", flush=True)

    determinism_ok = False
    render_ratio = None
    if eval_json_1.exists() and eval_json_2.exists():
        e1 = json.loads(eval_json_1.read_text(encoding="utf-8"))
        e2 = json.loads(eval_json_2.read_text(encoding="utf-8"))
        determinism_ok = (e1["episodes"] == e2["episodes"])
        render_ratio = round(e1["total_render_captures"] / max(1, e1["total_sim_steps"]), 4)
        print(
            f"  [Step 4 checks] determinism_ok={determinism_ok} | "
            f"renders={e1['total_render_captures']}/{e1['total_sim_steps']} (ratio={render_ratio})",
            flush=True,
        )

    # 5d. P0-7 negative tests: swapped sampler MUST fail in both Step 3 and Step 4!
    p07_s3_reject = _run_subproc(
        [
            py,
            str(_THIS_DIR / "step3_train_dp3_g2b.py"),
            "--dp3-repo",
            dp3_repo,
            "--zarr-path",
            str(lod_zarr),
            "--shared-norm",
            str(shared_norm),
            "--sampler",
            "fps",  # intentional mismatch with lod_zarr!
            "--max-steps",
            "2",
            "--out-dir",
            str(work_dir / "should_fail_s3"),
        ],
        expect_success=False,
    )
    p07_s4_reject = _run_subproc(
        [
            py,
            str(_THIS_DIR / "step4_eval_dp3_g2b.py"),
            "--dp3-repo",
            dp3_repo,
            "--ckpt",
            str(final_ckpt_path),
            "--sampler",
            "fps",  # intentional mismatch with lod ckpt without --allow-cross-eval!
            "--init-manifest",
            manifest_h5_path,
            "--num-episodes",
            "2",
            "--num-envs",
            "2",
            "--max-steps",
            "8",
            "--out-json",
            str(work_dir / "should_fail_s4.json"),
        ],
        expect_success=False,
    )
    print(
        f"  [P0-7 negative tests] s3_rejected={p07_s3_reject['ok']} | s4_rejected={p07_s4_reject['ok']}",
        flush=True,
    )

    all_pass = (
        s2_res["ok"]
        and s3_part1["ok"]
        and s3_part2["ok"]
        and resume_meta.get("global_step") == 4
        and resume_meta.get("ema_optimization_step") == 4
        and final_meta.get("global_step") == 8
        and final_meta.get("ema_optimization_step") == 8
        and s4_run1["ok"]
        and s4_run2["ok"]
        and determinism_ok
        and (render_ratio is not None and render_ratio <= 0.35)
        and p07_s3_reject["ok"]
        and p07_s4_reject["ok"]
    )
    return {
        "wall_sec": round(time.perf_counter() - t0, 2),
        "all_pass": all_pass,
        "step2_10ep": s2_res,
        "step3_part1": s3_part1,
        "resume_ckpt_meta": resume_meta,
        "step3_part2_resume": s3_part2,
        "final_ckpt_meta": final_meta,
        "step4_run1": s4_run1,
        "step4_run2": s4_run2,
        "step4_two_run_determinism_ok": determinism_ok,
        "step4_render_to_sim_step_ratio": render_ratio,
        "p07_step3_mismatch_rejected": p07_s3_reject["ok"],
        "p07_step4_mismatch_rejected": p07_s4_reject["ok"],
    }


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Joint 15-min Colab G4 Smoke & Diagnostic Suite")
    p.add_argument("--traj-path", type=str, required=True, help="Verified Step-1 H5 (e.g. peg2mm_pd_ee_delta_pose.h5)")
    p.add_argument("--dp3-repo", type=str, required=True, help="Unmodified 3D-Diffusion-Policy repo (@47385d9)")
    p.add_argument("--work-dir", type=str, default="/content/g4_smoke")
    p.add_argument("--out-dir", type=str, required=True, help="Directory to save g4_joint_smoke_report.json & heldout_2mm_100.h5")
    p.add_argument(
        "--checks",
        type=str,
        default="p04_gpu_replay,p12_p11_diag,p02_init_manifest,p01_dp3_roundtrip",
        help="Comma-separated checks to run",
    )
    p.add_argument("--max-eps", type=int, default=0, help="Optional cap on H5 episodes (0=all 50)")
    p.add_argument("--manifest-episodes", type=int, default=100)
    p.add_argument("--internal-subtask", type=str, default=None, help=argparse.SUPPRESS)
    return p.parse_args(argv)


def _run_isolated_subtask(args: argparse.Namespace, subtask: str) -> None:
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--traj-path",
        args.traj_path,
        "--dp3-repo",
        args.dp3_repo,
        "--work-dir",
        args.work_dir,
        "--out-dir",
        args.out_dir,
        "--max-eps",
        str(args.max_eps),
        "--manifest-episodes",
        str(args.manifest_episodes),
        "--internal-subtask",
        subtask,
    ]
    subprocess.run(cmd, check=True)


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    checks = [c.strip() for c in args.checks.split(",") if c.strip()]
    work_dir = Path(args.work_dir)
    out_dir = Path(args.out_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    env_id, trajs = _load_h5_trajs(args.traj_path, max_eps=args.max_eps)
    manifest_h5 = str(out_dir / f"heldout_{env_id.replace('-v1', '')}_{args.manifest_episodes}.h5")
    p04_cache_pt = work_dir / "p04_cpu_refs.pt"

    # Internal isolated worker entrypoints (each gets a clean SAPIEN PhysX CPU or GPU context)
    if args.internal_subtask == "p04_cpu":
        run_check_p04_cpu_collect(env_id, trajs, p04_cache_pt)
        return
    if args.internal_subtask == "p04_gpu":
        res = run_check_p04_gpu_verify(env_id, p04_cache_pt)
        _atomic_write_json(work_dir / "res_p04.json", res)
        return
    if args.internal_subtask == "p12_p11":
        res = run_check_p12_and_p11(env_id, trajs)
        _atomic_write_json(work_dir / "res_p12_p11.json", res)
        return
    if args.internal_subtask == "p02_freeze":
        run_check_p02_freeze_cpu(env_id, manifest_h5, start_seed=100_000, num_episodes=args.manifest_episodes)
        return
    if args.internal_subtask == "p02_verify":
        res = run_check_p02_verify_gpu(env_id, manifest_h5)
        _atomic_write_json(work_dir / "res_p02.json", res)
        return

    import mani_skill
    import sapien

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(
        f"=== G4 Joint Smoke & Diagnostics ===\n"
        f"GPU={gpu_name} | torch={torch.__version__} | cuda={torch.version.cuda} | "
        f"mani_skill={mani_skill.__version__} | sapien={sapien.__version__} | fpsample={samplers_ms._HAS_FPSAMPLE}\n"
        f"env={env_id} | trajs={len(trajs)} | checks={checks}",
        flush=True,
    )

    report_path = out_dir / "g4_joint_smoke_report.json"
    prior_results: Dict[str, Any] = {}
    if report_path.exists():
        try:
            prior_results = json.loads(report_path.read_text(encoding="utf-8")).get("results", {})
        except Exception:
            prior_results = {}

    t_all = time.perf_counter()
    report: Dict[str, Any] = {
        "gpu_name": gpu_name,
        "torch_version": str(torch.__version__),
        "cuda_version": str(torch.version.cuda),
        "maniskill_version": str(mani_skill.__version__),
        "sapien_version": str(sapien.__version__),
        "fpsample_enabled": bool(samplers_ms._HAS_FPSAMPLE),
        "env_id": env_id,
        "traj_path": args.traj_path,
        "n_trajs": len(trajs),
        "results": dict(prior_results),
    }

    eval_backend_for_p01 = "physx_cuda"
    if "p04_gpu_replay" in prior_results and prior_results["p04_gpu_replay"].get("gpu_b1_rate", 1.0) < 0.90:
        eval_backend_for_p01 = "physx_cpu"

    if "p04_gpu_replay" in checks:
        _run_isolated_subtask(args, "p04_cpu")
        _run_isolated_subtask(args, "p04_gpu")
        res_p04 = json.loads((work_dir / "res_p04.json").read_text(encoding="utf-8"))
        report["results"]["p04_gpu_replay"] = res_p04
        if res_p04["gpu_b1_rate"] < 0.90:
            eval_backend_for_p01 = "physx_cpu"

    if "p12_p11_diag" in checks:
        _run_isolated_subtask(args, "p12_p11")
        report["results"]["p12_p11_diag"] = json.loads((work_dir / "res_p12_p11.json").read_text(encoding="utf-8"))

    if "p02_init_manifest" in checks:
        _run_isolated_subtask(args, "p02_freeze")
        _run_isolated_subtask(args, "p02_verify")
        report["results"]["p02_init_manifest"] = json.loads((work_dir / "res_p02.json").read_text(encoding="utf-8"))

    if "p01_dp3_roundtrip" in checks:
        if not Path(manifest_h5).exists():
            _run_isolated_subtask(args, "p02_freeze")
        report["results"]["p01_dp3_roundtrip"] = run_check_p01_dp3_roundtrip(
            traj_path=args.traj_path,
            dp3_repo=args.dp3_repo,
            manifest_h5_path=manifest_h5,
            work_dir=work_dir,
            eval_sim_backend=eval_backend_for_p01,
        )

    report["total_wall_sec"] = round(time.perf_counter() - t_all, 2)
    report_path = out_dir / "g4_joint_smoke_report.json"
    _atomic_write_json(report_path, report)

    print(f"\n=== G4 Joint Smoke Complete ({report['total_wall_sec']}s) ===", flush=True)
    print(f"Saved report: {report_path}", flush=True)
    if "p02_init_manifest" in report["results"] and not report["results"]["p02_init_manifest"]["all_pass"]:
        sys.exit(1)
    if "p01_dp3_roundtrip" in report["results"] and not report["results"]["p01_dp3_roundtrip"]["all_pass"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
