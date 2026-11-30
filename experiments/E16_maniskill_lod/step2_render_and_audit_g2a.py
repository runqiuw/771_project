"""Gate G2-a Step 2 (Colab GPU: L4 / G4 RTX PRO 6000):
1. Verify SAPIEN Vulkan + default-shader float32 XYZ sub-mm precision (< 0.5 mm)
   and dual-camera (base_camera + hand_camera) registration residual.
2. Replay Step 1's converted pd_ee_delta_pose trajectories at 512x512 float32,
   audit alignment-phase critical-region visibility & FPS@1024 saturation
   (Gate G2-a Criterion 2: raw critical median >= 50 pts; FPS@1024 critical
   median <= 25 pts or 2mm/5mm coverage <= 40%).
3. Stream-write sampled zarr stores ({fps, uniform, lod, lod_ctrl}, N=1024) +
   shared pre-sampling normalizer stats, benchmark throughput & disk bytes/frame,
   and extrapolate to 500 / 1000 demos (Gate G2-a Criterion 3).

Uses a pure-CPU ``spawn`` worker pool (never touches CUDA/Vulkan) to run exact
full-resolution 512^2 sampling across all CPU cores in parallel (~8x faster
than single-threaded sampling with zero approximation).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import gymnasium as gym
import h5py
import numpy as np
import zarr

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import envs_ms  # noqa: E402
import samplers_ms  # noqa: E402
from step1_generate_and_convert import load_nested_dict_h5  # noqa: E402


def _to_np(x) -> np.ndarray:
    if hasattr(x, "detach"):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _dir_size_bytes(path: Path) -> int:
    total = 0
    for root, _, files in os.walk(path):
        for fn in files:
            total += os.path.getsize(os.path.join(root, fn))
    return total


def _sample_frame_worker(task: Tuple[Any, ...]) -> Dict[str, Any]:
    """Pure-CPU worker (safe under spawn): sample all methods & compute alignment coverage."""
    (
        xyz,
        crit_mask,
        ctrl_mask,
        peg_tip_mask,
        hole_rim_mask,
        n_points,
        lod_frac,
        seed,
        methods,
        is_align,
        return_indices,
    ) = task
    t0 = time.perf_counter()
    sampled = samplers_ms.sample_all_methods(
        xyz,
        critical_mask=crit_mask,
        control_mask=ctrl_mask,
        n_budget=n_points,
        lod_frac=lod_frac,
        seed=seed,
        methods=methods,
    )
    pcs = {m: xyz[sampled[m]].astype(np.float32, copy=False) for m in methods}
    t_samp = time.perf_counter() - t0

    align_rec = None
    if is_align:
        align_rec = {
            "raw_total": float(len(xyz)),
            "raw_crit": float(crit_mask.sum()),
            "raw_peg_tip": float(peg_tip_mask.sum()),
            "raw_hole_rim": float(hole_rim_mask.sum()),
            "raw_ctrl": float(ctrl_mask.sum()),
        }
        for m in methods:
            idx = sampled[m]
            cov = samplers_ms.critical_coverage(xyz, idx, crit_mask, taus_m=(0.002, 0.005))
            uniq = np.unique(idx)
            align_rec[f"{m}_crit_pts"] = cov["n_crit_sampled"]
            align_rec[f"{m}_peg_tip_pts"] = float(peg_tip_mask[uniq].sum())
            align_rec[f"{m}_hole_rim_pts"] = float(hole_rim_mask[uniq].sum())
            align_rec[f"{m}_cov_2mm"] = cov["cov_2mm"]
            align_rec[f"{m}_cov_5mm"] = cov["cov_5mm"]

    return {
        "pcs": pcs,
        "sampled_idx": sampled if return_indices else None,
        "align_rec": align_rec,
        "sample_sec": t_samp,
    }


def verify_float_xyz_precision(env) -> Dict[str, float]:
    """Check float32 Position precision against analytic peg AABB faces (< 0.5 mm)."""
    env.reset(seed=0)
    pc = envs_ms.extract_float_pointclouds_batched(
        env,
        camera_names=envs_ms.DEFAULT_CAMERAS,
        crop_bounds=envs_ms.DEFAULT_PEG_CROP_BOUNDS,
        need_rgb=False,
    )[0]
    xyz = pc["xyz"]
    seg = pc["seg"]
    cam_id = pc["cam_id"]
    peg_id, box_id = envs_ms.get_peg_actor_ids(env, env_idx=0)

    base_env = env.unwrapped
    half_sizes = _to_np(base_env.peg_half_sizes)[0].astype(np.float32)
    R_peg, t_peg = envs_ms._pose_to_rt(base_env.peg.pose, env_idx=0)

    peg_mask = seg == peg_id
    if not peg_mask.any():
        return {"ok": False, "reason": "No peg points rendered on seed=0"}

    p_loc = envs_ms._world_to_local(xyz[peg_mask], R_peg, t_peg)
    abs_p = np.abs(p_loc)
    outside = np.maximum(abs_p - half_sizes[None, :], 0.0)
    out_dist = np.linalg.norm(outside, axis=1)
    face_gap = np.min(np.abs(abs_p - half_sizes[None, :]), axis=1)
    surf_err = np.where(out_dist > 0, out_dist, face_gap)

    xyz_q = np.round(xyz[peg_mask] * 1000.0) / 1000.0
    p_loc_q = envs_ms._world_to_local(xyz_q, R_peg, t_peg)
    abs_pq = np.abs(p_loc_q)
    out_q = np.linalg.norm(np.maximum(abs_pq - half_sizes[None, :], 0.0), axis=1)
    fg_q = np.min(np.abs(abs_pq - half_sizes[None, :]), axis=1)
    surf_err_q = np.where(out_q > 0, out_q, fg_q)

    cam_peg = cam_id[peg_mask]
    top_face = np.abs(p_loc[:, 2] - half_sizes[2]) < 0.002
    z_base = p_loc[top_face & (cam_peg == 0), 2]
    z_hand = p_loc[top_face & (cam_peg == 1), 2]
    dual_cam_z_diff_mm = (
        float(abs(np.median(z_base) - np.median(z_hand)) * 1000.0)
        if (len(z_base) >= 10 and len(z_hand) >= 10)
        else float("nan")
    )

    p50_mm = float(np.median(surf_err) * 1000.0)
    p95_mm = float(np.percentile(surf_err, 95) * 1000.0)
    q_p50_mm = float(np.median(surf_err_q) * 1000.0)

    return {
        "ok": bool(p95_mm < 0.5),
        "n_peg_pts_seed0": int(peg_mask.sum()),
        "n_box_pts_seed0": int((seg == box_id).sum()),
        "n_base_pts_seed0": int((cam_id == 0).sum()),
        "n_hand_pts_seed0": int((cam_id == 1).sum()),
        "float_surface_err_p50_mm": round(p50_mm, 5),
        "float_surface_err_p95_mm": round(p95_mm, 5),
        "int16_mm_quant_err_p50_mm": round(q_p50_mm, 5),
        "dual_cam_peg_top_z_diff_mm": round(dual_cam_z_diff_mm, 5) if np.isfinite(dual_cam_z_diff_mm) else None,
    }


def _save_diagnostic_plot(
    out_png: Path,
    xyz: np.ndarray,
    crit: np.ndarray,
    ctrl: np.ndarray,
    sampled: Dict[str, np.ndarray],
    title: str,
) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return

    fig, axes = plt.subplots(1, 4, figsize=(18, 4.4), dpi=140)
    for ax, name in zip(axes, ["fps", "uniform", "lod", "lod_ctrl"]):
        idx = sampled[name]
        pts = xyz[idx]
        c_hit = crit[idx]
        k_hit = ctrl[idx]
        bg_hit = ~(c_hit | k_hit)

        ax.scatter(pts[bg_hit, 0], pts[bg_hit, 1], s=4, c="#9aa5b1", alpha=0.45, label="bg")
        if k_hit.any():
            ax.scatter(pts[k_hit, 0], pts[k_hit, 1], s=8, c="#2b6cb0", alpha=0.75, label=f"ctrl ({k_hit.sum()})")
        if c_hit.any():
            ax.scatter(pts[c_hit, 0], pts[c_hit, 1], s=10, c="#e53e3e", alpha=0.9, label=f"crit ({c_hit.sum()})")
        ax.set_title(f"{name.upper()} (crit={c_hit.sum()}/{crit.sum()})", fontsize=10)
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        ax.set_aspect("equal", adjustable="box")
        ax.legend(loc="upper right", fontsize=7, markerscale=1.3)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


class StreamingZarrDataset:
    """Append-only zarr store in official DP3 ReplayBuffer layout."""

    def __init__(self, path: Path, n_points: int, state_dim: int, action_dim: int) -> None:
        if path.exists():
            shutil.rmtree(path)
        self.path = path
        self.root = zarr.open(str(path), mode="w")
        self.data = self.root.create_group("data")
        self.meta = self.root.create_group("meta")
        self.pc_arr = self.data.zeros(
            "point_cloud",
            shape=(0, n_points, 3),
            chunks=(64, n_points, 3),
            dtype=np.float32,
        )
        self.state_arr = self.data.zeros(
            "state",
            shape=(0, state_dim),
            chunks=(256, state_dim),
            dtype=np.float32,
        )
        self.action_arr = self.data.zeros(
            "action",
            shape=(0, action_dim),
            chunks=(256, action_dim),
            dtype=np.float32,
        )
        self.episode_ends: List[int] = []
        self.total_steps = 0

    def append_episode(self, pcs: np.ndarray, states: np.ndarray, actions: np.ndarray) -> None:
        assert len(pcs) == len(states) == len(actions)
        self.pc_arr.append(pcs.astype(np.float32, copy=False), axis=0)
        self.state_arr.append(states.astype(np.float32, copy=False), axis=0)
        self.action_arr.append(actions.astype(np.float32, copy=False), axis=0)
        self.total_steps += len(pcs)
        self.episode_ends.append(self.total_steps)

    def finalize(self) -> None:
        self.meta.array(
            "episode_ends",
            data=np.asarray(self.episode_ends, dtype=np.int64),
            overwrite=True,
        )


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Gate G2-a Step 2: 512^2 float render audit + streaming zarr")
    p.add_argument("--traj-path", type=str, required=True, help="Step 1 converted pd_ee_delta_pose .h5")
    p.add_argument("--out-dir", type=str, required=True, help="Directory for reports & diagnostic plots")
    p.add_argument("--zarr-dir", type=str, default=None, help="Directory for streaming zarr stores")
    p.add_argument("--env-id", type=str, default=None, help="Override env_id (default read from h5 attrs)")
    p.add_argument("--width", type=int, default=512)
    p.add_argument("--height", type=int, default=512)
    p.add_argument("--n-points", type=int, default=1024)
    p.add_argument("--lod-frac", type=float, default=0.5)
    p.add_argument("--methods", type=str, default="fps,uniform,lod,lod_ctrl")
    p.add_argument("--max-traj", type=int, default=None)
    p.add_argument("--sample-workers", type=int, default=0, help="CPU spawn workers for sampling (0=auto)")
    p.add_argument("--sample-batch", type=int, default=16, help="Frames buffered per parallel sampling batch")
    p.add_argument("--no-write-zarr", action="store_true")
    p.add_argument("--diag-plots", type=int, default=3)
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    zarr_dir = Path(args.zarr_dir) if args.zarr_dir else (out_dir / "zarr")
    if not args.no_write_zarr:
        zarr_dir.mkdir(parents=True, exist_ok=True)

    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    for m in methods:
        if m not in samplers_ms.SAMPLER_NAMES:
            raise ValueError(f"Unknown method {m!r}")

    n_workers = args.sample_workers if args.sample_workers > 0 else max(1, min(10, (os.cpu_count() or 2) - 2))

    with h5py.File(args.traj_path, "r") as hf:
        env_id = args.env_id or str(hf.attrs.get("env_id", "PegInsertionSide2mm-v1"))
        traj_keys = sorted(hf.keys(), key=lambda s: int(s.split("_")[1]))
        if args.max_traj is not None:
            traj_keys = traj_keys[: args.max_traj]

    print(
        f"=== Gate G2-a Step 2 (GPU Vulkan float32 512^2 Render & Audit) ===\n"
        f"traj_path={args.traj_path}\n"
        f"env_id={env_id}, n_traj={len(traj_keys)}, res={args.width}x{args.height}, "
        f"N={args.n_points}, lod_frac={args.lod_frac}, methods={methods}, "
        f"fpsample={samplers_ms._HAS_FPSAMPLE}, sample_workers={n_workers}",
        flush=True,
    )

    # Start pure-CPU spawn worker pool BEFORE initializing CUDA/Vulkan
    executor: Optional[ProcessPoolExecutor] = None
    if n_workers > 1:
        ctx = mp.get_context("spawn")
        executor = ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx)

    env = gym.make(
        env_id,
        obs_mode="none",
        control_mode="pd_ee_delta_pose",
        render_mode=None,
        sim_backend="physx_cpu",
        render_backend="gpu",
        reconfiguration_freq=1,
        sensor_configs=envs_ms.make_peg_sensor_configs(
            width=args.width, height=args.height, shader_pack="default"
        ),
    )
    print(
        f"Env created: sim_backend={env.unwrapped.backend.sim_backend}, "
        f"render_backend={env.unwrapped.backend.render_backend}, "
        f"sensors={list(env.unwrapped._sensors.keys())}",
        flush=True,
    )

    prec_report = verify_float_xyz_precision(env)
    print(f"Float32 precision check: {json.dumps(prec_report)}", flush=True)

    writers: Dict[str, StreamingZarrDataset] = {}
    if not args.no_write_zarr:
        for m in methods:
            writers[m] = StreamingZarrDataset(
                zarr_dir / f"{env_id}_{m}_n{args.n_points}.zarr",
                n_points=args.n_points,
                state_dim=16,
                action_dim=7,
            )
    norm_acc = samplers_ms.RunningMinMaxNormalizer()

    align_stats: Dict[str, List[float]] = {
        "raw_total": [],
        "raw_crit": [],
        "raw_peg_tip": [],
        "raw_hole_rim": [],
        "raw_ctrl": [],
    }
    for m in methods:
        align_stats[f"{m}_crit_pts"] = []
        align_stats[f"{m}_peg_tip_pts"] = []
        align_stats[f"{m}_hole_rim_pts"] = []
        align_stats[f"{m}_cov_2mm"] = []
        align_stats[f"{m}_cov_5mm"] = []

    replay_successes = 0
    total_frames = 0
    t_render_sec = 0.0
    t_sample_wall_sec = 0.0
    t_zarr_sec = 0.0
    diag_saved = 0
    t_wall0 = time.perf_counter()

    def _flush_sample_batch(
        pending_tasks: List[Tuple[Any, ...]],
        pending_diag: List[Optional[Tuple[int, int, int, float, float]]],
        ep_pcs: Dict[str, List[np.ndarray]],
    ) -> None:
        nonlocal t_sample_wall_sec, diag_saved
        if not pending_tasks:
            return
        ts0 = time.perf_counter()
        if executor is not None:
            results = list(executor.map(_sample_frame_worker, pending_tasks))
        else:
            results = [_sample_frame_worker(t) for t in pending_tasks]
        t_sample_wall_sec += time.perf_counter() - ts0

        for task, diag_info, res in zip(pending_tasks, pending_diag, results):
            for m in methods:
                ep_pcs[m].append(res["pcs"][m])
            if res["align_rec"] is not None:
                for k, v in res["align_rec"].items():
                    align_stats[k].append(v)
            if diag_info is not None and res["sampled_idx"] is not None:
                ep_i, step_i, seed_i, depth_mm, lat_mm = diag_info
                _save_diagnostic_plot(
                    out_dir / f"g2a_diag_ep{ep_i:03d}_step{step_i:03d}.png",
                    task[0],
                    task[1],
                    task[2],
                    res["sampled_idx"],
                    f"{env_id} ep={ep_i} seed={seed_i} step={step_i} depth={depth_mm:.1f}mm lat={lat_mm:.1f}mm",
                )
                diag_saved += 1

    try:
        with h5py.File(args.traj_path, "r") as hf:
            for ep_idx, tkey in enumerate(traj_keys):
                grp = hf[tkey]
                seed = int(grp.attrs["seed"])
                actions = grp["actions"][:].astype(np.float32)
                init_state = load_nested_dict_h5(grp["init_state"])

                env.reset(seed=seed)
                env.unwrapped.set_state_dict(init_state)

                ep_pcs: Dict[str, List[np.ndarray]] = {m: [] for m in methods}
                ep_states: List[np.ndarray] = []
                ep_actions: List[np.ndarray] = []
                pending_tasks: List[Tuple[Any, ...]] = []
                pending_diag: List[Optional[Tuple[int, int, int, float, float]]] = []
                ep_diag_scheduled = False

                for step_i, act in enumerate(actions):
                    st_vec = envs_ms.extract_agent_pos(env)[0].copy()
                    stage = envs_ms.compute_peg_stage_metrics(env, env_idx=0)

                    tr0 = time.perf_counter()
                    pc = envs_ms.extract_float_pointclouds_batched(
                        env,
                        camera_names=envs_ms.DEFAULT_CAMERAS,
                        crop_bounds=envs_ms.DEFAULT_PEG_CROP_BOUNDS,
                        need_rgb=False,
                    )[0]
                    t_render_sec += time.perf_counter() - tr0

                    xyz = pc["xyz"]
                    seg = pc["seg"]
                    masks = envs_ms.compute_peg_part_masks(env, xyz, seg, env_idx=0)

                    norm_acc.update("point_cloud", xyz)
                    norm_acc.update("agent_pos", st_vec[None, :])
                    norm_acc.update("action", act[None, :])

                    ep_states.append(st_vec)
                    ep_actions.append(act)

                    want_diag = (
                        stage["is_alignment_phase"]
                        and diag_saved < args.diag_plots
                        and not ep_diag_scheduled
                        and stage["insertion_depth_m"] >= -0.04
                    )
                    if want_diag:
                        ep_diag_scheduled = True
                        pending_diag.append(
                            (
                                ep_idx,
                                step_i,
                                seed,
                                stage["insertion_depth_m"] * 1000.0,
                                stage["lateral_err_m"] * 1000.0,
                            )
                        )
                    else:
                        pending_diag.append(None)

                    pending_tasks.append(
                        (
                            xyz,
                            masks["critical"],
                            masks["control"],
                            masks["peg_tip"],
                            masks["hole_rim"],
                            args.n_points,
                            args.lod_frac,
                            seed * 1000 + step_i,
                            tuple(methods),
                            bool(stage["is_alignment_phase"]),
                            bool(want_diag),
                        )
                    )

                    if len(pending_tasks) >= args.sample_batch:
                        _flush_sample_batch(pending_tasks, pending_diag, ep_pcs)
                        pending_tasks.clear()
                        pending_diag.clear()

                    env.step(act)
                    total_frames += 1

                if pending_tasks:
                    _flush_sample_batch(pending_tasks, pending_diag, ep_pcs)
                    pending_tasks.clear()
                    pending_diag.clear()

                end_metrics = envs_ms.compute_peg_stage_metrics(env, env_idx=0)
                if end_metrics["success"]:
                    replay_successes += 1

                if not args.no_write_zarr:
                    tz0 = time.perf_counter()
                    st_arr = np.stack(ep_states, axis=0)
                    act_arr = np.stack(ep_actions, axis=0)
                    for m in methods:
                        pc_arr = np.stack(ep_pcs[m], axis=0)
                        writers[m].append_episode(pc_arr, st_arr, act_arr)
                    t_zarr_sec += time.perf_counter() - tz0

                if (ep_idx + 1) in (1, 2) or (ep_idx + 1) % 5 == 0 or (ep_idx + 1) == len(traj_keys):
                    elapsed = time.perf_counter() - t_wall0
                    print(
                        f"[Step 2] ep {ep_idx+1}/{len(traj_keys)} | frames={total_frames} | "
                        f"align_frames={len(align_stats['raw_crit'])} | "
                        f"replay_ok={replay_successes}/{ep_idx+1} | "
                        f"speed={total_frames/max(elapsed,1e-3):.1f} fr/s "
                        f"(render={t_render_sec/max(total_frames,1)*1000:.1f}ms, "
                        f"sample_wall={t_sample_wall_sec/max(total_frames,1)*1000:.1f}ms)",
                        flush=True,
                    )
    finally:
        env.close()
        if executor is not None:
            executor.shutdown(wait=True)

    zarr_sizes_mb: Dict[str, float] = {}
    if not args.no_write_zarr:
        for m, w in writers.items():
            w.finalize()
            zarr_sizes_mb[m] = round(_dir_size_bytes(w.path) / (1024 * 1024), 3)
        norm_path = zarr_dir / f"{env_id}_shared_normalizer.npz"
        norm_acc.save(str(norm_path))
        shutil.copy2(norm_path, out_dir / f"{env_id}_shared_normalizer.npz")

    t_wall = time.perf_counter() - t_wall0

    def _summ(vals: List[float]) -> Dict[str, Optional[float]]:
        arr = np.asarray(vals, dtype=np.float64)
        arr = arr[np.isfinite(arr)]
        if len(arr) == 0:
            return {"n": 0, "p10": None, "p50": None, "p90": None, "mean": None}
        return {
            "n": int(len(arr)),
            "p10": round(float(np.percentile(arr, 10)), 4),
            "p50": round(float(np.percentile(arr, 50)), 4),
            "p90": round(float(np.percentile(arr, 90)), 4),
            "mean": round(float(np.mean(arr)), 4),
        }

    align_summary = {k: _summ(v) for k, v in align_stats.items()}

    raw_crit_p50 = align_summary["raw_crit"]["p50"] or 0.0
    fps_crit_p50 = align_summary.get("fps_crit_pts", {}).get("p50")
    fps_cov2_p50 = align_summary.get("fps_cov_2mm", {}).get("p50")
    fps_cov5_p50 = align_summary.get("fps_cov_5mm", {}).get("p50")

    vis_ok = raw_crit_p50 >= 50.0
    fps_not_saturated = (
        (fps_crit_p50 is not None and fps_crit_p50 <= 25.0)
        or (fps_cov2_p50 is not None and fps_cov2_p50 <= 0.40)
        or (fps_cov5_p50 is not None and fps_cov5_p50 <= 0.40)
    )

    n_ep = max(1, len(traj_keys))
    total_zarr_mb = sum(zarr_sizes_mb.values())
    mb_per_ep_all4 = total_zarr_mb / n_ep
    sec_per_ep = t_wall / n_ep

    report = {
        "env_id": env_id,
        "traj_path": args.traj_path,
        "resolution": [args.width, args.height],
        "n_points": args.n_points,
        "lod_frac": args.lod_frac,
        "methods": methods,
        "fpsample_enabled": bool(samplers_ms._HAS_FPSAMPLE),
        "sample_workers": n_workers,
        "float_precision_check": prec_report,
        "replay_summary": {
            "episodes": len(traj_keys),
            "replay_successes": replay_successes,
            "replay_success_rate": round(replay_successes / n_ep, 4),
            "total_frames": total_frames,
            "alignment_frames": len(align_stats["raw_crit"]),
            "avg_frames_per_ep": round(total_frames / n_ep, 1),
        },
        "alignment_visibility_and_sampling": align_summary,
        "timing": {
            "wall_sec": round(t_wall, 2),
            "render_sec": round(t_render_sec, 2),
            "sample_wall_sec": round(t_sample_wall_sec, 2),
            "zarr_write_sec": round(t_zarr_sec, 2),
            "sec_per_ep": round(sec_per_ep, 3),
            "frames_per_sec": round(total_frames / max(t_wall, 1e-3), 2),
            "extrapolated_500_ep_min": round(sec_per_ep * 500 / 60.0, 1),
            "extrapolated_1000_ep_min": round(sec_per_ep * 1000 / 60.0, 1),
        },
        "storage": {
            "zarr_sizes_mb": zarr_sizes_mb,
            "total_zarr_mb_all_methods": round(total_zarr_mb, 2),
            "extrapolated_500_ep_gb_all_methods": round(mb_per_ep_all4 * 500 / 1024.0, 2),
            "extrapolated_1000_ep_gb_all_methods": round(mb_per_ep_all4 * 1000 / 1024.0, 2),
        },
        "gate_g2a_step2_verdict": {
            "float_precision_ok": bool(prec_report.get("ok", False)),
            "visibility_raw_crit_p50_ge_50": bool(vis_ok),
            "fps_unsat_crit_le_25_or_cov_le_40pct": bool(fps_not_saturated),
            "pass": bool(prec_report.get("ok", False) and vis_ok and fps_not_saturated),
        },
    }

    report_path = out_dir / "g2a_step2_report.json"
    with open(report_path, "w", encoding="utf-8") as rf:
        json.dump(report, rf, indent=2)

    print("\n=== Gate G2-a Step 2 Summary ===", flush=True)
    print(
        f"Float32 surface err p50/p95 : {prec_report.get('float_surface_err_p50_mm')} / "
        f"{prec_report.get('float_surface_err_p95_mm')} mm (int16 baseline p50: {prec_report.get('int16_mm_quant_err_p50_mm')} mm)",
        flush=True,
    )
    print(f"Replay consistency (GPU ren): {replay_successes}/{len(traj_keys)}", flush=True)
    print(f"Alignment frames analyzed   : {len(align_stats['raw_crit'])} / {total_frames}", flush=True)
    print(
        f"Raw critical pts p10/p50/p90: {align_summary['raw_crit']['p10']} / "
        f"{align_summary['raw_crit']['p50']} / {align_summary['raw_crit']['p90']} "
        f"(peg_tip p50={align_summary['raw_peg_tip']['p50']}, hole_rim p50={align_summary['raw_hole_rim']['p50']})",
        flush=True,
    )
    for m in methods:
        print(
            f"  {m:8s} @ {args.n_points}: crit_pts p50={align_summary[f'{m}_crit_pts']['p50']} "
            f"(tip={align_summary[f'{m}_peg_tip_pts']['p50']}, rim={align_summary[f'{m}_hole_rim_pts']['p50']}) | "
            f"cov@2mm p50={align_summary[f'{m}_cov_2mm']['p50']} | cov@5mm p50={align_summary[f'{m}_cov_5mm']['p50']}",
            flush=True,
        )
    print(
        f"Throughput                  : {sec_per_ep:.2f} s/ep ({report['timing']['frames_per_sec']} fr/s) "
        f"-> 500 eps ~ {report['timing']['extrapolated_500_ep_min']} min, 1000 eps ~ {report['timing']['extrapolated_1000_ep_min']} min",
        flush=True,
    )
    print(
        f"Disk (4 zarr stores)        : {total_zarr_mb:.1f} MB for {len(traj_keys)} eps "
        f"-> 500 eps ~ {report['storage']['extrapolated_500_ep_gb_all_methods']} GB, "
        f"1000 eps ~ {report['storage']['extrapolated_1000_ep_gb_all_methods']} GB",
        flush=True,
    )
    print(f"Gate G2-a Step 2 Verdict    : {'PASS' if report['gate_g2a_step2_verdict']['pass'] else 'FAIL'}", flush=True)
    print(f"Report written to           : {report_path}", flush=True)


if __name__ == "__main__":
    main()
