"""Gate G2-a Step 2 & G2-b Streaming Zarr Builder (Colab GPU: L4 / G4 RTX PRO 6000).

Audit-hardened invariants (P0-6, P0-7, P1-3, P1-4, P1-6, P1-10, P2-1, P2-3):
  - Atomic per-episode commit: only episodes whose GPU-rendered replay reaches
    strict final success are appended to Zarr stores or normalizer stats (P0-6).
  - Leak-free shared normalizer: tracks per-episode min/max (computed on GPU)
    and fits the shared normalizer STRICTLY on train-split episodes only (P1-3).
  - Artifact identity & manifest: writes ``dataset_manifest.json`` + Zarr meta
    attrs (sampler, env_id, crop_bounds, resolution, lod_frac, mask_version,
    source_h5_sha256, train/val split, normalizer_sha256, versions) (P0-7).
  - Mutually exclusive breakdown timers, ``reward_mode="none"``, per-episode
    static geometry cache, and ``--skip-audit`` for fast G2-b production (P1-6).
  - Atomic temporary staging directory before publishing Zarr stores (P1-10).
  - Dynamic diagnostic plots for any ``--methods`` subset, safe copy guard (P2-1).
  - Authentic upstream ``apply_texture_transforms=True`` int16 check + 3D
    dual-camera registration check (P2-3).
  - Returns non-zero exit code on Gate failure (P0-6).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    import gymnasium as gym
    import h5py
    import zarr
except ImportError:
    gym = None  # type: ignore[assignment]
    h5py = None  # type: ignore[assignment]
    zarr = None  # type: ignore[assignment]

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import envs_ms  # noqa: E402
import samplers_ms  # noqa: E402
from step1_generate_and_convert import compute_file_sha256, load_nested_dict_h5  # noqa: E402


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


def _git_commit_short() -> str:
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=str(_THIS_DIR), stderr=subprocess.DEVNULL)
            .decode("utf-8")
            .strip()
        )
    except Exception:
        return "unknown"


def _sample_frame_worker(task: Tuple[Any, ...]) -> Dict[str, Any]:
    """Pure-CPU worker (safe under spawn): sample all methods & optional alignment coverage."""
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
        do_audit_cov,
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
    if do_audit_cov:
        n_crit_raw = int(crit_mask.sum())
        n_ctrl_raw = int(ctrl_mask.sum())
        target_q = int(round(lod_frac * n_points))
        align_rec = {
            "raw_total": float(len(xyz)),
            "raw_crit": float(n_crit_raw),
            "raw_peg_tip": float(peg_tip_mask.sum()),
            "raw_hole_rim": float(hole_rim_mask.sum()),
            "raw_ctrl": float(n_ctrl_raw),
            "ctrl_shortfall": float(n_ctrl_raw < min(target_q, n_crit_raw)),
            "peg_tip_zero": float(peg_tip_mask.sum() == 0),
            "hole_rim_zero": float(hole_rim_mask.sum() == 0),
            "both_zero": float(n_crit_raw == 0),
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


def _peg_surface_errors_mm(xyz_peg: np.ndarray, R_peg: np.ndarray, t_peg: np.ndarray, half_sizes: np.ndarray) -> np.ndarray:
    p_loc = envs_ms._world_to_local(xyz_peg, R_peg, t_peg)
    abs_p = np.abs(p_loc)
    outside = np.maximum(abs_p - half_sizes[None, :], 0.0)
    out_dist = np.linalg.norm(outside, axis=1)
    face_gap = np.min(np.abs(abs_p - half_sizes[None, :]), axis=1)
    return np.where(out_dist > 0, out_dist, face_gap) * 1000.0


def verify_float_xyz_precision(env, crop_bounds) -> Dict[str, Any]:
    """Compare raw float32 default shader vs authentic upstream int16 camera-space path (P2-3)."""
    env.reset(seed=0)
    pc_f = envs_ms.extract_float_pointclouds_batched(
        env,
        camera_names=envs_ms.DEFAULT_CAMERAS,
        crop_bounds=crop_bounds,
        need_rgb=False,
    )[0]
    pc_i16 = envs_ms.extract_int16_pointclouds_batched(
        env,
        camera_names=envs_ms.DEFAULT_CAMERAS,
        crop_bounds=crop_bounds,
    )[0]

    peg_id, box_id = envs_ms.get_peg_actor_ids(env, env_idx=0)
    base_env = env.unwrapped
    half_sizes = _to_np(base_env.peg_half_sizes)[0].astype(np.float32)
    R_peg, t_peg = envs_ms._pose_to_rt(base_env.peg.pose, env_idx=0)

    peg_mask = pc_f["seg"] == peg_id
    if not peg_mask.any():
        return {"ok": False, "reason": "No peg points rendered on seed=0"}

    surf_err_f = _peg_surface_errors_mm(pc_f["xyz"][peg_mask], R_peg, t_peg, half_sizes)

    peg_mask_i16 = pc_i16["seg"] == peg_id
    surf_err_i16 = (
        _peg_surface_errors_mm(pc_i16["xyz"][peg_mask_i16], R_peg, t_peg, half_sizes)
        if peg_mask_i16.any()
        else np.array([float("nan")])
    )

    # 3D dual-camera registration check on peg local frame (top-face z AND x/y extremal face residual)
    p_loc = envs_ms._world_to_local(pc_f["xyz"][peg_mask], R_peg, t_peg)
    cam_peg = pc_f["cam_id"][peg_mask]
    top_face = np.abs(p_loc[:, 2] - half_sizes[2]) < 0.002
    z_base = p_loc[top_face & (cam_peg == 0), 2]
    z_hand = p_loc[top_face & (cam_peg == 1), 2]
    dual_z_mm = (
        float(abs(np.median(z_base) - np.median(z_hand)) * 1000.0)
        if (len(z_base) >= 10 and len(z_hand) >= 10)
        else None
    )
    # In-plane extremal x/y face check between cameras on peg top face
    dual_xy_edge_mm = None
    if len(z_base) >= 10 and len(z_hand) >= 10:
        b_top = p_loc[top_face & (cam_peg == 0)]
        h_top = p_loc[top_face & (cam_peg == 1)]
        dx = max(
            abs(float(np.percentile(b_top[:, 0], 99)) - float(np.percentile(h_top[:, 0], 99))),
            abs(float(np.percentile(b_top[:, 0], 1)) - float(np.percentile(h_top[:, 0], 1))),
        )
        dy = max(
            abs(float(np.percentile(b_top[:, 1], 99)) - float(np.percentile(h_top[:, 1], 99))),
            abs(float(np.percentile(b_top[:, 1], 1)) - float(np.percentile(h_top[:, 1], 1))),
        )
        dual_xy_edge_mm = round(max(dx, dy) * 1000.0, 4)

    p50_mm = float(np.median(surf_err_f))
    p95_mm = float(np.percentile(surf_err_f, 95))
    q_p50_mm = float(np.nanmedian(surf_err_i16))
    q_p95_mm = float(np.nanpercentile(surf_err_i16, 95))

    return {
        "ok": bool(p95_mm < 0.5),
        "n_peg_pts_seed0": int(peg_mask.sum()),
        "n_box_pts_seed0": int((pc_f["seg"] == box_id).sum()),
        "n_base_pts_seed0": int((pc_f["cam_id"] == 0).sum()),
        "n_hand_pts_seed0": int((pc_f["cam_id"] == 1).sum()),
        "float_surface_err_p50_mm": round(p50_mm, 5),
        "float_surface_err_p95_mm": round(p95_mm, 5),
        "upstream_int16_surface_err_p50_mm": round(q_p50_mm, 5),
        "upstream_int16_surface_err_p95_mm": round(q_p95_mm, 5),
        "dual_cam_peg_top_z_diff_mm": round(dual_z_mm, 5) if dual_z_mm is not None else None,
        "dual_cam_peg_top_xy_edge_diff_mm": dual_xy_edge_mm,
    }


def save_diagnostic_plot(
    out_png: Path,
    xyz: np.ndarray,
    crit: np.ndarray,
    ctrl: np.ndarray,
    sampled: Dict[str, np.ndarray],
    methods: Sequence[str],
    title: str,
) -> bool:
    """Plot only the requested ``methods`` dynamically; return True iff saved (P2-1)."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return False

    n_m = len(methods)
    if n_m == 0:
        return False
    fig, axes = plt.subplots(1, n_m, figsize=(4.5 * n_m, 4.4), dpi=140, squeeze=False)
    for ax, name in zip(axes[0], methods):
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
    return True


def safe_copy_file(src: Path, dst: Path) -> None:
    """Copy ``src`` -> ``dst`` only if they do not resolve to the same file (P2-1)."""
    if src.resolve() == dst.resolve():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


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

    def finalize(self, meta_attrs: Optional[Dict[str, Any]] = None) -> None:
        self.meta.array(
            "episode_ends",
            data=np.asarray(self.episode_ends, dtype=np.int64),
            overwrite=True,
        )
        if meta_attrs:
            for k, v in meta_attrs.items():
                self.meta.attrs[k] = v


def evaluate_step2_gate(
    *,
    mode: str,
    float_precision_ok: bool,
    replay_success_rate: float,
    saved_episodes: int,
    expected_min_episodes: int,
    skip_audit: bool,
    raw_crit_p50: Optional[float],
    fps_crit_p50: Optional[float],
    fps_cov2_p50: Optional[float],
    fps_cov5_p50: Optional[float],
    extrap_1000_gb: float,
    max_budget_gb: float = 50.0,
) -> Dict[str, bool]:
    replay_ok = (replay_success_rate >= 0.90) and (saved_episodes >= expected_min_episodes)
    storage_ok = extrap_1000_gb <= max_budget_gb
    if skip_audit:
        vis_ok = True
        fps_unsat = True
    else:
        vis_ok = (raw_crit_p50 is not None) and (raw_crit_p50 >= 50.0)
        fps_unsat = (
            (fps_crit_p50 is not None and fps_crit_p50 <= 25.0)
            or (fps_cov2_p50 is not None and fps_cov2_p50 <= 0.40)
            or (fps_cov5_p50 is not None and fps_cov5_p50 <= 0.40)
        )
    overall = bool(float_precision_ok and replay_ok and storage_ok and vis_ok and fps_unsat)
    return {
        "mode": mode,
        "float_precision_ok": bool(float_precision_ok),
        "replay_ok": bool(replay_ok),
        "storage_within_budget": bool(storage_ok),
        "visibility_raw_crit_p50_ge_50": bool(vis_ok),
        "fps_unsat_crit_le_25_or_cov_le_40pct": bool(fps_unsat),
        "pass": overall,
    }


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Gate G2-a Step 2 & G2-b streaming zarr builder")
    p.add_argument("--traj-path", type=str, required=True)
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--zarr-dir", type=str, default=None)
    p.add_argument("--env-id", type=str, default=None)
    p.add_argument("--mode", type=str, default="pilot", choices=["pilot", "production"])
    p.add_argument("--width", type=int, default=512)
    p.add_argument("--height", type=int, default=512)
    p.add_argument(
        "--z-min",
        type=float,
        default=envs_ms.DEFAULT_Z_MIN,
        help="Workspace crop z_min in meters (frozen Gate G2-b default +0.003 removes 100%% tabletop, P1-1)",
    )
    p.add_argument("--n-points", type=int, default=1024)
    p.add_argument("--lod-frac", type=float, default=0.5)
    p.add_argument("--methods", type=str, default="fps,uniform,lod,lod_ctrl")
    p.add_argument("--val-ratio", type=float, default=0.05, help="Episode-level validation fraction (excluded from normalizer, P1-3)")
    p.add_argument("--split-seed", type=int, default=42)
    p.add_argument("--max-traj", type=int, default=None)
    p.add_argument("--min-episodes", type=int, default=0, help="Required verified episodes (production defaults to all input trajs)")
    p.add_argument("--sample-workers", type=int, default=0)
    p.add_argument("--sample-batch", type=int, default=16)
    p.add_argument("--skip-audit", action="store_true", help="Skip per-frame cov_2mm/5mm audit for faster G2-b build (P1-6)")
    p.add_argument("--no-write-zarr", action="store_true")
    p.add_argument("--overwrite", action="store_true", help="Allow replacing existing published Zarr stores (P1-10)")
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
    if not methods:
        raise ValueError("--methods must specify at least one sampler")

    crop_bounds = envs_ms.make_crop_bounds(z_min=args.z_min)
    n_workers = args.sample_workers if args.sample_workers > 0 else max(1, min(10, (os.cpu_count() or 2) - 2))
    source_h5_sha256 = compute_file_sha256(args.traj_path)

    with h5py.File(args.traj_path, "r") as hf:
        env_id = args.env_id or str(hf.attrs.get("env_id", "PegInsertionSide2mm-v1"))
        traj_keys = sorted(hf.keys(), key=lambda s: int(s.split("_")[1]))
        if args.max_traj is not None:
            traj_keys = traj_keys[: args.max_traj]

    if not args.no_write_zarr and not args.overwrite:
        for m in methods:
            target_z = zarr_dir / f"{env_id}_{m}_n{args.n_points}.zarr"
            if target_z.exists():
                raise FileExistsError(
                    f"Target Zarr {target_z} already exists. Pass --overwrite to replace after atomic staging."
                )

    print(
        f"=== Step 2 (mode={args.mode}, skip_audit={args.skip_audit}) ===\n"
        f"traj_path={args.traj_path} (sha256={source_h5_sha256[:12]})\n"
        f"env_id={env_id}, n_traj={len(traj_keys)}, res={args.width}x{args.height}, z_min={args.z_min}, "
        f"N={args.n_points}, lod_frac={args.lod_frac}, methods={methods}, "
        f"fpsample={samplers_ms._HAS_FPSAMPLE}, sample_workers={n_workers}",
        flush=True,
    )

    executor: Optional[ProcessPoolExecutor] = None
    if n_workers > 1:
        ctx = mp.get_context("spawn")
        executor = ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx)

    env = gym.make(
        env_id,
        obs_mode="none",
        reward_mode="none",
        control_mode="pd_ee_delta_pose",
        render_mode=None,
        sim_backend="physx_cpu",
        render_backend="gpu",
        reconfiguration_freq=1,
        sensor_configs=envs_ms.make_peg_sensor_configs(
            width=args.width, height=args.height, shader_pack="default"
        ),
    )

    prec_report = verify_float_xyz_precision(env, crop_bounds)
    print(f"Float32 precision check: {json.dumps(prec_report)}", flush=True)

    staging_dir: Optional[Path] = None
    writers: Dict[str, StreamingZarrDataset] = {}
    if not args.no_write_zarr:
        staging_dir = zarr_dir / f".staging_{os.getpid()}_{int(time.time())}"
        staging_dir.mkdir(parents=True, exist_ok=True)
        for m in methods:
            writers[m] = StreamingZarrDataset(
                staging_dir / f"{env_id}_{m}_n{args.n_points}.zarr",
                n_points=args.n_points,
                state_dim=16,
                action_dim=7,
            )

    # Per-episode normalizer stats for leak-free train-only normalizer (P1-3)
    saved_ep_norm_stats: List[samplers_ms.RunningMinMaxNormalizer] = []
    saved_ep_seeds: List[int] = []
    saved_ep_lengths: List[int] = []
    failed_replay_episodes: List[Dict[str, Any]] = []

    align_stats: Dict[str, List[float]] = {
        "raw_total": [],
        "raw_crit": [],
        "raw_peg_tip": [],
        "raw_hole_rim": [],
        "raw_ctrl": [],
        "ctrl_shortfall": [],
        "peg_tip_zero": [],
        "hole_rim_zero": [],
        "both_zero": [],
    }
    for m in methods:
        align_stats[f"{m}_crit_pts"] = []
        align_stats[f"{m}_peg_tip_pts"] = []
        align_stats[f"{m}_hole_rim_pts"] = []
        align_stats[f"{m}_cov_2mm"] = []
        align_stats[f"{m}_cov_5mm"] = []

    timers = {
        "reset_sec": 0.0,
        "render_sec": 0.0,
        "mask_sec": 0.0,
        "sample_wall_sec": 0.0,
        "step_sec": 0.0,
        "zarr_write_sec": 0.0,
        "diag_plot_sec": 0.0,
    }
    total_frames = 0
    diag_saved = 0
    t_wall0 = time.perf_counter()

    def _flush_sample_batch(
        pending_tasks: List[Tuple[Any, ...]],
        pending_diag: List[Optional[Tuple[int, int, int, float, float]]],
        ep_pcs: Dict[str, List[np.ndarray]],
        ep_align_buf: List[Dict[str, float]],
    ) -> None:
        nonlocal diag_saved
        if not pending_tasks:
            return
        ts0 = time.perf_counter()
        if executor is not None:
            results = list(executor.map(_sample_frame_worker, pending_tasks))
        else:
            results = [_sample_frame_worker(t) for t in pending_tasks]
        timers["sample_wall_sec"] += time.perf_counter() - ts0

        for task, diag_info, res in zip(pending_tasks, pending_diag, results):
            for m in methods:
                ep_pcs[m].append(res["pcs"][m])
            if res["align_rec"] is not None:
                ep_align_buf.append(res["align_rec"])
            if diag_info is not None and res["sampled_idx"] is not None:
                tp0 = time.perf_counter()
                ep_i, step_i, seed_i, depth_mm, lat_mm = diag_info
                ok_plot = save_diagnostic_plot(
                    out_dir / f"g2a_diag_ep{ep_i:03d}_step{step_i:03d}.png",
                    task[0],
                    task[1],
                    task[2],
                    res["sampled_idx"],
                    methods,
                    f"{env_id} ep={ep_i} seed={seed_i} step={step_i} depth={depth_mm:.1f}mm lat={lat_mm:.1f}mm",
                )
                timers["diag_plot_sec"] += time.perf_counter() - tp0
                if ok_plot:
                    diag_saved += 1

    try:
        with h5py.File(args.traj_path, "r") as hf:
            for ep_idx, tkey in enumerate(traj_keys):
                grp = hf[tkey]
                seed = int(grp.attrs["seed"])
                actions = grp["actions"][:].astype(np.float32)
                init_state = load_nested_dict_h5(grp["init_state"])

                t_r0 = time.perf_counter()
                env.reset(seed=seed)
                env.unwrapped.set_state_dict(init_state)
                ep_cache = envs_ms.build_peg_episode_cache(env, env_idx=0)
                timers["reset_sec"] += time.perf_counter() - t_r0

                ep_pcs: Dict[str, List[np.ndarray]] = {m: [] for m in methods}
                ep_states: List[np.ndarray] = []
                ep_actions: List[np.ndarray] = []
                ep_norm = samplers_ms.RunningMinMaxNormalizer()
                ep_align_buf: List[Dict[str, float]] = []
                pending_tasks: List[Tuple[Any, ...]] = []
                pending_diag: List[Optional[Tuple[int, int, int, float, float]]] = []
                ep_diag_scheduled = False

                need_masks = (not args.skip_audit) or any(m in ("lod", "lod_ctrl") for m in methods)

                for step_i, act in enumerate(actions):
                    st_vec = envs_ms.extract_agent_pos(env)[0].copy()
                    stage = envs_ms.compute_peg_stage_metrics(env, env_idx=0) if not args.skip_audit else None

                    tr0 = time.perf_counter()
                    pc = envs_ms.extract_float_pointclouds_batched(
                        env,
                        camera_names=envs_ms.DEFAULT_CAMERAS,
                        crop_bounds=crop_bounds,
                        need_rgb=False,
                        return_gpu_minmax=True,
                    )[0]
                    timers["render_sec"] += time.perf_counter() - tr0

                    xyz = pc["xyz"]
                    seg = pc["seg"]
                    if pc["xyz_min"] is not None:
                        ep_norm.update_bounds("point_cloud", pc["xyz_min"], pc["xyz_max"], len(xyz))
                    ep_norm.update("agent_pos", st_vec[None, :])
                    ep_norm.update("action", act[None, :])

                    tm0 = time.perf_counter()
                    if need_masks:
                        masks = envs_ms.compute_peg_part_masks(env, xyz, seg, env_idx=0, cache=ep_cache)
                        crit_m = masks["critical"]
                        ctrl_m = masks["control"]
                        tip_m = masks["peg_tip"]
                        rim_m = masks["hole_rim"]
                    else:
                        empty_b = np.zeros(len(xyz), dtype=bool)
                        crit_m = ctrl_m = tip_m = rim_m = empty_b
                    timers["mask_sec"] += time.perf_counter() - tm0

                    ep_states.append(st_vec)
                    ep_actions.append(act)

                    is_align = bool(stage["is_alignment_phase"]) if stage is not None else False
                    want_diag = (
                        is_align
                        and diag_saved < args.diag_plots
                        and not ep_diag_scheduled
                        and stage is not None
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
                            crit_m,
                            ctrl_m,
                            tip_m,
                            rim_m,
                            args.n_points,
                            args.lod_frac,
                            seed * 1000 + step_i,
                            tuple(methods),
                            bool(is_align and not args.skip_audit),
                            bool(want_diag),
                        )
                    )

                    if len(pending_tasks) >= args.sample_batch:
                        _flush_sample_batch(pending_tasks, pending_diag, ep_pcs, ep_align_buf)
                        pending_tasks.clear()
                        pending_diag.clear()

                    t_st0 = time.perf_counter()
                    env.step(act)
                    timers["step_sec"] += time.perf_counter() - t_st0
                    total_frames += 1

                if pending_tasks:
                    _flush_sample_batch(pending_tasks, pending_diag, ep_pcs, ep_align_buf)
                    pending_tasks.clear()
                    pending_diag.clear()

                # P0-6: verify final strict replay success BEFORE committing to Zarr / normalizer!
                end_metrics = envs_ms.compute_peg_stage_metrics(env, env_idx=0)
                if not end_metrics["success"]:
                    failed_replay_episodes.append(
                        {
                            "ep_idx": int(ep_idx),
                            "seed": int(seed),
                            "final_depth_mm": round(end_metrics["insertion_depth_m"] * 1000.0, 3),
                            "final_lateral_mm": round(end_metrics["lateral_err_m"] * 1000.0, 3),
                        }
                    )
                    print(f"[Step 2] WARNING: ep {ep_idx} (seed={seed}) FAILED GPU-rendered replay -> DROPPED from Zarr!", flush=True)
                    continue

                # Commit verified episode atomically
                saved_ep_seeds.append(seed)
                saved_ep_lengths.append(len(ep_actions))
                saved_ep_norm_stats.append(ep_norm)
                for rec in ep_align_buf:
                    for k, v in rec.items():
                        align_stats[k].append(v)

                if not args.no_write_zarr:
                    tz0 = time.perf_counter()
                    st_arr = np.stack(ep_states, axis=0)
                    act_arr = np.stack(ep_actions, axis=0)
                    for m in methods:
                        writers[m].append_episode(np.stack(ep_pcs[m], axis=0), st_arr, act_arr)
                    timers["zarr_write_sec"] += time.perf_counter() - tz0

                if (ep_idx + 1) in (1, 2) or (ep_idx + 1) % 5 == 0 or (ep_idx + 1) == len(traj_keys):
                    elapsed = time.perf_counter() - t_wall0
                    print(
                        f"[Step 2] ep {ep_idx+1}/{len(traj_keys)} | saved={len(saved_ep_seeds)} | "
                        f"frames={total_frames} | speed={total_frames/max(elapsed,1e-3):.1f} fr/s "
                        f"(ren={timers['render_sec']/max(total_frames,1)*1000:.1f}ms, "
                        f"msk={timers['mask_sec']/max(total_frames,1)*1000:.1f}ms, "
                        f"smp={timers['sample_wall_sec']/max(total_frames,1)*1000:.1f}ms, "
                        f"stp={timers['step_sec']/max(total_frames,1)*1000:.1f}ms)",
                        flush=True,
                    )
    finally:
        env.close()
        if executor is not None:
            executor.shutdown(wait=True)

    # P1-3: Fixed train/val split & train-only shared normalizer
    n_saved = len(saved_ep_seeds)
    train_idx, val_idx = (
        samplers_ms.make_train_val_split(n_saved, val_ratio=args.val_ratio, seed=args.split_seed)
        if n_saved > 0
        else ([], [])
    )
    train_seeds = [saved_ep_seeds[i] for i in train_idx]
    val_seeds = [saved_ep_seeds[i] for i in val_idx]
    train_norm = samplers_ms.RunningMinMaxNormalizer.from_episode_stats(saved_ep_norm_stats, train_idx)

    import mani_skill
    import sapien

    t_wall = time.perf_counter() - t_wall0
    tracked_sum = sum(timers.values())
    timers["other_overhead_sec"] = round(max(0.0, t_wall - tracked_sum), 2)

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

    # Publish Zarr stores & manifest atomically (P0-7, P1-10)
    zarr_sizes_mb: Dict[str, float] = {}
    normalizer_sha256: Optional[str] = None
    manifest: Optional[Dict[str, Any]] = None

    if not args.no_write_zarr and n_saved > 0 and staging_dir is not None:
        norm_staging_path = staging_dir / f"{env_id}_shared_normalizer.npz"
        normalizer_sha256 = train_norm.save(
            str(norm_staging_path),
            extra_meta={
                "env_id": env_id,
                "source_h5_sha256": source_h5_sha256,
                "n_train_episodes": str(len(train_idx)),
                "z_min": str(args.z_min),
                "mask_version": envs_ms.MASK_VERSION,
            },
        )
        base_manifest = {
            "env_id": env_id,
            "control_mode": "pd_ee_delta_pose",
            "max_episode_steps": 300,
            "resolution": [args.width, args.height],
            "crop_bounds": [list(crop_bounds[0]), list(crop_bounds[1])],
            "z_min": args.z_min,
            "cameras": list(envs_ms.DEFAULT_CAMERAS),
            "mask_version": envs_ms.MASK_VERSION,
            "oracle_info_boundary": "LoD and LoD-ctrl use simulator GT segmentation and object poses/extents (oracle geometry-guided budget allocation).",
            "n_points": args.n_points,
            "lod_frac": args.lod_frac,
            "methods": methods,
            "source_h5_path": args.traj_path,
            "source_h5_sha256": source_h5_sha256,
            "n_saved_episodes": n_saved,
            "episode_seeds": saved_ep_seeds,
            "episode_lengths": saved_ep_lengths,
            "val_ratio": args.val_ratio,
            "split_seed": args.split_seed,
            "train_indices": train_idx,
            "val_indices": val_idx,
            "train_seeds": train_seeds,
            "val_seeds": val_seeds,
            "normalizer_file": f"{env_id}_shared_normalizer.npz",
            "normalizer_sha256": normalizer_sha256,
            "normalizer_fit_scope": "train_split_only",
            "maniskill_version": str(mani_skill.__version__),
            "sapien_version": str(sapien.__version__),
            "git_commit": _git_commit_short(),
        }
        for m, w in writers.items():
            w.finalize(
                meta_attrs={
                    "sampler": m,
                    "env_id": env_id,
                    "control_mode": "pd_ee_delta_pose",
                    "n_points": args.n_points,
                    "lod_frac": args.lod_frac,
                    "z_min": args.z_min,
                    "resolution": [args.width, args.height],
                    "mask_version": envs_ms.MASK_VERSION,
                    "source_h5_sha256": source_h5_sha256,
                    "normalizer_sha256": normalizer_sha256,
                    "train_indices": train_idx,
                    "val_indices": val_idx,
                    "episode_seeds": saved_ep_seeds,
                }
            )
            zarr_sizes_mb[m] = round(_dir_size_bytes(w.path) / (1024 * 1024), 3)

        # Publish from staging -> zarr_dir atomically
        for m in methods:
            src_z = staging_dir / f"{env_id}_{m}_n{args.n_points}.zarr"
            dst_z = zarr_dir / f"{env_id}_{m}_n{args.n_points}.zarr"
            if dst_z.exists():
                shutil.rmtree(dst_z)
            shutil.move(str(src_z), str(dst_z))

        dst_norm = zarr_dir / f"{env_id}_shared_normalizer.npz"
        shutil.move(str(norm_staging_path), str(dst_norm))
        safe_copy_file(dst_norm, out_dir / f"{env_id}_shared_normalizer.npz")

        manifest = dict(base_manifest, zarr_sizes_mb=zarr_sizes_mb)
        manifest_zarr_path = zarr_dir / f"{env_id}_dataset_manifest.json"
        with open(manifest_zarr_path, "w", encoding="utf-8") as mf:
            json.dump(manifest, mf, indent=2)
        safe_copy_file(manifest_zarr_path, out_dir / f"{env_id}_dataset_manifest.json")
        shutil.rmtree(staging_dir, ignore_errors=True)
    elif staging_dir is not None and staging_dir.exists():
        shutil.rmtree(staging_dir, ignore_errors=True)

    n_attempted = max(1, len(traj_keys))
    replay_rate = n_saved / n_attempted
    total_zarr_mb = sum(zarr_sizes_mb.values())
    mb_per_ep_all = total_zarr_mb / max(1, n_saved)
    extrap_1000_gb = round(mb_per_ep_all * 1000.0 / 1024.0, 2)
    sec_per_ep = t_wall / n_attempted

    expected_min = args.min_episodes if args.min_episodes > 0 else (len(traj_keys) if args.mode == "production" else min(30, len(traj_keys)))
    verdict = evaluate_step2_gate(
        mode=args.mode,
        float_precision_ok=bool(prec_report.get("ok", False)),
        replay_success_rate=replay_rate,
        saved_episodes=n_saved,
        expected_min_episodes=expected_min,
        skip_audit=args.skip_audit,
        raw_crit_p50=align_summary["raw_crit"]["p50"],
        fps_crit_p50=align_summary.get("fps_crit_pts", {}).get("p50"),
        fps_cov2_p50=align_summary.get("fps_cov_2mm", {}).get("p50"),
        fps_cov5_p50=align_summary.get("fps_cov_5mm", {}).get("p50"),
        extrap_1000_gb=extrap_1000_gb,
    )

    report = {
        "mode": args.mode,
        "env_id": env_id,
        "traj_path": args.traj_path,
        "source_h5_sha256": source_h5_sha256,
        "resolution": [args.width, args.height],
        "crop_bounds": [list(crop_bounds[0]), list(crop_bounds[1])],
        "mask_version": envs_ms.MASK_VERSION,
        "n_points": args.n_points,
        "lod_frac": args.lod_frac,
        "methods": methods,
        "skip_audit": args.skip_audit,
        "fpsample_enabled": bool(samplers_ms._HAS_FPSAMPLE),
        "sample_workers": n_workers,
        "normalizer_sha256": normalizer_sha256,
        "normalizer_fit_scope": "train_split_only",
        "float_precision_check": prec_report,
        "replay_summary": {
            "attempted_episodes": len(traj_keys),
            "saved_verified_episodes": n_saved,
            "failed_replay_episodes": failed_replay_episodes,
            "replay_success_rate": round(replay_rate, 4),
            "total_frames": total_frames,
            "alignment_frames": len(align_stats["raw_crit"]),
            "avg_frames_per_ep": round(total_frames / n_attempted, 1),
        },
        "alignment_visibility_and_sampling": align_summary,
        "timing": {
            "wall_sec": round(t_wall, 2),
            **{k: round(v, 2) for k, v in timers.items()},
            "sec_per_ep": round(sec_per_ep, 3),
            "frames_per_sec": round(total_frames / max(t_wall, 1e-3), 2),
            "extrapolated_500_ep_min": round(sec_per_ep * 500 / 60.0, 1),
            "extrapolated_1000_ep_min": round(sec_per_ep * 1000 / 60.0, 1),
        },
        "storage": {
            "zarr_sizes_mb": zarr_sizes_mb,
            "total_zarr_mb_all_methods": round(total_zarr_mb, 2),
            "extrapolated_500_ep_gb_all_methods": round(mb_per_ep_all * 500.0 / 1024.0, 2),
            "extrapolated_1000_ep_gb_all_methods": extrap_1000_gb,
        },
        "gate_g2a_step2_verdict": verdict,
    }

    report_path = out_dir / "g2a_step2_report.json"
    with open(report_path, "w", encoding="utf-8") as rf:
        json.dump(report, rf, indent=2)

    print("\n=== Step 2 Summary ===", flush=True)
    print(
        f"Float32 vs upstream int16 p50: {prec_report.get('float_surface_err_p50_mm')} mm vs "
        f"{prec_report.get('upstream_int16_surface_err_p50_mm')} mm | dual_cam z/xy: "
        f"{prec_report.get('dual_cam_peg_top_z_diff_mm')} / {prec_report.get('dual_cam_peg_top_xy_edge_diff_mm')} mm",
        flush=True,
    )
    print(f"Verified episodes committed  : {n_saved}/{len(traj_keys)} (train={len(train_idx)}, val={len(val_idx)})", flush=True)
    if not args.skip_audit:
        print(
            f"Raw critical p10/p50/p90     : {align_summary['raw_crit']['p10']} / {align_summary['raw_crit']['p50']} / {align_summary['raw_crit']['p90']} "
            f"(tip_zero={align_summary['peg_tip_zero']['mean']}, rim_zero={align_summary['hole_rim_zero']['mean']}, both_zero={align_summary['both_zero']['mean']})",
            flush=True,
        )
        print(
            f"Raw control p50 & shortfall  : {align_summary['raw_ctrl']['p50']} pts | shortfall_rate={align_summary['ctrl_shortfall']['mean']}",
            flush=True,
        )
        for m in methods:
            print(
                f"  {m:8s} @ {args.n_points}: crit p50={align_summary[f'{m}_crit_pts']['p50']} | "
                f"cov@2mm={align_summary[f'{m}_cov_2mm']['p50']} | cov@5mm={align_summary[f'{m}_cov_5mm']['p50']}",
                flush=True,
            )
    print(f"Timing breakdown (s)         : {json.dumps(report['timing'])}", flush=True)
    print(f"Storage                      : {total_zarr_mb:.1f} MB ({len(methods)} zarrs) -> 1000 eps ~ {extrap_1000_gb:.2f} GB", flush=True)
    print(f"Gate Step 2 Verdict          : {'PASS' if verdict['pass'] else 'FAIL'} ({json.dumps(verdict)})", flush=True)

    if not verdict["pass"]:
        print("ERROR: Step 2 Gate FAILED; exiting with non-zero status.", file=sys.stderr, flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
