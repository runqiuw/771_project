"""Gate G2-b Step 4 (Colab G4 / RTX PRO 6000 GPU):
Closed-loop paired evaluation of trained official DP3 checkpoints on
PegInsertionSide{2mm,1mm,0p5mm}-v1 enforcing all G2-a audit fixes:
  - P0-1: Uses fixed OmegaConf DictConfig DP3 constructor + verifies loaded normalizer keys
  - P0-2: Deletes silent reset fallback; supports frozen held-out initial-state manifest
          (--init-manifest) verified via envs_ms.verify_init_fingerprint per slot;
          excludes tail-batch padding slots from scoring
  - P0-3: Primary endpoint = strict final success at fixed max_steps=300 (removes
          batch-coupled `all(ever_success)` early break); also reports success_ever,
          first_success_step, sustained_success_steps, and strict alignment metrics
  - P0-7: Restores env/sampler/crop/lod_frac/resolution directly from checkpoint config
          and rejects mismatching overrides unless --allow-cross-eval is set
  - P1-4: Shared order-independent sampler RNG (matches Step 2 bit-for-bit) +
          deterministic diffusion inference RNG per (batch_seeds, decision_step)
  - P1-5: Default held-out start_seed=100000 + asserts eval_seeds disjoint from train/val
  - P1-7: Renders & samples observations ONLY on the final n_obs_steps of each action
          chunk (~4x eval speedup), skips GT part masks for fps/uniform, uses single
          vectorized compute_peg_stage_metrics_batched per step
  - P2-2: Fail-fast temporal/shape validation & device-safe reporting
  - P2-3: Built-in paired comparison stats (diff, paired bootstrap 95% CI, exact McNemar p)

Usage:
  # 1. Freeze held-out 100-episode initial-state manifest (once per task):
  python experiments/E16_maniskill_lod/step4_eval_dp3_g2b.py \
      --freeze-init-manifest /content/drive/MyDrive/771_plan23/g2b/heldout_2mm_100.h5 \
      --env-id PegInsertionSide2mm-v1 --start-seed 100000 --num-episodes 100

  # 2. Evaluate checkpoint on frozen manifest:
  python experiments/E16_maniskill_lod/step4_eval_dp3_g2b.py \
      --dp3-repo /content/3D-Diffusion-Policy \
      --ckpt /content/runs/dp3_2mm_lod_s42/ckpt_final.pt \
      --init-manifest /content/drive/MyDrive/771_plan23/g2b/heldout_2mm_100.h5 \
      --num-envs 16 \
      --out-json /content/drive/MyDrive/771_plan23/g2b/eval_2mm_lod_s42.json

  # 3. Paired statistical comparison (A=LoD vs B=FPS):
  python experiments/E16_maniskill_lod/step4_eval_dp3_g2b.py \
      --compare-a eval_2mm_lod_s42.json --compare-b eval_2mm_fps_s42.json
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import envs_ms  # noqa: E402
import samplers_ms  # noqa: E402
from step3_train_dp3_g2b import (  # noqa: E402
    _ensure_dp3_importable,
    build_official_dp3_policy,
    validate_horizon_and_budget,
)

DEFAULT_HELD_OUT_START_SEED = 100_000


def wilson_ci_95(k: int, n: int) -> Tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    z = 1.959963984540054
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def exact_mcnemar_pvalue(n10: int, n01: int) -> float:
    """Exact two-sided McNemar binomial p-value for paired binary outcomes (P2-3)."""
    n_disc = int(n10) + int(n01)
    if n_disc == 0:
        return 1.0
    k = min(int(n10), int(n01))
    tail = sum(math.comb(n_disc, i) for i in range(k + 1)) * (0.5**n_disc)
    return float(min(1.0, 2.0 * tail))


def paired_comparison_stats(
    episodes_a: Sequence[Dict[str, Any]],
    episodes_b: Sequence[Dict[str, Any]],
    metric_key: str = "success_final",
    n_bootstrap: int = 10000,
    boot_seed: int = 0,
) -> Dict[str, Any]:
    """Compute paired rate difference (A - B), paired bootstrap 95% CI, and exact McNemar p-value."""
    map_a = {int(e["seed"]): bool(e[metric_key]) for e in episodes_a}
    map_b = {int(e["seed"]): bool(e[metric_key]) for e in episodes_b}
    if set(map_a.keys()) != set(map_b.keys()):
        only_a = sorted(set(map_a.keys()) - set(map_b.keys()))[:5]
        only_b = sorted(set(map_b.keys()) - set(map_a.keys()))[:5]
        raise ValueError(
            f"Paired comparison requires identical episode seed sets! "
            f"n_a={len(map_a)}, n_b={len(map_b)}, sample only_a={only_a}, only_b={only_b}"
        )
    seeds = sorted(map_a.keys())
    n = len(seeds)
    if n == 0:
        raise ValueError("Cannot compare empty episode lists.")

    va = np.array([1 if map_a[s] else 0 for s in seeds], dtype=np.int64)
    vb = np.array([1 if map_b[s] else 0 for s in seeds], dtype=np.int64)
    diff_vec = (va - vb).astype(np.float64)

    n11 = int(np.sum((va == 1) & (vb == 1)))
    n10 = int(np.sum((va == 1) & (vb == 0)))
    n01 = int(np.sum((va == 0) & (vb == 1)))
    n00 = int(np.sum((va == 0) & (vb == 0)))

    rate_a = float(np.mean(va))
    rate_b = float(np.mean(vb))
    diff = rate_a - rate_b

    rng = np.random.default_rng(boot_seed)
    idx = rng.integers(0, n, size=(n_bootstrap, n))
    boot_diffs = diff_vec[idx].mean(axis=1)
    ci_lo, ci_hi = np.percentile(boot_diffs, [2.5, 97.5])

    return {
        "metric": metric_key,
        "n_paired": n,
        "k_a": int(va.sum()),
        "k_b": int(vb.sum()),
        "rate_a": round(rate_a, 4),
        "rate_b": round(rate_b, 4),
        "diff_a_minus_b": round(diff, 4),
        "paired_bootstrap_ci95": [round(float(ci_lo), 4), round(float(ci_hi), 4)],
        "contingency": {"both_pass": n11, "a_only": n10, "b_only": n01, "both_fail": n00},
        "mcnemar_exact_p": round(exact_mcnemar_pvalue(n10, n01), 6),
    }


def should_capture_obs_at_chunk_step(
    a_i: int,
    n_action_steps: int,
    n_obs_steps: int,
    next_step: int,
    max_steps: int,
) -> bool:
    """Return True iff observation at `next_step` is needed for the next policy call (P1-7)."""
    if next_step >= max_steps:
        return False
    return int(a_i) >= (int(n_action_steps) - int(n_obs_steps))


def derive_diffusion_inference_seed(batch_seeds: Sequence[int], decision_step: int) -> int:
    """Deterministic 31-bit PyTorch RNG seed for DP3 diffusion denoising (P1-4)."""
    payload = f"dp3_eval|{','.join(str(int(s)) for s in batch_seeds)}|{int(decision_step)}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:4], "little") & 0x7FFFFFFF


def assert_disjoint_eval_seeds(
    eval_seeds: Sequence[int],
    train_seeds: Sequence[int],
    val_seeds: Sequence[int],
) -> None:
    """Ensure held-out evaluation seeds never collide with training or validation seeds (P1-5)."""
    eval_set = {int(s) for s in eval_seeds}
    seen_set = {int(s) for s in train_seeds} | {int(s) for s in val_seeds}
    overlap = sorted(eval_set & seen_set)
    if overlap:
        raise ValueError(
            f"Data leakage detected! {len(overlap)} eval seeds overlap with train/val seeds: "
            f"{overlap[:10]} (train={len(train_seeds)}, val={len(val_seeds)})"
        )


def resolve_and_verify_eval_config(
    ckpt_cfg: Dict[str, Any],
    *,
    env_id: Optional[str] = None,
    sampler: Optional[str] = None,
    lod_frac: Optional[float] = None,
    width: Optional[int] = None,
    height: Optional[int] = None,
    z_min: Optional[float] = None,
    allow_cross_eval: bool = False,
) -> Dict[str, Any]:
    """Restore eval config from checkpoint and reject mismatching overrides unless --allow-cross-eval (P0-7)."""
    ckpt_env_id = str(ckpt_cfg.get("env_id", "PegInsertionSide2mm-v1"))
    ckpt_sampler = str(ckpt_cfg["sampler"])
    ckpt_lod_frac = float(ckpt_cfg.get("lod_frac", 0.5))
    ckpt_res = ckpt_cfg.get("resolution", [512, 512])
    ckpt_width = int(ckpt_res[0])
    ckpt_height = int(ckpt_res[1])
    ckpt_z_min = float(ckpt_cfg.get("z_min", -0.005))

    mismatches: List[str] = []
    if env_id is not None and str(env_id) != ckpt_env_id:
        mismatches.append(f"env_id: CLI={env_id!r} vs ckpt={ckpt_env_id!r}")
    if sampler is not None and str(sampler) != ckpt_sampler:
        mismatches.append(f"sampler: CLI={sampler!r} vs ckpt={ckpt_sampler!r}")
    if lod_frac is not None and abs(float(lod_frac) - ckpt_lod_frac) > 1e-6:
        mismatches.append(f"lod_frac: CLI={lod_frac} vs ckpt={ckpt_lod_frac}")
    if width is not None and int(width) != ckpt_width:
        mismatches.append(f"width: CLI={width} vs ckpt={ckpt_width}")
    if height is not None and int(height) != ckpt_height:
        mismatches.append(f"height: CLI={height} vs ckpt={ckpt_height}")
    if z_min is not None and abs(float(z_min) - ckpt_z_min) > 1e-6:
        mismatches.append(f"z_min: CLI={z_min} vs ckpt={ckpt_z_min}")

    if mismatches and not allow_cross_eval:
        raise ValueError(
            "Eval CLI config disagrees with checkpoint provenance (pass --allow-cross-eval to override):\n  - "
            + "\n  - ".join(mismatches)
        )

    eff_z_min = float(z_min) if z_min is not None else ckpt_z_min
    if z_min is None and "crop_bounds" in ckpt_cfg:
        cb = ckpt_cfg["crop_bounds"]
        crop_bounds = (
            (float(cb[0][0]), float(cb[0][1]), float(cb[0][2])),
            (float(cb[1][0]), float(cb[1][1]), float(cb[1][2])),
        )
    else:
        crop_bounds = envs_ms.make_crop_bounds(z_min=eff_z_min)

    horizon = int(ckpt_cfg["horizon"])
    n_obs_steps = int(ckpt_cfg["n_obs_steps"])
    n_action_steps = int(ckpt_cfg["n_action_steps"])
    validate_horizon_and_budget(
        horizon=horizon,
        n_obs_steps=n_obs_steps,
        n_action_steps=n_action_steps,
        batch_size=1,
        max_steps=1,
    )

    return {
        "env_id": str(env_id) if env_id is not None else ckpt_env_id,
        "sampler": str(sampler) if sampler is not None else ckpt_sampler,
        "lod_frac": float(lod_frac) if lod_frac is not None else ckpt_lod_frac,
        "width": int(width) if width is not None else ckpt_width,
        "height": int(height) if height is not None else ckpt_height,
        "z_min": eff_z_min,
        "crop_bounds": crop_bounds,
        "cameras": list(ckpt_cfg.get("cameras", list(envs_ms.DEFAULT_CAMERAS))),
        "mask_version": str(ckpt_cfg.get("mask_version", envs_ms.MASK_VERSION)),
        "n_points": int(ckpt_cfg["n_points"]),
        "state_dim": int(ckpt_cfg["state_dim"]),
        "action_dim": int(ckpt_cfg["action_dim"]),
        "horizon": horizon,
        "n_obs_steps": n_obs_steps,
        "n_action_steps": n_action_steps,
        "encoder_output_dim": int(ckpt_cfg["encoder_output_dim"]),
        "is_cross_eval": bool(mismatches),
        "cross_eval_overrides": mismatches,
    }


def verify_policy_normalizer_loaded(policy) -> Dict[str, List[int]]:
    """Verify official DP3 LinearNormalizer restored all expected subkeys (P0-1)."""
    shapes: Dict[str, List[int]] = {}
    if not hasattr(policy, "normalizer") or not hasattr(policy.normalizer, "params_dict"):
        raise RuntimeError("Policy missing normalizer.params_dict")
    pdict = policy.normalizer.params_dict
    for key in ("point_cloud", "agent_pos", "action"):
        if key not in pdict:
            raise RuntimeError(f"Policy normalizer missing key {key!r} (present: {list(pdict.keys())})")
        sub = pdict[key]
        if "scale" not in sub or "offset" not in sub:
            raise RuntimeError(f"Policy normalizer[{key!r}] missing scale/offset tensors")
        shapes[key] = list(sub["scale"].shape)
    return shapes


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, path)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Gate G2-b Step 4: Paired closed-loop DP3 evaluation")
    # Utility modes
    p.add_argument("--freeze-init-manifest", type=str, default=None, help="Freeze held-out initial states to H5 and exit")
    p.add_argument("--compare-a", type=str, default=None, help="Eval JSON A (e.g. LoD) for paired statistical comparison")
    p.add_argument("--compare-b", type=str, default=None, help="Eval JSON B (e.g. FPS) for paired statistical comparison")

    # Evaluation inputs
    p.add_argument("--dp3-repo", type=str, default=None)
    p.add_argument("--ckpt", type=str, default=None)
    p.add_argument("--init-manifest", type=str, default=None, help="Frozen held-out init-state H5 (required when num_envs > 1)")
    p.add_argument("--allow-unpaired-batch-rng", action="store_true", help="Debug only: allow num_envs > 1 without --init-manifest")
    p.add_argument("--env-id", type=str, default=None, help="Default restored from ckpt; override requires --allow-cross-eval")
    p.add_argument("--sampler", type=str, default=None, choices=["fps", "uniform", "lod", "lod_ctrl"])
    p.add_argument("--lod-frac", type=float, default=None)
    p.add_argument("--z-min", type=float, default=None)
    p.add_argument("--width", type=int, default=None)
    p.add_argument("--height", type=int, default=None)
    p.add_argument("--allow-cross-eval", action="store_true", help="Explicitly allow evaluating ckpt under different env/sampler/crop")
    p.add_argument("--num-episodes", type=int, default=100)
    p.add_argument("--start-seed", type=int, default=DEFAULT_HELD_OUT_START_SEED, help="Held-out seed start (default 100000)")
    p.add_argument("--num-envs", type=int, default=16, help="Vectorized GPU envs per batch")
    p.add_argument("--sim-backend", type=str, default="physx_cuda", choices=["physx_cuda", "physx_cpu", "gpu", "cpu"])
    p.add_argument("--max-steps", type=int, default=300)
    p.add_argument("--use-non-ema", action="store_true", help="Evaluate raw weights instead of EMA weights")
    p.add_argument("--pilot-mode", action="store_true", help="Allow pilot-only options like --early-stop-zero")
    p.add_argument("--early-stop-zero", type=int, default=0, help="Pilot-only: stop early if first K episodes are 0/K final+ever")
    p.add_argument("--out-json", type=str, default=None)
    p.add_argument("--device", type=str, default="cuda:0")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)

    # Mode A: Paired statistical comparison between two eval JSONs (P2-3)
    if args.compare_a or args.compare_b:
        if not (args.compare_a and args.compare_b):
            raise ValueError("Pass both --compare-a and --compare-b")
        with open(args.compare_a, "r", encoding="utf-8") as fa:
            ra = json.load(fa)
        with open(args.compare_b, "r", encoding="utf-8") as fb:
            rb = json.load(fb)
        res = {
            "a": {"path": args.compare_a, "sampler": ra.get("sampler"), "env_id": ra.get("env_id")},
            "b": {"path": args.compare_b, "sampler": rb.get("sampler"), "env_id": rb.get("env_id")},
            "primary_success_final": paired_comparison_stats(ra["episodes"], rb["episodes"], metric_key="success_final"),
            "secondary_success_ever": paired_comparison_stats(ra["episodes"], rb["episodes"], metric_key="success_ever"),
        }
        print(json.dumps(res, indent=2), flush=True)
        if args.out_json:
            _atomic_write_json(Path(args.out_json), res)
        return

    # Mode B: Freeze held-out initial-state manifest (P0-2)
    if args.freeze_init_manifest:
        env_id = args.env_id or "PegInsertionSide2mm-v1"
        seeds = [args.start_seed + i for i in range(args.num_episodes)]
        t0 = time.perf_counter()
        out_p = envs_ms.save_init_manifest(
            env_id=env_id,
            seeds=seeds,
            out_h5_path=args.freeze_init_manifest,
            sim_backend=args.sim_backend,
        )
        print(
            f"Frozen held-out init manifest: {out_p} | env={env_id} | n={len(seeds)} "
            f"(seeds {seeds[0]}..{seeds[-1]}) | backend={args.sim_backend} | wall={time.perf_counter()-t0:.1f}s",
            flush=True,
        )
        return

    # Mode C: Standard closed-loop DP3 evaluation
    if not args.dp3_repo or not args.ckpt or not args.out_json:
        raise ValueError("Evaluation requires --dp3-repo, --ckpt, and --out-json")
    if args.early_stop_zero > 0 and not args.pilot_mode:
        raise ValueError("--early-stop-zero is restricted to --pilot-mode (P2-3); remove it for formal evaluation.")
    if args.num_episodes < 1 or args.max_steps < 1 or args.num_envs < 1:
        raise ValueError("num_episodes, max_steps, and num_envs must be positive integers.")

    import gymnasium as gym

    _ensure_dp3_importable(args.dp3_repo)
    req_dev = torch.device(args.device)
    device = torch.device("cpu") if (req_dev.type == "cuda" and not torch.cuda.is_available()) else req_dev

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    ckpt_cfg = ckpt["config"]
    ecfg = resolve_and_verify_eval_config(
        ckpt_cfg,
        env_id=args.env_id,
        sampler=args.sampler,
        lod_frac=args.lod_frac,
        width=args.width,
        height=args.height,
        z_min=args.z_min,
        allow_cross_eval=args.allow_cross_eval,
    )

    sampler = ecfg["sampler"]
    env_id = ecfg["env_id"]
    n_points = ecfg["n_points"]
    n_obs_steps = ecfg["n_obs_steps"]
    n_action_steps = ecfg["n_action_steps"]
    crop_bounds = ecfg["crop_bounds"]
    lod_frac = ecfg["lod_frac"]
    need_part_masks = sampler in ("lod", "lod_ctrl")

    policy = build_official_dp3_policy(
        n_points=n_points,
        state_dim=ecfg["state_dim"],
        action_dim=ecfg["action_dim"],
        horizon=ecfg["horizon"],
        n_obs_steps=n_obs_steps,
        n_action_steps=n_action_steps,
        encoder_output_dim=ecfg["encoder_output_dim"],
    )
    sd_key = "policy_state_dict" if args.use_non_ema else "ema_state_dict"
    policy.load_state_dict(ckpt[sd_key])
    norm_shapes = verify_policy_normalizer_loaded(policy)
    policy.to(device)
    policy.eval()

    # Load frozen init manifest if provided, or prepare single-env seed list
    manifest_entries: Optional[List[Dict[str, Any]]] = None
    if args.init_manifest:
        mdata = envs_ms.load_init_manifest(args.init_manifest)
        m_env_id = str(mdata["meta"].get("env_id", ""))
        if m_env_id and m_env_id != env_id and not args.allow_cross_eval:
            raise ValueError(
                f"Init manifest env_id={m_env_id!r} != eval env_id={env_id!r} (pass --allow-cross-eval to override)"
            )
        manifest_entries = mdata["episodes"][: args.num_episodes]
        if len(manifest_entries) < args.num_episodes:
            raise ValueError(
                f"Init manifest has only {len(manifest_entries)} episodes, requested {args.num_episodes}"
            )
        all_seeds = [int(e["seed"]) for e in manifest_entries]
    else:
        all_seeds = [args.start_seed + i for i in range(args.num_episodes)]

    # P1-5: Verify eval seeds are strictly disjoint from training & validation seeds
    assert_disjoint_eval_seeds(
        all_seeds,
        ckpt_cfg.get("train_seeds", []),
        ckpt_cfg.get("val_seeds", []),
    )

    is_cpu_sim = args.sim_backend in ("physx_cpu", "cpu")
    batch_envs = 1 if is_cpu_sim else min(args.num_envs, len(all_seeds))
    if batch_envs > 1 and manifest_entries is None and not args.allow_unpaired_batch_rng:
        raise ValueError(
            f"Refusing to run num_envs={batch_envs} > 1 without --init-manifest (P0-2: PegInsertionSide "
            f"has batch-coupled pose/qpos RNG). Freeze a manifest first with --freeze-init-manifest, "
            f"or use --num-envs 1, or pass --allow-unpaired-batch-rng for debugging only."
        )

    print(
        f"=== DP3 Closed-Loop Eval (Strict Final @ step {args.max_steps}) ===\n"
        f"ckpt={args.ckpt} ({sd_key}) | norm_keys={norm_shapes}\n"
        f"env={env_id} | sampler={sampler} | N={n_points} | lod_frac={lod_frac} | z_min={ecfg['z_min']}\n"
        f"episodes={len(all_seeds)} (seeds {all_seeds[0]}..{all_seeds[-1]}) | "
        f"init_manifest={args.init_manifest or 'NONE(B=1_exact)'}\n"
        f"sim_backend={args.sim_backend} | num_envs={batch_envs} | "
        f"obs_capture=last_{n_obs_steps}_of_{n_action_steps}",
        flush=True,
    )

    env = gym.make(
        env_id,
        num_envs=batch_envs,
        obs_mode="none",
        reward_mode="none",
        control_mode="pd_ee_delta_pose",
        render_mode=None,
        sim_backend=args.sim_backend,
        render_backend="gpu",
        reconfiguration_freq=1,
        sensor_configs=envs_ms.make_peg_sensor_configs(
            width=ecfg["width"], height=ecfg["height"], shader_pack="default"
        ),
    )

    ep_records: List[Dict[str, Any]] = []
    t0 = time.perf_counter()
    total_renders = 0
    total_sim_steps = 0
    max_fp_diff = 0.0

    try:
        for b_start in range(0, len(all_seeds), batch_envs):
            batch_seeds = all_seeds[b_start : b_start + batch_envs]
            valid_b = len(batch_seeds)

            # P0-2: Exact reset without silent fallback; verify per-slot init fingerprint when manifest given
            if manifest_entries is not None:
                batch_entries = manifest_entries[b_start : b_start + valid_b]
                if valid_b < batch_envs:
                    padded_entries = list(batch_entries) + [batch_entries[-1]] * (batch_envs - valid_b)
                else:
                    padded_entries = list(batch_entries)
                fp_diffs = envs_ms.reset_env_from_manifest_batch(env, padded_entries, atol=1e-4)
                for d in fp_diffs[:valid_b]:
                    if d:
                        max_fp_diff = max(max_fp_diff, max(d.values()))
                padded_seeds = [int(e["seed"]) for e in padded_entries]
            else:
                padded_seeds = batch_seeds + [batch_seeds[-1]] * (batch_envs - valid_b)
                seed_arg: Any = padded_seeds if batch_envs > 1 else padded_seeds[0]
                env.reset(seed=seed_arg, options={"reconfigure": True})

            ep_caches = [envs_ms.build_peg_episode_cache(env, env_idx=i) for i in range(valid_b)]
            pc_hist: List[Deque[np.ndarray]] = [collections.deque(maxlen=n_obs_steps) for _ in range(batch_envs)]
            st_hist: List[Deque[np.ndarray]] = [collections.deque(maxlen=n_obs_steps) for _ in range(batch_envs)]

            ever_grasped = [False] * valid_b
            ever_near_hole = [False] * valid_b
            ever_aligned_strict = [False] * valid_b
            ever_success = [False] * valid_b
            first_success_step = [-1] * valid_b
            sustained_success_steps = [0] * valid_b
            current_success_streak = [0] * valid_b
            min_near_lat_mm = [float("inf")] * valid_b
            min_strict_lat_mm = [float("inf")] * valid_b
            max_depth_mm = [float("-inf")] * valid_b

            def _capture_obs(step_tag: int) -> None:
                nonlocal total_renders
                pcs = envs_ms.extract_float_pointclouds_batched(
                    env,
                    camera_names=ecfg["cameras"],
                    crop_bounds=crop_bounds,
                    need_rgb=False,
                )
                sts = envs_ms.extract_agent_pos(env)
                total_renders += 1
                last_valid_pc: Optional[np.ndarray] = None
                last_valid_st: Optional[np.ndarray] = None
                for i in range(valid_b):
                    xyz = pcs[i]["xyz"]
                    if need_part_masks:
                        seg = pcs[i]["seg"]
                        masks = envs_ms.compute_peg_part_masks(env, xyz, seg, env_idx=i, cache=ep_caches[i])
                        crit_m, ctrl_m = masks["critical"], masks["control"]
                    else:
                        crit_m = ctrl_m = None
                    idx = samplers_ms.sample_pointcloud_indices(
                        xyz,
                        sampler,
                        n_budget=n_points,
                        critical_mask=crit_m,
                        control_mask=ctrl_m,
                        lod_frac=lod_frac,
                        seed=padded_seeds[i] * 1000 + step_tag,
                    )
                    pc_s = xyz[idx]
                    st_s = sts[i]
                    last_valid_pc, last_valid_st = pc_s, st_s
                    if len(pc_hist[i]) == 0:
                        for _ in range(n_obs_steps):
                            pc_hist[i].append(pc_s)
                            st_hist[i].append(st_s)
                    else:
                        pc_hist[i].append(pc_s)
                        st_hist[i].append(st_s)
                # Fill padding slots (strictly excluded from scoring) without wasting FPS work
                for i in range(valid_b, batch_envs):
                    assert last_valid_pc is not None and last_valid_st is not None
                    if len(pc_hist[i]) == 0:
                        for _ in range(n_obs_steps):
                            pc_hist[i].append(last_valid_pc)
                            st_hist[i].append(last_valid_st)
                    else:
                        pc_hist[i].append(last_valid_pc)
                        st_hist[i].append(last_valid_st)

            _capture_obs(0)
            step = 0
            decision_idx = 0
            last_metrics: List[Dict[str, Any]] = []

            while step < args.max_steps:
                pc_batch = np.stack([np.stack(list(pc_hist[i]), axis=0) for i in range(batch_envs)], axis=0)
                st_batch = np.stack([np.stack(list(st_hist[i]), axis=0) for i in range(batch_envs)], axis=0)
                obs_dict = {
                    "point_cloud": torch.from_numpy(pc_batch).to(device=device, dtype=torch.float32),
                    "agent_pos": torch.from_numpy(st_batch).to(device=device, dtype=torch.float32),
                }
                # P1-4: Fix DP3 diffusion inference RNG deterministically
                inf_seed = derive_diffusion_inference_seed(batch_seeds, decision_idx)
                fork_devs = [device] if device.type == "cuda" else []
                with torch.random.fork_rng(devices=fork_devs), torch.no_grad():
                    torch.manual_seed(inf_seed)
                    if device.type == "cuda":
                        torch.cuda.manual_seed(inf_seed)
                    act_seq = policy.predict_action(obs_dict)["action"].detach().cpu().numpy()

                if act_seq.shape[1] < n_action_steps:
                    raise RuntimeError(
                        f"DP3 predict_action returned {act_seq.shape[1]} steps < n_action_steps={n_action_steps}"
                    )
                decision_idx += 1

                for a_i in range(n_action_steps):
                    if step >= args.max_steps:
                        break
                    act_step = act_seq[:, a_i, :]
                    if is_cpu_sim:
                        env.step(act_step[0])
                    else:
                        env.step(torch.from_numpy(act_step).to(device=env.unwrapped.device, dtype=torch.float32))
                    step += 1
                    total_sim_steps += 1

                    # P1-7: Single vectorized stage/success query per env step
                    last_metrics = envs_ms.compute_peg_stage_metrics_batched(env)
                    for i in range(valid_b):
                        m = last_metrics[i]
                        if m["is_grasped"]:
                            ever_grasped[i] = True
                        if m["is_near_hole"]:
                            ever_near_hole[i] = True
                            min_near_lat_mm[i] = min(min_near_lat_mm[i], float(m["lateral_err_m"]) * 1000.0)
                        if m["is_aligned_strict"]:
                            ever_aligned_strict[i] = True
                            min_strict_lat_mm[i] = min(min_strict_lat_mm[i], float(m["lateral_err_m"]) * 1000.0)
                        max_depth_mm[i] = max(max_depth_mm[i], float(m["insertion_depth_m"]) * 1000.0)
                        if m["success"]:
                            sustained_success_steps[i] += 1
                            current_success_streak[i] += 1
                            if not ever_success[i]:
                                ever_success[i] = True
                                first_success_step[i] = step
                        else:
                            current_success_streak[i] = 0

                    # P1-7: Capture obs ONLY on the final n_obs_steps of each action chunk (~4x faster)
                    if should_capture_obs_at_chunk_step(a_i, n_action_steps, n_obs_steps, step, args.max_steps):
                        _capture_obs(step)

            # P0-3: Strict final metrics at fixed max_steps=300 (independent of other batch slots)
            final_metrics = last_metrics if last_metrics else envs_ms.compute_peg_stage_metrics_batched(env)
            for i in range(valid_b):
                end_m = final_metrics[i]
                ep_records.append(
                    {
                        "seed": int(batch_seeds[i]),
                        "eval_steps": int(step),
                        "success_final": bool(end_m["success"]),
                        "success_ever": bool(ever_success[i]),
                        "first_success_step": int(first_success_step[i]),
                        "sustained_success_steps": int(sustained_success_steps[i]),
                        "final_sustained_streak": int(current_success_streak[i]),
                        "ever_grasped": bool(ever_grasped[i]),
                        "ever_near_hole": bool(ever_near_hole[i]),
                        "ever_aligned_strict": bool(ever_aligned_strict[i]),
                        "min_near_hole_lateral_err_mm": round(min_near_lat_mm[i], 3) if math.isfinite(min_near_lat_mm[i]) else None,
                        "min_align_strict_lateral_err_mm": round(min_strict_lat_mm[i], 3) if math.isfinite(min_strict_lat_mm[i]) else None,
                        "max_insertion_depth_mm": round(max_depth_mm[i], 3) if math.isfinite(max_depth_mm[i]) else None,
                        "final_lateral_err_mm": round(float(end_m["lateral_err_m"]) * 1000.0, 3),
                        "final_ang_err_deg": round(float(np.degrees(end_m["ang_err_rad"])), 2),
                        "final_insertion_depth_mm": round(float(end_m["insertion_depth_m"]) * 1000.0, 3),
                    }
                )

            n_done = len(ep_records)
            k_fin = sum(1 for r in ep_records if r["success_final"])
            k_ev = sum(1 for r in ep_records if r["success_ever"])
            k_gr = sum(1 for r in ep_records if r["ever_grasped"])
            print(
                f"[Eval {sampler}] {n_done}/{len(all_seeds)} | "
                f"final={k_fin}/{n_done} ({k_fin/n_done:.1%}) | "
                f"ever={k_ev}/{n_done} ({k_ev/n_done:.1%}) | "
                f"grasp={k_gr}/{n_done} ({k_gr/n_done:.1%}) | "
                f"elapsed={time.perf_counter()-t0:.1f}s",
                flush=True,
            )
            if args.early_stop_zero > 0 and n_done >= args.early_stop_zero and k_fin == 0 and k_ev == 0:
                print(f"[Eval {sampler}] Pilot early-stopping after 0/{n_done} successes.", flush=True)
                break
    finally:
        env.close()

    n_eval = len(ep_records)
    k_final = sum(1 for r in ep_records if r["success_final"])
    k_ever = sum(1 for r in ep_records if r["success_ever"])
    k_grasp = sum(1 for r in ep_records if r["ever_grasped"])
    k_near = sum(1 for r in ep_records if r["ever_near_hole"])
    k_strict = sum(1 for r in ep_records if r["ever_aligned_strict"])
    fin_lo, fin_hi = wilson_ci_95(k_final, n_eval)
    ev_lo, ev_hi = wilson_ci_95(k_ever, n_eval)

    out_payload = {
        "primary_endpoint": f"strict_final_success_at_step_{args.max_steps}",
        "ckpt": args.ckpt,
        "ckpt_weights_key": sd_key,
        "ckpt_global_step": int(ckpt.get("global_step", -1)),
        "ckpt_normalizer_sha256": ckpt_cfg.get("normalizer_sha256"),
        "ckpt_dp3_git_commit": ckpt_cfg.get("dp3_git_commit"),
        "env_id": env_id,
        "sampler": sampler,
        "n_points": n_points,
        "lod_frac": lod_frac,
        "z_min": ecfg["z_min"],
        "crop_bounds": [list(crop_bounds[0]), list(crop_bounds[1])],
        "mask_version": ecfg["mask_version"],
        "is_cross_eval": ecfg["is_cross_eval"],
        "cross_eval_overrides": ecfg["cross_eval_overrides"],
        "init_manifest": args.init_manifest,
        "max_init_fingerprint_diff": round(max_fp_diff, 7),
        "diffusion_rng_mode": "fork_rng_per_batch_decision_step",
        "sim_backend": args.sim_backend,
        "num_envs": batch_envs,
        "max_steps": args.max_steps,
        "n_episodes": n_eval,
        "success_final_count": k_final,
        "success_final_rate": round(k_final / max(1, n_eval), 4),
        "success_final_wilson95": [round(fin_lo, 4), round(fin_hi, 4)],
        "success_ever_count": k_ever,
        "success_ever_rate": round(k_ever / max(1, n_eval), 4),
        "success_ever_wilson95": [round(ev_lo, 4), round(ev_hi, 4)],
        "grasp_rate": round(k_grasp / max(1, n_eval), 4),
        "near_hole_rate": round(k_near / max(1, n_eval), 4),
        "align_strict_rate": round(k_strict / max(1, n_eval), 4),
        "total_sim_steps": total_sim_steps,
        "total_render_captures": total_renders,
        "wall_sec": round(time.perf_counter() - t0, 2),
        "episodes": ep_records,
    }
    out_path = Path(args.out_json)
    _atomic_write_json(out_path, out_payload)

    print("\n=== Eval Summary ===", flush=True)
    print(
        f"Env={env_id} | Sampler={sampler} | "
        f"PRIMARY Final@{args.max_steps}={k_final}/{n_eval} = {out_payload['success_final_rate']:.1%} "
        f"(95% CI [{fin_lo:.1%}, {fin_hi:.1%}]) | "
        f"Ever={k_ever}/{n_eval} ({out_payload['success_ever_rate']:.1%}) | "
        f"Grasp={out_payload['grasp_rate']:.1%} | NearHole={out_payload['near_hole_rate']:.1%} | "
        f"StrictAlign={out_payload['align_strict_rate']:.1%} | renders={total_renders}/{total_sim_steps} steps",
        flush=True,
    )
    print(f"Saved: {out_path}", flush=True)


if __name__ == "__main__":
    main()
