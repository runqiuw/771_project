"""Gate G2-b Step 3 (Colab G4 / RTX PRO 6000 GPU):
Train unmodified official 3D-Diffusion-Policy (DP3) on a ManiSkill3 zarr store
produced by Step 2, enforcing the **shared pre-sampling LinearNormalizer**
across {fps, uniform, lod, lod_ctrl}.

Supports launching 2-4 processes concurrently on a single 96 GB RTX PRO 6000
(each DP3 process uses ~4-8 GB VRAM).

Usage:
  python experiments/E16_maniskill_lod/step3_train_dp3_g2b.py \
      --dp3-repo /content/3D-Diffusion-Policy \
      --zarr-path /content/zarr_2mm/PegInsertionSide2mm-v1_lod_n1024.zarr \
      --shared-norm /content/zarr_2mm/PegInsertionSide2mm-v1_shared_normalizer.npz \
      --sampler lod \
      --seed 42 \
      --num-epochs 300 \
      --batch-size 128 \
      --out-dir /content/runs/dp3_2mm_lod_s42 \
      --sync-dir /content/drive/MyDrive/771_plan23/g2b/dp3_2mm_lod_s42
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import random
import shutil
import sys
import time
import types
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader


def _ensure_dp3_importable(dp3_repo: str) -> None:
    """Add official 3D-Diffusion-Policy package to sys.path with 0 repo edits.

    Note: official dp3.py has an unused top-level `import pytorch3d.ops` on line 11.
    If pytorch3d is not built for cu128/sm_120, register a minimal stub so unmodified
    upstream dp3.py imports cleanly.
    """
    pkg_root = Path(dp3_repo) / "3D-Diffusion-Policy"
    if not pkg_root.exists():
        pkg_root = Path(dp3_repo)
    if str(pkg_root) not in sys.path:
        sys.path.insert(0, str(pkg_root))

    try:
        import pytorch3d.ops  # noqa: F401
    except ImportError:
        p3d = types.ModuleType("pytorch3d")
        p3d_ops = types.ModuleType("pytorch3d.ops")
        p3d.ops = p3d_ops
        sys.modules["pytorch3d"] = p3d
        sys.modules["pytorch3d.ops"] = p3d_ops


def build_shared_normalizer(shared_norm_npz: str):
    """Build official DP3 LinearNormalizer (mode='limits') from pre-sampling min/max."""
    from diffusion_policy_3d.model.common.normalizer import LinearNormalizer

    stats = np.load(shared_norm_npz)
    data = {}
    for key in ("point_cloud", "agent_pos", "action"):
        mn = stats[f"{key}_min"].astype(np.float32)
        mx = stats[f"{key}_max"].astype(np.float32)
        # Passing a (2, D) [min, max] matrix to mode='limits' yields the exact
        # identical scale/offset as fitting over the entire pre-sampling dataset.
        data[key] = np.stack([mn, mx], axis=0)
    normalizer = LinearNormalizer()
    normalizer.fit(data=data, last_n_dims=1, mode="limits")
    return normalizer


def build_official_dp3_policy(
    n_points: int = 1024,
    state_dim: int = 16,
    action_dim: int = 7,
    horizon: int = 16,
    n_obs_steps: int = 2,
    n_action_steps: int = 8,
    encoder_output_dim: int = 64,
    num_inference_steps: int = 10,
):
    """Instantiate official unmodified DP3 matching diffusion_policy_3d/config/dp3.yaml."""
    from diffusers.schedulers.scheduling_ddim import DDIMScheduler
    from diffusion_policy_3d.policy.dp3 import DP3

    shape_meta = {
        "obs": {
            "point_cloud": {"shape": [n_points, 3], "type": "point_cloud"},
            "agent_pos": {"shape": [state_dim], "type": "low_dim"},
        },
        "action": {"shape": [action_dim]},
    }
    noise_scheduler = DDIMScheduler(
        num_train_timesteps=100,
        beta_start=0.0001,
        beta_end=0.02,
        beta_schedule="squaredcos_cap_v2",
        clip_sample=True,
        set_alpha_to_one=True,
        steps_offset=0,
        prediction_type="sample",
    )
    pc_enc_cfg = OmegaConf.create(
        {
            "in_channels": 3,
            "out_channels": encoder_output_dim,
            "use_layernorm": True,
            "final_norm": "layernorm",
            "normal_channel": False,
        }
    )
    policy = DP3(
        shape_meta=shape_meta,
        noise_scheduler=noise_scheduler,
        horizon=horizon,
        n_action_steps=n_action_steps,
        n_obs_steps=n_obs_steps,
        num_inference_steps=num_inference_steps,
        obs_as_global_cond=True,
        diffusion_step_embed_dim=128,
        down_dims=(512, 1024, 2048),
        kernel_size=5,
        n_groups=8,
        condition_type="film",
        use_down_condition=True,
        use_mid_condition=True,
        use_up_condition=True,
        encoder_output_dim=encoder_output_dim,
        crop_shape=None,
        use_pc_color=False,
        pointnet_type="pointnet",
        pointcloud_encoder_cfg=pc_enc_cfg,
    )
    return policy


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Gate G2-b Step 3: Official DP3 training with shared normalizer")
    p.add_argument("--dp3-repo", type=str, required=True, help="Path to unmodified 3D-Diffusion-Policy repo")
    p.add_argument("--zarr-path", type=str, required=True)
    p.add_argument("--shared-norm", type=str, required=True, help="Pre-sampling shared normalizer .npz")
    p.add_argument("--sampler", type=str, required=True, choices=["fps", "uniform", "lod", "lod_ctrl"])
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--sync-dir", type=str, default=None, help="Optional Google Drive dir to copy checkpoints/logs")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-6)
    p.add_argument("--warmup-steps", type=int, default=500)
    p.add_argument("--num-epochs", type=int, default=300)
    p.add_argument("--max-steps", type=int, default=None, help="Optional cap on optimizer steps (takes precedence over epochs)")
    p.add_argument("--horizon", type=int, default=16)
    p.add_argument("--n-obs-steps", type=int, default=2)
    p.add_argument("--n-action-steps", type=int, default=8)
    p.add_argument("--encoder-output-dim", type=int, default=64)
    p.add_argument("--save-every-epochs", type=int, default=50)
    p.add_argument("--val-ratio", type=float, default=0.05)
    p.add_argument("--device", type=str, default="cuda:0")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    _ensure_dp3_importable(args.dp3_repo)

    from diffusion_policy_3d.common.pytorch_util import dict_apply
    from diffusion_policy_3d.dataset.metaworld_dataset import MetaworldDataset
    from diffusion_policy_3d.model.diffusion.ema_model import EMAModel
    from diffusers.optimization import get_scheduler

    set_all_seeds(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sync_dir = Path(args.sync_dir) if args.sync_dir else None
    if sync_dir is not None:
        sync_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    # Official MetaworldDataset reads ['state', 'action', 'point_cloud'] from zarr
    dataset = MetaworldDataset(
        zarr_path=args.zarr_path,
        horizon=args.horizon,
        pad_before=args.n_obs_steps - 1,
        pad_after=args.n_action_steps - 1,
        seed=42,
        val_ratio=args.val_ratio,
    )
    val_dataset = dataset.get_validation_dataset() if args.val_ratio > 0 else None

    sample0 = dataset[0]
    n_points = int(sample0["obs"]["point_cloud"].shape[1])
    state_dim = int(sample0["obs"]["agent_pos"].shape[1])
    action_dim = int(sample0["action"].shape[1])

    policy = build_official_dp3_policy(
        n_points=n_points,
        state_dim=state_dim,
        action_dim=action_dim,
        horizon=args.horizon,
        n_obs_steps=args.n_obs_steps,
        n_action_steps=args.n_action_steps,
        encoder_output_dim=args.encoder_output_dim,
    )
    shared_norm = build_shared_normalizer(args.shared_norm)
    policy.set_normalizer(shared_norm)
    policy.to(device)

    ema_model = copy.deepcopy(policy)
    ema_model.to(device)
    ema = EMAModel(
        model=ema_model,
        update_after_step=0,
        inv_gamma=1.0,
        power=0.75,
        min_value=0.0,
        max_value=0.9999,
    )

    train_loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=len(dataset) >= args.batch_size,
    )
    val_loader = (
        DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=max(1, args.num_workers // 2),
            pin_memory=True,
        )
        if (val_dataset is not None and len(val_dataset) > 0)
        else None
    )

    steps_per_epoch = max(1, len(train_loader))
    total_steps = args.max_steps if args.max_steps is not None else (args.num_epochs * steps_per_epoch)

    optimizer = torch.optim.AdamW(
        policy.parameters(),
        lr=args.lr,
        betas=(0.95, 0.999),
        eps=1e-8,
        weight_decay=args.weight_decay,
    )
    lr_scheduler = get_scheduler(
        "cosine",
        optimizer=optimizer,
        num_warmup_steps=min(args.warmup_steps, max(1, total_steps // 10)),
        num_training_steps=total_steps,
    )

    cfg_meta = {
        "sampler": args.sampler,
        "zarr_path": args.zarr_path,
        "shared_norm": args.shared_norm,
        "seed": args.seed,
        "n_points": n_points,
        "state_dim": state_dim,
        "action_dim": action_dim,
        "horizon": args.horizon,
        "n_obs_steps": args.n_obs_steps,
        "n_action_steps": args.n_action_steps,
        "encoder_output_dim": args.encoder_output_dim,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "num_episodes_total": int(dataset.replay_buffer.n_episodes),
        "train_samples": int(len(dataset)),
        "steps_per_epoch": int(steps_per_epoch),
        "total_steps_target": int(total_steps),
    }
    with open(out_dir / "train_config.json", "w", encoding="utf-8") as f:
        json.dump(cfg_meta, f, indent=2)

    print(f"=== DP3 Training [{args.sampler}] seed={args.seed} ===", flush=True)
    print(json.dumps(cfg_meta, indent=2), flush=True)

    global_step = 0
    history: List[Dict[str, Any]] = []
    t_start = time.perf_counter()

    def _save_ckpt(tag: str, epoch: int) -> Path:
        ckpt_path = out_dir / f"ckpt_{tag}.pt"
        payload = {
            "config": cfg_meta,
            "epoch": epoch,
            "global_step": global_step,
            "policy_state_dict": policy.state_dict(),
            "ema_state_dict": ema_model.state_dict(),
        }
        torch.save(payload, ckpt_path)
        if sync_dir is not None:
            shutil.copy2(ckpt_path, sync_dir / ckpt_path.name)
            shutil.copy2(out_dir / "train_config.json", sync_dir / "train_config.json")
            if (out_dir / "train_log.jsonl").exists():
                shutil.copy2(out_dir / "train_log.jsonl", sync_dir / "train_log.jsonl")
        return ckpt_path

    log_file = out_dir / "train_log.jsonl"
    epoch = 0
    while global_step < total_steps and epoch < args.num_epochs:
        epoch += 1
        policy.train()
        ep_losses = []
        t_ep0 = time.perf_counter()
        for batch in train_loader:
            batch = dict_apply(batch, lambda x: x.to(device, non_blocking=True))
            loss, _ = policy.compute_loss(batch)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            lr_scheduler.step()
            ema.step(policy)
            ep_losses.append(float(loss.item()))
            global_step += 1
            if global_step >= total_steps:
                break

        dt_ep = time.perf_counter() - t_ep0
        train_loss = float(np.mean(ep_losses)) if ep_losses else float("nan")

        val_loss = None
        if val_loader is not None and (epoch == 1 or epoch % 10 == 0 or global_step >= total_steps):
            ema_model.eval()
            vlosses = []
            with torch.no_grad():
                for vb in val_loader:
                    vb = dict_apply(vb, lambda x: x.to(device, non_blocking=True))
                    vl, _ = ema_model.compute_loss(vb)
                    vlosses.append(float(vl.item()))
            val_loss = float(np.mean(vlosses)) if vlosses else None

        vram_gb = (
            round(torch.cuda.max_memory_allocated(device) / (1024**3), 2)
            if torch.cuda.is_available()
            else 0.0
        )
        it_per_sec = len(ep_losses) / max(dt_ep, 1e-6)
        rec = {
            "epoch": epoch,
            "global_step": global_step,
            "train_loss": round(train_loss, 6),
            "val_loss": round(val_loss, 6) if val_loss is not None else None,
            "lr": float(lr_scheduler.get_last_lr()[0]),
            "it_per_sec": round(it_per_sec, 2),
            "vram_gb": vram_gb,
            "elapsed_sec": round(time.perf_counter() - t_start, 1),
        }
        history.append(rec)
        with open(log_file, "a", encoding="utf-8") as lf:
            lf.write(json.dumps(rec) + "\n")

        if epoch == 1 or epoch % 10 == 0 or global_step >= total_steps:
            print(
                f"[{args.sampler} s{args.seed}] ep={epoch:04d} step={global_step:06d} "
                f"loss={train_loss:.5f} val={val_loss if val_loss is not None else -1:.5f} "
                f"speed={it_per_sec:.1f} it/s vram={vram_gb:.2f}GB t={rec['elapsed_sec']}s",
                flush=True,
            )

        if epoch % args.save_every_epochs == 0:
            _save_ckpt(f"ep{epoch:04d}", epoch)

    final_ckpt = _save_ckpt("final", epoch)
    print(f"Training complete: {final_ckpt} (total_sec={time.perf_counter()-t_start:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
