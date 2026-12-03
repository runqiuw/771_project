"""Gate G2-b Step 3 (Colab G4 / RTX PRO 6000 GPU):
Train unmodified official 3D-Diffusion-Policy (DP3 @ 47385d9) on a ManiSkill3
Zarr store produced by Step 2, enforcing:
  - P0-1: OmegaConf DictConfig shape_meta (fixes upstream dict_apply crash)
  - P0-7: Strict Zarr / normalizer SHA256 / dataset_manifest.json identity check
  - P1-3: Exact train/val episode split matching the train-only shared normalizer
  - P1-8: Explicit optimizer-step budget (--max-steps, default 60,000) without
          epoch-cap / cosine-LR mismatch
  - P1-10: Atomic checkpointing + full --resume (optimizer, scheduler, EMA step,
           RNG states)
  - P2-2: Fail-fast horizon/obs/action validation + device-safe VRAM reporting

Usage:
  python experiments/E16_maniskill_lod/step3_train_dp3_g2b.py \
      --dp3-repo /content/3D-Diffusion-Policy \
      --zarr-path /content/zarr_2mm/PegInsertionSide2mm-v1_lod_n1024.zarr \
      --shared-norm /content/zarr_2mm/PegInsertionSide2mm-v1_shared_normalizer.npz \
      --sampler lod \
      --seed 42 \
      --max-steps 60000 \
      --save-every-steps 20000 \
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
import subprocess
import sys
import time
import types
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

try:
    from omegaconf import DictConfig, OmegaConf
except ImportError:
    DictConfig = Any  # type: ignore[misc, assignment]
    OmegaConf = None  # type: ignore[assignment]

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import envs_ms  # noqa: E402
import samplers_ms  # noqa: E402


def _git_commit_in(repo_dir: Optional[str]) -> str:
    if not repo_dir:
        return "unknown"
    try:
        out = subprocess.check_output(
            ["git", "-C", str(repo_dir), "rev-parse", "--short=12", "HEAD"],
            stderr=subprocess.DEVNULL,
        )
        return out.decode().strip()
    except Exception:
        return "unknown"


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, path)


def _atomic_torch_save(payload: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}"
    torch.save(payload, tmp)
    os.replace(tmp, path)


def _safe_copy_file(src: Path, dst: Path) -> bool:
    if not src.exists():
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.resolve() == dst.resolve():
        return False
    tmp = dst.parent / f".{dst.name}.tmp.{os.getpid()}"
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)
    return True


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


def make_shape_meta(n_points: int, state_dim: int, action_dim: int) -> DictConfig:
    """Construct shape_meta as an OmegaConf DictConfig (P0-1).

    Official DP3.__init__ runs `dict_apply(shape_meta['obs'], lambda x: x['shape'])`,
    where `dict_apply` recurses into plain Python `dict` values (crashing with
    `TypeError: list indices must be integers or slices, not str`). Keeping
    `shape_meta` as a `DictConfig` matches upstream Hydra config loading and
    prevents recursion into the leaf metadata dicts.
    """
    return OmegaConf.create(
        {
            "obs": {
                "point_cloud": {"shape": [int(n_points), 3], "type": "point_cloud"},
                "agent_pos": {"shape": [int(state_dim)], "type": "low_dim"},
            },
            "action": {"shape": [int(action_dim)]},
        }
    )


def validate_horizon_and_budget(
    horizon: int,
    n_obs_steps: int,
    n_action_steps: int,
    batch_size: int = 1,
    max_steps: Optional[int] = None,
    num_epochs: int = 0,
) -> None:
    """Fail-fast validation of temporal parameters and training budget (P2-2)."""
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")
    if n_obs_steps < 1:
        raise ValueError(f"n_obs_steps must be >= 1, got {n_obs_steps}")
    if n_action_steps < 1:
        raise ValueError(f"n_action_steps must be >= 1, got {n_action_steps}")
    if n_obs_steps - 1 + n_action_steps > horizon:
        raise ValueError(
            f"Invalid temporal layout: n_obs_steps - 1 + n_action_steps "
            f"({n_obs_steps} - 1 + {n_action_steps} = {n_obs_steps - 1 + n_action_steps}) "
            f"exceeds horizon ({horizon}); official DP3 would truncate the action chunk."
        )
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if max_steps is not None and max_steps > 0:
        pass
    elif num_epochs >= 1:
        pass
    else:
        raise ValueError(f"Either --max-steps > 0 or --num-epochs >= 1 is required (got max_steps={max_steps}, num_epochs={num_epochs})")


def compute_training_schedule(
    steps_per_epoch: int,
    max_steps: Optional[int],
    num_epochs: int,
) -> Tuple[int, Optional[int]]:
    """Return (total_steps, max_epochs_or_None) (P1-8).

    When `max_steps` is a positive integer, it is the sole stopping criterion
    (`max_epochs = None`) so the cosine LR schedule always terminates smoothly
    at `global_step == total_steps` regardless of `num_epochs`.
    """
    if steps_per_epoch < 1:
        raise ValueError(f"steps_per_epoch must be >= 1, got {steps_per_epoch}")
    if max_steps is not None and max_steps > 0:
        return int(max_steps), None
    if num_epochs < 1:
        raise ValueError(f"num_epochs must be >= 1 when max_steps is unset, got {num_epochs}")
    return int(num_epochs * steps_per_epoch), int(num_epochs)


def verify_dataset_artifacts(
    zarr_path: str,
    shared_norm_path: str,
    expected_sampler: str,
    manifest_path: Optional[str] = None,
    expected_env_id: Optional[str] = None,
    expected_lod_frac: Optional[float] = None,
    expected_z_min: Optional[float] = None,
    allow_unverified: bool = False,
) -> Dict[str, Any]:
    """Cross-verify Zarr meta.attrs, shared normalizer SHA256, and dataset manifest (P0-7, P1-3)."""
    import zarr

    z_path = Path(zarr_path)
    n_path = Path(shared_norm_path)
    if not z_path.exists():
        raise FileNotFoundError(f"Zarr store not found: {z_path}")
    if not n_path.exists():
        raise FileNotFoundError(f"Shared normalizer not found: {n_path}")

    actual_norm_sha = samplers_ms.compute_normalizer_npz_sha256(str(n_path))

    root = zarr.open(str(z_path), mode="r")
    meta_attrs = dict(root["meta"].attrs) if "meta" in root else {}
    n_episodes = int(len(root["meta"]["episode_ends"]))

    # Locate manifest file if not explicitly provided
    m_path: Optional[Path] = Path(manifest_path) if manifest_path else None
    if m_path is None:
        env_hint = meta_attrs.get("env_id")
        candidates = []
        if env_hint:
            candidates.append(z_path.parent / f"{env_hint}_dataset_manifest.json")
        candidates.extend(sorted(z_path.parent.glob("*_dataset_manifest.json")))
        for cand in candidates:
            if cand.exists():
                m_path = cand
                break

    manifest: Optional[Dict[str, Any]] = None
    if m_path is not None and m_path.exists():
        with open(m_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)

    if not allow_unverified:
        required_meta_keys = [
            "sampler",
            "env_id",
            "n_points",
            "lod_frac",
            "z_min",
            "mask_version",
            "normalizer_sha256",
            "train_indices",
            "val_indices",
            "episode_seeds",
        ]
        missing = [k for k in required_meta_keys if k not in meta_attrs]
        if missing:
            raise ValueError(
                f"Zarr meta.attrs missing required provenance keys {missing} in {z_path}. "
                f"Re-run updated Step 2 or pass --allow-unverified-manifest only for legacy unit tests."
            )
        if str(meta_attrs["sampler"]) != str(expected_sampler):
            raise ValueError(
                f"Sampler mismatch! CLI --sampler={expected_sampler!r} but Zarr meta.attrs['sampler']="
                f"{meta_attrs['sampler']!r} ({z_path})"
            )
        if str(meta_attrs["normalizer_sha256"]) != actual_norm_sha:
            raise ValueError(
                f"Normalizer SHA256 mismatch! Zarr expects {meta_attrs['normalizer_sha256']}, "
                f"but {n_path} hashes to {actual_norm_sha}"
            )
        if manifest is None:
            raise FileNotFoundError(
                f"Dataset manifest JSON not found beside {z_path} (searched {m_path}). "
                f"Pass --manifest <path> or re-run Step 2."
            )
        if expected_sampler not in manifest.get("methods", []):
            raise ValueError(
                f"Sampler {expected_sampler!r} not listed in manifest methods {manifest.get('methods')}"
            )
        if str(manifest.get("normalizer_sha256")) != actual_norm_sha:
            raise ValueError(
                f"Manifest normalizer_sha256={manifest.get('normalizer_sha256')} != actual {actual_norm_sha}"
            )
        if str(manifest.get("normalizer_fit_scope")) != "train_split_only":
            raise ValueError(
                f"Refusing normalizer with fit_scope={manifest.get('normalizer_fit_scope')!r}; "
                f"must be 'train_split_only' (P1-3)."
            )
        if str(manifest.get("env_id")) != str(meta_attrs["env_id"]):
            raise ValueError(f"Manifest env_id={manifest.get('env_id')} != Zarr env_id={meta_attrs['env_id']}")
        if int(manifest.get("n_points", -1)) != int(meta_attrs["n_points"]):
            raise ValueError(f"Manifest n_points={manifest.get('n_points')} != Zarr n_points={meta_attrs['n_points']}")
        if abs(float(manifest.get("lod_frac", -1.0)) - float(meta_attrs["lod_frac"])) > 1e-6:
            raise ValueError(f"Manifest lod_frac={manifest.get('lod_frac')} != Zarr lod_frac={meta_attrs['lod_frac']}")
        if abs(float(manifest.get("z_min", -999.0)) - float(meta_attrs["z_min"])) > 1e-6:
            raise ValueError(f"Manifest z_min={manifest.get('z_min')} != Zarr z_min={meta_attrs['z_min']}")
        if str(manifest.get("mask_version")) != str(meta_attrs["mask_version"]):
            raise ValueError(
                f"Manifest mask_version={manifest.get('mask_version')} != Zarr mask_version={meta_attrs['mask_version']}"
            )
        if list(manifest.get("train_indices", [])) != list(meta_attrs["train_indices"]):
            raise ValueError("Manifest train_indices disagrees with Zarr meta.attrs train_indices")
        if list(manifest.get("val_indices", [])) != list(meta_attrs["val_indices"]):
            raise ValueError("Manifest val_indices disagrees with Zarr meta.attrs val_indices")
        if int(manifest.get("n_saved_episodes", -1)) != n_episodes:
            raise ValueError(
                f"Manifest n_saved_episodes={manifest.get('n_saved_episodes')} != Zarr n_episodes={n_episodes}"
            )

    if expected_env_id is not None and meta_attrs.get("env_id") is not None:
        if str(meta_attrs["env_id"]) != str(expected_env_id):
            raise ValueError(f"Expected env_id={expected_env_id!r}, got {meta_attrs['env_id']!r}")
    if expected_lod_frac is not None and meta_attrs.get("lod_frac") is not None:
        if abs(float(meta_attrs["lod_frac"]) - float(expected_lod_frac)) > 1e-6:
            raise ValueError(f"Expected lod_frac={expected_lod_frac}, got {meta_attrs['lod_frac']}")
    if expected_z_min is not None and meta_attrs.get("z_min") is not None:
        if abs(float(meta_attrs["z_min"]) - float(expected_z_min)) > 1e-6:
            raise ValueError(f"Expected z_min={expected_z_min}, got {meta_attrs['z_min']}")

    train_indices = [int(i) for i in meta_attrs.get("train_indices", list(range(n_episodes)))]
    val_indices = [int(i) for i in meta_attrs.get("val_indices", [])]
    episode_seeds = [int(s) for s in meta_attrs.get("episode_seeds", list(range(n_episodes)))]

    if len(train_indices) == 0:
        raise ValueError("Verified train_indices is empty.")
    if not set(train_indices).isdisjoint(set(val_indices)):
        raise ValueError("Overlap detected between train_indices and val_indices!")
    if max(train_indices + val_indices) >= n_episodes or min(train_indices + val_indices) < 0:
        raise ValueError(f"Split indices out of range for n_episodes={n_episodes}")

    train_seeds = [episode_seeds[i] for i in train_indices] if len(episode_seeds) == n_episodes else []
    val_seeds = [episode_seeds[i] for i in val_indices] if len(episode_seeds) == n_episodes else []

    resolution = (
        manifest.get("resolution")
        if manifest is not None and "resolution" in manifest
        else meta_attrs.get("resolution", [512, 512])
    )
    eff_z_min = float(meta_attrs.get("z_min", envs_ms.DEFAULT_Z_MIN))
    crop_bounds = (
        manifest.get("crop_bounds")
        if manifest is not None and "crop_bounds" in manifest
        else [list(b) for b in envs_ms.make_crop_bounds(z_min=eff_z_min)]
    )

    return {
        "verified": not allow_unverified,
        "manifest_path": str(m_path) if m_path is not None else None,
        "env_id": str(meta_attrs.get("env_id", expected_env_id or "PegInsertionSide2mm-v1")),
        "control_mode": str(meta_attrs.get("control_mode", "pd_ee_delta_pose")),
        "max_episode_steps": int(manifest.get("max_episode_steps", 300)) if manifest else 300,
        "sampler": str(meta_attrs.get("sampler", expected_sampler)),
        "n_points": int(meta_attrs.get("n_points", 1024)),
        "lod_frac": float(meta_attrs.get("lod_frac", 0.5)),
        "z_min": eff_z_min,
        "resolution": [int(resolution[0]), int(resolution[1])],
        "crop_bounds": crop_bounds,
        "cameras": list(manifest.get("cameras", ["base_camera", "hand_camera"])) if manifest else ["base_camera", "hand_camera"],
        "mask_version": str(meta_attrs.get("mask_version", "unknown")),
        "oracle_info_boundary": str(
            manifest.get(
                "oracle_info_boundary",
                "LoD and LoD-ctrl use simulator GT segmentation and object poses/extents (oracle geometry-guided budget allocation).",
            )
            if manifest
            else "LoD and LoD-ctrl use simulator GT segmentation and object poses/extents."
        ),
        "source_h5_sha256": str(meta_attrs.get("source_h5_sha256", "unknown")),
        "normalizer_sha256": actual_norm_sha,
        "normalizer_fit_scope": str(manifest.get("normalizer_fit_scope", "unknown")) if manifest else "unverified",
        "n_episodes": n_episodes,
        "train_indices": train_indices,
        "val_indices": val_indices,
        "episode_seeds": episode_seeds,
        "train_seeds": train_seeds,
        "val_seeds": val_seeds,
        "maniskill_version": str(manifest.get("maniskill_version", "unknown")) if manifest else "unknown",
        "sapien_version": str(manifest.get("sapien_version", "unknown")) if manifest else "unknown",
        "dataset_git_commit": str(manifest.get("git_commit", "unknown")) if manifest else "unknown",
    }


class PointCloudAttentionExtractor(nn.Module):
    """Adapt3R multi-head attention pooling point-cloud extractor (pre-authorized single-module swap).

    Drop-in replacement for official DP3's ``PointNetEncoderXYZ`` (``(B, N, 3) -> (B, out_channels)``).
    Unlike global max-pooling, softmax attention over learnable slot queries is explicitly sensitive
    to point density and preserves multi-part spatial relationships (e.g. peg tip vs hole rim).
    """

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 128,
        hidden_dim: int = 256,
        num_heads: int = 4,
        use_layernorm: bool = True,
        final_norm: str = "layernorm",
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.hidden_dim = int(hidden_dim)
        self.num_heads = int(num_heads)
        self.queries = nn.Parameter(torch.randn(self.num_heads, self.hidden_dim) * 0.02)

        def _make_branch() -> nn.Sequential:
            norm = (lambda: nn.LayerNorm(self.hidden_dim)) if use_layernorm else (lambda: nn.Identity())
            return nn.Sequential(
                nn.Linear(self.in_channels, self.hidden_dim),
                norm(),
                nn.ReLU(),
                nn.Linear(self.hidden_dim, self.hidden_dim),
                norm(),
                nn.ReLU(),
                nn.Linear(self.hidden_dim, self.hidden_dim),
                norm(),
                nn.ReLU(),
                nn.Linear(self.hidden_dim, self.hidden_dim),
            )

        self.K_mlp = _make_branch()
        self.V_mlp = _make_branch()
        if final_norm == "layernorm":
            self.final_projection = nn.Sequential(
                nn.Linear(self.hidden_dim * self.num_heads, self.out_channels),
                nn.LayerNorm(self.out_channels),
            )
        elif final_norm == "none":
            self.final_projection = nn.Linear(self.hidden_dim * self.num_heads, self.out_channels)
        else:
            raise ValueError(f"Unsupported final_norm={final_norm!r}")

    def forward(self, pc: torch.Tensor) -> torch.Tensor:
        B = pc.shape[0]
        K = self.K_mlp(pc)  # (B, N, hidden_dim)
        V = self.V_mlp(pc)  # (B, N, hidden_dim)
        Q = self.queries.unsqueeze(0).expand(B, -1, -1)  # (B, num_heads, hidden_dim)
        attn = F.scaled_dot_product_attention(Q, K, V, dropout_p=0.0, is_causal=False)
        x = attn.reshape(B, self.num_heads * self.hidden_dim)
        return self.final_projection(x)


class _HandFrameDatasetWrapper(Dataset):
    """On-the-fly world -> TCP/hand-frame point-cloud transform wrapper (zero Zarr edits)."""

    def __init__(self, base_dataset: Dataset) -> None:
        self.base = base_dataset

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        item = self.base[idx]
        pc_h = envs_ms.world_points_to_tcp_frame(item["obs"]["point_cloud"], item["obs"]["agent_pos"])
        return {
            "obs": {
                "point_cloud": pc_h,
                "agent_pos": item["obs"]["agent_pos"],
            },
            "action": item["action"],
        }


def build_shared_normalizer(
    shared_norm_npz: str,
    pc_minmax_override: Optional[Tuple[np.ndarray, np.ndarray]] = None,
):
    """Build official DP3 LinearNormalizer (mode='limits') from pre-sampling train-only min/max."""
    from diffusion_policy_3d.model.common.normalizer import LinearNormalizer

    stats = np.load(shared_norm_npz)
    data = {}
    for key in ("point_cloud", "agent_pos", "action"):
        if key == "point_cloud" and pc_minmax_override is not None:
            mn = np.asarray(pc_minmax_override[0], dtype=np.float32).reshape(-1)
            mx = np.asarray(pc_minmax_override[1], dtype=np.float32).reshape(-1)
        else:
            mn = stats[f"{key}_min"].astype(np.float32)
            mx = stats[f"{key}_max"].astype(np.float32)
        # Passing a (2, D) [min, max] matrix to mode='limits' yields the exact
        # identical scale/offset as fitting over the entire pre-sampling train split.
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
    pc_extractor: str = "pointnet",
):
    """Instantiate official DP3 (optionally swapping only obs_encoder.extractor -> AttentionExtractor)."""
    if pc_extractor not in ("pointnet", "attention"):
        raise ValueError(f"Unsupported pc_extractor={pc_extractor!r}; expected 'pointnet' or 'attention'")
    validate_horizon_and_budget(
        horizon=horizon,
        n_obs_steps=n_obs_steps,
        n_action_steps=n_action_steps,
        batch_size=1,
        max_steps=1,
    )
    from diffusers.schedulers.scheduling_ddim import DDIMScheduler
    from diffusion_policy_3d.policy.dp3 import DP3

    shape_meta = make_shape_meta(n_points=n_points, state_dim=state_dim, action_dim=action_dim)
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
            "out_channels": int(encoder_output_dim),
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
    if pc_extractor == "attention":
        policy.obs_encoder.extractor = PointCloudAttentionExtractor(
            in_channels=3,
            out_channels=int(encoder_output_dim),
            hidden_dim=256,
            num_heads=4,
            use_layernorm=True,
            final_norm="layernorm",
        )
    return policy


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _capture_rng_state(device: torch.device) -> Dict[str, Any]:
    state: Dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": None,
    }
    if device.type == "cuda":
        state["cuda"] = torch.cuda.get_rng_state(device)
    return state


def _restore_rng_state(state: Optional[Dict[str, Any]], device: torch.device) -> None:
    if not state:
        return
    if state.get("python") is not None:
        random.setstate(state["python"])
    if state.get("numpy") is not None:
        np.random.set_state(state["numpy"])
    if state.get("torch") is not None:
        t_state = state["torch"]
        if isinstance(t_state, torch.Tensor):
            t_state = t_state.to(device="cpu", dtype=torch.uint8)
        torch.set_rng_state(t_state)
    if device.type == "cuda" and state.get("cuda") is not None:
        c_state = state["cuda"]
        if isinstance(c_state, torch.Tensor):
            c_state = c_state.to(device="cpu", dtype=torch.uint8)
        torch.cuda.set_rng_state(c_state, device=device)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Gate G2-b Step 3: Official DP3 training with verified shared normalizer")
    p.add_argument("--dp3-repo", type=str, required=True, help="Path to unmodified 3D-Diffusion-Policy repo (@47385d9)")
    p.add_argument("--zarr-path", type=str, required=True)
    p.add_argument("--shared-norm", type=str, required=True, help="Pre-sampling train-only shared normalizer .npz")
    p.add_argument("--manifest", type=str, default=None, help="Optional explicit path to *_dataset_manifest.json")
    p.add_argument("--sampler", type=str, required=True, choices=["fps", "uniform", "lod", "lod_ctrl"])
    p.add_argument("--expected-env-id", type=str, default=None)
    p.add_argument("--expected-lod-frac", type=float, default=None)
    p.add_argument("--expected-z-min", type=float, default=None)
    p.add_argument(
        "--allow-unverified-manifest",
        action="store_true",
        help="Bypass strict manifest/SHA256 provenance checks (ONLY for legacy synthetic unit tests)",
    )
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--sync-dir", type=str, default=None, help="Optional Google Drive dir to sync checkpoints/logs")
    p.add_argument("--resume", type=str, default=None, help="Path to resume_latest.pt (or ckpt_*.pt) to resume training")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-6)
    p.add_argument("--warmup-steps", type=int, default=500)
    p.add_argument(
        "--max-steps",
        type=int,
        default=60000,
        help="Explicit optimizer step budget (P1-8; default 60000). Set 0 to fall back to --num-epochs.",
    )
    p.add_argument("--num-epochs", type=int, default=0, help="Used only when --max-steps=0")
    p.add_argument("--horizon", type=int, default=16)
    p.add_argument("--n-obs-steps", type=int, default=2)
    p.add_argument("--n-action-steps", type=int, default=8)
    p.add_argument("--encoder-output-dim", type=int, default=64)
    p.add_argument(
        "--pc-frame",
        type=str,
        default="world",
        choices=["world", "hand"],
        help="Point-cloud coordinate frame: 'world' (default) or 'hand' (TCP-centric via agent_pos[9:16])",
    )
    p.add_argument(
        "--pc-extractor",
        type=str,
        default="pointnet",
        choices=["pointnet", "attention"],
        help="Point-cloud extractor: 'pointnet' (official DP3 max-pool) or 'attention' (Adapt3R AttentionExtractor)",
    )
    p.add_argument("--save-every-steps", type=int, default=20000, help="Save numbered checkpoints at multiples of this step")
    p.add_argument("--resume-save-every-steps", type=int, default=2000, help="Update resume_latest.pt periodically")
    p.add_argument("--stop-after-steps", type=int, default=0, help="Optional: stop early after N steps in this process (saves resume_latest.pt; for interrupt/resume tests)")
    p.add_argument("--val-every-steps", type=int, default=2000, help="Compute validation loss every N steps")
    p.add_argument("--log-every-steps", type=int, default=500, help="Log progress every N steps")
    p.add_argument("--device", type=str, default="cuda:0")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    max_steps_opt = args.max_steps if args.max_steps > 0 else None
    validate_horizon_and_budget(
        horizon=args.horizon,
        n_obs_steps=args.n_obs_steps,
        n_action_steps=args.n_action_steps,
        batch_size=args.batch_size,
        max_steps=max_steps_opt,
        num_epochs=args.num_epochs,
    )
    if args.lr <= 0:
        raise ValueError(f"lr must be > 0, got {args.lr}")

    # P0-7 & P1-3: Verify Zarr + normalizer SHA256 + manifest before importing heavy DP3 modules
    art = verify_dataset_artifacts(
        zarr_path=args.zarr_path,
        shared_norm_path=args.shared_norm,
        expected_sampler=args.sampler,
        manifest_path=args.manifest,
        expected_env_id=args.expected_env_id,
        expected_lod_frac=args.expected_lod_frac,
        expected_z_min=args.expected_z_min,
        allow_unverified=args.allow_unverified_manifest,
    )

    _ensure_dp3_importable(args.dp3_repo)
    dp3_git_sha = _git_commit_in(args.dp3_repo)
    project_git_sha = _git_commit_in(str(_THIS_DIR))

    from diffusion_policy_3d.common.pytorch_util import dict_apply, optimizer_to
    from diffusion_policy_3d.common.sampler import SequenceSampler
    from diffusion_policy_3d.dataset.metaworld_dataset import MetaworldDataset
    from diffusion_policy_3d.model.diffusion.ema_model import EMAModel
    from diffusers.optimization import get_scheduler

    set_all_seeds(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sync_dir = Path(args.sync_dir) if args.sync_dir else None
    if sync_dir is not None:
        sync_dir.mkdir(parents=True, exist_ok=True)

    req_dev = torch.device(args.device)
    if req_dev.type == "cuda" and not torch.cuda.is_available():
        print("WARNING: CUDA requested but unavailable; falling back to CPU.", flush=True)
        device = torch.device("cpu")
    else:
        device = req_dev

    # Official MetaworldDataset reads ['state', 'action', 'point_cloud'] from Zarr.
    # Pass val_ratio=0.0, then apply the exact pre-computed train/val split from Step 2 (P1-3).
    dataset = MetaworldDataset(
        zarr_path=args.zarr_path,
        horizon=args.horizon,
        pad_before=args.n_obs_steps - 1,
        pad_after=args.n_action_steps - 1,
        seed=42,
        val_ratio=0.0,
    )
    n_episodes = int(dataset.replay_buffer.n_episodes)
    train_mask = np.zeros(n_episodes, dtype=bool)
    train_mask[art["train_indices"]] = True
    val_mask = np.zeros(n_episodes, dtype=bool)
    if art["val_indices"]:
        val_mask[art["val_indices"]] = True

    dataset.train_mask = train_mask
    dataset.sampler = SequenceSampler(
        replay_buffer=dataset.replay_buffer,
        sequence_length=args.horizon,
        pad_before=args.n_obs_steps - 1,
        pad_after=args.n_action_steps - 1,
        episode_mask=train_mask,
    )
    if len(dataset) == 0:
        raise RuntimeError(f"Training SequenceSampler is empty for {args.zarr_path} (train episodes={int(train_mask.sum())})")

    val_dataset = None
    if val_mask.any():
        val_dataset = copy.copy(dataset)
        val_dataset.train_mask = val_mask
        val_dataset.sampler = SequenceSampler(
            replay_buffer=dataset.replay_buffer,
            sequence_length=args.horizon,
            pad_before=args.n_obs_steps - 1,
            pad_after=args.n_action_steps - 1,
            episode_mask=val_mask,
        )
        if len(val_dataset) == 0:
            val_dataset = None

    sample0 = dataset[0]
    n_points = int(sample0["obs"]["point_cloud"].shape[1])
    state_dim = int(sample0["obs"]["agent_pos"].shape[1])
    action_dim = int(sample0["action"].shape[1])
    if not args.allow_unverified_manifest and n_points != int(art["n_points"]):
        raise ValueError(f"Point count mismatch: Zarr data has {n_points}, manifest expects {art['n_points']}")

    policy = build_official_dp3_policy(
        n_points=n_points,
        state_dim=state_dim,
        action_dim=action_dim,
        horizon=args.horizon,
        n_obs_steps=args.n_obs_steps,
        n_action_steps=args.n_action_steps,
        encoder_output_dim=args.encoder_output_dim,
        pc_extractor=args.pc_extractor,
    )

    pc_minmax_override: Optional[Tuple[np.ndarray, np.ndarray]] = None
    if args.pc_frame == "hand":
        norm_npz = np.load(args.shared_norm)
        ep_ends = np.asarray(dataset.replay_buffer.episode_ends[:], dtype=np.int64)
        all_states = np.asarray(dataset.replay_buffer["state"][:], dtype=np.float32)
        train_state_slices = [
            all_states[(0 if i == 0 else int(ep_ends[i - 1])) : int(ep_ends[i])]
            for i in art["train_indices"]
        ]
        train_states = np.concatenate(train_state_slices, axis=0)
        pc_minmax_override = envs_ms.compute_hand_frame_pc_bounds(
            norm_npz["point_cloud_min"],
            norm_npz["point_cloud_max"],
            train_states,
        )
        print(
            f"[Step 3] Hand-frame shared PC bounds (train-only, sampler-independent): "
            f"min={np.round(pc_minmax_override[0], 4).tolist()}, max={np.round(pc_minmax_override[1], 4).tolist()}",
            flush=True,
        )

    shared_norm = build_shared_normalizer(args.shared_norm, pc_minmax_override=pc_minmax_override)
    policy.set_normalizer(shared_norm)
    policy.to(device)

    train_ds: Dataset = _HandFrameDatasetWrapper(dataset) if args.pc_frame == "hand" else dataset
    val_ds: Optional[Dataset] = (
        (_HandFrameDatasetWrapper(val_dataset) if args.pc_frame == "hand" else val_dataset)
        if val_dataset is not None
        else None
    )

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

    pin_mem = device.type == "cuda"
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin_mem,
        drop_last=len(train_ds) >= args.batch_size,
    )
    val_loader = (
        DataLoader(
            val_ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=max(1, args.num_workers // 2) if args.num_workers > 0 else 0,
            pin_memory=pin_mem,
        )
        if val_ds is not None
        else None
    )

    steps_per_epoch = max(1, len(train_loader))
    total_steps, max_epochs = compute_training_schedule(
        steps_per_epoch=steps_per_epoch,
        max_steps=max_steps_opt,
        num_epochs=args.num_epochs,
    )

    optimizer = torch.optim.AdamW(
        policy.parameters(),
        lr=args.lr,
        betas=(0.95, 0.999),
        eps=1e-8,
        weight_decay=args.weight_decay,
    )
    warmup_steps = min(args.warmup_steps, max(1, total_steps // 10))
    lr_scheduler = get_scheduler(
        "cosine",
        optimizer=optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    cfg_meta: Dict[str, Any] = {
        "env_id": art["env_id"],
        "control_mode": art["control_mode"],
        "max_episode_steps": art["max_episode_steps"],
        "sampler": args.sampler,
        "zarr_path": args.zarr_path,
        "shared_norm": args.shared_norm,
        "manifest_path": art["manifest_path"],
        "provenance_verified": art["verified"],
        "source_h5_sha256": art["source_h5_sha256"],
        "normalizer_sha256": art["normalizer_sha256"],
        "normalizer_fit_scope": art["normalizer_fit_scope"],
        "lod_frac": art["lod_frac"],
        "z_min": art["z_min"],
        "resolution": art["resolution"],
        "crop_bounds": art["crop_bounds"],
        "cameras": art["cameras"],
        "mask_version": art["mask_version"],
        "oracle_info_boundary": art["oracle_info_boundary"],
        "seed": args.seed,
        "n_points": n_points,
        "state_dim": state_dim,
        "action_dim": action_dim,
        "horizon": args.horizon,
        "n_obs_steps": args.n_obs_steps,
        "n_action_steps": args.n_action_steps,
        "encoder_output_dim": args.encoder_output_dim,
        "pc_frame": args.pc_frame,
        "pc_extractor": args.pc_extractor,
        "hand_pc_minmax": (
            [pc_minmax_override[0].tolist(), pc_minmax_override[1].tolist()]
            if pc_minmax_override is not None
            else None
        ),
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "warmup_steps": warmup_steps,
        "num_episodes_total": n_episodes,
        "train_indices": art["train_indices"],
        "val_indices": art["val_indices"],
        "train_seeds": art["train_seeds"],
        "val_seeds": art["val_seeds"],
        "train_samples": int(len(dataset)),
        "val_samples": int(len(val_dataset)) if val_dataset is not None else 0,
        "steps_per_epoch": int(steps_per_epoch),
        "total_steps_target": int(total_steps),
        "max_epochs": max_epochs,
        "dp3_git_commit": dp3_git_sha,
        "project_git_commit": project_git_sha,
        "maniskill_version": art["maniskill_version"],
        "sapien_version": art["sapien_version"],
        "dataset_git_commit": art["dataset_git_commit"],
    }

    global_step = 0
    epoch = 0

    # P1-10: Resume support
    if args.resume:
        resume_path = Path(args.resume)
        if not resume_path.exists():
            raise FileNotFoundError(f"--resume checkpoint not found: {resume_path}")
        ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        rcfg = ckpt.get("config", {})
        if rcfg.get("sampler") and rcfg["sampler"] != args.sampler:
            raise ValueError(f"Resume sampler mismatch: ckpt has {rcfg['sampler']!r}, CLI has {args.sampler!r}")
        if rcfg.get("normalizer_sha256") and rcfg["normalizer_sha256"] != art["normalizer_sha256"]:
            raise ValueError(
                f"Resume normalizer SHA mismatch: ckpt has {rcfg['normalizer_sha256']}, "
                f"current normalizer is {art['normalizer_sha256']}"
            )
        if rcfg.get("total_steps_target") and int(rcfg["total_steps_target"]) != int(total_steps):
            raise ValueError(
                f"Resume total_steps_target mismatch: ckpt={rcfg['total_steps_target']}, CLI={total_steps}"
            )
        policy.load_state_dict(ckpt["policy_state_dict"])
        ema_model.load_state_dict(ckpt["ema_state_dict"])
        policy.to(device)
        ema_model.to(device)
        if "ema_optimization_step" in ckpt:
            ema.optimization_step = int(ckpt["ema_optimization_step"])
        else:
            ema.optimization_step = int(ckpt.get("global_step", 0))
        if "ema_decay" in ckpt:
            ema.decay = float(ckpt["ema_decay"])
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            optimizer_to(optimizer, device)
        if "lr_scheduler_state_dict" in ckpt:
            lr_scheduler.load_state_dict(ckpt["lr_scheduler_state_dict"])
        global_step = int(ckpt.get("global_step", 0))
        epoch = int(ckpt.get("epoch", 0))
        _restore_rng_state(ckpt.get("rng_state"), device)
        print(
            f"[Step 3] Resumed from {resume_path}: global_step={global_step}/{total_steps}, "
            f"epoch={epoch}, ema_step={ema.optimization_step}, lr={lr_scheduler.get_last_lr()[0]:.3e}",
            flush=True,
        )

    _atomic_write_json(out_dir / "train_config.json", cfg_meta)
    print(f"=== DP3 Training [{args.sampler}] env={art['env_id']} seed={args.seed} ===", flush=True)
    print(
        json.dumps(
            {
                k: v
                for k, v in cfg_meta.items()
                if k not in ("train_indices", "val_indices", "train_seeds", "val_seeds")
            },
            indent=2,
        ),
        flush=True,
    )

    t_start = time.perf_counter()
    log_file = out_dir / "train_log.jsonl"

    def _run_val() -> Optional[float]:
        if val_loader is None:
            return None
        ema_model.eval()
        vlosses = []
        with torch.no_grad():
            for vb in val_loader:
                vb = dict_apply(vb, lambda x: x.to(device, non_blocking=pin_mem))
                vl, _ = ema_model.compute_loss(vb)
                vlosses.append(float(vl.item()))
        return float(np.mean(vlosses)) if vlosses else None

    def _save_ckpt(filename: str, include_resume_state: bool = True) -> Path:
        ckpt_path = out_dir / filename
        payload: Dict[str, Any] = {
            "config": cfg_meta,
            "epoch": epoch,
            "global_step": global_step,
            "policy_state_dict": policy.state_dict(),
            "ema_state_dict": ema_model.state_dict(),
            "ema_optimization_step": int(ema.optimization_step),
            "ema_decay": float(ema.decay),
        }
        if include_resume_state:
            payload["optimizer_state_dict"] = optimizer.state_dict()
            payload["lr_scheduler_state_dict"] = lr_scheduler.state_dict()
            payload["rng_state"] = _capture_rng_state(device)
        _atomic_torch_save(payload, ckpt_path)
        if sync_dir is not None:
            _safe_copy_file(ckpt_path, sync_dir / ckpt_path.name)
            _safe_copy_file(out_dir / "train_config.json", sync_dir / "train_config.json")
            _safe_copy_file(log_file, sync_dir / log_file.name)
        return ckpt_path

    window_losses: List[float] = []
    t_win = time.perf_counter()
    steps_this_run = 0
    stopped_early = False
    best_val_loss = float("inf")
    best_val_step = -1

    while global_step < total_steps and (max_epochs is None or epoch < max_epochs) and not stopped_early:
        epoch += 1
        policy.train()
        for batch in train_loader:
            batch = dict_apply(batch, lambda x: x.to(device, non_blocking=pin_mem))
            loss, _ = policy.compute_loss(batch)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            lr_scheduler.step()
            ema.step(policy)
            global_step += 1
            steps_this_run += 1
            window_losses.append(float(loss.item()))

            is_final = global_step >= total_steps
            hit_early_stop = args.stop_after_steps > 0 and steps_this_run >= args.stop_after_steps and not is_final
            need_val = val_loader is not None and (
                global_step == 1
                or (args.val_every_steps > 0 and global_step % args.val_every_steps == 0)
                or is_final
            )
            need_log = (
                global_step == 1
                or (args.log_every_steps > 0 and global_step % args.log_every_steps == 0)
                or need_val
                or is_final
                or hit_early_stop
            )
            if need_log:
                dt_win = max(time.perf_counter() - t_win, 1e-6)
                train_loss = float(np.mean(window_losses))
                it_per_sec = len(window_losses) / dt_win
                window_losses.clear()
                t_win = time.perf_counter()

                val_loss = _run_val() if need_val else None
                if val_loss is not None and val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_val_step = global_step
                    if global_step > 1:
                        _save_ckpt("ckpt_best_val.pt", include_resume_state=False)
                vram_gb = (
                    round(torch.cuda.max_memory_allocated(device) / (1024**3), 2)
                    if device.type == "cuda"
                    else 0.0
                )
                rec = {
                    "epoch": epoch,
                    "global_step": global_step,
                    "ema_step": int(ema.optimization_step),
                    "train_loss": round(train_loss, 6),
                    "val_loss": round(val_loss, 6) if val_loss is not None else None,
                    "lr": float(lr_scheduler.get_last_lr()[0]),
                    "it_per_sec": round(it_per_sec, 2),
                    "vram_gb": vram_gb,
                    "elapsed_sec": round(time.perf_counter() - t_start, 1),
                }
                with open(log_file, "a", encoding="utf-8") as lf:
                    lf.write(json.dumps(rec) + "\n")
                print(
                    f"[{args.sampler} s{args.seed}] ep={epoch:04d} step={global_step:06d}/{total_steps:06d} "
                    f"loss={train_loss:.5f} val={val_loss if val_loss is not None else -1:.5f} "
                    f"lr={rec['lr']:.2e} speed={it_per_sec:.1f} it/s vram={vram_gb:.2f}GB t={rec['elapsed_sec']}s",
                    flush=True,
                )

            if args.save_every_steps > 0 and global_step % args.save_every_steps == 0 and not is_final:
                _save_ckpt(f"ckpt_step{global_step:06d}.pt", include_resume_state=True)
                _save_ckpt("resume_latest.pt", include_resume_state=True)
            elif args.resume_save_every_steps > 0 and global_step % args.resume_save_every_steps == 0 and not is_final:
                _save_ckpt("resume_latest.pt", include_resume_state=True)

            if is_final:
                break
            if hit_early_stop:
                stopped_early = True
                break

    resume_ckpt = _save_ckpt("resume_latest.pt", include_resume_state=True)
    if stopped_early:
        print(
            f"Stopped early after {steps_this_run} steps (saved {resume_ckpt}): "
            f"global_step={global_step}/{total_steps}, ema_step={ema.optimization_step}, "
            f"lr={lr_scheduler.get_last_lr()[0]:.3e}",
            flush=True,
        )
        return

    final_ckpt = _save_ckpt("ckpt_final.pt", include_resume_state=False)
    print(
        f"Training complete: {final_ckpt} | global_step={global_step}/{total_steps} | "
        f"ema_step={ema.optimization_step} | final_lr={lr_scheduler.get_last_lr()[0]:.3e} | "
        f"total_sec={time.perf_counter() - t_start:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
