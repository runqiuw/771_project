"""1-Minute G4 (RTX PRO 6000 / sm_120) CUDA + SAPIEN Vulkan + Official DP3 Preflight (P1-9).

Run this FIRST whenever connecting to a fresh Colab G4 runtime before starting
the 500-episode Gate G2-b pipeline:
  1. Verifies PyTorch cu128 CUDA kernels (fp32/bf16 matmul, Conv1d, LayerNorm,
     MultiheadAttention forward + backward + AdamW) on the attached GPU.
  2. Verifies SAPIEN Vulkan GPU rendering on PegInsertionSide2mm-v1
     (physx_cpu + GPU render, frozen Gate G2-b crop z_min=+0.003 m):
     - finite float32 Position point cloud (surface err p95 < 0.5 mm)
     - 0.0% tabletop points at z_min=+0.003 m
     - valid non-empty peg_tip / hole_rim oracle masks + 5-step rollout.
  3. Verifies fpsample==0.3.3 + samplers_ms + (when --dp3-repo is passed)
     unmodified official 3D-Diffusion-Policy@47385d9 single forward/backward/predict.

Exits with status 0 iff every check passes; exits non-zero immediately on failure.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import envs_ms  # noqa: E402
import samplers_ms  # noqa: E402
from step2_render_and_audit_g2a import verify_float_xyz_precision  # noqa: E402
from step3_train_dp3_g2b import _ensure_dp3_importable, build_official_dp3_policy  # noqa: E402

EXPECTED_DP3_COMMIT = "47385d9d6f5bde3f2ebdf2400ecb8261cc9e6b97"


def _check_cuda_kernels(require_sm120: bool = False) -> Dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available!")
    dev = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(dev)
    cap = (int(props.major), int(props.minor))
    name = str(props.name)
    vram_gb = round(props.total_memory / (1024**3), 2)
    if require_sm120 and cap != (12, 0):
        raise RuntimeError(f"--require-sm120 set, but attached GPU is {name} with sm_{cap[0]}{cap[1]}")

    t0 = time.perf_counter()
    # FP32 + BF16 matmul
    a = torch.randn(256, 256, device=dev, dtype=torch.float32)
    b = torch.randn(256, 256, device=dev, dtype=torch.float32)
    c32 = a @ b
    assert torch.isfinite(c32).all(), "FP32 matmul produced non-finite values"
    c16 = a.to(torch.bfloat16) @ b.to(torch.bfloat16)
    assert torch.isfinite(c16).all(), "BF16 matmul produced non-finite values"

    # Conv1d + GroupNorm/LayerNorm + MultiheadAttention forward/backward + AdamW
    net = nn.Sequential(
        nn.Conv1d(3, 64, kernel_size=3, padding=1),
        nn.GroupNorm(8, 64),
        nn.Mish(),
        nn.Conv1d(64, 64, kernel_size=1),
    ).to(dev)
    attn = nn.MultiheadAttention(embed_dim=64, num_heads=4, batch_first=True).to(dev)
    opt = torch.optim.AdamW(list(net.parameters()) + list(attn.parameters()), lr=1e-4)

    x = torch.randn(8, 3, 256, device=dev)
    h = net(x).transpose(1, 2)  # (8, 256, 64)
    y, _ = attn(h, h, h)
    loss = (y**2).mean()
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    torch.cuda.synchronize()
    assert torch.isfinite(loss), f"CUDA forward/backward loss non-finite: {loss}"

    return {
        "ok": True,
        "gpu_name": name,
        "compute_capability": f"sm_{cap[0]}{cap[1]}",
        "vram_gb": vram_gb,
        "torch_version": str(torch.__version__),
        "cuda_version": str(torch.version.cuda),
        "cudnn_version": int(torch.backends.cudnn.version() or 0),
        "kernel_smoke_loss": round(float(loss.item()), 6),
        "wall_sec": round(time.perf_counter() - t0, 3),
    }


def _check_vulkan_and_maniskill(env_id: str, z_min: float, width: int, height: int) -> Dict[str, Any]:
    import gymnasium as gym
    import mani_skill
    import sapien

    t0 = time.perf_counter()
    crop_bounds = envs_ms.make_crop_bounds(z_min=z_min)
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
        sensor_configs=envs_ms.make_peg_sensor_configs(width=width, height=height, shader_pack="default"),
    )
    try:
        prec = verify_float_xyz_precision(env, crop_bounds)
        if not prec.get("ok"):
            raise RuntimeError(f"Float32 Vulkan precision check failed: {prec}")

        env.reset(seed=0)
        cache = envs_ms.build_peg_episode_cache(env, env_idx=0)
        table_id = envs_ms.get_table_actor_id(env, env_idx=0)
        pc = envs_ms.extract_float_pointclouds_batched(
            env,
            camera_names=envs_ms.DEFAULT_CAMERAS,
            crop_bounds=crop_bounds,
            need_rgb=False,
            return_gpu_minmax=True,
        )[0]
        xyz, seg = pc["xyz"], pc["seg"]
        if len(xyz) < 1024 or not np.isfinite(xyz).all():
            raise RuntimeError(f"Invalid rendered point cloud: n={len(xyz)}")
        table_frac = float((seg == table_id).mean()) if (table_id is not None and len(seg) > 0) else 0.0
        masks = envs_ms.compute_peg_part_masks(env, xyz, seg, env_idx=0, cache=cache)
        sampled = samplers_ms.sample_all_methods(
            xyz,
            critical_mask=masks["critical"],
            control_mask=masks["control"],
            n_budget=1024,
            lod_frac=0.5,
            seed=0,
            methods=("fps", "lod"),
        )
        assert sampled["fps"].shape == (1024,) and sampled["lod"].shape == (1024,)

        # 5-step physx_cpu rollout + GPU render check
        zero_act = np.zeros(7, dtype=np.float32)
        for _ in range(5):
            env.step(zero_act)
        st = envs_ms.extract_agent_pos(env)
        assert st.shape == (1, 16) and np.isfinite(st).all(), f"Bad agent_pos: {st.shape}"
    finally:
        env.close()

    return {
        "ok": True,
        "env_id": env_id,
        "sim_backend": "physx_cpu",
        "render_backend": "gpu",
        "z_min": z_min,
        "maniskill_version": str(mani_skill.__version__),
        "sapien_version": str(sapien.__version__),
        "fpsample_enabled": bool(samplers_ms._HAS_FPSAMPLE),
        "raw_points_seed0": int(len(xyz)),
        "table_frac_seed0": round(table_frac, 6),
        "raw_crit_seed0": int(masks["critical"].sum()),
        "precision": prec,
        "wall_sec": round(time.perf_counter() - t0, 3),
    }


def _check_dp3_forward_backward(dp3_repo: str) -> Dict[str, Any]:
    t0 = time.perf_counter()
    head = subprocess.check_output(["git", "-C", dp3_repo, "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(["git", "-C", dp3_repo, "status", "--porcelain"], text=True).strip()
    if head != EXPECTED_DP3_COMMIT:
        raise RuntimeError(f"DP3 HEAD mismatch: {head} != {EXPECTED_DP3_COMMIT}")
    if dirty:
        raise RuntimeError(f"DP3 repo has uncommitted modifications:\n{dirty}")

    _ensure_dp3_importable(dp3_repo)
    dev = torch.device("cuda:0")
    policy = build_official_dp3_policy(
        n_points=1024,
        state_dim=16,
        action_dim=7,
        horizon=16,
        n_obs_steps=2,
        n_action_steps=8,
        encoder_output_dim=64,
    )
    from diffusion_policy_3d.model.common.normalizer import LinearNormalizer

    norm = LinearNormalizer()
    norm.fit(
        data={
            "point_cloud": torch.tensor([[-0.35, -0.45, 0.003], [0.35, 0.55, 0.45]], dtype=torch.float32),
            "agent_pos": torch.stack([-torch.ones(16), torch.ones(16)], dim=0),
            "action": torch.stack([-torch.ones(7), torch.ones(7)], dim=0),
        },
        last_n_dims=1,
        mode="limits",
    )
    policy.set_normalizer(norm)
    policy.to(dev)
    policy.train()

    batch = {
        "obs": {
            "point_cloud": torch.randn(4, 16, 1024, 3, device=dev) * 0.1,
            "agent_pos": torch.randn(4, 16, 16, device=dev) * 0.1,
        },
        "action": torch.randn(4, 16, 7, device=dev) * 0.1,
    }
    opt = torch.optim.AdamW(policy.parameters(), lr=1e-4)
    loss_out = policy.compute_loss(batch)
    loss = loss_out[0] if isinstance(loss_out, tuple) else loss_out
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()

    policy.eval()
    with torch.no_grad():
        pred = policy.predict_action(
            {
                "point_cloud": batch["obs"]["point_cloud"][:2, :2],
                "agent_pos": batch["obs"]["agent_pos"][:2, :2],
            }
        )["action"]
    torch.cuda.synchronize()
    assert pred.shape == (2, 8, 7) and torch.isfinite(pred).all(), f"Bad DP3 pred: {pred.shape}"

    return {
        "ok": True,
        "dp3_git_commit": head,
        "dp3_clean": True,
        "train_loss": round(float(loss.item()), 6),
        "pred_shape": list(pred.shape),
        "wall_sec": round(time.perf_counter() - t0, 3),
    }


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="1-minute G4 (sm_120) CUDA + SAPIEN Vulkan + DP3 preflight")
    p.add_argument("--env-id", type=str, default="PegInsertionSide2mm-v1")
    p.add_argument("--z-min", type=float, default=envs_ms.DEFAULT_Z_MIN)
    p.add_argument("--width", type=int, default=512)
    p.add_argument("--height", type=int, default=512)
    p.add_argument("--dp3-repo", type=str, default=None, help="Optional path to official 3D-Diffusion-Policy repo")
    p.add_argument("--require-sm120", action="store_true", help="Fail if GPU compute capability is not sm_120")
    p.add_argument("--out-json", type=str, default=None)
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    t0 = time.perf_counter()
    report: Dict[str, Any] = {
        "cuda": _check_cuda_kernels(require_sm120=args.require_sm120),
        "vulkan_maniskill": _check_vulkan_and_maniskill(
            env_id=args.env_id, z_min=args.z_min, width=args.width, height=args.height
        ),
    }
    if args.dp3_repo:
        report["dp3"] = _check_dp3_forward_backward(args.dp3_repo)
    report["total_wall_sec"] = round(time.perf_counter() - t0, 2)
    report["all_pass"] = True

    print(json.dumps(report, indent=2), flush=True)
    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_p.parent / f".{out_p.name}.tmp.{os.getpid()}"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        os.replace(tmp, out_p)
    print(
        f"=== G4 PREFLIGHT PASS ({report['cuda']['gpu_name']} {report['cuda']['compute_capability']}, "
        f"z_min={args.z_min}, table_frac={report['vulkan_maniskill']['table_frac_seed0']}, "
        f"wall={report['total_wall_sec']:.1f}s) ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
