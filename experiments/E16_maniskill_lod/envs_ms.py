"""ManiSkill3 Plan-2 environments, float32 point-cloud extraction, and part masks.

Key invariants (from opus-xhigh + astra-6.2 audited plan):
1. Register PegInsertionSide clearance variants (2 mm, 1 mm, 0.5 mm, plus 3 mm)
   with ``max_episode_steps=300`` so motion-planned trajectories are not
   truncated at the default 100-step limit.
2. Extract unquantized float32 camera-space XYZ from SAPIEN's ``default`` shader
   (``apply_texture_transforms=False``) and transform by ``cam2world_gl`` into
   world meters, avoiding ManiSkill's default int16 millimeter quantization.
3. Provide exact task-critical (peg tip + hole opening rim) and matched
   non-critical control (peg tail + box back face) masks plus stage metrics.
"""
from __future__ import annotations

from typing import Dict, Iterable, Optional, Sequence, Tuple

import numpy as np
import torch

import mani_skill.envs  # noqa: F401 - register built-in envs
from mani_skill.envs.tasks.tabletop.peg_insertion_side import PegInsertionSideEnv
from mani_skill.utils.registration import register_env


# ---------------------------------------------------------------------------
# Custom clearance variants with max_episode_steps=300
# ---------------------------------------------------------------------------

@register_env("PegInsertionSide3mm-v1", max_episode_steps=300)
class PegInsertionSide3mmEnv(PegInsertionSideEnv):
    _clearance = 0.003


@register_env("PegInsertionSide2mm-v1", max_episode_steps=300)
class PegInsertionSide2mmEnv(PegInsertionSideEnv):
    _clearance = 0.002


@register_env("PegInsertionSide1mm-v1", max_episode_steps=300)
class PegInsertionSide1mmEnv(PegInsertionSideEnv):
    _clearance = 0.001


@register_env("PegInsertionSide0p5mm-v1", max_episode_steps=300)
class PegInsertionSide0p5mmEnv(PegInsertionSideEnv):
    _clearance = 0.0005


PEG_CLEARANCE_ENV_IDS = {
    "3mm": "PegInsertionSide3mm-v1",
    "2mm": "PegInsertionSide2mm-v1",
    "1mm": "PegInsertionSide1mm-v1",
    "0.5mm": "PegInsertionSide0p5mm-v1",
}

# Workspace crop shared identically across all samplers before sampling.
# Covers peg spawn x in [-0.1, 0.1], y in [-0.3, 0.0] and box spawn
# x in [-0.05, 0.05], y in [0.2, 0.4] (outer half-size <= 0.125 m) plus arm workspace.
DEFAULT_PEG_CROP_BOUNDS: Tuple[Tuple[float, float, float], Tuple[float, float, float]] = (
    (-0.35, -0.45, -0.005),
    (0.35, 0.55, 0.45),
)

DEFAULT_CAMERAS: Tuple[str, ...] = ("base_camera", "hand_camera")


def make_peg_sensor_configs(
    width: int = 512,
    height: int = 512,
    shader_pack: str = "default",
) -> dict:
    """Return sensor_configs dict applying resolution & default float shader to all cameras."""
    return dict(width=width, height=height, shader_pack=shader_pack)


def register_all_e16_envs() -> None:
    """No-op entry point confirming module import registered all custom envs."""
    return None


# ---------------------------------------------------------------------------
# Float32 point-cloud extraction (bypasses int16 mm quantization)
# ---------------------------------------------------------------------------

def _as_numpy_4x4(mat) -> np.ndarray:
    if isinstance(mat, torch.Tensor):
        arr = mat.detach().cpu().numpy()
    else:
        arr = np.asarray(mat)
    if arr.ndim == 2:
        arr = arr[None, :, :]
    return arr.astype(np.float32, copy=False)


def _to_numpy(x) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def extract_float_pointclouds_batched(
    env,
    camera_names: Sequence[str] = DEFAULT_CAMERAS,
    crop_bounds: Optional[Tuple[Tuple[float, float, float], Tuple[float, float, float]]] = DEFAULT_PEG_CROP_BOUNDS,
    min_depth_m: float = 0.005,
    max_depth_m: float = 5.0,
    need_rgb: bool = False,
) -> list[Dict[str, np.ndarray]]:
    """Capture & fuse exact float32 world-space point clouds for all parallel envs.

    Reads SAPIEN's raw ``Position`` (float32 meters in OpenGL camera space) and
    ``Segmentation`` (channel 1 = actor/link per_scene_id) BEFORE ManiSkill's
    ``default_position_texture_transform`` quantizes coordinates to int16 mm.

    Returns a list of length ``num_envs``, where each item has:
      - ``xyz``: (M, 3) float32 world meters
      - ``seg``: (M,) int32 actor/link per_scene_id
      - ``cam_id``: (M,) int8 camera index in ``camera_names``
      - ``rgb``: (M, 3) uint8 (only if ``need_rgb=True``)
    """
    base_env = env.unwrapped
    scene = base_env.scene
    scene.update_render()

    sensors = base_env._sensors
    num_envs = int(base_env.num_envs)

    per_env_xyz: list[list[np.ndarray]] = [[] for _ in range(num_envs)]
    per_env_seg: list[list[np.ndarray]] = [[] for _ in range(num_envs)]
    per_env_cam: list[list[np.ndarray]] = [[] for _ in range(num_envs)]
    per_env_rgb: list[list[np.ndarray]] = [[] for _ in range(num_envs)]

    lo = np.asarray(crop_bounds[0], dtype=np.float32) if crop_bounds is not None else None
    hi = np.asarray(crop_bounds[1], dtype=np.float32) if crop_bounds is not None else None

    for cam_idx, cam_uid in enumerate(camera_names):
        if cam_uid not in sensors:
            raise KeyError(f"Camera {cam_uid!r} not in env sensors: {list(sensors.keys())}")
        cam = sensors[cam_uid]
        cam.capture()
        raw = cam.get_obs(
            rgb=need_rgb,
            depth=False,
            position=True,
            segmentation=True,
            apply_texture_transforms=False,
        )
        if "Position" not in raw:
            raise RuntimeError(
                f"Camera {cam_uid!r} returned textures {list(raw.keys())} without 'Position'. "
                "Ensure sensor_configs uses shader_pack='default' (not 'minimal')."
            )
        pos_tex = raw["Position"]  # (B, H, W, 4) float32 in OpenGL camera space (meters)
        seg_tex = raw["Segmentation"]  # (B, H, W, 4) uint32/int32; channel 1 is actor/link id
        if pos_tex.dtype not in (torch.float32, torch.float16, torch.float64):
            raise RuntimeError(
                f"Expected float Position texture from default shader, got dtype={pos_tex.dtype}"
            )

        cam2world = cam.get_params()["cam2world_gl"]  # (B, 4, 4)
        if isinstance(cam2world, torch.Tensor):
            cam2world_t = cam2world.to(device=pos_tex.device, dtype=torch.float32)
        else:
            cam2world_t = torch.as_tensor(cam2world, device=pos_tex.device, dtype=torch.float32)
        if cam2world_t.ndim == 2:
            cam2world_t = cam2world_t.unsqueeze(0)

        pos_f32 = pos_tex[..., :3].float()  # (B, H, W, 3)
        if pos_f32.ndim == 3:
            pos_f32 = pos_f32.unsqueeze(0)
            seg_tex = seg_tex.unsqueeze(0)
        seg_actor = seg_tex[..., 1].to(torch.int32)  # (B, H, W)

        # OpenGL camera looks down -Z, so depth in front of camera is -z_cam
        depth = -pos_f32[..., 2]
        valid = (
            (seg_actor != 0)
            & torch.isfinite(pos_f32).all(dim=-1)
            & (depth > min_depth_m)
            & (depth < max_depth_m)
        )

        # Homogeneous transform on GPU before transferring only valid cropped points
        B, H, W, _ = pos_f32.shape
        ones = torch.ones((B, H, W, 1), device=pos_f32.device, dtype=torch.float32)
        xyzw_cam = torch.cat([pos_f32, ones], dim=-1).reshape(B, H * W, 4)
        xyz_world = (xyzw_cam @ cam2world_t.transpose(1, 2))[..., :3]  # (B, H*W, 3)

        valid_flat = valid.reshape(B, H * W)
        seg_flat = seg_actor.reshape(B, H * W)

        if lo is not None and hi is not None:
            lo_t = torch.as_tensor(lo, device=xyz_world.device, dtype=torch.float32)
            hi_t = torch.as_tensor(hi, device=xyz_world.device, dtype=torch.float32)
            in_box = ((xyz_world >= lo_t) & (xyz_world <= hi_t)).all(dim=-1)
            valid_flat = valid_flat & in_box

        rgb_flat = None
        if need_rgb and "Color" in raw:
            col = raw["Color"]
            if col.ndim == 3:
                col = col.unsqueeze(0)
            rgb_u8 = torch.clamp(col[..., :3].float() * 255.0, 0.0, 255.0).to(torch.uint8)
            rgb_flat = rgb_u8.reshape(B, H * W, 3)

        for b in range(num_envs):
            m = valid_flat[b]
            pts_b = xyz_world[b][m].detach().cpu().numpy().astype(np.float32, copy=False)
            seg_b = seg_flat[b][m].detach().cpu().numpy().astype(np.int32, copy=False)
            per_env_xyz[b].append(pts_b)
            per_env_seg[b].append(seg_b)
            per_env_cam[b].append(np.full(len(pts_b), cam_idx, dtype=np.int8))
            if rgb_flat is not None:
                per_env_rgb[b].append(rgb_flat[b][m].detach().cpu().numpy())

    out = []
    for b in range(num_envs):
        item = {
            "xyz": np.concatenate(per_env_xyz[b], axis=0) if per_env_xyz[b] else np.zeros((0, 3), np.float32),
            "seg": np.concatenate(per_env_seg[b], axis=0) if per_env_seg[b] else np.zeros((0,), np.int32),
            "cam_id": np.concatenate(per_env_cam[b], axis=0) if per_env_cam[b] else np.zeros((0,), np.int8),
        }
        if need_rgb:
            item["rgb"] = (
                np.concatenate(per_env_rgb[b], axis=0)
                if per_env_rgb[b]
                else np.zeros((0, 3), np.uint8)
            )
        out.append(item)
    return out


# ---------------------------------------------------------------------------
# Actor IDs, part masks (critical vs control), proprio, and stage metrics
# ---------------------------------------------------------------------------

def _pose_to_rt(pose, env_idx: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """Return (R[3,3], t[3]) float32 for ManiSkill Pose at env_idx."""
    mat = pose.to_transformation_matrix()
    mat_np = _to_numpy(mat)
    if mat_np.ndim == 3:
        mat_np = mat_np[env_idx]
    return mat_np[:3, :3].astype(np.float32), mat_np[:3, 3].astype(np.float32)


def _world_to_local(xyz: np.ndarray, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Transform world xyz (M, 3) into local frame defined by world = R @ local + t."""
    return (xyz - t[None, :]) @ R


def get_peg_actor_ids(env, env_idx: int = 0) -> Tuple[int, int]:
    """Return (peg_per_scene_id, box_per_scene_id) matching Segmentation[..., 1]."""
    base_env = env.unwrapped
    peg_id = int(base_env.peg._objs[env_idx].per_scene_id)
    box_id = int(base_env.box._objs[env_idx].per_scene_id)
    return peg_id, box_id


def compute_peg_part_masks(
    env,
    xyz: np.ndarray,
    seg: np.ndarray,
    env_idx: int = 0,
    tip_length_m: float = 0.04,
    hole_rim_margin_m: float = 0.025,
    hole_depth_window_m: float = 0.04,
) -> Dict[str, np.ndarray]:
    """Compute exact critical & matched non-critical control masks on PegInsertionSide.

    Critical region (``critical`` = ``peg_tip | hole_rim``):
      - ``peg_tip``: points on ``peg`` within ``tip_length_m`` of the orange insertion
        tip (+x end in peg local frame).
      - ``hole_rim``: points on ``box`` around the hole entrance mouth (at x = -depth
        in ``box_hole_pose`` frame, extending ``hole_depth_window_m`` into the bore and
        ``hole_rim_margin_m`` outside ``box_hole_radii`` in y/z).

    Non-critical control region (``control`` = ``peg_tail | box_back``):
      - ``peg_tail``: mirror-equal length ``tip_length_m`` at the far (-x) peg tail.
      - ``box_back``: mirror-equal slab on the opposite (+x) face / far exterior of the
        box (same thickness & lateral size as ``hole_rim``, away from the opening).
    """
    base_env = env.unwrapped
    peg_id, box_id = get_peg_actor_ids(base_env, env_idx=env_idx)

    peg_mask = seg == peg_id
    box_mask = seg == box_id

    half_sizes = _to_numpy(base_env.peg_half_sizes)[env_idx].astype(np.float32)
    peg_half_len = float(half_sizes[0])
    hole_r = float(_to_numpy(base_env.box_hole_radii)[env_idx])

    R_peg, t_peg = _pose_to_rt(base_env.peg.pose, env_idx=env_idx)
    R_hole, t_hole = _pose_to_rt(base_env.box_hole_pose, env_idx=env_idx)

    M = len(xyz)
    peg_tip = np.zeros(M, dtype=bool)
    peg_tail = np.zeros(M, dtype=bool)
    if peg_mask.any():
        p_loc = _world_to_local(xyz[peg_mask], R_peg, t_peg)
        peg_tip[peg_mask] = p_loc[:, 0] >= (peg_half_len - tip_length_m)
        peg_tail[peg_mask] = p_loc[:, 0] <= (-peg_half_len + tip_length_m)

    hole_rim = np.zeros(M, dtype=bool)
    box_back = np.zeros(M, dtype=bool)
    if box_mask.any():
        b_loc = _world_to_local(xyz[box_mask], R_hole, t_hole)
        depth = peg_half_len  # _build_box_with_hole uses depth = length
        # Entrance face is at x = -depth; bore extends towards +x
        in_x_front = (b_loc[:, 0] >= -depth - 0.01) & (b_loc[:, 0] <= -depth + hole_depth_window_m)
        in_yz_rim = (
            (np.abs(b_loc[:, 1]) <= hole_r + hole_rim_margin_m)
            & (np.abs(b_loc[:, 2]) <= hole_r + hole_rim_margin_m)
        )
        hole_rim[box_mask] = in_x_front & in_yz_rim

        # Mirror-volume non-critical control region on the box:
        # Take the far side along +x (away from entrance) OR top far edge if back is occluded
        in_x_back = (b_loc[:, 0] >= depth - hole_depth_window_m) & (b_loc[:, 0] <= depth + 0.01)
        box_back[box_mask] = in_x_back & in_yz_rim
        if box_back.sum() < max(10, hole_rim.sum() // 4):
            # Back face may face away from cameras; use equal-volume non-hole box top/side slab
            non_rim_box = box_mask & (~hole_rim)
            if non_rim_box.any():
                b_nr = _world_to_local(xyz[non_rim_box], R_hole, t_hole)
                # Far x half of the box (x > 0, away from the -depth opening)
                far_half = b_nr[:, 0] >= 0.0
                if far_half.any():
                    box_back[non_rim_box] = far_half
                else:
                    box_back[non_rim_box] = True

    critical = peg_tip | hole_rim
    control = (peg_tail | box_back) & (~critical)
    return {
        "peg": peg_mask,
        "box": box_mask,
        "peg_tip": peg_tip,
        "hole_rim": hole_rim,
        "peg_tail": peg_tail,
        "box_back": box_back,
        "critical": critical,
        "control": control,
    }


def extract_agent_pos(env) -> np.ndarray:
    """Return non-privileged proprioception vector (num_envs, 16): qpos[9] + tcp_pose[7]."""
    base_env = env.unwrapped
    qpos = _to_numpy(base_env.agent.robot.get_qpos()).astype(np.float32)  # (B, 9)
    tcp = _to_numpy(base_env.agent.tcp.pose.raw_pose).astype(np.float32)  # (B, 7)
    if qpos.ndim == 1:
        qpos = qpos[None, :]
    if tcp.ndim == 1:
        tcp = tcp[None, :]
    return np.concatenate([qpos, tcp], axis=-1)


def compute_peg_stage_metrics(env, env_idx: int = 0) -> Dict[str, float | bool]:
    """Compute per-step geometric diagnostics & stage flags for PegInsertionSide."""
    base_env = env.unwrapped
    is_grasped = bool(_to_numpy(base_env.agent.is_grasping(base_env.peg, max_angle=20))[env_idx])
    success, head_at_hole = base_env.has_peg_inserted()
    success_b = bool(_to_numpy(success)[env_idx])
    h = _to_numpy(head_at_hole)[env_idx].astype(np.float64)

    depth = float(_to_numpy(base_env.peg_half_sizes)[env_idx, 0])
    hole_r = float(_to_numpy(base_env.box_hole_radii)[env_idx])
    insertion_depth_m = float(h[0] + depth)  # >= 0 means peg tip crossed opening plane
    lateral_err_m = float(np.hypot(h[1], h[2]))

    R_peg, _ = _pose_to_rt(base_env.peg.pose, env_idx=env_idx)
    R_hole, _ = _pose_to_rt(base_env.box_hole_pose, env_idx=env_idx)
    cos_ang = float(np.clip(np.dot(R_peg[:, 0], R_hole[:, 0]), -1.0, 1.0))
    ang_err_rad = float(np.arccos(cos_ang))

    # Alignment / insertion phase: peg is grasped and tip is approaching or entering the hole mouth
    is_alignment_phase = bool(
        is_grasped
        and (-0.12 <= insertion_depth_m <= 0.05)
        and (lateral_err_m <= 0.08)
    )
    return {
        "success": success_b,
        "is_grasped": is_grasped,
        "is_alignment_phase": is_alignment_phase,
        "head_x_hole_m": float(h[0]),
        "head_y_hole_m": float(h[1]),
        "head_z_hole_m": float(h[2]),
        "insertion_depth_m": insertion_depth_m,
        "lateral_err_m": lateral_err_m,
        "ang_err_rad": ang_err_rad,
        "hole_radius_m": hole_r,
        "clearance_m": float(base_env._clearance),
    }
