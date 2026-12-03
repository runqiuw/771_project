"""ManiSkill3 Plan-2 environments, float32 point-cloud extraction, and oracle part masks.

Audit-hardened invariants (P0-2, P0-4, P0-5, P0-7, P1-1, P1-2, P1-6, P1-7, P2-3):
1. Register PegInsertionSide clearance variants (2 mm, 1 mm, 0.5 mm, plus 3 mm)
   with ``max_episode_steps=300``.
2. Extract unquantized float32 camera-space XYZ from SAPIEN's ``default`` shader
   (``apply_texture_transforms=False``) and transform by ``cam2world_gl`` into
   world meters, avoiding ManiSkill's default int16 millimeter quantization.
   Also provides ``extract_int16_pointclouds_batched`` using true upstream
   ``apply_texture_transforms=True`` for authentic int16 error comparison (P2-3).
3. Oracle geometric masks (explicitly declared as privileged simulator GT masks
   for studying budget allocation given known critical regions, P0-7):
   - ``critical`` = ``peg_tip | hole_rim``
   - ``control``  = ``peg_tail | box_ctrl`` (true equal-volume non-critical patch
     on the box's far/top edge, NO fallback to half the box, P0-5).
4. Fast batched stage metrics, episode-static caching, GPU min/max, per-camera
   occlusion diagnostics (P1-2), table actor ID (P1-1), and initial-state
   fingerprinting for deterministic paired evaluation (P0-2).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

try:
    import mani_skill.envs  # noqa: F401 - register built-in envs
    from mani_skill.envs.tasks.tabletop.peg_insertion_side import PegInsertionSideEnv
    from mani_skill.utils.registration import register_env
    _HAS_MANISKILL = True
except ImportError:  # Allows importing pure-numpy geometry helpers in CPU-only unit tests
    _HAS_MANISKILL = False


# ---------------------------------------------------------------------------
# Custom clearance variants with max_episode_steps=300
# ---------------------------------------------------------------------------

if _HAS_MANISKILL:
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

MASK_VERSION = "v2_equal_vol_oracle_gt"

# Frozen Gate G2-b default (P1-1): z_min=+0.003 m removes 100% of empty tabletop
# (60.4% -> 0.0%, 2.5x smaller cloud) with 0 critical points lost (493.0 identical)
# while keeping FPS@1024 strongly unsaturated (crit=24.0, cov@2mm=16.36% vs LoD 100%).
DEFAULT_Z_MIN: float = 0.003

DEFAULT_PEG_CROP_BOUNDS: Tuple[Tuple[float, float, float], Tuple[float, float, float]] = (
    (-0.35, -0.45, DEFAULT_Z_MIN),
    (0.35, 0.55, 0.45),
)

DEFAULT_CAMERAS: Tuple[str, ...] = ("base_camera", "hand_camera")


def make_crop_bounds(z_min: float = DEFAULT_Z_MIN) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
    return ((-0.35, -0.45, float(z_min)), (0.35, 0.55, 0.45))


def make_peg_sensor_configs(
    width: int = 512,
    height: int = 512,
    shader_pack: str = "default",
) -> dict:
    return dict(width=width, height=height, shader_pack=shader_pack)


def register_all_e16_envs() -> None:
    return None


def _to_numpy(x) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _update_sensors_only(scene) -> None:
    """Update only sensor cameras (skip unused human render cameras, P1-7)."""
    try:
        scene.update_render(update_sensors=True, update_human_render_cameras=False)
    except TypeError:
        scene.update_render()


# ---------------------------------------------------------------------------
# Float32 & authentic int16 point-cloud extraction
# ---------------------------------------------------------------------------

def extract_float_pointclouds_batched(
    env,
    camera_names: Sequence[str] = DEFAULT_CAMERAS,
    crop_bounds: Optional[Tuple[Tuple[float, float, float], Tuple[float, float, float]]] = DEFAULT_PEG_CROP_BOUNDS,
    min_depth_m: float = 0.005,
    max_depth_m: float = 5.0,
    need_rgb: bool = False,
    return_gpu_minmax: bool = False,
) -> list[Dict[str, Any]]:
    """Capture & fuse exact float32 world-space point clouds for all parallel envs."""
    base_env = env.unwrapped
    scene = base_env.scene
    _update_sensors_only(scene)

    sensors = base_env._sensors
    num_envs = int(base_env.num_envs)

    per_env_xyz: list[list[np.ndarray]] = [[] for _ in range(num_envs)]
    per_env_seg: list[list[np.ndarray]] = [[] for _ in range(num_envs)]
    per_env_cam: list[list[np.ndarray]] = [[] for _ in range(num_envs)]
    per_env_rgb: list[list[np.ndarray]] = [[] for _ in range(num_envs)]
    per_env_min: list[Optional[np.ndarray]] = [None for _ in range(num_envs)]
    per_env_max: list[Optional[np.ndarray]] = [None for _ in range(num_envs)]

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
        pos_tex = raw["Position"]
        seg_tex = raw["Segmentation"]
        if pos_tex.dtype not in (torch.float32, torch.float16, torch.float64):
            raise RuntimeError(
                f"Expected float Position texture from default shader, got dtype={pos_tex.dtype}"
            )

        cam2world = cam.get_params()["cam2world_gl"]
        if isinstance(cam2world, torch.Tensor):
            cam2world_t = cam2world.to(device=pos_tex.device, dtype=torch.float32)
        else:
            cam2world_t = torch.as_tensor(cam2world, device=pos_tex.device, dtype=torch.float32)
        if cam2world_t.ndim == 2:
            cam2world_t = cam2world_t.unsqueeze(0)

        pos_f32 = pos_tex[..., :3].float()
        if pos_f32.ndim == 3:
            pos_f32 = pos_f32.unsqueeze(0)
            seg_tex = seg_tex.unsqueeze(0)
        seg_actor = seg_tex[..., 1].to(torch.int32)

        depth = -pos_f32[..., 2]
        valid = (
            (seg_actor != 0)
            & torch.isfinite(pos_f32).all(dim=-1)
            & (depth > min_depth_m)
            & (depth < max_depth_m)
        )

        B, H, W, _ = pos_f32.shape
        ones = torch.ones((B, H, W, 1), device=pos_f32.device, dtype=torch.float32)
        xyzw_cam = torch.cat([pos_f32, ones], dim=-1).reshape(B, H * W, 4)
        xyz_world = (xyzw_cam @ cam2world_t.transpose(1, 2))[..., :3]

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
            pts_t = xyz_world[b][m]
            if return_gpu_minmax and pts_t.shape[0] > 0:
                mn_b = pts_t.min(dim=0).values.detach().cpu().numpy().astype(np.float32)
                mx_b = pts_t.max(dim=0).values.detach().cpu().numpy().astype(np.float32)
                if per_env_min[b] is None:
                    per_env_min[b] = mn_b
                    per_env_max[b] = mx_b
                else:
                    np.minimum(per_env_min[b], mn_b, out=per_env_min[b])
                    np.maximum(per_env_max[b], mx_b, out=per_env_max[b])
            pts_b = pts_t.detach().cpu().numpy().astype(np.float32, copy=False)
            seg_b = seg_flat[b][m].detach().cpu().numpy().astype(np.int32, copy=False)
            per_env_xyz[b].append(pts_b)
            per_env_seg[b].append(seg_b)
            per_env_cam[b].append(np.full(len(pts_b), cam_idx, dtype=np.int8))
            if rgb_flat is not None:
                per_env_rgb[b].append(rgb_flat[b][m].detach().cpu().numpy())

    out = []
    for b in range(num_envs):
        item: Dict[str, Any] = {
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
        if return_gpu_minmax:
            item["xyz_min"] = per_env_min[b]
            item["xyz_max"] = per_env_max[b]
        out.append(item)
    return out


def extract_int16_pointclouds_batched(
    env,
    camera_names: Sequence[str] = DEFAULT_CAMERAS,
    crop_bounds: Optional[Tuple[Tuple[float, float, float], Tuple[float, float, float]]] = DEFAULT_PEG_CROP_BOUNDS,
) -> list[Dict[str, np.ndarray]]:
    """Authentic upstream ManiSkill int16 millimeter camera-space path (P2-3).

    Uses ``apply_texture_transforms=True`` (camera-space ``int16`` mm -> ``/1000``
    -> ``cam2world_gl``), matching ``sensor_data_to_pointcloud`` verbatim.
    """
    base_env = env.unwrapped
    scene = base_env.scene
    _update_sensors_only(scene)
    sensors = base_env._sensors
    num_envs = int(base_env.num_envs)

    per_env_xyz: list[list[np.ndarray]] = [[] for _ in range(num_envs)]
    per_env_seg: list[list[np.ndarray]] = [[] for _ in range(num_envs)]
    per_env_cam: list[list[np.ndarray]] = [[] for _ in range(num_envs)]

    lo = np.asarray(crop_bounds[0], dtype=np.float32) if crop_bounds is not None else None
    hi = np.asarray(crop_bounds[1], dtype=np.float32) if crop_bounds is not None else None

    for cam_idx, cam_uid in enumerate(camera_names):
        cam = sensors[cam_uid]
        cam.capture()
        obs = cam.get_obs(
            rgb=False,
            depth=False,
            position=True,
            segmentation=True,
            apply_texture_transforms=True,
        )
        pos_i16 = obs["position"]  # (B, H, W, 3) int16 mm in camera space
        seg_i = obs["segmentation"]  # (B, H, W, 1)
        if pos_i16.ndim == 3:
            pos_i16 = pos_i16.unsqueeze(0)
            seg_i = seg_i.unsqueeze(0)
        pos_m = pos_i16.float() / 1000.0
        seg_actor = seg_i[..., 0].to(torch.int32)

        cam2world = cam.get_params()["cam2world_gl"]
        cam2world_t = torch.as_tensor(cam2world, device=pos_m.device, dtype=torch.float32)
        if cam2world_t.ndim == 2:
            cam2world_t = cam2world_t.unsqueeze(0)

        B, H, W, _ = pos_m.shape
        valid = (seg_actor != 0) & (-pos_m[..., 2] > 0.005) & (-pos_m[..., 2] < 5.0)
        ones = torch.ones((B, H, W, 1), device=pos_m.device, dtype=torch.float32)
        xyzw_cam = torch.cat([pos_m, ones], dim=-1).reshape(B, H * W, 4)
        xyz_world = (xyzw_cam @ cam2world_t.transpose(1, 2))[..., :3]
        valid_flat = valid.reshape(B, H * W)
        seg_flat = seg_actor.reshape(B, H * W)
        if lo is not None and hi is not None:
            lo_t = torch.as_tensor(lo, device=xyz_world.device, dtype=torch.float32)
            hi_t = torch.as_tensor(hi, device=xyz_world.device, dtype=torch.float32)
            valid_flat = valid_flat & ((xyz_world >= lo_t) & (xyz_world <= hi_t)).all(dim=-1)

        for b in range(num_envs):
            m = valid_flat[b]
            pts_b = xyz_world[b][m].detach().cpu().numpy().astype(np.float32, copy=False)
            seg_b = seg_flat[b][m].detach().cpu().numpy().astype(np.int32, copy=False)
            per_env_xyz[b].append(pts_b)
            per_env_seg[b].append(seg_b)
            per_env_cam[b].append(np.full(len(pts_b), cam_idx, dtype=np.int8))

    return [
        {
            "xyz": np.concatenate(per_env_xyz[b], axis=0) if per_env_xyz[b] else np.zeros((0, 3), np.float32),
            "seg": np.concatenate(per_env_seg[b], axis=0) if per_env_seg[b] else np.zeros((0,), np.int32),
            "cam_id": np.concatenate(per_env_cam[b], axis=0) if per_env_cam[b] else np.zeros((0,), np.int8),
        }
        for b in range(num_envs)
    ]


# ---------------------------------------------------------------------------
# Actor IDs, episode cache, equal-volume oracle part masks, proprio, metrics
# ---------------------------------------------------------------------------

def _pose_to_rt(pose, env_idx: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    mat = pose.to_transformation_matrix()
    mat_np = _to_numpy(mat)
    if mat_np.ndim == 3:
        mat_np = mat_np[env_idx]
    return mat_np[:3, :3].astype(np.float32), mat_np[:3, 3].astype(np.float32)


def _world_to_local(xyz: np.ndarray, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    return (xyz - t[None, :]) @ R


def get_peg_actor_ids(env, env_idx: int = 0) -> Tuple[int, int]:
    base_env = env.unwrapped
    peg_id = int(base_env.peg._objs[env_idx].per_scene_id)
    box_id = int(base_env.box._objs[env_idx].per_scene_id)
    return peg_id, box_id


def get_table_actor_id(env, env_idx: int = 0) -> Optional[int]:
    """Return table actor per_scene_id for table-share & crop ablation (P1-1)."""
    base_env = env.unwrapped
    try:
        table = base_env.table_scene.table
        return int(table._objs[env_idx].per_scene_id)
    except Exception:
        return None


def get_scene_id_to_name_map(env, env_idx: int = 0) -> Dict[int, str]:
    """Map actor/link per_scene_id -> human-readable name for occlusion audits (P1-2)."""
    base_env = env.unwrapped
    mapping: Dict[int, str] = {}
    try:
        sub_scene = base_env.scene.sub_scenes[env_idx]
        for ent in sub_scene.entities:
            mapping[int(ent.per_scene_id)] = str(ent.name)
    except Exception:
        peg_id, box_id = get_peg_actor_ids(base_env, env_idx)
        mapping[peg_id] = "peg"
        mapping[box_id] = "box_with_hole"
        tid = get_table_actor_id(base_env, env_idx)
        if tid is not None:
            mapping[tid] = "table"
    return mapping


@dataclass(frozen=True)
class PegEpisodeCache:
    """Episode-static geometry & kinematic box poses cached once after reset (P1-6)."""

    peg_id: int
    box_id: int
    peg_half_sizes: np.ndarray  # (3,) [L, R, R]
    hole_r: float
    R_hole: np.ndarray  # (3, 3)
    t_hole: np.ndarray  # (3,)
    R_box: np.ndarray   # (3, 3)
    t_box: np.ndarray   # (3,)


def build_peg_episode_cache(env, env_idx: int = 0) -> PegEpisodeCache:
    base_env = env.unwrapped
    peg_id, box_id = get_peg_actor_ids(base_env, env_idx=env_idx)
    half_sizes = _to_numpy(base_env.peg_half_sizes)[env_idx].astype(np.float32).copy()
    hole_r = float(_to_numpy(base_env.box_hole_radii)[env_idx])
    R_hole, t_hole = _pose_to_rt(base_env.box_hole_pose, env_idx=env_idx)
    R_box, t_box = _pose_to_rt(base_env.box.pose, env_idx=env_idx)
    return PegEpisodeCache(
        peg_id=peg_id,
        box_id=box_id,
        peg_half_sizes=half_sizes,
        hole_r=hole_r,
        R_hole=R_hole.copy(),
        t_hole=t_hole.copy(),
        R_box=R_box.copy(),
        t_box=t_box.copy(),
    )


def compute_peg_part_masks_from_geometry(
    xyz: np.ndarray,
    seg: np.ndarray,
    *,
    peg_id: int,
    box_id: int,
    peg_half_len: float,
    hole_r: float,
    R_peg: np.ndarray,
    t_peg: np.ndarray,
    R_hole: np.ndarray,
    t_hole: np.ndarray,
    R_box: np.ndarray,
    t_box: np.ndarray,
    tip_length_m: float = 0.04,
    hole_rim_margin_m: float = 0.025,
    hole_depth_window_m: float = 0.04,
) -> Dict[str, np.ndarray]:
    """Pure-numpy analytic geometry mask computation (unit-testable without ManiSkill, P1-2).

    Oracle GT critical vs equal-volume non-critical control regions (P0-5, P0-7):
      - ``peg_tip``:  peg points with ``x_peg in [L - tip_length_m, L + 0.01]``
      - ``peg_tail``: mirror-equal peg tail ``x_peg in [-L - 0.01, -L + tip_length_m]``
      - ``hole_rim``: box points in ``box_hole`` frame:
                      ``x in [-L - 0.01, -L + hole_depth_window_m]`` (width 5 cm),
                      ``|y| <= R_rim``, ``|z| <= R_rim`` where ``R_rim = hole_r + hole_rim_margin_m``.
      - ``box_ctrl``: **fixed equal-volume non-critical patch** on the box's far
                      top-back edge (``box`` frame, NO fallback to half the box!):
                      ``x in [L - hole_depth_window_m, L + 0.01]`` (same 5 cm x-slab),
                      ``|y| <= R_rim`` (same 2*R_rim y-span),
                      ``z in [L - 2*R_rim, L + 0.01]`` (same 2*R_rim z-span, flush
                      with the visible top face ``z = +L`` of the box).
                      Guaranteed disjoint from ``hole_rim`` (gap >= 80 mm since L >= 85 mm).
    """
    M = len(xyz)
    peg_mask = seg == peg_id
    box_mask = seg == box_id

    peg_tip = np.zeros(M, dtype=bool)
    peg_tail = np.zeros(M, dtype=bool)
    if peg_mask.any():
        p_loc = _world_to_local(xyz[peg_mask], R_peg, t_peg)
        peg_tip[peg_mask] = p_loc[:, 0] >= (peg_half_len - tip_length_m)
        peg_tail[peg_mask] = p_loc[:, 0] <= (-peg_half_len + tip_length_m)

    hole_rim = np.zeros(M, dtype=bool)
    box_ctrl = np.zeros(M, dtype=bool)
    if box_mask.any():
        depth = peg_half_len  # _build_box_with_hole uses outer_radius = depth = length
        r_rim = hole_r + hole_rim_margin_m

        b_hole = _world_to_local(xyz[box_mask], R_hole, t_hole)
        in_x_front = (b_hole[:, 0] >= -depth - 0.01) & (b_hole[:, 0] <= -depth + hole_depth_window_m)
        in_yz_rim = (np.abs(b_hole[:, 1]) <= r_rim) & (np.abs(b_hole[:, 2]) <= r_rim)
        hole_rim[box_mask] = in_x_front & in_yz_rim

        # Equal-volume non-critical patch on box far/top edge (no half-box fallback!)
        b_box = _world_to_local(xyz[box_mask], R_box, t_box)
        in_x_back = (b_box[:, 0] >= depth - hole_depth_window_m) & (b_box[:, 0] <= depth + 0.01)
        in_y_ctrl = np.abs(b_box[:, 1]) <= r_rim
        in_z_ctrl = (b_box[:, 2] >= depth - 2.0 * r_rim) & (b_box[:, 2] <= depth + 0.01)
        box_ctrl[box_mask] = in_x_back & in_y_ctrl & in_z_ctrl

    critical = peg_tip | hole_rim
    control = (peg_tail | box_ctrl) & (~critical)
    return {
        "peg": peg_mask,
        "box": box_mask,
        "peg_tip": peg_tip,
        "hole_rim": hole_rim,
        "peg_tail": peg_tail,
        "box_ctrl": box_ctrl,
        "critical": critical,
        "control": control,
    }


def compute_peg_part_masks(
    env,
    xyz: np.ndarray,
    seg: np.ndarray,
    env_idx: int = 0,
    cache: Optional[PegEpisodeCache] = None,
    tip_length_m: float = 0.04,
    hole_rim_margin_m: float = 0.025,
    hole_depth_window_m: float = 0.04,
) -> Dict[str, np.ndarray]:
    """Compute oracle critical & equal-volume non-critical control masks on PegInsertionSide."""
    base_env = env.unwrapped
    if cache is None:
        cache = build_peg_episode_cache(base_env, env_idx=env_idx)
    R_peg, t_peg = _pose_to_rt(base_env.peg.pose, env_idx=env_idx)
    return compute_peg_part_masks_from_geometry(
        xyz,
        seg,
        peg_id=cache.peg_id,
        box_id=cache.box_id,
        peg_half_len=float(cache.peg_half_sizes[0]),
        hole_r=cache.hole_r,
        R_peg=R_peg,
        t_peg=t_peg,
        R_hole=cache.R_hole,
        t_hole=cache.t_hole,
        R_box=cache.R_box,
        t_box=cache.t_box,
        tip_length_m=tip_length_m,
        hole_rim_margin_m=hole_rim_margin_m,
        hole_depth_window_m=hole_depth_window_m,
    )


def extract_agent_pos(env) -> np.ndarray:
    """Return non-privileged proprioception vector (num_envs, 16): qpos[9] + tcp_pose[7]."""
    base_env = env.unwrapped
    qpos = _to_numpy(base_env.agent.robot.get_qpos()).astype(np.float32)
    tcp = _to_numpy(base_env.agent.tcp.pose.raw_pose).astype(np.float32)
    if qpos.ndim == 1:
        qpos = qpos[None, :]
    if tcp.ndim == 1:
        tcp = tcp[None, :]
    return np.concatenate([qpos, tcp], axis=-1)


def compute_peg_stage_metrics_batched(env) -> List[Dict[str, float | bool]]:
    """Vectorized once-per-step stage & geometric diagnostics for all parallel envs (P1-7, P2-3)."""
    base_env = env.unwrapped
    num_envs = int(base_env.num_envs)
    grasped_all = _to_numpy(base_env.agent.is_grasping(base_env.peg, max_angle=20)).reshape(num_envs)
    success_t, head_at_hole_t = base_env.has_peg_inserted()
    success_all = _to_numpy(success_t).reshape(num_envs)
    head_all = _to_numpy(head_at_hole_t).reshape(num_envs, 3).astype(np.float64)

    depths = _to_numpy(base_env.peg_half_sizes)[:, 0].astype(np.float64)
    hole_rs = _to_numpy(base_env.box_hole_radii).reshape(num_envs).astype(np.float64)

    peg_mats = _to_numpy(base_env.peg.pose.to_transformation_matrix()).reshape(num_envs, 4, 4)
    hole_mats = _to_numpy(base_env.box_hole_pose.to_transformation_matrix()).reshape(num_envs, 4, 4)
    clearance = float(base_env._clearance)

    out: List[Dict[str, float | bool]] = []
    for i in range(num_envs):
        h = head_all[i]
        depth = float(depths[i])
        hole_r = float(hole_rs[i])
        ins_depth = float(h[0] + depth)
        lat_err = float(np.hypot(h[1], h[2]))
        cos_ang = float(np.clip(np.dot(peg_mats[i, :3, 0], hole_mats[i, :3, 0]), -1.0, 1.0))
        ang_err = float(np.arccos(cos_ang))
        is_grasped = bool(grasped_all[i])
        is_near_hole = bool(is_grasped and (-0.12 <= ins_depth <= 0.05) and (lat_err <= 0.08))
        is_aligned_strict = bool(
            is_grasped
            and (-0.06 <= ins_depth <= 0.05)
            and (lat_err <= 0.015)
            and (ang_err <= np.radians(15.0))
        )
        out.append(
            {
                "success": bool(success_all[i]),
                "is_grasped": is_grasped,
                "is_alignment_phase": is_near_hole,  # Kept for G2-a continuity (approach/align window)
                "is_near_hole": is_near_hole,
                "is_aligned_strict": is_aligned_strict,
                "head_x_hole_m": float(h[0]),
                "head_y_hole_m": float(h[1]),
                "head_z_hole_m": float(h[2]),
                "insertion_depth_m": ins_depth,
                "lateral_err_m": lat_err,
                "ang_err_rad": ang_err,
                "hole_radius_m": hole_r,
                "clearance_m": clearance,
            }
        )
    return out


def compute_peg_stage_metrics(env, env_idx: int = 0) -> Dict[str, float | bool]:
    """Single-env wrapper over ``compute_peg_stage_metrics_batched``."""
    return compute_peg_stage_metrics_batched(env)[env_idx]


# ---------------------------------------------------------------------------
# Held-out initial-state fingerprint & verification (P0-2)
# ---------------------------------------------------------------------------

def extract_init_fingerprint(env, env_idx: int = 0) -> Dict[str, np.ndarray]:
    """Extract geometric & physical state fingerprint for verifying paired eval init states."""
    base_env = env.unwrapped
    return {
        "peg_half_sizes": _to_numpy(base_env.peg_half_sizes)[env_idx].astype(np.float32).copy(),
        "box_hole_offsets": _to_numpy(base_env.box_hole_offsets.p)[env_idx].astype(np.float32).copy(),
        "box_hole_radius": np.array([float(_to_numpy(base_env.box_hole_radii)[env_idx])], dtype=np.float32),
        "peg_pose": _to_numpy(base_env.peg.pose.raw_pose)[env_idx].astype(np.float32).copy(),
        "box_pose": _to_numpy(base_env.box.pose.raw_pose)[env_idx].astype(np.float32).copy(),
        "qpos": _to_numpy(base_env.agent.robot.get_qpos())[env_idx].astype(np.float32).copy(),
        "qvel": _to_numpy(base_env.agent.robot.get_qvel())[env_idx].astype(np.float32).copy(),
    }


def verify_init_fingerprint(
    env,
    expected: Dict[str, np.ndarray],
    env_idx: int = 0,
    atol: float = 1e-4,
) -> Tuple[bool, Dict[str, float]]:
    """Verify current env slot matches expected geometric & pose fingerprint."""
    actual = extract_init_fingerprint(env, env_idx=env_idx)
    diffs: Dict[str, float] = {}
    ok = True
    for k, exp_v in expected.items():
        if k not in actual:
            continue
        act_v = actual[k]
        if k in ("peg_pose", "box_pose"):
            # Position diff + quaternion sign-invariant diff
            p_diff = float(np.max(np.abs(act_v[:3] - exp_v[:3])))
            q_diff = float(min(np.max(np.abs(act_v[3:] - exp_v[3:])), np.max(np.abs(act_v[3:] + exp_v[3:]))))
            d = max(p_diff, q_diff)
        else:
            d = float(np.max(np.abs(act_v - exp_v)))
        diffs[k] = d
        if d > atol:
            ok = False
    return ok, diffs


# ---------------------------------------------------------------------------
# Per-camera occlusion & visibility diagnostic (P1-2)
# ---------------------------------------------------------------------------

def audit_frame_per_camera(
    env,
    env_idx: int = 0,
    camera_names: Sequence[str] = DEFAULT_CAMERAS,
    crop_bounds: Optional[Tuple[Tuple[float, float, float], Tuple[float, float, float]]] = DEFAULT_PEG_CROP_BOUNDS,
) -> Dict[str, Any]:
    """Per-camera pre/post-crop pixel counts & analytic corner projection occlusion check (P1-2)."""
    base_env = env.unwrapped
    scene = base_env.scene
    _update_sensors_only(scene)
    sensors = base_env._sensors
    cache = build_peg_episode_cache(base_env, env_idx=env_idx)
    id2name = get_scene_id_to_name_map(base_env, env_idx=env_idx)
    table_id = get_table_actor_id(base_env, env_idx=env_idx)

    R_peg, t_peg = _pose_to_rt(base_env.peg.pose, env_idx=env_idx)
    peg_tip_world = t_peg + R_peg @ np.array([cache.peg_half_sizes[0], 0.0, 0.0], dtype=np.float32)
    hole_mouth_world = cache.t_hole + cache.R_hole @ np.array([-cache.peg_half_sizes[0], 0.0, 0.0], dtype=np.float32)

    lo = np.asarray(crop_bounds[0], dtype=np.float32) if crop_bounds is not None else None
    hi = np.asarray(crop_bounds[1], dtype=np.float32) if crop_bounds is not None else None

    per_cam: Dict[str, Any] = {}
    for cam_uid in camera_names:
        cam = sensors[cam_uid]
        cam.capture()
        raw = cam.get_obs(rgb=False, depth=False, position=True, segmentation=True, apply_texture_transforms=False)
        params = cam.get_params()
        pos_tex = raw["Position"][env_idx, ..., :3].float() if raw["Position"].ndim == 4 else raw["Position"][..., :3].float()
        seg_tex = raw["Segmentation"][env_idx, ..., 1].to(torch.int32) if raw["Segmentation"].ndim == 4 else raw["Segmentation"][..., 1].to(torch.int32)
        c2w = _to_numpy(params["cam2world_gl"])
        if c2w.ndim == 3:
            c2w = c2w[env_idx]
        ext_cv = _to_numpy(params["extrinsic_cv"])
        if ext_cv.ndim == 3:
            ext_cv = ext_cv[env_idx]
        intr_cv = _to_numpy(params["intrinsic_cv"])
        if intr_cv.ndim == 3:
            intr_cv = intr_cv[env_idx]

        H, W, _ = pos_tex.shape
        pos_np = pos_tex.detach().cpu().numpy()
        seg_np = seg_tex.detach().cpu().numpy()
        depth = -pos_np[..., 2]
        valid = (seg_np != 0) & np.isfinite(pos_np).all(axis=-1) & (depth > 0.005) & (depth < 5.0)

        ones = np.ones((H, W, 1), dtype=np.float32)
        xyz_w = (np.concatenate([pos_np, ones], axis=-1).reshape(-1, 4) @ c2w.T)[:, :3]
        seg_f = seg_np.reshape(-1)
        val_f = valid.reshape(-1)

        xyz_pre = xyz_w[val_f]
        seg_pre = seg_f[val_f]
        m_pre = compute_peg_part_masks(base_env, xyz_pre, seg_pre, env_idx=env_idx, cache=cache)

        if lo is not None and hi is not None:
            in_box = np.all((xyz_pre >= lo) & (xyz_pre <= hi), axis=-1)
        else:
            in_box = np.ones(len(xyz_pre), dtype=bool)
        xyz_post = xyz_pre[in_box]
        seg_post = seg_pre[in_box]
        m_post = compute_peg_part_masks(base_env, xyz_post, seg_post, env_idx=env_idx, cache=cache)

        # Project analytic peg_tip & hole_mouth centers into CV pixel coords to inspect occluder
        proj_info = {}
        for pname, pw in [("peg_tip_center", peg_tip_world), ("hole_mouth_center", hole_mouth_world)]:
            pcv = ext_cv[:3, :3] @ pw + ext_cv[:3, 3]
            if pcv[2] <= 1e-4:
                proj_info[pname] = {"in_front": False}
                continue
            uv = intr_cv @ pcv
            u, v = int(round(uv[0] / uv[2])), int(round(uv[1] / uv[2]))
            in_img = (0 <= u < W) and (0 <= v < H)
            if in_img:
                occ_id = int(seg_np[v, u])
                occ_depth = float(depth[v, u])
                proj_info[pname] = {
                    "in_front": True,
                    "in_image": True,
                    "u": u,
                    "v": v,
                    "analytic_depth_m": round(float(pcv[2]), 4),
                    "rendered_depth_m": round(occ_depth, 4),
                    "pixel_actor_id": occ_id,
                    "pixel_actor_name": id2name.get(occ_id, f"id_{occ_id}"),
                }
            else:
                proj_info[pname] = {"in_front": True, "in_image": False, "u": u, "v": v}

        # Local xyz ranges of visible peg and box points (P1-2)
        peg_loc_range = None
        if m_pre["peg"].any():
            p_loc = _world_to_local(xyz_pre[m_pre["peg"]], R_peg, t_peg)
            peg_loc_range = {
                "min": [round(float(v), 4) for v in p_loc.min(axis=0)],
                "max": [round(float(v), 4) for v in p_loc.max(axis=0)],
            }
        hole_loc_range = None
        if m_pre["box"].any():
            b_loc = _world_to_local(xyz_pre[m_pre["box"]], cache.R_hole, cache.t_hole)
            hole_loc_range = {
                "min": [round(float(v), 4) for v in b_loc.min(axis=0)],
                "max": [round(float(v), 4) for v in b_loc.max(axis=0)],
            }

        per_cam[cam_uid] = {
            "pre_crop_valid": int(len(xyz_pre)),
            "post_crop_valid": int(len(xyz_post)),
            "pre_crop_peg": int(m_pre["peg"].sum()),
            "post_crop_peg": int(m_post["peg"].sum()),
            "pre_crop_box": int(m_pre["box"].sum()),
            "post_crop_box": int(m_post["box"].sum()),
            "pre_crop_peg_tip": int(m_pre["peg_tip"].sum()),
            "post_crop_peg_tip": int(m_post["peg_tip"].sum()),
            "pre_crop_hole_rim": int(m_pre["hole_rim"].sum()),
            "post_crop_hole_rim": int(m_post["hole_rim"].sum()),
            "post_crop_table": int((seg_post == table_id).sum()) if table_id is not None else None,
            "peg_local_xyz_range": peg_loc_range,
            "box_hole_local_xyz_range": hole_loc_range,
            "projections": proj_info,
        }
    return per_cam


# ---------------------------------------------------------------------------
# Frozen held-out initial-state manifest (P0-2)
# ---------------------------------------------------------------------------

def _state_dict_to_numpy(state_dict: Dict[str, Any]) -> Dict[str, Dict[str, np.ndarray]]:
    out: Dict[str, Dict[str, np.ndarray]] = {}
    for top_k in ("actors", "articulations"):
        if top_k not in state_dict:
            continue
        out[top_k] = {}
        for k, v in state_dict[top_k].items():
            arr = _to_numpy(v).astype(np.float32)
            if arr.ndim == 1:
                arr = arr[None, :]
            out[top_k][str(k)] = arr.copy()
    return out


def save_init_manifest(
    env_id: str,
    seeds: Sequence[int],
    out_h5_path: str,
    sim_backend: str = "physx_cpu",
    control_mode: str = "pd_ee_delta_pose",
) -> str:
    """Freeze exact per-episode geometry & initial states on num_envs=1 (P0-2).

    Guarantees identical initial conditions across B=1, B=2, B=16, and shuffled
    batch orders when restored via ``reset_env_from_manifest_batch``.
    """
    import os
    from pathlib import Path

    import gymnasium as gym
    import h5py

    out_path = Path(out_h5_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.parent / f".{out_path.name}.tmp.{os.getpid()}"

    render_backend = "none" if sim_backend == "physx_cpu" else "gpu"
    env = gym.make(
        env_id,
        num_envs=1,
        obs_mode="none",
        reward_mode="none",
        control_mode=control_mode,
        render_mode=None,
        sim_backend=sim_backend,
        render_backend=render_backend,
        reconfiguration_freq=1,
    )
    try:
        with h5py.File(tmp_path, "w") as hf:
            hf.attrs["env_id"] = str(env_id)
            hf.attrs["sim_backend_frozen"] = str(sim_backend)
            hf.attrs["control_mode"] = str(control_mode)
            hf.attrs["num_episodes"] = int(len(seeds))
            hf.create_dataset("seeds", data=np.asarray([int(s) for s in seeds], dtype=np.int64))

            for idx, seed in enumerate(seeds):
                s_int = int(seed)
                env.reset(seed=s_int, options={"reconfigure": True})
                fp = extract_init_fingerprint(env, env_idx=0)
                sd = _state_dict_to_numpy(env.unwrapped.get_state_dict())

                grp = hf.create_group(f"ep_{idx:05d}")
                grp.attrs["seed"] = s_int
                fp_grp = grp.create_group("fingerprint")
                for k, arr in fp.items():
                    fp_grp.create_dataset(k, data=np.asarray(arr, dtype=np.float32))
                sd_grp = grp.create_group("env_state")
                for top_k, sub in sd.items():
                    tg = sd_grp.create_group(top_k)
                    for k, arr in sub.items():
                        tg.create_dataset(k, data=np.asarray(arr, dtype=np.float32))
    finally:
        env.close()

    os.replace(tmp_path, out_path)
    return str(out_path)


def load_init_manifest(h5_path: str) -> Dict[str, Any]:
    """Load a frozen held-out initial-state manifest created by ``save_init_manifest``."""
    import h5py

    episodes: List[Dict[str, Any]] = []
    with h5py.File(h5_path, "r") as hf:
        meta = {k: (v.item() if hasattr(v, "item") else v) for k, v in hf.attrs.items()}
        ep_keys = sorted(k for k in hf.keys() if k.startswith("ep_"))
        for ek in ep_keys:
            grp = hf[ek]
            fp = {k: grp["fingerprint"][k][...].astype(np.float32) for k in grp["fingerprint"].keys()}
            env_state: Dict[str, Dict[str, np.ndarray]] = {}
            for top_k in grp["env_state"].keys():
                env_state[top_k] = {
                    k: grp["env_state"][top_k][k][...].astype(np.float32)
                    for k in grp["env_state"][top_k].keys()
                }
            episodes.append(
                {
                    "ep_key": ek,
                    "seed": int(grp.attrs["seed"]),
                    "fingerprint": fp,
                    "env_state": env_state,
                }
            )
    return {"meta": meta, "episodes": episodes}


def build_batched_state_dict(
    batch_entries: Sequence[Dict[str, Any]],
    device: torch.device,
) -> Dict[str, Dict[str, torch.Tensor]]:
    """Stack per-episode (1, D) frozen env_state dicts into a batched (B, D) state dict."""
    if not batch_entries:
        raise ValueError("batch_entries must be non-empty")
    batched: Dict[str, Dict[str, torch.Tensor]] = {}
    ref = batch_entries[0]["env_state"]
    for top_k, sub in ref.items():
        batched[top_k] = {}
        for k in sub.keys():
            arrs = [e["env_state"][top_k][k] for e in batch_entries]
            stacked = np.concatenate(arrs, axis=0).astype(np.float32)
            batched[top_k][k] = torch.from_numpy(stacked).to(device=device, dtype=torch.float32)
    return batched


def reset_env_from_manifest_batch(
    env,
    batch_entries: Sequence[Dict[str, Any]],
    atol: float = 1e-4,
) -> List[Dict[str, float]]:
    """Reset a (possibly vectorized) ManiSkill3 env to exact frozen manifest states and verify every slot (P0-2).

    Uses ManiSkill3's native ``options={"reconfigure": True, "reset_to_env_states": ...}``
    so per-slot peg/box geometry is rebuilt from ``seed``, frozen poses/qpos/qvel are
    applied before ``controller.reset()``, and every slot's fingerprint is checked.
    """
    base_env = env.unwrapped
    batch_envs = int(base_env.num_envs)
    if len(batch_entries) != batch_envs:
        raise ValueError(f"Expected {batch_envs} batch_entries, got {len(batch_entries)}")

    seeds = [int(e["seed"]) for e in batch_entries]
    batched_state = build_batched_state_dict(batch_entries, device=base_env.device)

    seed_arg: Any = seeds if batch_envs > 1 else seeds[0]
    env.reset(
        seed=seed_arg,
        options={
            "reconfigure": True,
            "reset_to_env_states": {"env_states": batched_state},
        },
    )

    all_diffs: List[Dict[str, float]] = []
    for i, entry in enumerate(batch_entries):
        ok, diffs = verify_init_fingerprint(env, entry["fingerprint"], env_idx=i, atol=atol)
        all_diffs.append(diffs)
        if not ok:
            raise RuntimeError(
                f"Init-state fingerprint mismatch at slot {i} (seed={entry['seed']}): "
                f"max diffs={diffs} (atol={atol})"
            )
    return all_diffs


# ---------------------------------------------------------------------------
# Pure TCP / hand-frame point-cloud transform (shared identically by S3 & S4)
# ---------------------------------------------------------------------------

def quat_wxyz_to_rotmat(quat_wxyz: np.ndarray) -> np.ndarray:
    """Convert unit quaternion(s) [..., 4] in wxyz order to rotation matrix [..., 3, 3]."""
    q = np.asarray(quat_wxyz, dtype=np.float64)
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    q = q / np.maximum(norm, 1e-12)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    R = np.empty(q.shape[:-1] + (3, 3), dtype=np.float32)
    R[..., 0, 0] = 1.0 - 2.0 * (yy + zz)
    R[..., 0, 1] = 2.0 * (xy - wz)
    R[..., 0, 2] = 2.0 * (xz + wy)
    R[..., 1, 0] = 2.0 * (xy + wz)
    R[..., 1, 1] = 1.0 - 2.0 * (xx + zz)
    R[..., 1, 2] = 2.0 * (yz - wx)
    R[..., 2, 0] = 2.0 * (xz - wy)
    R[..., 2, 1] = 2.0 * (yz + wx)
    R[..., 2, 2] = 1.0 - 2.0 * (xx + yy)
    return R


def world_points_to_tcp_frame(pc_world, agent_pos):
    """Transform world XYZ point cloud [..., N, 3] into TCP/hand frame using agent_pos[..., 9:16].

    ``agent_pos[..., 9:12]`` is TCP position ``t_tcp`` (m) and ``agent_pos[..., 12:16]``
    is TCP quaternion ``q_tcp`` in SAPIEN ``wxyz`` order. Computes ``(p - t_tcp) @ R_tcp``
    (equivalent to ``R_tcp^T (p - t_tcp)``), preserving torch.Tensor or np.ndarray type.
    """
    is_torch = isinstance(pc_world, torch.Tensor)
    if is_torch:
        pc_np = pc_world.detach().cpu().numpy().astype(np.float32, copy=False)
    else:
        pc_np = np.asarray(pc_world, dtype=np.float32)
    if isinstance(agent_pos, torch.Tensor):
        st_np = agent_pos.detach().cpu().numpy().astype(np.float32, copy=False)
    else:
        st_np = np.asarray(agent_pos, dtype=np.float32)

    if pc_np.ndim < 2 or pc_np.shape[-1] != 3:
        raise ValueError(f"pc_world must have shape [..., N, 3], got {pc_np.shape}")
    if st_np.shape[-1] < 16 or st_np.shape[:-1] != pc_np.shape[:-2]:
        raise ValueError(
            f"agent_pos shape {st_np.shape} incompatible with pc_world shape {pc_np.shape}"
        )

    t_tcp = st_np[..., 9:12]
    q_tcp = st_np[..., 12:16]
    R_tcp = quat_wxyz_to_rotmat(q_tcp)  # [..., 3, 3]
    diff = pc_np - t_tcp[..., None, :]
    pc_hand = np.einsum("...ni,...ij->...nj", diff, R_tcp).astype(np.float32, copy=False)

    if is_torch:
        return torch.from_numpy(pc_hand).to(device=pc_world.device, dtype=pc_world.dtype)
    return pc_hand


def compute_hand_frame_pc_bounds(
    world_pc_min: np.ndarray,
    world_pc_max: np.ndarray,
    train_agent_pos: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute exact sampler-independent train-only [min, max] in TCP/hand frame.

    Transforms the 8 corners of the pre-sampling world bounding box into every training
    TCP pose so all samplers (FPS, Uniform, LoD, LoD-ctrl) share the exact same
    hand-frame LinearNormalizer bounds without per-sampler drift.
    """
    lo = np.asarray(world_pc_min, dtype=np.float32).reshape(3)
    hi = np.asarray(world_pc_max, dtype=np.float32).reshape(3)
    st = np.asarray(train_agent_pos, dtype=np.float32).reshape(-1, train_agent_pos.shape[-1])
    if len(st) == 0:
        raise ValueError("train_agent_pos must be non-empty")

    corners = np.array(
        [[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])],
        dtype=np.float32,
    )  # (8, 3)
    t_tcp = st[:, 9:12]  # (M, 3)
    R_tcp = quat_wxyz_to_rotmat(st[:, 12:16])  # (M, 3, 3)
    # Broadcast: (M, 8, 3)
    diff = corners[None, :, :] - t_tcp[:, None, :]
    hand_corners = np.einsum("mni,mij->mnj", diff, R_tcp)
    h_min = hand_corners.min(axis=(0, 1)).astype(np.float32)
    h_max = hand_corners.max(axis=(0, 1)).astype(np.float32)
    return h_min, h_max
