"""E16 v2: Pure-Geometry Causal VLM Cache Loader & Grasp-Anchored Rigid Ring Tracker.

Zero PyRep / zero oracle dependency. Uses ONLY:
  - Frozen Step-0 VLM 3D lifted boxes from vlm_grounding_cache.json
  - Raw observed robot gripper pose (x, y, z, qx, qy, qz, qw) in RLBench xyzw format
    and raw observed binary gripper_open state (1=open, 0=closed).

Causal tracking rules (identical across offline training/val prefix replay and online
closed-loop RLBench evaluation):
  - Step 0: ring_box = step0_vlm_ring_box, pillar_box = step0_vlm_pillar_box, held = False.
  - Observed open (gripper_open >= 0.5): stage_flag = 0.
    If previously held, release and freeze ring_box at its last carried pose (never snap
    back to Step 0).
  - Observed closed (gripper_open < 0.5): stage_flag = 1.
    If not yet held and ||t_grip - ring_box.t|| <= grasp_radius_m (pure VLM proximity
    gate preventing mid-air miss-grasps from dragging the box off the ring), latch
    anchor T_grasp = T_grip(t) and anchor_ring = current ring_box, set held = True.
    While held, transform ring_box rigidly by T_grip(t) @ inv(T_grasp).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial.transform import Rotation


Box3D = Tuple[np.ndarray, np.ndarray, np.ndarray]  # (R (3,3), t (3,), half (3,))


def load_vlm_cache(cache_path: str | Path) -> Tuple[dict, str]:
    """Load frozen vlm_grounding_cache.json and return (data, sha256_hex)."""
    p = Path(cache_path)
    raw = p.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    data = json.loads(raw.decode("utf-8"))
    if "splits" not in data:
        raise ValueError(f"Invalid VLM grounding cache (missing 'splits'): {p}")
    return data, sha


def _norm_text(s: str) -> str:
    return " ".join(str(s).strip().lower().split())


def _parse_box(box_dict: dict) -> Box3D:
    R = np.asarray(box_dict["R"], dtype=np.float32).reshape(3, 3)
    t = np.asarray(box_dict["t"], dtype=np.float32).reshape(3)
    h_key = "h" if "h" in box_dict else "half"
    h = np.asarray(box_dict[h_key], dtype=np.float32).reshape(3)
    return (R, t, h)


def get_vlm_scene_boxes(
    cache_data: dict,
    split: str,
    ep_idx: int,
    expected_variation: Optional[int] = None,
    expected_descriptions: Optional[Sequence[str] | str] = None,
) -> Tuple[Box3D, Box3D, dict]:
    """Lookup frozen Step-0 VLM (ring_box, pillar_box, entry) strictly by (split, ep_idx)."""
    splits = cache_data["splits"]
    if split not in splits:
        raise KeyError(f"Split {split!r} not in VLM cache (available: {list(splits.keys())})")
    key = str(int(ep_idx))
    if key not in splits[split]:
        raise KeyError(f"Episode ({split!r}, {ep_idx}) missing from VLM cache")
    entry = splits[split][key]

    if expected_variation is not None:
        cached_var = int(entry["variation"])
        if cached_var != int(expected_variation):
            raise ValueError(
                f"VLM cache variation mismatch for ({split}, ep={ep_idx}): "
                f"cache has var={cached_var}, runtime has var={expected_variation}"
            )

    if expected_descriptions is not None:
        cached_instr = _norm_text(entry.get("instruction", ""))
        if isinstance(expected_descriptions, str):
            cand = {_norm_text(expected_descriptions)}
        else:
            cand = {_norm_text(x) for x in expected_descriptions}
        if cached_instr and cand and cached_instr not in cand:
            raise ValueError(
                f"VLM cache instruction mismatch for ({split}, ep={ep_idx}): "
                f"cache={cached_instr!r}, runtime={sorted(cand)!r}"
            )

    ring_box = _parse_box(entry["lifted_ring"]["box"])
    pillar_box = _parse_box(entry["lifted_pillar"]["box"])
    return ring_box, pillar_box, entry


def _quat_xyzw_to_rotmat(q_xyzw: np.ndarray) -> np.ndarray:
    q = np.asarray(q_xyzw, dtype=np.float64).reshape(4)
    n = float(np.linalg.norm(q))
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    return Rotation.from_quat(q / n).as_matrix()


def transform_box_rigid(
    anchor_box: Box3D,
    anchor_R: np.ndarray,
    anchor_t: np.ndarray,
    curr_R: np.ndarray,
    curr_t: np.ndarray,
) -> Box3D:
    """Apply rigid delta T_curr @ inv(T_anchor) to oriented box (R, t, half)."""
    R0, t0, h0 = anchor_box
    dR = curr_R @ anchor_R.T
    t_new = curr_t + dR @ (t0.astype(np.float64) - anchor_t)
    R_new = dR @ R0.astype(np.float64)
    return (
        R_new.astype(np.float32),
        t_new.astype(np.float32),
        h0.astype(np.float32).copy(),
    )


class StatefulVlmRingTracker:
    """Causal grasp-anchored rigid ring tracker (pure geometry, RLBench xyzw quaternions)."""

    def __init__(
        self,
        step0_ring_box: Box3D,
        step0_pillar_box: Box3D,
        grasp_radius_m: float = 0.10,
    ):
        self.ring_box: Box3D = (
            step0_ring_box[0].astype(np.float32).copy(),
            step0_ring_box[1].astype(np.float32).copy(),
            step0_ring_box[2].astype(np.float32).copy(),
        )
        self.pillar_box: Box3D = (
            step0_pillar_box[0].astype(np.float32).copy(),
            step0_pillar_box[1].astype(np.float32).copy(),
            step0_pillar_box[2].astype(np.float32).copy(),
        )
        self.grasp_radius_m = float(grasp_radius_m)
        self.held: bool = False
        self.anchor_R: Optional[np.ndarray] = None
        self.anchor_t: Optional[np.ndarray] = None
        self.anchor_ring: Optional[Box3D] = None

    def update(self, gripper_pose_7d: np.ndarray, gripper_open: float | bool) -> Tuple[Box3D, Box3D, int, bool]:
        """Advance tracker causally with raw observed gripper_pose (xyzw) and gripper_open."""
        pose = np.asarray(gripper_pose_7d, dtype=np.float64).reshape(7)
        t_grip = pose[:3]
        R_grip = _quat_xyzw_to_rotmat(pose[3:7])
        is_open = float(gripper_open) >= 0.5
        stage_flag = 0 if is_open else 1

        if not is_open:
            if not self.held:
                dist = float(np.linalg.norm(t_grip - self.ring_box[1].astype(np.float64)))
                if dist <= self.grasp_radius_m:
                    self.held = True
                    self.anchor_R = R_grip.copy()
                    self.anchor_t = t_grip.copy()
                    self.anchor_ring = (
                        self.ring_box[0].copy(),
                        self.ring_box[1].copy(),
                        self.ring_box[2].copy(),
                    )
            if self.held:
                assert self.anchor_ring is not None and self.anchor_R is not None and self.anchor_t is not None
                self.ring_box = transform_box_rigid(
                    self.anchor_ring, self.anchor_R, self.anchor_t, R_grip, t_grip
                )
        else:
            if self.held:
                # Release: freeze ring_box at last carried pose; never snap back to Step 0
                self.held = False
                self.anchor_R = None
                self.anchor_t = None
                self.anchor_ring = None

        return self.ring_box, self.pillar_box, stage_flag, self.held


def track_vlm_episode(
    step0_ring_box: Box3D,
    step0_pillar_box: Box3D,
    curr_grippers: np.ndarray,
    grasp_radius_m: float = 0.10,
) -> List[Dict]:
    """Compute strictly causal per-keyframe tracked VLM boxes & stage_flags for one episode.

    Args:
        curr_grippers: (T, 8) array of raw observed gripper states
                       [x, y, z, qx, qy, qz, qw, gripper_open] (NEVER target_actions!).
    """
    tracker = StatefulVlmRingTracker(
        step0_ring_box=step0_ring_box,
        step0_pillar_box=step0_pillar_box,
        grasp_radius_m=grasp_radius_m,
    )
    out = []
    T = int(curr_grippers.shape[0])
    for t in range(T):
        g = curr_grippers[t]
        rb, pb, stage_flag, held = tracker.update(g[:7], float(g[7]))
        out.append({
            "ring_box": rb,
            "pillar_box": pb,
            "stage_flag": int(stage_flag),
            "held": bool(held),
        })
    return out
