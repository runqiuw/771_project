"""Step-0 Blind VLM 2D Grounding -> Multi-View 3D Lifting & Oracle Evaluation (E16 v2).

Zero PyRep handles or oracle inputs are ever used for grounding or 3D lifting.
Oracle boxes from dataset `.dat` files are used STRICTLY for offline evaluation/audit.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw

CAMERAS = ("left_shoulder", "right_shoulder", "wrist", "front")

FROZEN_PROMPT_V1 = """You are a strictly blind 3D manipulation vision grounder.
You are given 4 calibrated RGB camera images (256x256 each) of a tabletop robot manipulation scene at Step 0, plus the raw natural-language task instruction.

CRITICAL RULES:
- Read ONLY the provided image files. Do NOT inspect any repository, code, JSON, or other files.
- Return STRICT valid JSON only (no markdown prose outside the JSON block).

For each scene, determine:
1. `stages`: An ordered list of subtasks required by the instruction, specifying which object role (`"manipuland"` or `"target"`) should be prioritized at each stage.
2. `objects`: Two entries — `"manipuland"` (the object to be grasped/moved) and `"target"` (the specific destination object/pillar matching the color or attribute named in the instruction, NOT distractors).
   For each object, output its tight 2D bounding box `[ymin, xmin, ymax, xmax]` in normalized integer coordinates `0..1000` (where `(0,0)` is top-left and `(1000,1000)` is bottom-right) for each of the 4 camera views: `"left_shoulder"`, `"right_shoulder"`, `"wrist"`, `"front"`.
   - Use `null` if the object is occluded or out of frame in a given view.
   - Pay very close attention to exact colors (e.g., red vs maroon, blue vs navy vs cyan vs azure vs teal, green vs lime vs olive, gray vs silver vs white, purple vs violet vs magenta vs rose). Cross-check all 4 views to be 100% certain you localize the exact target color named in the instruction!

Return a JSON array of objects, one per scene, matching this exact schema:
[
  {
    "scene_id": "<exact scene_id>",
    "stages": [
      {"stage_idx": 0, "subtask": "<short description>", "focus_object": "manipuland"},
      {"stage_idx": 1, "subtask": "<short description>", "focus_object": "target"}
    ],
    "objects": {
      "manipuland": {
        "description": "<short visual description>",
        "boxes_0_1000": {
          "left_shoulder": [ymin, xmin, ymax, xmax],
          "right_shoulder": [ymin, xmin, ymax, xmax],
          "wrist": [ymin, xmin, ymax, xmax],
          "front": [ymin, xmin, ymax, xmax]
        }
      },
      "target": {
        "description": "<short visual description incl. observed color>",
        "boxes_0_1000": {
          "left_shoulder": [ymin, xmin, ymax, xmax],
          "right_shoulder": [ymin, xmin, ymax, xmax],
          "wrist": [ymin, xmin, ymax, xmax],
          "front": [ymin, xmin, ymax, xmax]
        }
      }
    }
  }
]
"""

PROMPT_SHA256 = hashlib.sha256(FROZEN_PROMPT_V1.encode("utf-8")).hexdigest()


def load_dat_episode(dat_path: Path) -> Dict[str, Any]:
    import blosc

    with open(dat_path, "rb") as f:
        return pickle.loads(blosc.decompress(f.read()))


def load_instruction_for_episode(raw_seeds_split_dir: Path, ep_idx: int) -> str:
    vd_path = (
        raw_seeds_split_dir
        / "insert_onto_square_peg"
        / "all_variations"
        / "episodes"
        / f"episode{ep_idx}"
        / "variation_descriptions.pkl"
    )
    with open(vd_path, "rb") as f:
        descs = pickle.load(f)
    return str(descs[0])


def make_scene_id(split: str, ep_idx: int, salt: str = "e16_v2_blind") -> str:
    h = hashlib.sha256(f"{salt}:{split}:{ep_idx}".encode("utf-8")).hexdigest()[:10]
    return f"sc_{h}"


def export_blind_scenes(
    items: Sequence[Dict[str, Any]],
    blind_dir: Path,
    private_key_path: Path,
) -> Dict[str, Any]:
    """Export strictly anonymized Step-0 PNGs and blind manifest (zero episode/oracle leakage).

    Each item in `items` must provide: split, ep_idx, variation, instruction, rgbs0 (4,3,H,W uint8).
    """
    blind_dir.mkdir(parents=True, exist_ok=True)
    manifest = []
    private_key = {}

    for it in items:
        sid = make_scene_id(it["split"], int(it["ep_idx"]))
        rgbs0 = it["rgbs0"]  # (4, 3, H, W) uint8
        views = {}
        for ci, cname in enumerate(CAMERAS):
            img_arr = np.transpose(rgbs0[ci], (1, 2, 0))  # (H, W, 3)
            fname = f"{sid}_v{ci}_{cname}.png"
            Image.fromarray(img_arr).save(blind_dir / fname)
            views[cname] = str((blind_dir / fname).resolve())
        manifest.append(
            {
                "scene_id": sid,
                "instruction": str(it["instruction"]),
                "views": views,
            }
        )
        private_key[sid] = {
            "split": str(it["split"]),
            "ep_idx": int(it["ep_idx"]),
            "variation": int(it["variation"]),
            "instruction": str(it["instruction"]),
        }

    # Shuffle blind manifest deterministically by scene_id hash so order leaks nothing
    manifest.sort(key=lambda x: x["scene_id"])
    (blind_dir / "blind_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    private_key_path.parent.mkdir(parents=True, exist_ok=True)
    private_key_path.write_text(json.dumps(private_key, indent=2), encoding="utf-8")
    return {"n_scenes": len(manifest), "blind_dir": str(blind_dir), "prompt_sha256": PROMPT_SHA256}


def estimate_table_z(pcds0: np.ndarray) -> float:
    """Self-calibrate table plane z from scene 3D point cloud (no hardcoded constant)."""
    z = pcds0[:, 2, :, :].reshape(-1)
    mask = np.isfinite(z) & (z > 0.65) & (z < 0.85)
    z = z[mask]
    if z.size == 0:
        return 0.7505
    hist, edges = np.histogram(z, bins=200)
    idx = int(np.argmax(hist))
    return float(0.5 * (edges[idx] + edges[idx + 1]))


def _extract_view_fg_points(
    pcd_cam: np.ndarray,
    box_0_1000: Optional[Sequence[float]],
    z_table: float,
    z_min_above: float = 0.008,
    z_max_above: float = 0.24,
) -> np.ndarray:
    """Extract workspace-gated foreground 3D points inside a 2D normalized box."""
    if box_0_1000 is None or len(box_0_1000) != 4:
        return np.zeros((0, 3), dtype=np.float32)
    ymin, xmin, ymax, xmax = [float(v) for v in box_0_1000]
    if ymax <= ymin or xmax <= xmin:
        return np.zeros((0, 3), dtype=np.float32)
    _, H, W = pcd_cam.shape
    r0 = max(0, min(H - 1, int(np.floor(ymin / 1000.0 * H))))
    r1 = max(r0 + 1, min(H, int(np.ceil(ymax / 1000.0 * H))))
    c0 = max(0, min(W - 1, int(np.floor(xmin / 1000.0 * W))))
    c1 = max(c0 + 1, min(W, int(np.ceil(xmax / 1000.0 * W))))

    crop = pcd_cam[:, r0:r1, c0:c1].reshape(3, -1).T  # (K, 3)
    ok = (
        np.isfinite(crop).all(axis=1)
        & (crop[:, 0] > -0.15)
        & (crop[:, 0] < 0.65)
        & (crop[:, 1] > -0.45)
        & (crop[:, 1] < 0.45)
        & (crop[:, 2] > z_table + z_min_above)
        & (crop[:, 2] < z_table + z_max_above)
    )
    return crop[ok].astype(np.float32)


def _multiview_consensus_points(
    view_pts_list: List[np.ndarray],
    consensus_radius: float = 0.030,
    max_per_view: int = 800,
) -> Tuple[np.ndarray, int]:
    """Keep foreground 3D points supported by >=2 camera views (natural outlier rejection)."""
    non_empty = []
    for pts in view_pts_list:
        if len(pts) > 0:
            if len(pts) > max_per_view:
                idx = np.linspace(0, len(pts) - 1, max_per_view, dtype=int)
                pts = pts[idx]
            non_empty.append(pts)
    if not non_empty:
        return np.zeros((0, 3), dtype=np.float32), 0
    if len(non_empty) == 1:
        return non_empty[0], 1

    r2 = consensus_radius * consensus_radius
    all_pts = []
    all_sup = []
    for i, pi in enumerate(non_empty):
        sup = np.ones(len(pi), dtype=np.int32)
        for j, pj in enumerate(non_empty):
            if i == j:
                continue
            # Min squared distance from each point in pi to pj
            diff = pi[:, None, :] - pj[None, :, :]
            min_d2 = np.min(np.sum(diff * diff, axis=-1), axis=1)
            sup += (min_d2 <= r2).astype(np.int32)
        all_pts.append(pi)
        all_sup.append(sup)

    pts_cat = np.concatenate(all_pts, axis=0)
    sup_cat = np.concatenate(all_sup, axis=0)
    max_sup = int(sup_cat.max())
    thresh = 2 if max_sup >= 2 else 1
    return pts_cat[sup_cat >= thresh], max_sup


def _spatial_mode_filter(pts: np.ndarray, xy_radius: float, voxel_size: float = 0.020) -> np.ndarray:
    """Keep points belonging to the densest 3D mode (rejects stray distractor/arm clips)."""
    if len(pts) <= 5:
        return pts
    vox = np.floor(pts / voxel_size).astype(np.int64)
    uniq, counts = np.unique(vox, axis=0, return_counts=True)
    best_vox = uniq[int(np.argmax(counts))]
    mode_center = (best_vox.astype(np.float32) + 0.5) * voxel_size
    # Refine mode center using points within xy_radius
    d_xy = np.linalg.norm(pts[:, :2] - mode_center[:2], axis=1)
    core = pts[d_xy <= xy_radius]
    if len(core) < 5:
        return pts
    c2 = np.median(core[:, :2], axis=0)
    d_xy2 = np.linalg.norm(pts[:, :2] - c2, axis=1)
    refined = pts[d_xy2 <= xy_radius]
    return refined if len(refined) >= 5 else core


def lift_object_box_3d(
    boxes_by_cam: Dict[str, Optional[Sequence[float]]],
    pcds0: np.ndarray,
    z_table: float,
    role: str,
) -> Dict[str, Any]:
    """Lift multi-view 2D VLM boxes into a world-frame axis-aligned 3D ROI box (R=I, t, h)."""
    assert role in ("manipuland", "target")
    z_min_above = 0.006 if role == "manipuland" else 0.012
    view_pts = [
        _extract_view_fg_points(pcds0[ci], boxes_by_cam.get(cname), z_table, z_min_above=z_min_above)
        for ci, cname in enumerate(CAMERAS)
    ]
    n_views_with_pts = sum(1 for vp in view_pts if len(vp) > 0)
    cons_pts, max_sup = _multiview_consensus_points(view_pts, consensus_radius=0.030)
    if len(cons_pts) == 0:
        return {"ok": False, "n_views": n_views_with_pts, "max_sup": 0, "n_pts": 0, "box": None}

    if role == "manipuland":
        core = _spatial_mode_filter(cons_pts, xy_radius=0.065, voxel_size=0.020)
        lo = np.percentile(core, 5, axis=0) - np.array([0.012, 0.012, 0.012], dtype=np.float32)
        hi = np.percentile(core, 95, axis=0) + np.array([0.012, 0.012, 0.012], dtype=np.float32)
        # Keep symmetric -margin below ring bottom so 32x32 bilinearly-blended ring-edge tokens
        # (z near z_table) are preserved while staying within ~10mm below table surface.
        lo[2] = min(lo[2], z_table - 0.010)
        center = 0.5 * (lo + hi)
        half = np.clip(0.5 * (hi - lo), [0.020, 0.020, 0.014], [0.055, 0.055, 0.030]).astype(np.float32)
    else:
        # Target pillar: find top surface z_top, take top 5 cm segment + margin
        core = _spatial_mode_filter(cons_pts, xy_radius=0.045, voxel_size=0.015)
        z_top = float(np.percentile(core[:, 2], 98))
        top_pts = core[core[:, 2] >= z_top - 0.055]
        if len(top_pts) < 5:
            top_pts = core
        lo_xy = np.percentile(top_pts[:, :2], 5, axis=0) - 0.012
        hi_xy = np.percentile(top_pts[:, :2], 95, axis=0) + 0.012
        c_xy = 0.5 * (lo_xy + hi_xy)
        h_xy = np.clip(0.5 * (hi_xy - lo_xy), 0.018, 0.040)
        z_lo = z_top - 0.050 - 0.010
        z_hi = z_top + 0.010
        center = np.array([c_xy[0], c_xy[1], 0.5 * (z_lo + z_hi)], dtype=np.float32)
        half = np.array([h_xy[0], h_xy[1], 0.5 * (z_hi - z_lo)], dtype=np.float32)

    R = np.eye(3, dtype=np.float32)
    return {
        "ok": True,
        "n_views": n_views_with_pts,
        "max_sup": max_sup,
        "n_pts": int(len(core)),
        "box": {
            "R": R.tolist(),
            "t": [round(float(x), 5) for x in center],
            "h": [round(float(x), 5) for x in half],
        },
    }


def box_dict_to_tuple(b: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    return (
        np.asarray(b["R"], dtype=np.float32),
        np.asarray(b["t"], dtype=np.float32),
        np.asarray(b["h"], dtype=np.float32),
    )


def in_single_box_np(pts: np.ndarray, box: Tuple[np.ndarray, np.ndarray, np.ndarray]) -> np.ndarray:
    R, t, h = box
    local = (pts - t[None, :]) @ R
    return (np.abs(local) <= h[None, :]).all(axis=1)


def downsample_pcd_32(pcds0: np.ndarray) -> np.ndarray:
    """Bilinearly downsample (4, 3, 256, 256) -> (4096, 3) matching 3DDA context XYZ."""
    import torch
    import torch.nn.functional as F

    t = torch.from_numpy(pcds0.astype(np.float32))
    p32 = F.interpolate(t, (32, 32), mode="bilinear").permute(0, 2, 3, 1).reshape(-1, 3)
    return p32.numpy()


def evaluate_grounding_scene(
    lifted_ring: Dict[str, Any],
    lifted_pillar: Dict[str, Any],
    stages: Any,
    pcds0: np.ndarray,
    oracle_crit_boxes: Sequence[Tuple[np.ndarray, np.ndarray, np.ndarray]],
    oracle_distractor_boxes: Optional[Sequence[Tuple[np.ndarray, np.ndarray, np.ndarray]]] = None,
) -> Dict[str, Any]:
    """Score VLM lifted 3D boxes strictly offline against simulator oracle boxes."""
    ora_ring, ora_pil = oracle_crit_boxes[0], oracle_crit_boxes[1]
    p32 = downsample_pcd_32(pcds0)
    m_ora_ring = in_single_box_np(p32, ora_ring)
    m_ora_pil = in_single_box_np(p32, ora_pil)
    m_ora_all = m_ora_ring | m_ora_pil

    plan_valid = (
        isinstance(stages, list)
        and len(stages) == 2
        and stages[0].get("focus_object") == "manipuland"
        and stages[1].get("focus_object") == "target"
    )

    if not lifted_ring["ok"] or not lifted_pillar["ok"]:
        return {
            "plan_valid": plan_valid,
            "lifted_ok": False,
            "pillar_id_ok": False,
            "ring_err_mm": None,
            "pillar_err_mm": None,
            "recall_all": 0.0,
            "precision_all": 0.0,
        }

    vb_ring = box_dict_to_tuple(lifted_ring["box"])
    vb_pil = box_dict_to_tuple(lifted_pillar["box"])
    ring_err_mm = float(np.linalg.norm(vb_ring[1] - ora_ring[1]) * 1000.0)
    pil_err_mm = float(np.linalg.norm(vb_pil[1] - ora_pil[1]) * 1000.0)
    pil_xy_err_mm = float(np.linalg.norm(vb_pil[1][:2] - ora_pil[1][:2]) * 1000.0)

    # Check pillar identity against distractors (if provided) and 40mm XY threshold
    closer_than_distractors = True
    if oracle_distractor_boxes:
        for db in oracle_distractor_boxes:
            d_dist = float(np.linalg.norm(vb_pil[1][:2] - db[1][:2]) * 1000.0)
            if d_dist <= pil_xy_err_mm:
                closer_than_distractors = False
    pillar_id_ok = closer_than_distractors and (pil_xy_err_mm < 40.0)

    m_vlm_ring = in_single_box_np(p32, vb_ring)
    m_vlm_pil = in_single_box_np(p32, vb_pil)
    m_vlm_all = m_vlm_ring | m_vlm_pil

    def _pr(pred, gt):
        tp = int((pred & gt).sum())
        rec = tp / max(1, int(gt.sum()))
        prec = tp / max(1, int(pred.sum()))
        return round(rec, 4), round(prec, 4), int(pred.sum()), int(gt.sum())

    rec_r, prec_r, n_vr, n_or = _pr(m_vlm_ring, m_ora_ring)
    rec_p, prec_p, n_vp, n_op = _pr(m_vlm_pil, m_ora_pil)
    rec_a, prec_a, n_va, n_oa = _pr(m_vlm_all, m_ora_all)

    vol_ratio_r = float(np.prod(vb_ring[2]) / max(1e-9, np.prod(ora_ring[2])))
    vol_ratio_p = float(np.prod(vb_pil[2]) / max(1e-9, np.prod(ora_pil[2])))

    return {
        "plan_valid": plan_valid,
        "lifted_ok": True,
        "pillar_id_ok": pillar_id_ok,
        "ring_err_mm": round(ring_err_mm, 1),
        "pillar_err_mm": round(pil_err_mm, 1),
        "pillar_xy_err_mm": round(pil_xy_err_mm, 1),
        "ring_recall": rec_r,
        "ring_precision": prec_r,
        "ring_vlm_tokens": n_vr,
        "ring_ora_tokens": n_or,
        "pillar_recall": rec_p,
        "pillar_precision": prec_p,
        "pillar_vlm_tokens": n_vp,
        "pillar_ora_tokens": n_op,
        "recall_all": rec_a,
        "precision_all": prec_a,
        "vol_ratio_ring": round(vol_ratio_r, 2),
        "vol_ratio_pillar": round(vol_ratio_p, 2),
    }


def render_grounding_overlay(
    rgbs0: np.ndarray,
    pcds0: np.ndarray,
    vlm_obj: Dict[str, Any],
    lifted_ring: Dict[str, Any],
    lifted_pillar: Dict[str, Any],
    oracle_crit_boxes: Optional[Sequence[Tuple[np.ndarray, np.ndarray, np.ndarray]]],
    title_text: str,
    out_png: Path,
) -> None:
    """Render 2x2 4-camera visual verification overlay: VLM 2D boxes + 3D lifted ROI vs Oracle."""
    canvas = Image.new("RGB", (512, 540), (18, 22, 28))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 6), title_text[:86], fill=(240, 244, 248))

    vb_ring = box_dict_to_tuple(lifted_ring["box"]) if lifted_ring.get("ok") else None
    vb_pil = box_dict_to_tuple(lifted_pillar["box"]) if lifted_pillar.get("ok") else None

    for ci, cname in enumerate(CAMERAS):
        ox = (ci % 2) * 256
        oy = 28 + (ci // 2) * 256
        img = np.transpose(rgbs0[ci], (1, 2, 0)).copy()  # (256, 256, 3)
        pcd = np.transpose(pcds0[ci], (1, 2, 0)).reshape(-1, 3)

        # Tint pixels falling inside VLM 3D boxes (green=ring, cyan=pillar_top)
        if vb_ring is not None:
            mr = in_single_box_np(pcd, vb_ring).reshape(256, 256)
            img[mr] = (0.55 * img[mr] + 0.45 * np.array([34, 197, 94])).astype(np.uint8)
        if vb_pil is not None:
            mp = in_single_box_np(pcd, vb_pil).reshape(256, 256)
            img[mp] = (0.55 * img[mp] + 0.45 * np.array([56, 189, 248])).astype(np.uint8)

        # Subtle red outline pixels for oracle critical boxes (border only via stride)
        if oracle_crit_boxes is not None:
            mo = (
                in_single_box_np(pcd, oracle_crit_boxes[0])
                | in_single_box_np(pcd, oracle_crit_boxes[1])
            ).reshape(256, 256)
            # 1px edge mask
            edge = mo & ~(
                np.roll(mo, 1, 0) & np.roll(mo, -1, 0) & np.roll(mo, 1, 1) & np.roll(mo, -1, 1)
            )
            img[edge] = np.array([239, 68, 68], dtype=np.uint8)

        canvas.paste(Image.fromarray(img), (ox, oy))
        draw.text((ox + 4, oy + 4), cname, fill=(255, 255, 255))

        # Draw raw VLM 2D boxes (green=manipuland, cyan=target)
        for role, col in (("manipuland", (34, 197, 94)), ("target", (56, 189, 248))):
            box = vlm_obj.get("objects", {}).get(role, {}).get("boxes_0_1000", {}).get(cname)
            if box is not None and len(box) == 4:
                y0, x0, y1, x1 = [int(round(v / 1000.0 * 255)) for v in box]
                draw.rectangle([ox + x0, oy + y0, ox + x1, oy + y1], outline=col, width=2)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png)
