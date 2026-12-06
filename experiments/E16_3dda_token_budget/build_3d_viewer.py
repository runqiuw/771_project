"""Build standalone, zero-CDN interactive WebGL 3D Point Cloud Distribution Viewer for E16.

Extracts 100% REAL multi-episode, multi-keyframe 3D point clouds and REAL token selections
(both Hook H1 input pool AND exact Post-FPS decoder tokens) by running the ACTUAL trained
step_10000.pth checkpoints on GPU across 7 schemes and 15 real VAL cases (5 diverse episodes
x 3 keyframe stages: Step 0 far, Step 2 close-up grasp, Step 4 precision alignment).

Output: D:/scripts/771-plan1/docs/experiments/e16_3d_pointcloud_viewer.html
"""
from __future__ import annotations

import base64
import io
import json
import pathlib
import pickle
import sys
from typing import Dict, List

import blosc
import einops
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = pathlib.Path("/mnt/d/scripts/771-plan1")
E16_DIR = ROOT / "experiments/E16_3dda_token_budget"
E15_DIR = ROOT / "experiments/E15_sam2act_local_coarsening"
DDA_DIR = ROOT / "third_party/3d_diffuser_actor"
RUNS = ROOT / "runs/E16_3dda_token_budget"
VAL_DIR = ROOT / "data/e16_insert_peg_256/val"
OUT_HTML = ROOT / "docs/experiments/e16_3d_pointcloud_viewer.html"

sys.path.insert(0, str(E16_DIR))
sys.path.insert(0, str(DDA_DIR))
sys.path.insert(0, str(E15_DIR))

import token_budget
import vlm_tracker
from run_e16 import DEFAULT_BOUNDS, DEFAULT_INSTR, load_3dda_model
from utils.common_utils import load_instructions

# 5 diverse VAL episodes (5 distinct target spoke colors: magenta, teal, green, maroon, blue)
EPISODES = [0, 1, 3, 5, 10]
STEPS = [0, 2, 4]  # Step 0: open/far, Step 2: close-up grasp, Step 4: precision align/place

STEP_LABELS = {
    0: {"short": "Step 0", "name": "Step 0 · 开局远景", "desc": "夹爪打开、腕部远景（关键物体仅占 ~25 格）"},
    2: {"short": "Step 2", "name": "Step 2 · 近景抓环", "desc": "夹爪刚闭合锁存方环、腕部拉近（关键点暴涨至 ~280 格）"},
    4: {"short": "Step 4", "name": "Step 4 · 对齐套柱", "desc": "夹爪持环悬于目标柱顶（刚性追踪环框 + 目标柱框双聚集）"},
}

COLOR_ZH = {
    "magenta": ("品红柱", "#d946ef"),
    "teal": ("青绿柱", "#14b8a6"),
    "green": ("绿色柱", "#22c55e"),
    "maroon": ("暗红柱", "#be123c"),
    "blue": ("蓝色柱", "#3b82f6"),
}

SCHEMES = [
    {
        "id": "vlm_lod_h1_1024",
        "name": "vlm_lod_h1_1024 (v3 主方法 · 25%)",
        "short": "vlm_lod_h1",
        "hook": "H1",
        "ckpt": RUNS / "ft_ckpts_v3/vlm_lod_h1_1024/step_10000.pth",
        "sr": "57.3%",
        "color": "#10b981",
        "note": "零 Oracle · Hook H1 (1024→204) · VLM 3D框必保 + 随机背景正则 + 原生 5× FPS",
    },
    {
        "id": "vlm_checker_2048",
        "name": "vlm_checker_2048 (50% VLM+棋盘格)",
        "short": "vlm_chk2048",
        "hook": "H1",
        "ckpt": RUNS / "ft_ckpts_v3_2048/vlm_checker_2048/step_10000.pth",
        "sr": "48.0%",
        "color": "#14b8a6",
        "note": "零 Oracle · Hook H1 (2048→409) · VLM 3D框必保 + 确定性棋盘格背景 + 原生 5× FPS",
    },
    {
        "id": "checker_2048",
        "name": "checker_2048 (50% 纯棋盘格)",
        "short": "checker2048",
        "hook": "H1",
        "ckpt": RUNS / "ft_ckpts_v3_2048/checker_2048/step_10000.pth",
        "sr": "52.0%",
        "color": "#84cc16",
        "note": "确定性 50% 棋盘格下采样 · Hook H1 (2048→409) · 无任务先验",
    },
    {
        "id": "lod_1024",
        "name": "lod_1024 (Oracle 真值上界)",
        "short": "oracle_lod",
        "hook": "H1",
        "ckpt": RUNS / "ft_ckpts/lod_1024/step_10000.pth",
        "sr": "58.7%",
        "color": "#3b82f6",
        "note": "仿真器真值框上界 · Hook H1 (1024→204) · 仅用于衡量 VLM 感知损耗",
    },
    {
        "id": "stride2_1024",
        "name": "stride2_1024 (v3 规则网格)",
        "short": "stride2",
        "hook": "H1",
        "ckpt": RUNS / "ft_ckpts_v3/stride2_1024/step_10000.pth",
        "sr": "33.3%",
        "color": "#f59e0b",
        "note": "确定性 16×16 步长2下采样 · Hook H1 (1024→204) · 无任务先验",
    },
    {
        "id": "uniform_1024",
        "name": "uniform_1024 (随机采样)",
        "short": "uniform",
        "hook": "H1",
        "ckpt": RUNS / "ft_ckpts/uniform_1024/step_10000.pth",
        "sr": "29.3%",
        "color": "#f43f5e",
        "note": "全局均匀随机抽样 · Hook H1 (1024→204) · 关键区丢失 75%",
    },
    {
        "id": "dense",
        "name": "dense (4× 全量参考上限)",
        "short": "dense",
        "hook": "H1",
        "ckpt": RUNS / "ft_ckpts/dense/step_10000.pth",
        "sr": "76.0%",
        "color": "#94a3b8",
        "note": "原版 3DDA 无裁剪上限 · 4096 → 819（4× Token 预算）",
    },
    {
        "id": "vlm_lod_fixed_204",
        "name": "vlm_lod_fixed_204 (v2 H2 直压)",
        "short": "v2_vlm_204",
        "hook": "H2",
        "ckpt": RUNS / "ft_ckpts_v2/vlm_lod_fixed_204/step_10000.pth",
        "sr": "50.7%",
        "color": "#06b6d4",
        "note": "v2 旁路 5× FPS · Hook H2 直出 204（32环+32柱含径向扩张+140背景FPS）",
    },
    {
        "id": "feat_fps_204",
        "name": "feat_fps_204 (v2 特征 FPS)",
        "short": "v2_fps_204",
        "hook": "H2",
        "ckpt": RUNS / "ft_ckpts_v2/feat_fps_204/step_10000.pth",
        "sr": "49.3%",
        "color": "#a855f7",
        "note": "v2 旁路 5× FPS · Hook H2 全图特征空间 FPS 直出 204",
    },
]


def pack_bits_b64(mask_bool: np.ndarray) -> str:
    """Pack length-4096 boolean array into 512 bytes (LSB-first per byte) -> base64."""
    assert mask_bool.shape == (4096,), f"Unexpected mask shape {mask_bool.shape}"
    packed = np.packbits(mask_bool.astype(np.uint8), bitorder="little")
    return base64.b64encode(packed.tobytes()).decode("ascii")


def idx_to_mask(indices: np.ndarray) -> np.ndarray:
    m = np.zeros(4096, dtype=bool)
    m[indices] = True
    return m


def box_to_json(box) -> dict:
    R, t, h = box
    return {
        "R": [round(float(x), 5) for x in np.asarray(R, dtype=np.float64).reshape(-1)],
        "t": [round(float(x), 5) for x in np.asarray(t, dtype=np.float64).reshape(-1)],
        "h": [round(float(x), 5) for x in np.asarray(h, dtype=np.float64).reshape(-1)],
    }


def make_quad_thumb_b64(rgbs_4x3x256x256: np.ndarray) -> str:
    """Compact 256x256 2x2 quad JPEG thumbnail for visual camera orientation reference."""
    quad = Image.new("RGB", (256, 256))
    coords = [(0, 0), (128, 0), (0, 128), (128, 128)]
    for ci, (ox, oy) in enumerate(coords):
        arr = np.transpose(rgbs_4x3x256x256[ci], (1, 2, 0))
        im = Image.fromarray(arr).resize((128, 128), Image.BILINEAR)
        quad.paste(im, (ox, oy))
    buf = io.BytesIO()
    quad.save(buf, format="JPEG", quality=80, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


@torch.no_grad()
def run_scheme_on_cases(scheme: dict, cases_raw: List[dict], instrs: dict, device: str) -> List[dict]:
    """Load real trained step_10000.pth and capture exact H1 & Post-FPS 4096-space indices."""
    cond = scheme["id"]
    ckpt_path = str(scheme["ckpt"])
    print(f"[EXTRACT] Loading {cond} from {ckpt_path} ...", flush=True)
    model = load_3dda_model(ckpt_path, DEFAULT_BOUNDS, device=device)
    model.eval()

    results = []
    for case in cases_raw:
        rgb_01 = case["rgb_01"].to(device)
        pcd_world = case["pcd_world"].to(device)
        pcd_norm = torch.permute(
            model.normalize_pos(torch.permute(pcd_world, [0, 1, 3, 4, 2])),
            [0, 1, 4, 2, 3],
        )
        ins_t = instrs["insert_onto_square_peg"][case["variation"]][0].to(device)
        if ins_t.ndim == 2:
            ins_t = ins_t.unsqueeze(0)

        # 1. Exact CLIP RN50 + FPN forward with this checkpoint's trained FPN weights
        rgb_pyr, pcd_pyr = model.encoder.encode_images(rgb_01, pcd_norm)
        cf_full = einops.rearrange(rgb_pyr[0], "b ncam c h w -> b (ncam h w) c")  # (1, 4096, C)
        ctx_full = pcd_pyr[0]  # (1, 4096, 3)
        cw_full = model.unnormalize_pos(ctx_full)  # (1, 4096, 3)

        vr_box = [case["vlm_ring"]]
        vp_box = [case["vlm_pillar"]]
        gt_boxes = case["crit_boxes"]
        seed = 0

        if scheme["hook"] == "H2":
            # E16 v2 Hook H2: VL-Attn on all 4096 FIRST, then select exact 204 tokens (bypass FPS)
            ins_f, _ = model.encoder.encode_instruction(ins_t)
            cf_vl = model.encoder.vision_language_attention(cf_full, ins_f)
            idx_h2, _ = token_budget.select_v2_token_indices(
                context_feats=cf_vl,
                context_world=cw_full,
                cond=cond,
                vlm_ring_boxes=vr_box if token_budget.needs_vlm_cond(cond) else None,
                vlm_pillar_boxes=vp_box if token_budget.needs_vlm_cond(cond) else None,
                stage_flags=[case["stage_flag"]],
            )
            idx_h2_np = idx_h2[0].detach().cpu().numpy()
            idx_h1_np = idx_h2_np
            idx_fps_np = idx_h2_np
        else:
            # Hook H1 selection (exact index mapping back to 0..4095)
            if cond == "dense":
                idx_h1 = torch.arange(4096, device=device, dtype=torch.long)
            elif cond == "stride2_1024":
                ys = torch.arange(0, 32, 2, device=device, dtype=torch.long)
                xs = torch.arange(0, 32, 2, device=device, dtype=torch.long)
                gy, gx = torch.meshgrid(ys, xs, indexing="ij")
                cam_ids = torch.arange(4, device=device, dtype=torch.long)[:, None, None]
                idx_h1 = (cam_ids * 1024 + gy[None, :, :] * 32 + gx[None, :, :]).reshape(-1)
            elif cond == "checker_2048":
                yy, xx = torch.meshgrid(
                    torch.arange(32, device=device, dtype=torch.long),
                    torch.arange(32, device=device, dtype=torch.long),
                    indexing="ij",
                )
                ys, xs = torch.nonzero(((yy + xx) % 2) == 0, as_tuple=True)
                cam_ids = torch.arange(4, device=device, dtype=torch.long)[:, None]
                idx_h1 = (cam_ids * 1024 + ys[None, :] * 32 + xs[None, :]).reshape(-1)
            elif cond == "vlm_checker_2048":
                yy, xx = torch.meshgrid(
                    torch.arange(32, device=device, dtype=torch.long),
                    torch.arange(32, device=device, dtype=torch.long),
                    indexing="ij",
                )
                ys, xs = torch.nonzero(((yy + xx) % 2) == 0, as_tuple=True)
                cam_ids = torch.arange(4, device=device, dtype=torch.long)[:, None]
                chk_idx = (cam_ids * 1024 + ys[None, :] * 32 + xs[None, :]).reshape(-1)
                chk_mask = torch.zeros(4096, dtype=torch.bool, device=device)
                chk_mask[chk_idx] = True
                w32 = cw_full[0].detach().float()
                mr = token_budget.in_boxes(w32, vr_box)
                mp = token_budget.in_boxes(w32, vp_box) & (~mr)
                mv = mr | mp
                def _det_sub(pool, k):
                    if k <= 0: return pool[:0]
                    if pool.numel() <= k: return pool
                    pos = torch.linspace(0, pool.numel() - 1, steps=k, device=device).round().long()
                    return pool[pos]
                fg_pool = torch.nonzero(mv, as_tuple=False).squeeze(-1)
                fg_sel = _det_sub(fg_pool, min(int(fg_pool.numel()), 1024))
                need = 2048 - int(fg_sel.numel())
                bg_chk = torch.nonzero((~mv) & chk_mask, as_tuple=False).squeeze(-1)
                if bg_chk.numel() >= need:
                    bg_sel = _det_sub(bg_chk, need)
                else:
                    rem = torch.nonzero((~mv) & (~chk_mask), as_tuple=False).squeeze(-1)
                    bg_sel = torch.cat([bg_chk, _det_sub(rem, need - int(bg_chk.numel()))], dim=0)
                idx_h1 = torch.sort(torch.cat([fg_sel, bg_sel], dim=0)).values
            elif cond == "vlm_lod_h1_1024":
                w32 = cw_full[0].detach().float()
                gen = torch.Generator(device=device)
                gen.manual_seed(seed)
                mr = token_budget.in_boxes(w32, vr_box)
                mp = token_budget.in_boxes(w32, vp_box) & (~mr)
                mv = mr | mp
                fg_pool = torch.nonzero(mv, as_tuple=False).squeeze(-1)
                bg_pool = torch.nonzero(~mv, as_tuple=False).squeeze(-1)
                k_fg = min(int(fg_pool.numel()), 512)
                fg_sel = token_budget._rand_choice(fg_pool, k_fg, gen)
                bg_sel = token_budget._rand_choice(bg_pool, 1024 - int(fg_sel.numel()), gen)
                idx_h1 = torch.sort(torch.cat([fg_sel, bg_sel], dim=0)).values
            elif cond in ("lod_1024", "uniform_1024"):
                idx_b, _ = token_budget.select_token_indices(
                    context_world=cw_full,
                    cond=cond,
                    crit_boxes=gt_boxes if cond == "lod_1024" else [],
                    ctrl_boxes=[],
                    crit_cap=0.5,
                    seed=seed,
                )
                idx_h1 = idx_b[0]
            else:
                raise ValueError(cond)

            # Gather kept features -> VL-Attn -> Exact stock 5x feature-space FPS
            idx_b1 = idx_h1.unsqueeze(0)
            cf_h1 = torch.gather(cf_full, 1, idx_b1.unsqueeze(-1).expand(-1, -1, cf_full.shape[-1]))
            ins_f, _ = model.encoder.encode_instruction(ins_t)
            cf_vl = model.encoder.vision_language_attention(cf_h1, ins_f)
            n_fps = max(int(idx_h1.numel()) // model.encoder.fps_subsampling_factor, 1)
            fps_local = token_budget.gpu_farthest_point_sampler(cf_vl.to(torch.float64), n_fps, start_idx=0)[0]
            idx_fps = torch.sort(idx_h1[fps_local]).values
            idx_h1_np = idx_h1.detach().cpu().numpy()
            idx_fps_np = idx_fps.detach().cpu().numpy()

        m_h1 = idx_to_mask(idx_h1_np)
        m_fps = idx_to_mask(idx_fps_np)
        m_gt = case["gt_mask"]
        m_vr = case["vlm_ring_mask"]
        m_vp = case["vlm_pil_mask"]

        def _stats(m: np.ndarray) -> dict:
            n_tot = int(m.sum())
            n_gt = int((m & m_gt).sum())
            n_vr = int((m & m_vr).sum())
            n_vp = int((m & m_vp).sum())
            return {
                "n": n_tot,
                "gt_hit": n_gt,
                "vlm_ring": n_vr,
                "vlm_pil": n_vp,
                "bg": n_tot - n_vr - n_vp,
            }

        results.append({
            "h1_b64": pack_bits_b64(m_h1),
            "fps_b64": pack_bits_b64(m_fps),
            "h1_stats": _stats(m_h1),
            "fps_stats": _stats(m_fps),
        })

    del model
    torch.cuda.empty_cache()
    return results


def main():
    if "--html-only" in sys.argv and OUT_HTML.exists():
        old_txt = OUT_HTML.read_text(encoding="utf-8")
        marker = "const DATA = "
        i0 = old_txt.index(marker) + len(marker)
        i1 = old_txt.index(";\n", i0)
        payload_json = old_txt[i0:i1]
        html = HTML_TEMPLATE.replace("__DATA_JSON__", payload_json)
        OUT_HTML.write_text(html, encoding="utf-8")
        print(f"[OK] Rebuilt HTML-only {OUT_HTML} ({len(html)/1024:.1f} KB)", flush=True)
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[3D-VIEWER] Device: {device}", flush=True)
    vc, _ = vlm_tracker.load_vlm_cache(E16_DIR / "vlm_grounding_cache.json")
    instrs = load_instructions(pathlib.Path(DEFAULT_INSTR))

    cases_raw = []
    cases_payload = []

    for ep in EPISODES:
        d = pickle.loads(blosc.decompress((VAL_DIR / f"ep{ep:03d}.dat").read_bytes()))
        var = int(d["variation"])
        vr0, vp0, entry = vlm_tracker.get_vlm_scene_boxes(vc, "val", ep, expected_variation=var)
        tracked = vlm_tracker.track_vlm_episode(vr0, vp0, d["curr_grippers"])
        instr_text = entry["instruction"]
        col_key = next((k for k in COLOR_ZH if k in instr_text.lower()), "blue")
        col_zh, col_hex = COLOR_ZH[col_key]

        for step in STEPS:
            rgbs_t = d["rgbs"][step]  # (4, 3, 256, 256) uint8
            pcds_t = torch.from_numpy(d["pcds"][step]).float()  # (4, 3, 256, 256)
            rgb_t = torch.from_numpy(rgbs_t).float()

            pcd32 = F.interpolate(pcds_t, size=(32, 32), mode="bilinear", align_corners=False)
            rgb32 = F.interpolate(rgb_t, size=(32, 32), mode="bilinear", align_corners=False)

            xyz = pcd32.permute(0, 2, 3, 1).reshape(4096, 3).numpy()
            rgb = np.clip(np.round(rgb32.permute(0, 2, 3, 1).reshape(4096, 3).numpy()), 0, 255).astype(np.uint8)

            # Quantize world XYZ to int16 at 0.25 mm resolution (scale=4000, range ±8.19m)
            xyz_clamped = np.clip(xyz, -8.0, 8.0)
            xyz_q = np.round(xyz_clamped * 4000.0).astype("<i2")  # little-endian int16

            cw_t = torch.from_numpy(xyz).float()
            vr_t = tracked[step]["ring_box"]
            vp_t = tracked[step]["pillar_box"]
            gt_boxes = d["crit_boxes"][step]

            gt_mask = token_budget.in_boxes(cw_t, gt_boxes).numpy()
            vr_mask = token_budget.in_boxes(cw_t, [vr_t]).numpy()
            vp_mask = (token_budget.in_boxes(cw_t, [vp_t]).numpy()) & (~vr_mask)

            grip = np.asarray(d["curr_grippers"][step], dtype=np.float64).reshape(8)
            cid = f"ep{ep:02d}_t{step}"

            cases_raw.append({
                "id": cid,
                "ep": ep,
                "step": step,
                "variation": var,
                "rgb_01": (rgb_t.unsqueeze(0) / 255.0),
                "pcd_world": pcds_t.unsqueeze(0),
                "vlm_ring": vr_t,
                "vlm_pillar": vp_t,
                "crit_boxes": gt_boxes,
                "stage_flag": int(tracked[step]["stage_flag"]),
                "gt_mask": gt_mask,
                "vlm_ring_mask": vr_mask,
                "vlm_pil_mask": vp_mask,
            })

            cases_payload.append({
                "id": cid,
                "ep": ep,
                "step": step,
                "variation": var,
                "instruction": instr_text,
                "color_zh": col_zh,
                "color_hex": col_hex,
                "held": bool(tracked[step]["held"]),
                "stage_flag": int(tracked[step]["stage_flag"]),
                "total_gt": int(gt_mask.sum()),
                "total_vlm_ring": int(vr_mask.sum()),
                "total_vlm_pil": int(vp_mask.sum()),
                "xyz_b64": base64.b64encode(xyz_q.tobytes()).decode("ascii"),
                "rgb_b64": base64.b64encode(rgb.tobytes()).decode("ascii"),
                "gt_b64": pack_bits_b64(gt_mask),
                "vr_b64": pack_bits_b64(vr_mask),
                "vp_b64": pack_bits_b64(vp_mask),
                "vlm_ring_box": box_to_json(vr_t),
                "vlm_pil_box": box_to_json(vp_t),
                "gt_boxes": [box_to_json(b) for b in gt_boxes],
                "gripper": [round(float(x), 5) for x in grip.tolist()],
                "thumb_b64": make_quad_thumb_b64(rgbs_t),
                "schemes": {},
            })

    for sc in SCHEMES:
        per_case = run_scheme_on_cases(sc, cases_raw, instrs, device)
        for ci, res in enumerate(per_case):
            cases_payload[ci]["schemes"][sc["id"]] = res

    # Print quick sanity summary across the 3 stages
    print("\n[SUMMARY] Mean GT critical survival across 5 VAL episodes:", flush=True)
    for st in STEPS:
        st_cases = [c for c in cases_payload if c["step"] == st]
        gt_m = np.mean([c["total_gt"] for c in st_cases])
        print(f"  Step {st} (GT raw mean = {gt_m:.1f}):", flush=True)
        for sc in SCHEMES:
            sid = sc["id"]
            h1_m = np.mean([c["schemes"][sid]["h1_stats"]["gt_hit"] for c in st_cases])
            fps_m = np.mean([c["schemes"][sid]["fps_stats"]["gt_hit"] for c in st_cases])
            fps_n = np.mean([c["schemes"][sid]["fps_stats"]["n"] for c in st_cases])
            print(f"    {sid:18s}: H1={h1_m:5.1f}/{gt_m:5.1f} | Post-FPS={fps_m:5.1f}/{fps_n:5.1f} ({100*fps_m/fps_n:4.1f}% of cloud)", flush=True)

    payload = {
        "episodes": [
            {
                "ep": ep,
                "label": f"ep{ep:02d}",
                "instruction": next(c["instruction"] for c in cases_payload if c["ep"] == ep),
                "color_zh": next(c["color_zh"] for c in cases_payload if c["ep"] == ep),
                "color_hex": next(c["color_hex"] for c in cases_payload if c["ep"] == ep),
            }
            for ep in EPISODES
        ],
        "steps": [
            {"step": s, **STEP_LABELS[s]} for s in STEPS
        ],
        "schemes": [
            {k: v for k, v in sc.items() if k != "ckpt"} for sc in SCHEMES
        ],
        "cases": cases_payload,
    }

    payload_json = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
    html = HTML_TEMPLATE.replace("__DATA_JSON__", payload_json)
    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    OUT_HTML.write_text(html, encoding="utf-8")
    print(f"\n[OK] Built {OUT_HTML} ({len(html)/1024:.1f} KB)", flush=True)


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>E16 · 3D 真实点云分布交互查看器</title>
  <style>
    :root {
      --bg: #f8fafc;
      --card: #ffffff;
      --fg: #0f172a;
      --muted: #475569;
      --subtle: #64748b;
      --border: #e2e8f0;
      --surface: #f1f5f9;
      --primary: #0f172a;
      --canvas-bg: #0b1120;
      --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", Inter, system-ui, sans-serif;
      --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      background: var(--bg);
      color: var(--fg);
      font-family: var(--sans);
      font-size: 13.5px;
      line-height: 1.5;
      -webkit-font-smoothing: antialiased;
    }
    .wrap { max-width: 1340px; margin: 0 auto; padding: 14px 18px 34px; }
    .mono { font-family: var(--mono); font-variant-numeric: tabular-nums; }
    .muted { color: var(--muted); }
    .subtle { color: var(--subtle); }
    code {
      font-family: var(--mono); font-size: 0.88em;
      background: var(--surface); padding: 1px 5px; border-radius: 4px;
    }

    /* Header */
    header {
      display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
      gap: 10px 16px; padding-bottom: 10px; margin-bottom: 12px;
      border-bottom: 1px solid var(--border);
    }
    h1 { margin: 0; font-size: 17px; font-weight: 700; letter-spacing: -0.01em; }
    .sub { margin: 2px 0 0; font-size: 12px; color: var(--subtle); }
    .badge {
      display: inline-flex; align-items: center; gap: 4px;
      font-size: 11px; font-weight: 600; padding: 2px 8px; border-radius: 999px;
      background: var(--surface); color: var(--muted); font-family: var(--mono);
    }
    .badge-ok { background: #dcfce7; color: #166534; }
    .badge-warn { background: #fef3c7; color: #92400e; }
    .badge-cyan { background: #cffafe; color: #155e75; }

    /* Pills & Segmented controls */
    .seg {
      display: inline-flex; gap: 3px; padding: 3px;
      background: var(--card); border: 1px solid var(--border); border-radius: 9px;
    }
    .seg button {
      border: 0; background: transparent; color: var(--muted);
      padding: 5px 11px; border-radius: 6px; font-size: 12px; font-weight: 600;
      cursor: pointer; white-space: nowrap; transition: all 120ms ease;
    }
    .seg button:hover { background: var(--surface); color: var(--fg); }
    .seg button[data-active="true"] { background: var(--primary); color: #fff; }

    .pills { display: flex; flex-wrap: wrap; gap: 5px; align-items: center; }
    .pill {
      border: 1px solid var(--border); background: var(--card); color: var(--muted);
      padding: 4px 10px; border-radius: 7px; font-size: 12px; font-weight: 500;
      cursor: pointer; transition: all 120ms ease; display: inline-flex; align-items: center; gap: 5px;
    }
    .pill:hover { background: var(--surface); color: var(--fg); }
    .pill[data-active="true"] { background: var(--primary); color: #fff; border-color: var(--primary); }

    .card {
      background: var(--card); border: 1px solid var(--border);
      border-radius: 11px; padding: 12px 14px;
    }
    .stack { display: flex; flex-direction: column; gap: 12px; }
    .dot { display: inline-block; width: 8px; height: 8px; border-radius: 50%; flex-shrink: 0; }

    /* Case selector bar */
    .case-bar {
      display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
      gap: 10px 14px;
    }
    .case-group { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
    .grp-lbl { font-size: 11.5px; font-weight: 700; color: var(--subtle); text-transform: uppercase; letter-spacing: 0.03em; }

    /* Viewports */
    .vp-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px; }
    .vp-grid.single { grid-template-columns: 1fr; }
    @media (max-width: 920px) { .vp-grid { grid-template-columns: 1fr; } }

    .vp-card {
      background: var(--canvas-bg);
      border: 1px solid #1e293b;
      border-radius: 12px;
      overflow: hidden;
      display: flex;
      flex-direction: column;
      position: relative;
    }
    .vp-top {
      display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
      gap: 8px; padding: 9px 12px;
      background: #0f172a; border-bottom: 1px solid #1e293b; color: #f8fafc;
    }
    .vp-top select {
      background: #1e293b; color: #f8fafc; border: 1px solid #334155;
      border-radius: 7px; padding: 4px 9px; font-family: var(--mono); font-size: 12px;
      font-weight: 600; cursor: pointer;
    }
    .vp-metrics { display: flex; flex-wrap: wrap; gap: 6px; font-size: 11.5px; font-family: var(--mono); }
    .vp-chip {
      background: #1e293b; color: #cbd5e1; padding: 2px 7px; border-radius: 6px;
      border: 1px solid #334155;
    }
    .vp-chip strong { color: #f8fafc; }
    .vp-chip.good { background: rgba(16, 185, 129, 0.16); border-color: rgba(16, 185, 129, 0.45); color: #6ee7b7; }
    .vp-chip.good strong { color: #a7f3d0; }

    .vp-stage {
      position: relative;
      width: 100%;
      height: 460px;
      cursor: grab;
      user-select: none;
      touch-action: none;
    }
    .vp-stage:active { cursor: grabbing; }
    .vp-grid.single .vp-stage { height: 540px; }
    .vp-stage canvas { width: 100%; height: 100%; display: block; }
    .vp-labels {
      position: absolute; inset: 0; pointer-events: none; overflow: hidden;
    }
    .tag3d {
      position: absolute;
      transform: translate(-50%, -135%);
      font-size: 11px; font-weight: 700; font-family: var(--mono);
      padding: 1px 6px; border-radius: 4px; white-space: nowrap;
      box-shadow: 0 1px 4px rgba(0,0,0,0.45);
    }
    .tag-ring { background: rgba(6, 182, 212, 0.9); color: #083344; }
    .tag-pil  { background: rgba(245, 158, 11, 0.92); color: #451a03; }
    .tag-grip { background: rgba(217, 70, 239, 0.9); color: #fff; }
    .vp-foot {
      display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
      gap: 6px 12px; padding: 6px 12px;
      background: #0f172a; border-top: 1px solid #1e293b;
      font-size: 11px; color: #94a3b8;
    }
    .vp-thumb {
      position: absolute; right: 10px; top: 10px;
      width: 118px; border-radius: 7px; overflow: hidden;
      border: 1px solid #334155; background: #0f172a;
      box-shadow: 0 4px 14px rgba(0,0,0,0.45);
      pointer-events: auto;
    }
    .vp-thumb img { width: 100%; display: block; }
    .vp-thumb .cap {
      font-size: 10px; color: #cbd5e1; text-align: center; padding: 2px 4px;
      font-family: var(--mono); background: #0f172a;
    }

    /* Controls bar */
    .ctrl-bar {
      display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
      gap: 10px 16px;
    }
    .ctrl-row { display: flex; flex-wrap: wrap; align-items: center; gap: 10px 14px; }
    label.chk {
      display: inline-flex; align-items: center; gap: 5px;
      font-size: 12px; color: var(--muted); cursor: pointer; user-select: none;
    }
    label.slider {
      display: inline-flex; align-items: center; gap: 6px;
      font-size: 12px; color: var(--muted);
    }
    label.slider input[type="range"] { width: 82px; accent-color: var(--primary); }

    /* Callout */
    .callout {
      background: #ecfdf5; border: 1px solid #a7f3d0; color: #065f46;
      border-radius: 9px; padding: 9px 13px; font-size: 12.5px;
    }
    .callout strong { color: #064e3b; }

    /* Table */
    .tbl-wrap { overflow-x: auto; }
    table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
    th {
      text-align: left; padding: 7px 8px; color: var(--subtle);
      font-weight: 600; border-bottom: 1px solid var(--border); white-space: nowrap;
    }
    td { padding: 7px 8px; border-bottom: 1px solid #f1f5f9; vertical-align: middle; }
    tr:last-child td { border-bottom: 0; }
    tr.hl-left { background: #ecfdf5; }
    tr.hl-right { background: #fffbeb; }
    .num { text-align: right; font-family: var(--mono); font-variant-numeric: tabular-nums; white-space: nowrap; }
    .mini-btn {
      border: 1px solid var(--border); background: var(--card); color: var(--muted);
      border-radius: 5px; padding: 2px 7px; font-size: 11px; font-weight: 600; cursor: pointer;
    }
    .mini-btn:hover { background: var(--primary); color: #fff; border-color: var(--primary); }
    .bar-bg {
      display: inline-block; width: 64px; height: 7px; background: #e2e8f0;
      border-radius: 4px; overflow: hidden; vertical-align: middle; margin-left: 6px;
    }
    .bar-fg { display: block; height: 100%; border-radius: 4px; }
    .legend-bar {
      display: flex; flex-wrap: wrap; gap: 12px; font-size: 12px; color: var(--muted); align-items: center;
    }
  </style>
</head>
<body>
  <div class="wrap stack">
    <header>
      <div>
        <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
          <h1>E16 · 3D 真实点云分布交互查看器</h1>
          <span class="badge badge-ok">15 个真实多阶段 Case · 9 种方案</span>
          <span class="badge">真实 step_10000.pth 编码器输出（含 25% / 50% / 100% 三档）</span>
        </div>
        <p class="sub">
          可拖拽旋转 / 滚轮缩放 / 同步双屏对比 · 直接核验 Hook H1（1024 输入池）与 Post-FPS（204 解码器真实输入）的 3D 空间密度差异
        </p>
      </div>
      <div style="display:flex;flex-wrap:wrap;gap:8px;align-items:center;">
        <div class="seg" id="stage-seg">
          <button data-stage="fps" data-active="true">Post-FPS 解码器 (204点)</button>
          <button data-stage="h1" data-active="false">Hook H1 入口 (1024点)</button>
        </div>
        <div class="seg" id="layout-seg">
          <button data-layout="dual" data-active="true">左右同步双 3D</button>
          <button data-layout="single" data-active="false">单屏大视图</button>
        </div>
      </div>
    </header>

    <!-- Case Selector: 5 Episodes x 3 Keyframe Stages = 15 Real Cases -->
    <div class="card case-bar">
      <div class="case-group">
        <span class="grp-lbl">场景 (5 组)</span>
        <div class="pills" id="ep-pills"></div>
      </div>
      <div class="case-group">
        <span class="grp-lbl">关键帧阶段 (3 步)</span>
        <div class="pills" id="step-pills"></div>
        <button class="pill" id="btn-prev" title="上一个 Case">◀</button>
        <button class="pill" id="btn-next" title="下一个 Case">▶</button>
      </div>
    </div>

    <!-- Active Case Context Strip -->
    <div class="callout" id="case-insight"></div>

    <!-- Dual / Single Synchronized WebGL 3D Viewports -->
    <div class="vp-grid" id="vp-grid">
      <div class="vp-card" id="vp-card-L">
        <div class="vp-top">
          <div style="display:flex;align-items:center;gap:7px;">
            <span class="badge badge-ok">左屏 A</span>
            <select id="sel-left"></select>
          </div>
          <div class="vp-metrics" id="metrics-L"></div>
        </div>
        <div class="vp-stage" id="stage-L">
          <canvas id="gl-L"></canvas>
          <div class="vp-labels" id="labels-L"></div>
          <div class="vp-thumb" id="thumb-box">
            <img id="thumb-img" alt="4-cam RGB" />
            <div class="cap" id="thumb-cap">4 视角参考</div>
          </div>
        </div>
        <div class="vp-foot">
          <span id="note-L"></span>
          <span class="mono" style="color:#64748b;">左键旋转 · 滚轮缩放 · 右键/Shift平移</span>
        </div>
      </div>

      <div class="vp-card" id="vp-card-R">
        <div class="vp-top">
          <div style="display:flex;align-items:center;gap:7px;">
            <span class="badge badge-warn">右屏 B（同步视角）</span>
            <select id="sel-right"></select>
          </div>
          <div class="vp-metrics" id="metrics-R"></div>
        </div>
        <div class="vp-stage" id="stage-R">
          <canvas id="gl-R"></canvas>
          <div class="vp-labels" id="labels-R"></div>
        </div>
        <div class="vp-foot">
          <span id="note-R"></span>
          <span class="mono" style="color:#64748b;">双击画布重置视角</span>
        </div>
      </div>
    </div>

    <!-- Camera Presets & Rendering Controls -->
    <div class="card stack" style="gap:10px;">
      <div class="ctrl-bar">
        <div class="ctrl-row">
          <span class="grp-lbl">视角预设</span>
          <div class="pills" id="cam-presets">
            <button class="pill" data-cam="overview" data-active="true">工作区全景</button>
            <button class="pill" data-cam="focus_both" data-active="false">🔍 聚焦方环+目标柱</button>
            <button class="pill" data-cam="focus_ring" data-active="false">🔍 聚焦方环</button>
            <button class="pill" data-cam="focus_pil" data-active="false">🔍 聚焦目标柱</button>
            <button class="pill" data-cam="top" data-active="false">正顶视</button>
            <button class="pill" data-cam="side" data-active="false">正侧视</button>
          </div>
        </div>
        <div class="ctrl-row">
          <span class="grp-lbl">着色模式</span>
          <div class="pills" id="color-modes">
            <button class="pill" data-cm="semantic" data-active="true">语义高亮（环/柱亮 + 背景淡）</button>
            <button class="pill" data-cm="rgb" data-active="false">真实 RGB 原色（等大小）</button>
            <button class="pill" data-cm="gt" data-active="false">真值关键区命中</button>
          </div>
        </div>
      </div>

      <div class="ctrl-bar" style="padding-top:8px;border-top:1px solid var(--border);">
        <div class="ctrl-row">
          <label class="slider">点大小 <input type="range" id="rng-size" min="3" max="12" step="0.5" value="6.5" /><span class="mono" id="val-size">6.5</span></label>
          <label class="slider">背景透明度 <input type="range" id="rng-bg" min="0.06" max="1.0" step="0.02" value="0.34" /><span class="mono" id="val-bg">34%</span></label>
          <label class="chk"><input type="checkbox" id="chk-vlm-box" checked /> VLM 3D 框</label>
          <label class="chk"><input type="checkbox" id="chk-gt-box" /> 真值 3D 框</label>
          <label class="chk"><input type="checkbox" id="chk-grip" checked /> 夹爪位姿</label>
          <label class="chk"><input type="checkbox" id="chk-labels" checked /> 3D 标签</label>
          <label class="chk"><input type="checkbox" id="chk-grid" checked /> 桌面网格</label>
          <label class="chk"><input type="checkbox" id="chk-crop" checked /> 裁剪远景墙面</label>
          <label class="chk"><input type="checkbox" id="chk-thumb" checked /> 4 视角缩略图</label>
        </div>
        <div class="legend-bar">
          <span><span class="dot" style="background:#22d3ee;"></span>VLM 方环点/框</span>
          <span><span class="dot" style="background:#f59e0b;"></span>VLM 目标柱点/框</span>
          <span><span class="dot" style="background:#10b981;"></span>真值关键区</span>
          <span><span class="dot" style="background:#d946ef;"></span>机械臂夹爪</span>
        </div>
      </div>
    </div>

    <!-- All 7 Schemes Quantitative Comparison Table (Current Case + 5-Episode Mean) -->
    <div class="card">
      <div style="display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:8px;margin-bottom:8px;">
        <h2 style="margin:0;font-size:14.5px;" id="tbl-title">全部 9 种方案量化对比</h2>
        <span class="badge mono" id="tbl-sub"></span>
      </div>
      <div class="tbl-wrap" id="cmp-table-wrap"></div>
    </div>
  </div>

  <script>
    const DATA = __DATA_JSON__;

    // ---------------- DECODE BINARY BUFFERS LAZILY ----------------
    function b64ToBytes(b64) {
      const bin = atob(b64);
      const out = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
      return out;
    }
    function unpackMask(b64) {
      const bytes = b64ToBytes(b64);
      const out = new Uint8Array(4096);
      for (let i = 0; i < 4096; i++) out[i] = (bytes[i >> 3] >> (i & 7)) & 1;
      return out;
    }

    const DECODED = {};
    function getDecodedCase(cid) {
      if (DECODED[cid]) return DECODED[cid];
      const raw = DATA.cases.find(c => c.id === cid);
      const xyzBytes = b64ToBytes(raw.xyz_b64);
      const dv = new DataView(xyzBytes.buffer, xyzBytes.byteOffset, xyzBytes.byteLength);
      const xyz = new Float32Array(4096 * 3);
      for (let i = 0; i < 4096 * 3; i++) xyz[i] = dv.getInt16(i * 2, true) / 4000.0;
      const rgbU8 = b64ToBytes(raw.rgb_b64);
      const rgb = new Float32Array(4096 * 3);
      for (let i = 0; i < 4096 * 3; i++) rgb[i] = rgbU8[i] / 255.0;

      const gt = unpackMask(raw.gt_b64);
      const vr = unpackMask(raw.vr_b64);
      const vp = unpackMask(raw.vp_b64);

      // Workspace crop mask (keeps table, robot, all 3 pegs, square ring; hides far 2m wall pixels)
      const inWs = new Uint8Array(4096);
      for (let i = 0; i < 4096; i++) {
        const x = xyz[i * 3], y = xyz[i * 3 + 1], z = xyz[i * 3 + 2];
        inWs[i] = (x >= -0.35 && x <= 0.85 && y >= -0.60 && y <= 0.60 && z >= 0.70 && z <= 1.50) ? 1 : 0;
      }

      const schemes = {};
      for (const [sid, sObj] of Object.entries(raw.schemes)) {
        schemes[sid] = {
          h1: unpackMask(sObj.h1_b64),
          fps: unpackMask(sObj.fps_b64),
          h1_stats: sObj.h1_stats,
          fps_stats: sObj.fps_stats,
        };
      }
      DECODED[cid] = { raw, xyz, rgb, gt, vr, vp, inWs, schemes };
      return DECODED[cid];
    }

    // ---------------- STATE ----------------
    const st = {
      ep: 3,               // default: ep03 (green spoke)
      step: 4,             // default: Step 4 (precision alignment — both ring & pillar crystal clear!)
      stage: "fps",        // "fps" (204 decoder) | "h1" (1024 input)
      layout: "dual",      // "dual" | "single"
      left: "vlm_lod_h1_1024",
      right: "stride2_1024",
      colorMode: "semantic", // "semantic" | "rgb" | "gt"
      ptSize: 6.5,
      bgAlpha: 0.34,
      showVlmBox: true,
      showGtBox: false,
      showGrip: true,
      showLabels: true,
      showGrid: true,
      cropWs: true,
      showThumb: true,
      camPreset: "overview",
    };

    const cam = {
      theta: -0.78,  // azimuth (rad)
      phi: 0.62,     // elevation above XY plane (rad)
      dist: 0.92,
      target: [0.24, 0.0, 0.84],
    };

    function activeCaseId() { return `ep${String(st.ep).padStart(2, "0")}_t${st.step}`; }

    // ---------------- MINIMAL 3D MATRIX MATH ----------------
    function sub3(a, b) { return [a[0]-b[0], a[1]-b[1], a[2]-b[2]]; }
    function cross3(a, b) { return [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]]; }
    function dot3(a, b) { return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]; }
    function norm3(a) { const l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0]/l, a[1]/l, a[2]/l]; }

    function mulMat4(a, b) {
      const out = new Float32Array(16);
      for (let c = 0; c < 4; c++) {
        for (let r = 0; r < 4; r++) {
          out[c*4+r] = a[0*4+r]*b[c*4+0] + a[1*4+r]*b[c*4+1] + a[2*4+r]*b[c*4+2] + a[3*4+r]*b[c*4+3];
        }
      }
      return out;
    }

    function perspective(fovRad, aspect, near, far) {
      const f = 1.0 / Math.tan(fovRad * 0.5);
      const nf = 1.0 / (near - far);
      return new Float32Array([
        f / aspect, 0, 0, 0,
        0, f, 0, 0,
        0, 0, (far + near) * nf, -1,
        0, 0, 2 * far * near * nf, 0,
      ]);
    }

    function lookAt(eye, target, up) {
      const z = norm3(sub3(eye, target));
      const x = norm3(cross3(up, z));
      const y = cross3(z, x);
      return new Float32Array([
        x[0], y[0], z[0], 0,
        x[1], y[1], z[1], 0,
        x[2], y[2], z[2], 0,
        -dot3(x, eye), -dot3(y, eye), -dot3(z, eye), 1,
      ]);
    }

    function getEyeAndBasis() {
      const cp = Math.cos(cam.phi), sp = Math.sin(cam.phi);
      const ct = Math.cos(cam.theta), st_ = Math.sin(cam.theta);
      const eye = [
        cam.target[0] + cam.dist * cp * ct,
        cam.target[1] + cam.dist * cp * st_,
        cam.target[2] + cam.dist * sp,
      ];
      const up = [0, 0, 1];
      const fwd = norm3(sub3(cam.target, eye));
      const right = norm3(cross3(fwd, up));
      const camUp = cross3(right, fwd);
      return { eye, up, right, camUp };
    }

    function projectPoint(mvp, p, w, h) {
      const x = p[0], y = p[1], z = p[2];
      const cx = mvp[0]*x + mvp[4]*y + mvp[8]*z + mvp[12];
      const cy = mvp[1]*x + mvp[5]*y + mvp[9]*z + mvp[13];
      const cz = mvp[2]*x + mvp[6]*y + mvp[10]*z + mvp[14];
      const cw = mvp[3]*x + mvp[7]*y + mvp[11]*z + mvp[15];
      if (cw <= 0.01) return null;
      const nx = cx / cw, ny = cy / cw, nz = cz / cw;
      if (nz < -1 || nz > 1) return null;
      return [(nx * 0.5 + 0.5) * w, (0.5 - ny * 0.5) * h];
    }

    // Build 12 wireframe edges of an oriented 3D box (R (9), t (3), h (3))
    function obbEdges(box) {
      const R = box.R, t = box.t, h = box.h;
      const signs = [
        [-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],
        [-1,-1, 1],[1,-1, 1],[1,1, 1],[-1,1, 1],
      ];
      const corners = signs.map(([sx, sy, sz]) => {
        const lx = sx * h[0], ly = sy * h[1], lz = sz * h[2];
        return [
          t[0] + R[0]*lx + R[1]*ly + R[2]*lz,
          t[1] + R[3]*lx + R[4]*ly + R[5]*lz,
          t[2] + R[6]*lx + R[7]*ly + R[8]*lz,
        ];
      });
      const pairs = [
        [0,1],[1,2],[2,3],[3,0],
        [4,5],[5,6],[6,7],[7,4],
        [0,4],[1,5],[2,6],[3,7],
      ];
      const out = [];
      for (const [i, j] of pairs) out.push(...corners[i], ...corners[j]);
      return out;
    }

    function quatToRot(qx, qy, qz, qw) {
      const n = Math.hypot(qx, qy, qz, qw) || 1;
      qx /= n; qy /= n; qz /= n; qw /= n;
      return [
        1 - 2*(qy*qy + qz*qz), 2*(qx*qy - qz*qw),     2*(qx*qz + qy*qw),
        2*(qx*qy + qz*qw),     1 - 2*(qx*qx + qz*qz), 2*(qy*qz - qx*qw),
        2*(qx*qz - qy*qw),     2*(qy*qz + qx*qw),     1 - 2*(qx*qx + qy*qy),
      ];
    }

    function gripperLines(g) {
      const [tx, ty, tz, qx, qy, qz, qw, open] = g;
      const R = quatToRot(qx, qy, qz, qw);
      const tf = (lx, ly, lz) => [
        tx + R[0]*lx + R[1]*ly + R[2]*lz,
        ty + R[3]*lx + R[4]*ly + R[5]*lz,
        tz + R[6]*lx + R[7]*ly + R[8]*lz,
      ];
      const w = open >= 0.5 ? 0.036 : 0.016;
      const p0 = tf(0, 0, -0.05);
      const pMid = tf(0, 0, -0.018);
      const pL0 = tf(0, -w, -0.018), pL1 = tf(0, -w, 0.022);
      const pR0 = tf(0,  w, -0.018), pR1 = tf(0,  w, 0.022);
      return [
        ...p0, ...pMid,
        ...pL0, ...pR0,
        ...pL0, ...pL1,
        ...pR0, ...pR1,
      ];
    }

    // ---------------- ZERO-DEPENDENCY HIDPI 3D CANVAS RENDERER ----------------
    function project3D(mvp, x, y, z, w, h) {
      const cx = mvp[0]*x + mvp[4]*y + mvp[8]*z + mvp[12];
      const cy = mvp[1]*x + mvp[5]*y + mvp[9]*z + mvp[13];
      const cz = mvp[2]*x + mvp[6]*y + mvp[10]*z + mvp[14];
      const cw = mvp[3]*x + mvp[7]*y + mvp[11]*z + mvp[15];
      if (cw <= 0.02) return null;
      const nz = cz / cw;
      if (nz < -1.05 || nz > 1.05) return null;
      return [(cx / cw * 0.5 + 0.5) * w, (0.5 - cy / cw * 0.5) * h, cw];
    }

    class Canvas3DViewport {
      constructor(canvasId, labelsId) {
        this.canvas = document.getElementById(canvasId);
        this.labels = document.getElementById(labelsId);
        this.ctx = this.canvas.getContext("2d");
        this.bgPts = []; // [{x,y,z,fill,sz}]
        this.fgPts = []; // [{x,y,z,fill,stroke,sz}]
        this.gridSegs = [];
        this.axesSegs = [];
        this.vlmRingSegs = [];
        this.vlmPilSegs = [];
        this.gtSegs = [];
        this.gripSegs = [];
        this.gripClosed = false;
      }
      upload(dec, schemeId) {
        const scData = dec.schemes[schemeId];
        const mask = st.stage === "fps" ? scData.fps : scData.h1;
        const xyz = dec.xyz, rgb = dec.rgb;
        const gt = dec.gt, vr = dec.vr, vp = dec.vp, inWs = dec.inWs;

        const bgPts = [], fgPts = [];
        const baseR = st.ptSize * 0.55;
        const isRgb = st.colorMode === "rgb";
        const isGt  = st.colorMode === "gt";
        const bgA = st.bgAlpha.toFixed(2);

        for (let i = 0; i < 4096; i++) {
          if (!mask[i]) continue;
          if (st.cropWs && !inWs[i]) continue;
          const x = xyz[i*3], y = xyz[i*3+1], z = xyz[i*3+2];
          const r8 = Math.round(rgb[i*3] * 255);
          const g8 = Math.round(rgb[i*3+1] * 255);
          const b8 = Math.round(rgb[i*3+2] * 255);

          if (isRgb) {
            fgPts.push({ x, y, z, fill: `rgb(${r8},${g8},${b8})`, stroke: "rgba(15,23,42,0.55)", r: baseR });
          } else if (isGt) {
            if (gt[i]) {
              fgPts.push({ x, y, z, fill: "#10b981", stroke: "#022c22", r: baseR * 1.45 });
            } else {
              const mr = Math.round(r8 * 0.78 + 24), mg = Math.round(g8 * 0.78 + 24), mb = Math.round(b8 * 0.78 + 28);
              bgPts.push({ x, y, z, fill: `rgba(${mr},${mg},${mb},${bgA})`, r: baseR * 0.85 });
            }
          } else {
            if (vr[i]) {
              fgPts.push({ x, y, z, fill: "#22d3ee", stroke: "#083344", r: baseR * 1.42 });
            } else if (vp[i]) {
              fgPts.push({ x, y, z, fill: "#fbbf24", stroke: "#451a03", r: baseR * 1.50 });
            } else if (gt[i]) {
              fgPts.push({ x, y, z, fill: "#10b981", stroke: "#022c22", r: baseR * 1.38 });
            } else {
              const mr = Math.round(r8 * 0.80 + 18), mg = Math.round(g8 * 0.80 + 18), mb = Math.round(b8 * 0.80 + 22);
              bgPts.push({ x, y, z, fill: `rgba(${mr},${mg},${mb},${bgA})`, r: baseR * 0.84 });
            }
          }
        }
        this.bgPts = bgPts;
        this.fgPts = fgPts;

        // Prebuild wireframe line segments
        this.gridSegs = [];
        this.axesSegs = [];
        if (st.showGrid) {
          const zT = 0.752;
          for (let x = -0.2; x <= 0.701; x += 0.1) this.gridSegs.push([x, -0.45, zT, x, 0.45, zT]);
          for (let y = -0.45; y <= 0.451; y += 0.1) this.gridSegs.push([-0.2, y, zT, 0.7, y, zT]);
          this.axesSegs.push(
            { seg: [-0.2, -0.45, zT, -0.08, -0.45, zT], col: "#f87171", lbl: "X" },
            { seg: [-0.2, -0.45, zT, -0.2, -0.33, zT], col: "#4ade80", lbl: "Y" },
            { seg: [-0.2, -0.45, zT, -0.2, -0.45, zT + 0.12], col: "#60a5fa", lbl: "Z" }
          );
        }
        const toPairs = (flat) => {
          const out = [];
          for (let i = 0; i < flat.length; i += 6) out.push(flat.slice(i, i + 6));
          return out;
        };
        this.vlmRingSegs = st.showVlmBox ? toPairs(obbEdges(dec.raw.vlm_ring_box)) : [];
        this.vlmPilSegs  = st.showVlmBox ? toPairs(obbEdges(dec.raw.vlm_pil_box)) : [];
        this.gtSegs = [];
        if (st.showGtBox) {
          for (const gb of dec.raw.gt_boxes) this.gtSegs.push(...toPairs(obbEdges(gb)));
        }
        this.gripSegs = st.showGrip ? toPairs(gripperLines(dec.raw.gripper)) : [];
        this.gripClosed = dec.raw.gripper[7] < 0.5;
      }
      _drawSegs(ctx, mvp, segs, w, h, strokeStyle, lineWidth, dash) {
        if (!segs.length) return;
        ctx.save();
        ctx.strokeStyle = strokeStyle;
        ctx.lineWidth = lineWidth;
        if (dash) ctx.setLineDash(dash);
        ctx.beginPath();
        for (const s of segs) {
          const p0 = project3D(mvp, s[0], s[1], s[2], w, h);
          const p1 = project3D(mvp, s[3], s[4], s[5], w, h);
          if (!p0 || !p1) continue;
          ctx.moveTo(p0[0], p0[1]);
          ctx.lineTo(p1[0], p1[1]);
        }
        ctx.stroke();
        ctx.restore();
      }
      render(dec) {
        const ctx = this.ctx;
        if (!ctx) return;
        const rect = this.canvas.getBoundingClientRect();
        if (rect.width < 2 || rect.height < 2) return;
        const dpr = Math.min(window.devicePixelRatio || 1, 2);
        const w = rect.width, h = rect.height;
        const pw = Math.round(w * dpr), ph = Math.round(h * dpr);
        if (this.canvas.width !== pw || this.canvas.height !== ph) {
          this.canvas.width = pw;
          this.canvas.height = ph;
        }
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

        // Dark studio backdrop with subtle vignette
        const grad = ctx.createRadialGradient(w * 0.5, h * 0.48, 40, w * 0.5, h * 0.5, Math.max(w, h) * 0.72);
        grad.addColorStop(0, "#111b31");
        grad.addColorStop(1, "#090e1a");
        ctx.fillStyle = grad;
        ctx.fillRect(0, 0, w, h);

        const { eye, up } = getEyeAndBasis();
        const proj = perspective(44 * Math.PI / 180, w / h, 0.02, 12.0);
        const view = lookAt(eye, cam.target, up);
        const mvp = mulMat4(proj, view);

        // 1. Tabletop grid + XYZ triad
        this._drawSegs(ctx, mvp, this.gridSegs, w, h, "rgba(100,116,139,0.28)", 1.0, null);
        for (const ax of this.axesSegs) {
          this._drawSegs(ctx, mvp, [ax.seg], w, h, ax.col, 1.8, null);
          const tip = project3D(mvp, ax.seg[3], ax.seg[4], ax.seg[5], w, h);
          if (tip) {
            ctx.fillStyle = ax.col;
            ctx.font = "700 10px monospace";
            ctx.fillText(ax.lbl, tip[0] + 3, tip[1] + 3);
          }
        }

        // 2. Back-to-front depth-sorted background points
        if (this.bgPts.length) {
          const list = [];
          for (const p of this.bgPts) {
            const pr = project3D(mvp, p.x, p.y, p.z, w, h);
            if (!pr) continue;
            list.push([pr[2], pr[0], pr[1], p]);
          }
          list.sort((a, b) => b[0] - a[0]);
          for (const [depth, sx, sy, p] of list) {
            const rad = p.r * Math.min(2.2, Math.max(0.65, 0.92 / Math.max(depth, 0.16)));
            ctx.fillStyle = p.fill;
            ctx.beginPath();
            ctx.arc(sx, sy, rad, 0, Math.PI * 2);
            ctx.fill();
          }
        }

        // 3. Back-to-front depth-sorted foreground points (crisp outlined dots!)
        if (this.fgPts.length) {
          const list = [];
          for (const p of this.fgPts) {
            const pr = project3D(mvp, p.x, p.y, p.z, w, h);
            if (!pr) continue;
            list.push([pr[2], pr[0], pr[1], p]);
          }
          list.sort((a, b) => b[0] - a[0]);
          ctx.lineWidth = 0.9;
          for (const [depth, sx, sy, p] of list) {
            const rad = p.r * Math.min(2.3, Math.max(0.7, 0.95 / Math.max(depth, 0.16)));
            ctx.fillStyle = p.fill;
            ctx.strokeStyle = p.stroke;
            ctx.beginPath();
            ctx.arc(sx, sy, rad, 0, Math.PI * 2);
            ctx.fill();
            ctx.stroke();
          }
        }

        // 4. 3D OBB wireframes + Gripper pincer
        this._drawSegs(ctx, mvp, this.gtSegs, w, h, "rgba(16,185,129,0.88)", 1.6, [5, 3]);
        this._drawSegs(ctx, mvp, this.vlmRingSegs, w, h, "rgba(34,211,238,0.95)", 2.0, null);
        this._drawSegs(ctx, mvp, this.vlmPilSegs, w, h, "rgba(251,191,36,0.98)", 2.2, null);
        this._drawSegs(ctx, mvp, this.gripSegs, w, h, this.gripClosed ? "#e879f9" : "#cbd5e1", 2.4, null);
        if (st.showGrip) {
          const g = dec.raw.gripper;
          const gp = project3D(mvp, g[0], g[1], g[2], w, h);
          if (gp) {
            ctx.fillStyle = this.gripClosed ? "#e879f9" : "#e2e8f0";
            ctx.beginPath(); ctx.arc(gp[0], gp[1], 3.8, 0, Math.PI * 2); ctx.fill();
          }
        }

        // 5. Projected 2D anchor tags positioned off to the side so dots inside boxes stay unobstructed
        let lblHtml = "";
        if (st.showLabels) {
          if (st.showVlmBox) {
            const rt = dec.raw.vlm_ring_box.t;
            const pt = dec.raw.vlm_pil_box.t;
            const pR = projectPoint(mvp, [rt[0], rt[1], rt[2]], w, h);
            const pP = projectPoint(mvp, [pt[0], pt[1], pt[2] - dec.raw.vlm_pil_box.h[2]], w, h);
            if (pR) lblHtml += `<div class="tag3d tag-ring" style="left:${(pR[0] + 44).toFixed(1)}px;top:${(pR[1] + 6).toFixed(1)}px;transform:translate(0,-50%);">方环${dec.raw.held ? '·追踪' : ''}</div>`;
            if (pP) lblHtml += `<div class="tag3d tag-pil"  style="left:${(pP[0] + 34).toFixed(1)}px;top:${(pP[1] + 10).toFixed(1)}px;transform:translate(0,-50%);">目标柱</div>`;
          }
          if (st.showGrip) {
            const g = dec.raw.gripper;
            const pG = projectPoint(mvp, [g[0], g[1], g[2] + 0.055], w, h);
            if (pG) lblHtml += `<div class="tag3d tag-grip" style="left:${pG[0].toFixed(1)}px;top:${(pG[1] - 6).toFixed(1)}px;transform:translate(-50%,-100%);">夹爪</div>`;
          }
        }
        this.labels.innerHTML = lblHtml;
      }
    }

    const vpL = new Canvas3DViewport("gl-L", "labels-L");
    const vpR = new Canvas3DViewport("gl-R", "labels-R");

    // ---------------- CAMERA PRESETS & INTERACTION ----------------
    function applyCameraPreset(preset) {
      st.camPreset = preset;
      document.querySelectorAll("#cam-presets .pill").forEach(b => {
        b.dataset.active = b.dataset.cam === preset ? "true" : "false";
      });
      const dec = getDecodedCase(activeCaseId());
      const rt = dec.raw.vlm_ring_box.t;
      const pt = dec.raw.vlm_pil_box.t;
      const mid = [(rt[0]+pt[0])*0.5, (rt[1]+pt[1])*0.5, (rt[2]+pt[2])*0.5];
      const sep = Math.hypot(rt[0]-pt[0], rt[1]-pt[1], rt[2]-pt[2]);

      if (preset === "overview") {
        cam.target = [0.24, 0.0, 0.84];
        cam.theta = -0.75; cam.phi = 0.58; cam.dist = 0.90;
      } else if (preset === "focus_both") {
        cam.target = mid;
        cam.theta = -0.68; cam.phi = 0.52; cam.dist = Math.max(0.32, sep * 1.9 + 0.16);
      } else if (preset === "focus_ring") {
        cam.target = [...rt];
        cam.theta = -0.65; cam.phi = 0.48; cam.dist = 0.28;
      } else if (preset === "focus_pil") {
        cam.target = [...pt];
        cam.theta = -0.65; cam.phi = 0.48; cam.dist = 0.28;
      } else if (preset === "top") {
        cam.target = [0.24, 0.0, 0.84];
        cam.theta = -Math.PI * 0.5; cam.phi = 1.48; cam.dist = 0.88;
      } else if (preset === "side") {
        cam.target = [0.24, 0.0, 0.86];
        cam.theta = -Math.PI * 0.5; cam.phi = 0.10; cam.dist = 0.88;
      }
      renderBoth();
    }

    function bindDrag(stageId) {
      const el = document.getElementById(stageId);
      let drag = null;
      el.addEventListener("contextmenu", e => e.preventDefault());
      el.addEventListener("pointerdown", e => {
        if (e.target.closest(".vp-thumb")) return;
        el.setPointerCapture(e.pointerId);
        drag = {
          x: e.clientX, y: e.clientY,
          pan: (e.button === 2 || e.shiftKey),
        };
      });
      el.addEventListener("pointermove", e => {
        if (!drag) return;
        const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
        drag.x = e.clientX; drag.y = e.clientY;
        if (drag.pan) {
          const { right, camUp } = getEyeAndBasis();
          const scale = cam.dist * 0.0018;
          for (let k = 0; k < 3; k++) {
            cam.target[k] += (-dx * right[k] + dy * camUp[k]) * scale;
          }
        } else {
          cam.theta -= dx * 0.0085;
          cam.phi = Math.max(-1.45, Math.min(1.52, cam.phi + dy * 0.0085));
        }
        renderBoth();
      });
      el.addEventListener("pointerup", () => { drag = null; });
      el.addEventListener("pointercancel", () => { drag = null; });
      el.addEventListener("wheel", e => {
        e.preventDefault();
        const factor = Math.exp(e.deltaY * 0.0012);
        cam.dist = Math.max(0.14, Math.min(3.2, cam.dist * factor));
        renderBoth();
      }, { passive: false });
      el.addEventListener("dblclick", () => applyCameraPreset(st.camPreset));
    }

    // ---------------- UI RENDERING ----------------
    function schemeMeta(sid) { return DATA.schemes.find(s => s.id === sid); }

    function renderMetrics(elId, noteId, dec, sid) {
      const sc = schemeMeta(sid);
      const sd = dec.schemes[sid];
      const stats = st.stage === "fps" ? sd.fps_stats : sd.h1_stats;
      const totGt = dec.raw.total_gt;
      const recPct = totGt > 0 ? (100 * stats.gt_hit / totGt) : 0;
      const fgPct = stats.n > 0 ? (100 * (stats.vlm_ring + stats.vlm_pil) / stats.n) : 0;
      const isGood = recPct >= 75 || (st.stage === "fps" && stats.gt_hit >= 20 && fgPct >= 10);
      const h2Tag = (sc.hook === "H2" && st.stage === "h1")
        ? `<span class="vp-chip" style="border-color:#06b6d4;color:#67e8f9;">H2 旁路直出</span>` : "";

      document.getElementById(elId).innerHTML =
        `${h2Tag}` +
        `<span class="vp-chip">总点 <strong>${stats.n}</strong></span>` +
        `<span class="vp-chip ${isGood ? 'good' : ''}">关键命中 <strong>${stats.gt_hit}/${totGt}</strong> (${recPct.toFixed(0)}%)</span>` +
        `<span class="vp-chip">环/柱 <strong>${stats.vlm_ring}+${stats.vlm_pil}</strong> (${fgPct.toFixed(1)}%)</span>`;
      document.getElementById(noteId).textContent = `${sc.short} · SR ${sc.sr} · ${sc.note}`;
    }

    function renderInsight(dec) {
      const r = dec.raw;
      const sV = dec.schemes.vlm_lod_h1_1024;
      const sS = dec.schemes.stride2_1024;
      const svSt = st.stage === "fps" ? sV.fps_stats : sV.h1_stats;
      const ssSt = st.stage === "fps" ? sS.fps_stats : sS.h1_stats;
      const stageTxt = st.stage === "fps" ? "Post-FPS 解码器真实输入 (204点)" : "Hook H1 入口池 (1024点)";
      const fgPctV = (100 * (svSt.vlm_ring + svSt.vlm_pil) / svSt.n).toFixed(1);
      const fgPctS = (100 * (ssSt.vlm_ring + ssSt.vlm_pil) / ssSt.n).toFixed(1);

      let extra = "";
      if (st.step === 0 && st.stage === "h1") {
        extra = `<strong>为什么 Step 0 的 H1 看起来像随机？</strong> 因为此时远景方环+目标柱在 32×32 网格上只有 ${r.total_vlm_ring+r.total_vlm_pil} 格，剩余 ${svSt.bg} 格按规则由背景均匀补齐。点击 <strong>“🔍 聚焦方环+目标柱”</strong> 或切到 <strong>“Post-FPS (204点)” / “Step 2 / Step 4”</strong> 即可立刻看出 4× 局部密度差！`;
      } else if (st.step === 0 && st.stage === "fps") {
        extra = `经过 3DDA 原生 5× FPS 压缩到 204 点后，背景大幅稀疏，而 <code>vlm_lod_h1</code> 在方环与目标柱内仍保住 <strong>${svSt.gt_hit}/${r.total_gt}</strong>（占比 ${fgPctV}%），对比 <code>stride2</code> 仅剩 <strong>${ssSt.gt_hit}/${r.total_gt}</strong>（占比 ${fgPctS}%）。`;
      } else if (st.step === 2) {
        extra = `<strong>近景抓环阶段：</strong>夹爪刚闭合，VLM 刚性追踪已锁存方环；腕部拉近使关键区增至 <strong>${r.total_gt} 格</strong>。在 ${stageTxt} 下，<code>vlm_lod_h1</code> 关键区命中 <strong>${svSt.gt_hit}/${r.total_gt}</strong>（占整幅点云 <strong>${fgPctV}%</strong>），而 <code>stride2</code> 仅 <strong>${ssSt.gt_hit}/${r.total_gt}</strong>（${fgPctS}%）。`;
      } else {
        extra = `<strong>高精对齐套柱阶段（2.5 mm 间隙）：</strong>青色方环框已随夹爪刚性移动到橙色目标柱上方。在 ${stageTxt} 下，<code>vlm_lod_h1</code> 将 <strong>${fgPctV}%</strong> 的点云集中在环/柱接触区（命中 <strong>${svSt.gt_hit}/${r.total_gt}</strong>），对比 <code>stride2</code> 仅 <strong>${ssSt.gt_hit}/${r.total_gt}</strong>（${fgPctS}%）。`;
      }

      document.getElementById("case-insight").innerHTML =
        `<strong>当前 Case：ep${String(r.ep).padStart(2, "0")} · Step ${r.step}（${r.color_zh}）</strong> — <em>"${r.instruction}"</em> · ${extra}`;
    }

    function renderComparisonTable(dec) {
      const stageKey = st.stage === "fps" ? "fps_stats" : "h1_stats";
      const stageLabel = st.stage === "fps" ? "Post-FPS 解码器 (204 / 819 点)" : "Hook H1 入口 (1024 / 4096 点)";
      document.getElementById("tbl-title").textContent = `全部 9 种方案点云分布量化对比（当前：ep${String(st.ep).padStart(2,"0")} Step ${st.step}）`;
      document.getElementById("tbl-sub").textContent = `${stageLabel} · 含 5 组场景同阶段均值`;

      const sameStepCases = DATA.cases.filter(c => c.step === st.step);
      const meanGtRaw = sameStepCases.reduce((s, c) => s + c.total_gt, 0) / sameStepCases.length;

      let rows = "";
      for (const sc of DATA.schemes) {
        const sid = sc.id;
        const cur = dec.schemes[sid][stageKey];
        const totGt = dec.raw.total_gt;
        const rec = totGt > 0 ? (100 * cur.gt_hit / totGt) : 0;
        const fgShare = cur.n > 0 ? (100 * (cur.vlm_ring + cur.vlm_pil) / cur.n) : 0;

        // 5-episode mean at same step
        const meanHit = sameStepCases.reduce((s, c) => s + c.schemes[sid][stageKey].gt_hit, 0) / sameStepCases.length;
        const meanN   = sameStepCases.reduce((s, c) => s + c.schemes[sid][stageKey].n, 0) / sameStepCases.length;
        const meanFg  = sameStepCases.reduce((s, c) => {
          const x = c.schemes[sid][stageKey];
          return s + (100 * (x.vlm_ring + x.vlm_pil) / x.n);
        }, 0) / sameStepCases.length;

        const cls = sid === st.left ? "hl-left" : (sid === st.right && st.layout === "dual" ? "hl-right" : "");
        const tag = sid === st.left ? " [左]" : (sid === st.right && st.layout === "dual" ? " [右]" : "");
        rows += `<tr class="${cls}">
          <td class="mono"><span class="dot" style="background:${sc.color};margin-right:6px;"></span><strong>${sc.short}</strong><span class="subtle">${tag}</span></td>
          <td class="num">${sc.sr}</td>
          <td class="num">${cur.n}</td>
          <td class="num"><strong>${cur.gt_hit}/${totGt}</strong> (${rec.toFixed(0)}%)<span class="bar-bg"><span class="bar-fg" style="width:${Math.min(100,rec).toFixed(0)}%;background:${sc.color};"></span></span></td>
          <td class="num">${cur.vlm_ring} + ${cur.vlm_pil} <span class="muted">(${fgShare.toFixed(1)}%)</span></td>
          <td class="num muted">${cur.bg}</td>
          <td class="num"><strong>${meanHit.toFixed(1)}</strong>/${meanGtRaw.toFixed(0)} <span class="muted">(${meanFg.toFixed(1)}% / ${meanN.toFixed(0)})</span></td>
          <td class="num">
            <button class="mini-btn" data-set="L" data-sid="${sid}">左屏</button>
            <button class="mini-btn" data-set="R" data-sid="${sid}">右屏</button>
          </td>
        </tr>`;
      }

      const wrap = document.getElementById("cmp-table-wrap");
      wrap.innerHTML = `<table>
        <thead>
          <tr>
            <th>方案</th>
            <th class="num">闭环 SR</th>
            <th class="num">总点数</th>
            <th class="num">真值关键区命中</th>
            <th class="num">VLM 环+柱 (占比)</th>
            <th class="num">背景点数</th>
            <th class="num">5 场景 Step ${st.step} 均值</th>
            <th class="num">切换对比</th>
          </tr>
        </thead>
        <tbody>${rows}</tbody>
      </table>`;
      wrap.querySelectorAll(".mini-btn").forEach(btn => {
        btn.addEventListener("click", () => {
          if (btn.dataset.set === "L") {
            st.left = btn.dataset.sid;
            document.getElementById("sel-left").value = st.left;
          } else {
            st.right = btn.dataset.sid;
            document.getElementById("sel-right").value = st.right;
            if (st.layout === "single") setLayout("dual");
          }
          uploadAndRender();
        });
      });
    }

    function uploadAndRender() {
      const dec = getDecodedCase(activeCaseId());
      vpL.upload(dec, st.left);
      if (st.layout === "dual") vpR.upload(dec, st.right);
      renderMetrics("metrics-L", "note-L", dec, st.left);
      if (st.layout === "dual") renderMetrics("metrics-R", "note-R", dec, st.right);
      renderInsight(dec);
      renderComparisonTable(dec);

      const thumbBox = document.getElementById("thumb-box");
      thumbBox.style.display = st.showThumb ? "block" : "none";
      document.getElementById("thumb-img").src = dec.raw.thumb_b64;
      document.getElementById("thumb-cap").textContent = `ep${String(dec.raw.ep).padStart(2,"0")} · Step ${dec.raw.step}`;
      renderBoth();
    }

    function renderBoth() {
      const dec = getDecodedCase(activeCaseId());
      vpL.render(dec);
      if (st.layout === "dual") vpR.render(dec);
    }

    function syncCasePills() {
      document.querySelectorAll("#ep-pills .pill").forEach(b => {
        b.dataset.active = Number(b.dataset.ep) === st.ep ? "true" : "false";
      });
      document.querySelectorAll("#step-pills .pill").forEach(b => {
        b.dataset.active = Number(b.dataset.step) === st.step ? "true" : "false";
      });
    }

    function setLayout(mode) {
      st.layout = mode;
      document.querySelectorAll("#layout-seg button").forEach(b => {
        b.dataset.active = b.dataset.layout === mode ? "true" : "false";
      });
      const grid = document.getElementById("vp-grid");
      const cardR = document.getElementById("vp-card-R");
      grid.classList.toggle("single", mode === "single");
      cardR.style.display = mode === "single" ? "none" : "flex";
      requestAnimationFrame(() => uploadAndRender());
    }

    // ---------------- INIT ----------------
    function initUI() {
      // Episode pills
      const epWrap = document.getElementById("ep-pills");
      epWrap.innerHTML = DATA.episodes.map(e =>
        `<button class="pill mono" data-ep="${e.ep}" data-active="${e.ep === st.ep}">` +
        `<span class="dot" style="background:${e.color_hex};"></span>${e.label} ${e.color_zh}</button>`
      ).join("");
      epWrap.querySelectorAll(".pill").forEach(b => {
        b.addEventListener("click", () => {
          st.ep = Number(b.dataset.ep);
          syncCasePills();
          if (st.camPreset.startsWith("focus")) applyCameraPreset(st.camPreset);
          uploadAndRender();
        });
      });

      // Step pills
      const stWrap = document.getElementById("step-pills");
      stWrap.innerHTML = DATA.steps.map(s =>
        `<button class="pill" data-step="${s.step}" data-active="${s.step === st.step}">${s.name}</button>`
      ).join("");
      stWrap.querySelectorAll(".pill").forEach(b => {
        b.addEventListener("click", () => {
          st.step = Number(b.dataset.step);
          syncCasePills();
          if (st.camPreset.startsWith("focus")) applyCameraPreset(st.camPreset);
          uploadAndRender();
        });
      });

      // Prev / Next case cycling through all 15 cases
      const stepCycle = (dir) => {
        const idx = DATA.cases.findIndex(c => c.id === activeCaseId());
        const next = DATA.cases[(idx + dir + DATA.cases.length) % DATA.cases.length];
        st.ep = next.ep; st.step = next.step;
        syncCasePills();
        if (st.camPreset.startsWith("focus")) applyCameraPreset(st.camPreset);
        uploadAndRender();
      };
      document.getElementById("btn-prev").addEventListener("click", () => stepCycle(-1));
      document.getElementById("btn-next").addEventListener("click", () => stepCycle(+1));

      // Scheme selectors
      const opts = DATA.schemes.map(s => `<option value="${s.id}">${s.name}</option>`).join("");
      const sL = document.getElementById("sel-left"), sR = document.getElementById("sel-right");
      sL.innerHTML = opts; sR.innerHTML = opts;
      sL.value = st.left; sR.value = st.right;
      sL.addEventListener("change", () => { st.left = sL.value; uploadAndRender(); });
      sR.addEventListener("change", () => { st.right = sR.value; uploadAndRender(); });

      // Stage & Layout toggles
      document.querySelectorAll("#stage-seg button").forEach(b => {
        b.addEventListener("click", () => {
          st.stage = b.dataset.stage;
          document.querySelectorAll("#stage-seg button").forEach(x => x.dataset.active = x === b ? "true" : "false");
          uploadAndRender();
        });
      });
      document.querySelectorAll("#layout-seg button").forEach(b => {
        b.addEventListener("click", () => setLayout(b.dataset.layout));
      });

      // Camera presets
      document.querySelectorAll("#cam-presets .pill").forEach(b => {
        b.addEventListener("click", () => applyCameraPreset(b.dataset.cam));
      });

      // Color modes
      document.querySelectorAll("#color-modes .pill").forEach(b => {
        b.addEventListener("click", () => {
          st.colorMode = b.dataset.cm;
          document.querySelectorAll("#color-modes .pill").forEach(x => x.dataset.active = x === b ? "true" : "false");
          uploadAndRender();
        });
      });

      // Sliders & checkboxes
      document.getElementById("rng-size").addEventListener("input", e => {
        st.ptSize = Number(e.target.value);
        document.getElementById("val-size").textContent = st.ptSize.toFixed(1);
        uploadAndRender();
      });
      document.getElementById("rng-bg").addEventListener("input", e => {
        st.bgAlpha = Number(e.target.value);
        document.getElementById("val-bg").textContent = Math.round(st.bgAlpha * 100) + "%";
        uploadAndRender();
      });
      const bindChk = (id, key) => {
        document.getElementById(id).addEventListener("change", e => {
          st[key] = e.target.checked;
          uploadAndRender();
        });
      };
      bindChk("chk-vlm-box", "showVlmBox");
      bindChk("chk-gt-box", "showGtBox");
      bindChk("chk-grip", "showGrip");
      bindChk("chk-labels", "showLabels");
      bindChk("chk-grid", "showGrid");
      bindChk("chk-crop", "cropWs");
      bindChk("chk-thumb", "showThumb");

      // Optional URL params (?ep=3&step=2&stage=h1&cm=rgb&cam=focus_both&left=...&right=...)
      const qp = new URLSearchParams(window.location.search);
      if (qp.has("ep") && DATA.episodes.some(e => e.ep === Number(qp.get("ep")))) st.ep = Number(qp.get("ep"));
      if (qp.has("step") && DATA.steps.some(s => s.step === Number(qp.get("step")))) st.step = Number(qp.get("step"));
      if (qp.get("stage") === "h1" || qp.get("stage") === "fps") {
        st.stage = qp.get("stage");
        document.querySelectorAll("#stage-seg button").forEach(x => x.dataset.active = x.dataset.stage === st.stage ? "true" : "false");
      }
      if (qp.get("cm") && ["semantic", "rgb", "gt"].includes(qp.get("cm"))) {
        st.colorMode = qp.get("cm");
        document.querySelectorAll("#color-modes .pill").forEach(x => x.dataset.active = x.dataset.cm === st.colorMode ? "true" : "false");
      }
      if (qp.get("left") && DATA.schemes.some(s => s.id === qp.get("left"))) { st.left = qp.get("left"); sL.value = st.left; }
      if (qp.get("right") && DATA.schemes.some(s => s.id === qp.get("right"))) { st.right = qp.get("right"); sR.value = st.right; }
      syncCasePills();

      window.addEventListener("keydown", e => {
        if (e.target.tagName === "SELECT" || e.target.tagName === "INPUT") return;
        if (e.key === "ArrowLeft") stepCycle(-1);
        else if (e.key === "ArrowRight") stepCycle(+1);
      });

      bindDrag("stage-L");
      bindDrag("stage-R");
      window.addEventListener("resize", () => renderBoth());

      applyCameraPreset(qp.get("cam") || "overview");
      uploadAndRender();
    }

    initUI();
  </script>
</body>
</html>
"""


if __name__ == "__main__":
    main()
