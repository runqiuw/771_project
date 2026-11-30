"""Build all image and video assets for the E01-E15 Teammate Experiment Atlas.

Run using:
    "D:\\scripts\\771 project\\envs\\r4_torch\\Scripts\\python.exe" "D:\\scripts\\771 project\\docs\\team_experiment_atlas\\build_atlas_assets.py"

All outputs are written strictly inside:
    D:\\scripts\\771 project\\docs\\team_experiment_atlas\\bundle\\assets\\
"""
from __future__ import annotations

import base64
import json
import os
import shutil
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT_ROOT = os.path.dirname(os.path.abspath(__file__))
FIGS_DIR = os.path.join(OUT_ROOT, "bundle", "assets", "figs")
VIDS_DIR = os.path.join(OUT_ROOT, "bundle", "assets", "videos")

sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, os.path.join(REPO, "experiments", "E01_synthetic_sampling"))

from lodsampling import SAMPLERS, nearest_dist  # noqa: E402
from lodsampling.weights import knn_linearity  # noqa: E02
from scene import Scene  # noqa: E02

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#cbd5e1",
    "axes.linewidth": 0.9,
    "grid.color": "#e2e8f0",
    "grid.linestyle": "--",
    "grid.linewidth": 0.6,
})


def ensure_dirs() -> None:
    os.makedirs(FIGS_DIR, exist_ok=True)
    os.makedirs(VIDS_DIR, exist_ok=True)


def save_opt_png(src_rel: str, dst_name: str, max_width: int = 1800) -> None:
    src = os.path.join(REPO, src_rel)
    dst = os.path.join(FIGS_DIR, dst_name)
    with Image.open(src) as im:
        if im.mode not in ("RGB", "RGBA"):
            im = im.convert("RGB")
        elif im.mode == "RGBA":
            bg = Image.new("RGB", im.size, (255, 255, 255))
            bg.paste(im, mask=im.split()[3])
            im = bg
        if im.width > max_width:
            h = int(round(im.height * max_width / im.width))
            im = im.resize((max_width, h), Image.Resampling.LANCZOS)
        im.save(dst, format="PNG", optimize=True)


def open_rgb(src_rel: str) -> Image.Image:
    src = os.path.join(REPO, src_rel)
    im = Image.open(src)
    if im.mode == "RGBA":
        bg = Image.new("RGB", im.size, (255, 255, 255))
        bg.paste(im, mask=im.split()[3])
        return bg
    return im.convert("RGB")


def stitch_vertical(items: list[tuple[str, str]], dst_name: str, max_width: int = 1650) -> None:
    imgs = [(label, open_rgb(rel)) for label, rel in items]
    target_w = min(max_width, max(im.width for _, im in imgs))
    banner_h = 34
    pad = 12
    resized = []
    total_h = pad
    for label, im in imgs:
        if im.width != target_w:
            nh = int(round(im.height * target_w / im.width))
            im = im.resize((target_w, nh), Image.Resampling.LANCZOS)
        resized.append((label, im))
        total_h += banner_h + im.height + pad
    canvas = Image.new("RGB", (target_w, total_h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    y = pad
    for label, im in resized:
        draw.rectangle([0, y, target_w, y + banner_h - 4], fill=(241, 245, 249))
        draw.text((12, y + 8), label, fill=(15, 23, 42), font=font)
        y += banner_h
        canvas.paste(im, (0, y))
        y += im.height + pad
    canvas.save(os.path.join(FIGS_DIR, dst_name), format="PNG", optimize=True)


def stitch_horizontal(items: list[tuple[str, str]], dst_name: str, max_width: int = 1800) -> None:
    imgs = [(label, open_rgb(rel)) for label, rel in items]
    target_h = min(650, min(im.height for _, im in imgs))
    gap = 18
    banner_h = 32
    panels = []
    for label, im in imgs:
        nw = int(round(im.width * target_h / im.height))
        panels.append((label, im.resize((nw, target_h), Image.Resampling.LANCZOS)))
    total_w = sum(p.width for _, p in panels) + gap * (len(panels) - 1)
    canvas = Image.new("RGB", (total_w, target_h + banner_h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    x = 0
    for label, im in panels:
        draw.rectangle([x, 0, x + im.width, banner_h - 4], fill=(241, 245, 249))
        draw.text((x + 10, 7), label, fill=(15, 23, 42), font=font)
        canvas.paste(im, (x, banner_h))
        x += im.width + gap
    if canvas.width > max_width:
        nh = int(round(canvas.height * max_width / canvas.width))
        canvas = canvas.resize((max_width, nh), Image.Resampling.LANCZOS)
    canvas.save(os.path.join(FIGS_DIR, dst_name), format="PNG", optimize=True)


def copy_existing_figures() -> None:
    print("Copying and optimizing existing figures...")
    copies = [
        ("experiments/E01_synthetic_sampling/coverage_vis.png", "e01_coverage_vis.png", 1800),
        ("experiments/E01_synthetic_sampling/on_target_count.png", "e01_on_target_count.png", 1800),
        ("experiments/E02_mimicgen_audit/debug_threading_d0.png", "e02_debug_threading.png", 1700),
        ("experiments/E02_mimicgen_audit/debug_square_d0.png", "e02_debug_square.png", 1700),
        ("experiments/E02_mimicgen_audit/threading_counts_vs_res.png", "e02_counts_vs_res.png", 1700),
        ("experiments/E04_stereo_depth_probe/figs/crop_D415_disp256_0.3.png", "e04_d415_0.3m.png", 1700),
        ("experiments/E04_stereo_depth_probe/figs/retention_vs_width.png", "e04_retention_scurve.png", 1600),
        ("experiments/E05_robo3r_thin/figs/census.png", "e05_census.png", 1600),
        ("experiments/E05_robo3r_thin/figs/recall_vs_width.png", "e05_recall_vs_width.png", 1700),
        ("experiments/E05_robo3r_thin/figs/random_thin_robo3r_wq__grip.png", "e05_qual_examples.png", 1600),
        ("experiments/E06_depth_restore/figs/crop_D415_0.3_A_f0.png", "e06_d415_models_crop.png", 1600),
        ("experiments/E06_depth_restore/figs/bgfill_D415.png", "e06_bgfill_d415.png", 1600),
        ("experiments/E09_demo_audit/figs/threading_entry_plane.png", "e09_threading_entry_plane.png", 1700),
        ("experiments/E09_demo_audit/figs/threading_traces.png", "e09_threading_traces.png", 1700),
        ("experiments/E09_demo_audit/figs/square_entry_plane.png", "e09_square_entry_plane.png", 1700),
        ("experiments/E11_baseline_training/figs/loss.png", "e11_loss.png", 1500),
        ("experiments/E11_baseline_training/figs/entry_offsets.png", "e11_entry_offsets.png", 1600),
        ("experiments/E12_gt_state_policy/figs/entry_offsets.png", "e12_entry_offsets.png", 1600),
        ("experiments/E13_scripted_expert/figs/offset_sweep.png", "e13_offset_sweep.png", 1600),
        ("experiments/E13_scripted_expert/figs/clearance_sweep.png", "e13_clearance_sweep.png", 1500),
        ("runs/E14_relpose_sensitivity/viz/200014/200014_strip.png", "e14_rollout_strip_200014.png", 1650),
        ("experiments/E14_relpose_sensitivity/viz/figs/ex_200000.png", "e14_ex_200000.png", 1700),
        ("experiments/E15_sam2act_local_coarsening/figs/peg_summary.png", "e15_peg_summary.png", 1700),
    ]
    for src, dst, mw in copies:
        save_opt_png(src, dst, max_width=mw)

    stitch_vertical([
        ("D405 Active IR Speckle Stereo (0.2 m) - thin 1-2 mm rods drop out / get background-filled",
         "experiments/E04_stereo_depth_probe/figs/crop_D405_active_0.2.png"),
        ("D405 Passive Stereo (Projector Off, 0.2 m) - textured thin rods survive, ~2x fattened",
         "experiments/E04_stereo_depth_probe/figs/crop_D405_passive_0.2.png"),
    ], "e04_d405_active_vs_passive.png", max_width=1650)

    stitch_horizontal([
        ("Active D415 IR Speckle: no model beats raw SGM (~5.9 px S-curve)",
         "experiments/E06_depth_restore/figs/scurve_D415.png"),
        ("Passive D415 (Projector Off): FoundationStereo + raw SGM recover <6 px rods",
         "experiments/E06_depth_restore/figs/scurve_D415_passive.png"),
    ], "e06_scurve_active_vs_passive.png", max_width=1800)

    stitch_horizontal([
        ("Approach Funnel (Lateral Error in Last 25 mm)",
         "experiments/E14_relpose_sensitivity/viz/figs/ov_funnel.png"),
        ("Success Rate vs. Nearest Training Init Distance",
         "experiments/E14_relpose_sensitivity/viz/figs/ov_nn.png"),
    ], "e14_funnel_and_nn.png", max_width=1750)

    stitch_horizontal([
        ("Sort Shape (tight shapes affected only at 20 mm)",
         "experiments/E15_sam2act_local_coarsening/figs/shape_summary.png"),
        ("Stack Cups (loose clearances: unaffected)",
         "experiments/E15_sam2act_local_coarsening/figs/cups_summary.png"),
        ("Shape Sorter Plate & Hole Clearances",
         "experiments/E15_sam2act_local_coarsening/figs/sorter_plate.png"),
    ], "e15_other_tasks.png", max_width=1800)


def gen_e01_qual_3d() -> None:
    print("Generating e01_qual_3d_samplers.png...")
    sc = Scene(0.002, 0)
    c = sc.render()
    pts, cam, part = c["points"], c["cam_id"], c["part_id"]
    seg, crit, selfm = part >= 2, c["critical"], part == 1
    thin = knn_linearity(pts)
    crit_xyz = pts[crit]
    N = 512

    configs = [
        ("Uniform FPS (fps_xyz)", "fps_xyz", {}),
        ("EE Ball (global+gripper 8cm)", "global_plus_gripper", {"radius": 0.08, "frac_local": 0.3}),
        ("Hierarchical LoD (weighted_hier)", "weighted_fps_hier", {"frac_object": 0.4, "frac_ee": 0.2, "beta": 3.0}),
        ("Mask FPS (90% object mask)", "mask_fps", {"frac_global": 0.1}),
    ]

    fig = plt.figure(figsize=(14.4, 3.85), dpi=180)
    colors_map = {0: "#cbd5e1", 1: "#3b82f6", 2: "#d97706", 3: "#dc2626", 4: "#dc2626"}
    sizes_map = {0: 4, 1: 9, 2: 9, 3: 24, 4: 24}

    for i, (title, fn, kw) in enumerate(configs, 1):
        idx = SAMPLERS[fn](pts, cam, sc.ee_pos, seg, N, seed=0, self_mask=selfm, critical=crit, thin=thin, **kw)
        sx = pts[idx]
        sp = part[idx]
        dist = sc.dist_to_critical(sx)
        on_tgt = int((dist <= 0.005).sum())
        cov = float((nearest_dist(crit_xyz, sx) <= 0.005).mean())

        ax = fig.add_subplot(1, 4, i, projection="3d")
        for pval in [0, 1, 2, 3, 4]:
            m = sp == pval
            if m.any():
                alpha = 0.45 if pval == 0 else (0.95 if pval >= 3 else 0.75)
                ax.scatter(sx[m, 0], sx[m, 1], sx[m, 2], c=colors_map[pval], s=sizes_map[pval],
                           alpha=alpha, edgecolors="none", depthshade=False)
        ax.set_xlim(-0.32, 0.32)
        ax.set_ylim(-0.25, 0.25)
        ax.set_zlim(-0.02, 0.24)
        ax.view_init(elev=25, azim=-52)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_zticks([])
        ax.set_title(f"{title}\non-target={on_tgt}/{N} | cov={cov:.2f}", fontsize=9.5, fontweight="bold", pad=2)

    from matplotlib.lines import Line2D
    legend_elems = [
        Line2D([0], [0], marker="o", color="w", label="Table (bg)", markerfacecolor="#cbd5e1", markersize=6),
        Line2D([0], [0], marker="o", color="w", label="Gripper fingers", markerfacecolor="#3b82f6", markersize=6),
        Line2D([0], [0], marker="o", color="w", label="Distractor box", markerfacecolor="#d97706", markersize=6),
        Line2D([0], [0], marker="o", color="w", label="Critical 2 mm rods (target)", markerfacecolor="#dc2626", markersize=7),
    ]
    fig.legend(handles=legend_elems, loc="lower center", ncol=4, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("E01 Synthetic 2 mm Thin-Cylinder Scene (N = 512 Samples Rendered by Each Strategy)", fontsize=11, fontweight="bold", y=0.98)
    plt.subplots_adjust(left=0.01, right=0.99, top=0.84, bottom=0.10, wspace=0.03)
    fig.savefig(os.path.join(FIGS_DIR, "e01_qual_3d_samplers.png"), dpi=180)
    plt.close(fig)


def gen_e02_cloud_amputation() -> None:
    print("Generating e02_cloud_amputation.png...")
    p2_dir = os.path.join(REPO, "data", "p2_clouds")
    z_full = np.load(os.path.join(p2_dir, "threading_d0_t113_align_r128.npz"), allow_pickle=True)
    z_adap = np.load(os.path.join(p2_dir, "threading_d0_t113_align_adapt3r.npz"), allow_pickle=True)

    fig = plt.figure(figsize=(14.0, 4.3), dpi=180)
    # 0=bg, 1=robot, 2=needle, 3=needle_tip, 4=needle_handle, 5=ring_rim, 6=tripod
    pal = {0: "#e2e8f0", 1: "#64748b", 2: "#dc2626", 3: "#991b1b", 4: "#2563eb", 5: "#f59e0b", 6: "#0d9488"}
    sz = {0: 2, 1: 4, 2: 18, 3: 28, 4: 8, 5: 18, 6: 6}

    for idx_panel, (z, ttl) in enumerate([
        (z_full, "Full 128x128 Dual-Camera Cloud (r128)\nneedle=77, tip=3, ring_rim=30 pts"),
        (z_adap, "Default Adapt3R Input (32x32 Grid + Hand z>0 Crop)\nneedle=0, tip=0, handle=0, ring_rim=1 pt"),
    ], 1):
        pts, pid = z["points"], z["part_id"]
        in_box = (
            (pts[:, 0] >= -0.28) & (pts[:, 0] <= 0.12) &
            (pts[:, 1] >= -0.22) & (pts[:, 1] <= 0.16) &
            (pts[:, 2] >= 0.78) & (pts[:, 2] <= 1.15)
        )
        ax = fig.add_subplot(1, 3, idx_panel, projection="3d")
        for pv in [0, 1, 6, 4, 5, 2, 3]:
            m = in_box & (pid == pv)
            if not m.any():
                continue
            p_sub = pts[m]
            if pv == 0 and len(p_sub) > 1800:
                rng = np.random.default_rng(0)
                p_sub = p_sub[rng.choice(len(p_sub), 1800, replace=False)]
            ax.scatter(p_sub[:, 0], p_sub[:, 1], p_sub[:, 2], c=pal[pv], s=sz[pv],
                       alpha=0.25 if pv == 0 else 0.92, edgecolors="none", depthshade=False)
        ax.set_xlim(-0.26, 0.10)
        ax.set_ylim(-0.22, 0.14)
        ax.set_zlim(0.78, 1.12)
        ax.view_init(elev=22, azim=-48)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_zticks([])
        ax.set_title(ttl, fontsize=9.5, fontweight="bold", pad=4)

    # Panel 3: Bar chart from E02 REPORT (align phase mean counts across demos 0-3, cleaned labels)
    ax3 = fig.add_subplot(1, 3, 3)
    stages = ["Full 256px\n(r256)", "Full 128px\n(r128)", "Adapt3R 32x32\n(no crop)", "Adapt3R Default\n(+hand z>0 crop)"]
    needle_vals = [180.0, 46.8, 2.5, 0.0]
    ring_vals = [89.0, 23.0, 1.6, 0.1]
    x = np.arange(len(stages))
    w = 0.35
    b1 = ax3.bar(x - w/2, needle_vals, w, color="#dc2626", label="Needle (shaft + tip)")
    b2 = ax3.bar(x + w/2, ring_vals, w, color="#f59e0b", label="Ring rim")
    ax3.set_yscale("symlog", linthresh=1.0)
    ax3.set_ylim(0, 400)
    ax3.set_xticks(x)
    ax3.set_xticklabels(stages, fontsize=8.5)
    ax3.set_ylabel("Mean surviving points per frame (symlog)", fontsize=8.5)
    ax3.set_title("Align Phase Critical Points Before Sampling\n(Bottleneck Occurs BEFORE FPS)", fontsize=9.5, fontweight="bold")
    ax3.grid(axis="y", alpha=0.5)
    for bar, val in zip(b1, needle_vals):
        ax3.text(bar.get_x() + bar.get_width()/2, val + 0.35, f"{val:.1f}" if val < 10 else f"{val:.0f}",
                 ha="center", va="bottom", fontsize=7.5, color="#991b1b", fontweight="bold")
    for bar, val in zip(b2, ring_vals):
        ax3.text(bar.get_x() + bar.get_width()/2, val + 0.35, f"{val:.1f}" if val < 10 else f"{val:.0f}",
                 ha="center", va="bottom", fontsize=7.5, color="#b45309", fontweight="bold")
    ax3.legend(frameon=False, fontsize=8, loc="upper right")

    from matplotlib.lines import Line2D
    leg = [
        Line2D([0], [0], marker="o", color="w", label="Needle / Tip (critical)", markerfacecolor="#dc2626", markersize=7),
        Line2D([0], [0], marker="o", color="w", label="Ring rim (critical)", markerfacecolor="#f59e0b", markersize=7),
        Line2D([0], [0], marker="o", color="w", label="Needle handle", markerfacecolor="#2563eb", markersize=6),
        Line2D([0], [0], marker="o", color="w", label="Tripod / Robot", markerfacecolor="#0d9488", markersize=6),
    ]
    fig.legend(handles=leg, loc="lower left", ncol=4, frameon=False, fontsize=8.5, bbox_to_anchor=(0.03, 0.01))
    fig.suptitle("E02 Pipeline Audit: Default Adapt3R 32x32 Grid + Hand Crop Discards the Needle & Ring", fontsize=11, fontweight="bold", y=0.98)
    plt.subplots_adjust(left=0.02, right=0.98, top=0.82, bottom=0.14, wspace=0.18)
    fig.savefig(os.path.join(FIGS_DIR, "e02_cloud_amputation.png"), dpi=180)
    plt.close(fig)


def gen_e03_charts() -> None:
    print("Generating E03 cost charts...")
    # 1. Speed & VRAM
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.2), dpi=180)
    labels = ["DataLoader\n(4 workers)", "DataLoader\n(0 workers)", "Train pos\nN=128", "Train pos\nN=512", "Train feat\nN=512 (def.)", "Train pos\nN=2048"]
    lat = [0.103, 0.213, 0.152, 0.179, 0.197, 0.310]
    cols = ["#64748b", "#94a3b8", "#3b82f6", "#2563eb", "#0284c7", "#1d4ed8"]
    bars = ax1.bar(labels, lat, color=cols, width=0.58)
    ax1.set_ylabel("Seconds per batch (batch=64)", fontsize=9.5)
    ax1.set_title("Per-Batch Latency: DataLoader vs. Policy Step\n(RTX 4060 8 GB, 100 Threading Demos)", fontsize=10, fontweight="bold")
    ax1.set_ylim(0, 0.38)
    ax1.grid(axis="y", alpha=0.5)
    ax1.tick_params(axis="x", labelsize=8)
    for b, v in zip(bars, lat):
        its = 1.0 / v
        ax1.text(b.get_x() + b.get_width()/2, v + 0.008, f"{v:.3f}s\n({its:.1f} it/s)", ha="center", va="bottom", fontsize=7.5)

    budgets = ["N=128\n(pos)", "N=512\n(pos / feat)", "N=2048\n(pos)", "Laptop VRAM\nCeiling"]
    vram = [2.3, 2.3, 3.1, 8.0]
    vcols = ["#10b981", "#10b981", "#f59e0b", "#cbd5e1"]
    vb = ax2.bar(budgets, vram, color=vcols, width=0.5)
    ax2.axhline(5.76, color="#ef4444", linestyle="--", linewidth=1.1, label="Available above ~2.24 GB desktop baseline")
    ax2.set_ylabel("Active Model VRAM (GB)", fontsize=9.5)
    ax2.set_title("Peak Model VRAM & Loss Flatness Across N", fontsize=10, fontweight="bold")
    ax2.set_ylim(0, 9.0)
    ax2.grid(axis="y", alpha=0.5)
    for b, v in zip(vb, vram):
        ax2.text(b.get_x() + b.get_width()/2, v + 0.18, f"{v:.1f} GB", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax2.text(0.5, 6.3, "Early 2-epoch loss across N=128/512/2048:\nidentical to 5 sig. digits (0.3668 -> 0.1127)\n-> confirms E02 (point tokens barely active)",
             ha="center", va="bottom", fontsize=8, bbox=dict(boxstyle="round,pad=0.35", facecolor="#fef3c7", edgecolor="#f59e0b"))
    ax2.legend(frameon=False, fontsize=8, loc="upper right")
    plt.tight_layout()
    fig.savefig(os.path.join(FIGS_DIR, "e03_speed_vram.png"), dpi=180)
    plt.close(fig)

    # 2. P4 GPU-h & Disk
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.2), dpi=180)
    setups = [
        "Full (1000 demos x 102 ep\n+ in-train rollouts)",
        "Reduced B (1000 demos\nx 20 ep, final eval)",
        "Reduced A (100 demos\nx 102 ep, final eval)",
        "Reduced C (200 demos\nx 50 ep, final eval)",
    ]
    n128 = np.array([15.47, 2.9 + 0.8, 1.5 + 0.8, 1.5 + 0.8])
    n512 = np.array([18.17, 3.5 + 0.8, 1.8 + 0.8, 1.7 + 0.8])
    n2048 = np.array([31.07, 6.0 + 0.8, 3.0 + 0.8, 3.0 + 0.8])
    # Full reported total is ~67 h (16+19+32)
    n128[0], n512[0], n2048[0] = 16.4, 19.1, 32.0
    y = np.arange(len(setups))
    ax1.barh(y, n128, color="#60a5fa", label="N=128")
    ax1.barh(y, n512, left=n128, color="#2563eb", label="N=512")
    ax1.barh(y, n2048, left=n128 + n512, color="#1e3a8a", label="N=2048")
    ax1.axvline(24, color="#dc2626", linestyle="--", linewidth=1.2, label="24 GPU-h local laptop cap")
    ax1.set_yticks(y)
    ax1.set_yticklabels(setups, fontsize=8.5)
    ax1.invert_yaxis()
    ax1.set_xlabel("Total GPU-Hours (3-Run N-Sweep)", fontsize=9.5)
    ax1.set_title("Projected 3-Run Sweep Runtime vs. Laptop Limit", fontsize=10, fontweight="bold")
    ax1.set_xlim(0, 79)
    ax1.grid(axis="x", alpha=0.5)
    totals = n128 + n512 + n2048
    for yi, tot in zip(y, totals):
        ax1.text(tot + 1.0, yi, f"~{tot:.1f} h", va="center", fontsize=8.5, fontweight="bold",
                 color="#b91c1c" if tot > 24 else "#0f172a")
    ax1.legend(frameon=False, fontsize=8, loc="lower right")

    cats = ["third_party\n(.venv + LIBERO)", "data\n(raw + n100)", "runs/E03\n(ckpt 1.12GB)", ".cache + .wslhome\n(CLIP + uv)"]
    gb = [9.5, 6.8, 1.12, 0.745]
    dcols = ["#475569", "#0ea5e9", "#f97316", "#94a3b8"]
    db = ax2.bar(cats, gb, color=dcols, width=0.52)
    ax2.set_ylabel("Disk Usage (GB)", fontsize=9.5)
    ax2.set_title("P3 Disk Footprint (~18.2 GB; full 1000-demo depth adds +34 GB)", fontsize=10, fontweight="bold")
    ax2.set_ylim(0, 11.2)
    ax2.grid(axis="y", alpha=0.5)
    ax2.tick_params(axis="x", labelsize=8)
    for b, v in zip(db, gb):
        ax2.text(b.get_x() + b.get_width()/2, v + 0.2, f"{v:.2f} GB" if v < 2 else f"{v:.1f} GB",
                 ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    plt.tight_layout()
    fig.savefig(os.path.join(FIGS_DIR, "e03_p4_budget_and_disk.png"), dpi=180)
    plt.close(fig)


def gen_e07_charts() -> None:
    print("Generating E07 anchor & occlusion charts...")
    phases = ["reach", "transport", "align", "insert"]
    x = np.arange(len(phases))

    # 1. Anchor distance + coverage
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.3), dpi=180)
    d_now_tip = [15.1, 13.4, 13.6, 13.6]
    d_fut16_tip = [14.0, 10.6, 11.5, 13.1]
    d_now_ring = [39.4, 26.3, 16.8, 14.5]
    d_goal_tip = [43.1, 16.5, 3.5, 1.1]
    ax1.plot(x, d_now_tip, "o-", lw=2, color="#64748b", label="now EE -> needle_tip")
    ax1.plot(x, d_fut16_tip, "s--", lw=2, color="#2563eb", label="fut16 EE -> needle_tip")
    ax1.plot(x, d_now_ring, "^:", lw=1.8, color="#94a3b8", label="now EE -> ring_rim")
    ax1.plot(x, d_goal_tip, "D-", lw=2.2, color="#dc2626", label="goal -> needle_tip")
    ax1.axhspan(0, 8, color="#dcfce7", alpha=0.6, label="8 cm anchor ball radius")
    ax1.set_xticks(x)
    ax1.set_xticklabels(phases, fontsize=9)
    ax1.set_ylabel("Mean Distance to Critical Part (cm)", fontsize=9.5)
    ax1.set_title("Why Future-EE Fails on Threading:\nGripper Holds Handle ~13.6 cm Behind Tip", fontsize=10, fontweight="bold")
    ax1.set_ylim(0, 46)
    ax1.grid(True, alpha=0.5)
    ax1.legend(frameon=False, fontsize=7.8, loc="upper right")

    series = [
        ("fps", [0.09, 0.10, 0.14, 0.11], "#94a3b8", "o-"),
        ("now_r08", [0.13, 0.13, 0.22, 0.18], "#64748b", "s-"),
        ("fut16_r08", [0.14, 0.21, 0.30, 0.22], "#3b82f6", "^--"),
        ("path16_r08", [0.17, 0.25, 0.32, 0.23], "#0284c7", "v--"),
        ("goal_r08", [0.64, 0.78, 0.82, 0.93], "#f59e0b", "D-"),
        ("now+goal_r08", [0.59, 0.81, 0.91, 0.97], "#16a34a", "o-"),
        ("centroid (oracle)", [0.35, 0.83, 0.98, 0.99], "#dc2626", "*-"),
    ]
    for name, vals, col, fmt in series:
        ax2.plot(x, vals, fmt, lw=2.1 if "goal" in name or "centroid" in name else 1.7, color=col, label=name)
    ax2.set_xticks(x)
    ax2.set_xticklabels(phases, fontsize=9)
    ax2.set_ylabel("Critical Coverage (r = 5 mm, N = 512)", fontsize=9.5)
    ax2.set_title("Threading Coverage by Phase (r128, N = 512)\nGoal Anchor Bridges the 13 cm Handle Gap", fontsize=10, fontweight="bold")
    ax2.set_ylim(0, 1.07)
    ax2.grid(True, alpha=0.5)
    ax2.legend(frameon=False, fontsize=7.8, loc="upper left", ncol=2)
    plt.tight_layout()
    fig.savefig(os.path.join(FIGS_DIR, "e07_anchor_dist_and_cov.png"), dpi=180)
    plt.close(fig)

    # 2. Occlusion memory
    gaps = [2, 4, 8, 16]
    xg = np.arange(len(gaps))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.1), dpi=180)
    for ax, title, data in [
        (ax1, "Synthetic Occlusion During TRANSPORT (N=512, tau=inf)", {
            "occluded (no mem)": [0.04, 0.04, 0.04, 0.04],
            "mem_id (static carry)": [0.78, 0.76, 0.75, 0.75],
            "mem_ee (gripper-rigid)": [0.32, 0.24, 0.20, 0.12],
            "mem_gt (per-part rigid)": [0.98, 0.95, 0.91, 0.86],
        }),
        (ax2, "Synthetic Occlusion During INSERT (N=512, tau=inf)", {
            "occluded (no mem)": [0.03, 0.03, 0.03, 0.03],
            "mem_id (static carry)": [0.88, 0.72, 0.57, 0.49],
            "mem_ee (gripper-rigid)": [0.88, 0.75, 0.62, 0.54],
            "mem_gt (per-part rigid)": [0.95, 0.92, 0.89, 0.82],
        }),
    ]:
        ax.plot(xg, data["occluded (no mem)"], "x:", color="#94a3b8", lw=2, label="No memory (occluded)")
        ax.plot(xg, data["mem_id (static carry)"], "o-", color="#f59e0b", lw=2, label="Static carry (mem_id)")
        ax.plot(xg, data["mem_ee (gripper-rigid)"], "s--", color="#3b82f6", lw=2, label="Gripper-rigid carry (mem_ee)")
        ax.plot(xg, data["mem_gt (per-part rigid)"], "D-", color="#16a34a", lw=2.3, label="Per-part carry (mem_gt)")
        ax.set_xticks(xg)
        ax.set_xticklabels([f"gap={g}" for g in gaps], fontsize=9)
        ax.set_ylim(0, 1.06)
        ax.set_ylabel("Coverage of True Unoccluded Critical Surface", fontsize=9)
        ax.set_title(title, fontsize=9.8, fontweight="bold")
        ax.grid(True, alpha=0.5)
        ax.legend(frameon=False, fontsize=8, loc="lower left")
    fig.suptitle("E07 Occlusion + Memory Test: Single Rigid Assumption Breaks When Held & Static Parts Both Exist", fontsize=10.8, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(os.path.join(FIGS_DIR, "e07_occlusion_memory.png"), dpi=180, bbox_inches="tight")
    plt.close(fig)


def gen_e08_charts() -> None:
    print("Generating E08 tool-tip anchor charts...")
    # 1. Coverage + release failure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.3), dpi=180)
    phases_t = ["transport", "align", "insert"]
    xt = np.arange(len(phases_t))
    w = 0.13
    methods_t = [
        ("fps", [0.10, 0.14, 0.11], "#94a3b8"),
        ("now_r08", [0.13, 0.22, 0.18], "#64748b"),
        ("goal_r08", [0.78, 0.82, 0.93], "#f59e0b"),
        ("now+goal", [0.81, 0.91, 0.97], "#3b82f6"),
        ("tip_r08", [0.34, 0.92, 0.94], "#8b5cf6"),
        ("tip+goal_r08", [0.98, 0.92, 0.94], "#16a34a"),
    ]
    for k, (name, vals, col) in enumerate(methods_t):
        off = (k - (len(methods_t) - 1) / 2) * w
        bars = ax1.bar(xt + off, vals, w, color=col, label=name)
        if name in ("now_r08", "tip+goal_r08"):
            for b, v in zip(bars, vals):
                ax1.text(b.get_x() + b.get_width()/2, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=7, fontweight="bold")
    ax1.set_xticks(xt)
    ax1.set_xticklabels(phases_t, fontsize=9.5)
    ax1.set_ylim(0, 1.22)
    ax1.set_ylabel("Critical Coverage (r128, N = 512)", fontsize=9.5)
    ax1.set_title("Threading Post-Grasp Coverage\ntip+goal Beats now+goal Across All Phases", fontsize=10, fontweight="bold")
    ax1.grid(axis="y", alpha=0.5)
    ax1.legend(frameon=False, fontsize=7.6, ncol=3, loc="upper left")

    phases_s = ["transport", "align", "insert", "released\n(all crit)", "released\n(nut rim only!)"]
    xs = np.arange(len(phases_s))
    w2 = 0.18
    methods_s = [
        ("fps", [0.08, 0.09, 0.11, 0.09, 0.09], "#94a3b8"),
        ("now_r08", [0.39, 0.35, 0.35, 0.27, 0.25], "#64748b"),
        ("tip_r08 (carried)", [0.72, 0.96, 0.93, 0.68, 0.43], "#8b5cf6"),
        ("tip+goal_r08", [0.95, 0.98, 0.96, 0.87, 0.69], "#16a34a"),
        ("tip_true (oracle)", [0.73, 0.97, 0.92, 0.63, 0.84], "#dc2626"),
    ]
    # Note: for released nut rim only, exact REPORT numbers: tip=0.43, tip_true=0.84, goal=0.69 (show goal/tip+goal note)
    for k, (name, vals, col) in enumerate(methods_s):
        if name == "now_r08":
            vals = [0.39, 0.35, 0.35, 0.27, np.nan]
        elif name == "fps":
            vals = [0.08, 0.09, 0.11, 0.09, np.nan]
        elif name == "tip+goal_r08":
            vals = [0.95, 0.98, 0.96, 0.87, 0.69]  # label note
        off = (k - 2) * w2
        bars = ax2.bar(xs + off, vals, w2, color=col, label=name if name != "tip+goal_r08" else "tip+goal / goal (on rim)")
        for b, v in zip(bars, vals):
            if np.isfinite(v) and b.get_x() > 3.2 and name in ("tip_r08 (carried)", "tip_true (oracle)"):
                ax2.text(b.get_x() + b.get_width()/2, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax2.axvline(2.5, color="#ef4444", linestyle="--", lw=1.1)
    ax2.text(3.45, 0.96, "Gripper opens ->\ncarried tip drifts\n8-10 cm upward!", fontsize=8, color="#b91c1c", ha="center",
             bbox=dict(boxstyle="round,pad=0.25", facecolor="#fee2e2", edgecolor="#ef4444"))
    ax2.set_xticks(xs)
    ax2.set_xticklabels(phases_s, fontsize=8.5)
    ax2.set_ylim(0, 1.12)
    ax2.set_ylabel("Coverage (r128, N = 512)", fontsize=9.5)
    ax2.set_title("Square Phase Coverage & Post-Release Drift\n(Requires Gripper-Opening Gate)", fontsize=10, fontweight="bold")
    ax2.grid(axis="y", alpha=0.5)
    ax2.legend(frameon=False, fontsize=7.5, loc="lower left")
    plt.tight_layout()
    fig.savefig(os.path.join(FIGS_DIR, "e08_tip_coverage_and_release.png"), dpi=180)
    plt.close(fig)

    # 2. Noise vs ball radius
    noise = ["exact\n(0 mm)", "2 mm\n1 deg", "5 mm\n3 deg", "10 mm\n5 deg", "20 mm\n10 deg"]
    xn = np.arange(len(noise))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.0), dpi=180)
    ax1.plot(xn, [1.00, 1.00, 1.00, 1.00, 1.00], "o-", lw=2.3, color="#16a34a", label="tip r=8 cm (align)")
    ax1.plot(xn, [1.00, 1.00, 1.00, 1.00, 1.00], "s--", lw=2, color="#2563eb", label="tip r=4 cm (align)")
    ax1.plot(xn, [1.00, 1.00, 1.00, 1.00, 0.91], "d:", lw=2, color="#0284c7", label="tip r=4 cm (insert)")
    ax1.plot(xn, [0.99, 0.99, 0.99, 0.93, 0.61], "^-", lw=2.1, color="#f59e0b", label="tip r=2 cm (align)")
    ax1.plot(xn, [0.91, 0.92, 0.92, 0.73, 0.46], "v-", lw=2.1, color="#dc2626", label="tip r=2 cm (insert)")
    ax1.set_xticks(xn); ax1.set_xticklabels(noise, fontsize=8.5)
    ax1.set_ylim(0.35, 1.06)
    ax1.set_ylabel("Needle-Tip Part Coverage", fontsize=9.5)
    ax1.set_title("Needle-Tip Coverage vs. Pose Noise & Ball Radius", fontsize=10, fontweight="bold")
    ax1.grid(True, alpha=0.5)
    ax1.legend(frameon=False, fontsize=8, loc="lower left")

    ax2.plot(xn, [0.92, 0.93, 0.93, 0.92, 0.92], "o-", lw=2.3, color="#16a34a", label="tip r=8 cm (align total)")
    ax2.plot(xn, [0.94, 0.94, 0.94, 0.94, 0.93], "s-", lw=2.0, color="#15803d", label="tip r=8 cm (insert total)")
    ax2.plot(xn, [0.61, 0.60, 0.59, 0.60, 0.57], "^--", lw=2.0, color="#2563eb", label="tip r=4 cm (align total)")
    ax2.plot(xn, [0.79, 0.79, 0.79, 0.76, 0.66], "d--", lw=2.0, color="#0284c7", label="tip r=4 cm (insert total)")
    ax2.plot(xn, [0.28, 0.28, 0.27, 0.28, 0.25], "v:", lw=2.0, color="#dc2626", label="tip r=2 cm (align total)")
    ax2.set_xticks(xn); ax2.set_xticklabels(noise, fontsize=8.5)
    ax2.set_ylim(0.15, 1.05)
    ax2.set_ylabel("All Critical Parts Coverage (Needle + Ring)", fontsize=9.5)
    ax2.set_title("8 cm Ball Absorbs 20 mm/10 deg Error & 14 mm Grasp Slip\n(Tight <=4 cm Balls Lose Coverage Unless Budget Is Split)", fontsize=9.8, fontweight="bold")
    ax2.grid(True, alpha=0.5)
    ax2.legend(frameon=False, fontsize=8, loc="center right")
    plt.tight_layout()
    fig.savefig(os.path.join(FIGS_DIR, "e08_noise_vs_ball_radius.png"), dpi=180)
    plt.close(fig)


def gen_e10_charts() -> None:
    print("Generating E10 survival & paired thin-term charts...")
    # 1. Baseline survival vs allocations
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.3), dpi=180)
    names = ["DP3 def\nN=512", "DP3 def\nN=1024", "iDP3 def\nN=4096", "EE ball\nN=512", "EE only\nN=512", "tip+goal\nN=512", "mask_fps\nN=512"]
    x = np.arange(len(names))
    w = 0.36
    # Threading insert
    thr_ideal = [0.10, 0.18, 0.42, 0.18, 0.11, 0.94, 1.00]
    thr_sgm640 = [0.09, 0.15, 0.35, 0.16, 0.10, 0.76, 0.75]
    # Wait use exact ranges/means from E10 REPORT §3-4:
    # Threading insert ideal: DP3 512=0.10, DP3 1024=0.18, iDP3 4096=0.42, EE ball 512=0.18, EE only ~0.12 (0.06-0.17), tip+goal=0.94, mask_fps=1.00
    # sgm640: DP3 1024 ~0.15 (0.14-0.21), iDP3 4096 ~0.35 (0.34-0.38), mask_fps 512=0.75, tip+goal=0.76 (ceiling 0.82 at N=1024)
    # Square align ideal: DP3 512=0.08, DP3 1024=0.19, iDP3 4096=0.53, EE ball 512=0.36, EE only=0.33, tip+goal=0.97, mask_fps=1.00
    # Square align sgm640: mask_fps 512=0.90, tip+goal=0.94, iDP3 4096 ~0.48 (0.44-0.50), DP3 1024 ~0.17
    sq_ideal = [0.08, 0.19, 0.53, 0.36, 0.33, 0.97, 1.00]
    sq_sgm640 = [0.08, 0.17, 0.48, 0.33, 0.31, 0.94, 0.90]

    for ax, ttl, id_v, deg_v in [
        (ax1, "Threading (insert phase): Critical Coverage\nSampling Loses ~80% at Baseline; Sensor Ceiling = 0.82 at 640px", thr_ideal, thr_sgm640),
        (ax2, "Square (align phase): Critical Coverage\nMask-Free tip+goal (512) Doubles iDP3 (4096) at 1/8 Budget", sq_ideal, sq_sgm640),
    ]:
        b1 = ax.bar(x - w/2, id_v, w, color="#2563eb", label="Ideal depth (128 px)")
        b2 = ax.bar(x + w/2, deg_v, w, color="#f59e0b", label="Degraded D415 SGM (640x360)")
        ax.set_xticks(x); ax.set_xticklabels(names, fontsize=8)
        ax.set_ylim(0, 1.12)
        ax.set_ylabel("Critical Surface Coverage (r = 5 mm)", fontsize=9.5)
        ax.set_title(ttl, fontsize=9.6, fontweight="bold")
        ax.grid(axis="y", alpha=0.5)
        for b, v in zip(b1, id_v):
            ax.text(b.get_x() + b.get_width()/2, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=7.2, color="#1e3a8a", fontweight="bold")
        ax.legend(frameon=False, fontsize=8, loc="upper left")
    plt.tight_layout()
    fig.savefig(os.path.join(FIGS_DIR, "e10_baseline_vs_allocations.png"), dpi=180)
    plt.close(fig)

    # 2. Paired thin term delta
    fig, ax = plt.subplots(figsize=(10.5, 4.2), dpi=180)
    conds = [
        "Threading · Ideal · q90 · N=512",
        "Threading · Ideal · q90 · N=1024",
        "Threading · SGM640 · q90 · N=512",
        "Threading · Ideal · q40 (starved) · N=512",
        "Threading · SGM640 · q40 (starved) · N=512",
        "Threading · SGM640 · q40 (starved) · N=1024",
        "Square · Ideal · q90 · N=512",
        "Square · Ideal · q40 (starved) · N=512",
        "Square · SGM640 · q40 (starved) · N=512",
    ]
    deltas = [-0.001, 0.000, +0.045, +0.149, +0.084, +0.105, -0.004, -0.043, -0.032]
    notes = [
        "0 / 26 / 426 tied (quota suffices)",
        "all tied (0.000)",
        "down-weights moved table pts",
        "427 / 5 / 20 wins (rod favored)",
        "strong gain on thin rod",
        "389 / 14 / 49 wins",
        "0 / 130 / 155 (negligible)",
        "0 / 253 / 32 losses (chases plate edges)",
        "chases edges & loses",
    ]
    y = np.arange(len(conds))
    cols = ["#16a34a" if d > 0.01 else ("#dc2626" if d < -0.01 else "#94a3b8") for d in deltas]
    ax.barh(y, deltas, color=cols, height=0.6)
    ax.axvline(0, color="#334155", linewidth=1.0)
    ax.set_yticks(y); ax.set_yticklabels(conds, fontsize=8.8)
    ax.invert_yaxis()
    ax.set_xlim(-0.085, 0.28)
    ax.set_xlabel("Paired Delta Coverage = (Mask + kNN Linearity Thin) - (Mask Only at Equal Quota)", fontsize=9.2)
    ax.set_title("E10 Paired Ablation of kNN Thin Term: Zero Gain at Sufficient Quota, Hurts Plate-Like Square", fontsize=10.2, fontweight="bold")
    ax.grid(axis="x", alpha=0.5)
    for yi, d, note in zip(y, deltas, notes):
        if d >= 0:
            ax.text(d + 0.005, yi, f"{d:+.3f}  ({note})", va="center", ha="left", fontsize=8, color="#0f172a")
        else:
            ax.text(0.005, yi, f"{d:+.3f}  ({note})", va="center", ha="left", fontsize=8, color="#991b1b" if d < -0.01 else "#475569")
    plt.tight_layout()
    fig.savefig(os.path.join(FIGS_DIR, "e10_thin_term_paired.png"), dpi=180)
    plt.close(fig)


def gen_e12_shift() -> None:
    print("Generating e12_e11_vs_e12_shift.png...")
    fig, ax = plt.subplots(figsize=(9.8, 4.4), dpi=180)
    policies = [
        "Adapt3R xyz-only\n(E11, N=1024, 100 demos)",
        "DP3 + LayerNorm\n(E11, N=1024, 100 demos)",
        "GT-State Diffusion Policy\n(E12, 28-D poses, 100 demos)",
    ]
    strict_ok = np.array([0, 0, 18])        # Note DP3 raw sim had 1/100 non-strict
    no_grasp = np.array([87, 87, 16])
    ring_fail = np.array([3, 4, 50])        # E12 report: reached-not-threaded 3-4% -> 50%
    other_fail = np.array([10, 9, 16])      # drop / missed plane / remainder

    x = np.arange(len(policies))
    w = 0.45
    ax.bar(x, strict_ok, w, color="#16a34a", label="Strict threaded-through success")
    ax.bar(x, ring_fail, w, bottom=strict_ok, color="#f59e0b", label="Reached ring & failed insertion (contact p50 11.6 mm off)")
    ax.bar(x, other_fail, w, bottom=strict_ok + ring_fail, color="#94a3b8", label="Other post-grasp failure / never reached")
    ax.bar(x, no_grasp, w, bottom=strict_ok + ring_fail + other_fail, color="#dc2626", label="Failed before grasp (no_grasp)")

    ax.set_xticks(x); ax.set_xticklabels(policies, fontsize=9)
    ax.set_ylim(0, 134)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("Percentage of 100 Eval Rollouts (%)", fontsize=9.5)
    ax.set_title("E11 vs. E12 Failure Breakdown:\nTrue State Shifts Failures from Grasp (87%->16%) to Ring Contact (50%)",
                 fontsize=10, fontweight="bold")
    ax.grid(axis="y", alpha=0.4)
    for xi, ok, rf, ng in zip(x, strict_ok, ring_fail, no_grasp):
        ax.text(xi, max(ok/2, 3), f"{ok}% strict", ha="center", va="center", fontsize=8.5, fontweight="bold",
                color="white" if ok > 10 else "#15803d")
        if rf >= 10:
            ax.text(xi, ok + rf/2, f"{rf}% ring fail", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#78350f")
        ax.text(xi, ok + rf + other_fail[xi] + ng/2, f"{ng}% no-grasp", ha="center", va="center", fontsize=8.5, fontweight="bold", color="white")
    ax.text(1.0, 102, "*E11 raw sim logged 1/100 DP3\n(E12 check: tip never passed ring)", ha="center", va="bottom", fontsize=7.5, color="#475569")
    ax.legend(frameon=False, fontsize=8, loc="upper center", ncol=2)
    plt.tight_layout()
    fig.savefig(os.path.join(FIGS_DIR, "e12_e11_vs_e12_shift.png"), dpi=180)
    plt.close(fig)


def gen_e15_visuals() -> None:
    print("Generating E15 3D cloud coarsening & filmstrip...")
    with open(os.path.join(REPO, "runs", "E15_sam2act_local_coarsening", "web", "data", "clouds.json"), "r", encoding="utf-8") as f:
        cdata = json.load(f)
    step = cdata["steps"][0]
    conds = [
        ("none", "Unmodified Cloud (none)\nSuccess 69/75 (92%)"),
        ("coarse10", "Critical Box Coarsened 10 mm\nSuccess 51/75 (68%, p=0.0001)"),
        ("coarse20", "Critical Box Coarsened 20 mm\nSuccess 29/75 (39%)"),
        ("ctrl10", "Non-Critical Control Box 10 mm\nSuccess 70/75 (93%)"),
    ]
    fig = plt.figure(figsize=(14.4, 4.1), dpi=180)
    for i, (cid, ttl) in enumerate(conds, 1):
        n = step["n"][cid]
        raw = base64.b64decode(step["b64"][cid])
        pc = np.frombuffer(raw[:n * 12], dtype=np.float32).reshape(n, 3)
        rgb = np.frombuffer(raw[n * 12:n * 15], dtype=np.uint8).reshape(n, 3) / 255.0
        ax = fig.add_subplot(1, 4, i, projection="3d")
        if len(pc) > 12000:
            rng = np.random.default_rng(i)
            sel = rng.choice(len(pc), 12000, replace=False)
            pc, rgb = pc[sel], rgb[sel]
        ax.scatter(pc[:, 0], pc[:, 1], pc[:, 2], c=rgb, s=6 if "coarse20" not in cid else 18,
                   alpha=0.88, edgecolors="none", depthshade=False)
        ax.set_xlim(-0.18, 0.18)
        ax.set_ylim(-0.18, 0.18)
        ax.set_zlim(-0.10, 0.14)
        ax.view_init(elev=36, azim=-46)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
        ax.set_title(f"{ttl}\n(cropped pts = {n})", fontsize=8.8, fontweight="bold", pad=4)
    fig.suptitle("E15 Input Point Clouds (SAM2Act Insert Peg, Step 0): Ring Shape Preserved vs. 10-20 mm Voxel Coarsening",
                 fontsize=10.8, fontweight="bold", y=0.97)
    plt.subplots_adjust(left=0.01, right=0.99, top=0.75, bottom=0.03, wspace=0.02)
    fig.savefig(os.path.join(FIGS_DIR, "e15_cloud_coarsening_3d.png"), dpi=180)
    plt.close(fig)

    # Video filmstrip
    vdir = os.path.join(REPO, "runs", "E15_sam2act_local_coarsening", "web", "videos")
    rows = [
        ("none\n(SUCCESS)", "peg_ep1_none.mp4"),
        ("coarse20\n(FAIL)", "peg_ep1_coarse20.mp4"),
        ("ctrl10\n(SUCCESS)", "peg_ep1_ctrl10.mp4"),
    ]
    fracs = [0.02, 0.25, 0.50, 0.75, 0.96]
    fig, axes = plt.subplots(3, 5, figsize=(13.6, 5.2), dpi=160)
    for r_idx, (rlabel, vname) in enumerate(rows):
        cap = cv2.VideoCapture(os.path.join(vdir, vname))
        total = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        for c_idx, fr in enumerate(fracs):
            fnum = min(total - 1, max(0, int(round(fr * (total - 1)))))
            cap.set(cv2.CAP_PROP_POS_FRAMES, fnum)
            ok, frame = cap.read()
            ax = axes[r_idx, c_idx]
            if ok:
                rgb_im = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                ax.imshow(rgb_im)
            ax.set_xticks([]); ax.set_yticks([])
            if r_idx == 0:
                ax.set_title(f"t ~ {int(round(fr * 100))}%", fontsize=9.5, fontweight="bold")
            if c_idx == 0:
                ax.set_ylabel(rlabel, fontsize=9.2, fontweight="bold", labelpad=8)
        cap.release()
    fig.suptitle("E15 SAM2Act Insert Peg Ep 1: none & ctrl10 Seat Cleanly; Critical 20 mm Coarsening Skews Grasp Yaw -> Catches on Pillar",
                 fontsize=10.5, fontweight="bold", y=0.97)
    plt.subplots_adjust(left=0.06, right=0.99, top=0.87, bottom=0.03, wspace=0.03, hspace=0.08)
    fig.savefig(os.path.join(FIGS_DIR, "e15_rollout_filmstrip.png"), dpi=160)
    plt.close(fig)


def copy_videos() -> None:
    print("Copying representative rollout videos...")
    vids = [
        ("runs/E14_relpose_sensitivity/viz/200014/200014.mp4", "e14_200014.mp4"),
        ("runs/E15_sam2act_local_coarsening/web/videos/peg_ep1_none.mp4", "e15_peg_ep1_none.mp4"),
        ("runs/E15_sam2act_local_coarsening/web/videos/peg_ep1_coarse20.mp4", "e15_peg_ep1_coarse20.mp4"),
        ("runs/E15_sam2act_local_coarsening/web/videos/peg_ep1_ctrl10.mp4", "e15_peg_ep1_ctrl10.mp4"),
    ]
    for src_rel, dst_name in vids:
        shutil.copy2(os.path.join(REPO, src_rel), os.path.join(VIDS_DIR, dst_name))


def main() -> None:
    ensure_dirs()
    copy_existing_figures()
    gen_e01_qual_3d()
    gen_e02_cloud_amputation()
    gen_e03_charts()
    gen_e07_charts()
    gen_e08_charts()
    gen_e10_charts()
    gen_e12_shift()
    gen_e15_visuals()
    copy_videos()

    figs = sorted(os.listdir(FIGS_DIR))
    vids = sorted(os.listdir(VIDS_DIR))
    fig_mb = sum(os.path.getsize(os.path.join(FIGS_DIR, f)) for f in figs) / (1024 * 1024)
    vid_mb = sum(os.path.getsize(os.path.join(VIDS_DIR, v)) for v in vids) / (1024 * 1024)
    print(f"Done: {len(figs)} PNGs ({fig_mb:.2f} MB), {len(vids)} MP4s ({vid_mb:.2f} MB).")


if __name__ == "__main__":
    main()
