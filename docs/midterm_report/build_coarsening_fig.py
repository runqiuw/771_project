"""Generate a clean single-column 2x2 qualitative figure for the CS 771 midterm report.

Reads only existing repository outputs:
- Point clouds: runs/E15_sam2act_local_coarsening/web/data/clouds.json (step 0)
- Rollout close-ups: runs/E15_sam2act_local_coarsening/web/videos/peg_ep1_{none,coarse20}.mp4

Outputs:
- docs/midterm_report/fig_local_coarsening.png (300 dpi preview)
- docs/midterm_report/fig_local_coarsening.pdf (vector-text PDF for Overleaf)
"""
from __future__ import annotations

import base64
import json
import os

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT_DIR = os.path.dirname(os.path.abspath(__file__))
CLOUDS_PATH = os.path.join(
    REPO, "runs", "E15_sam2act_local_coarsening", "web", "data", "clouds.json"
)
VIDEOS_DIR = os.path.join(
    REPO, "runs", "E15_sam2act_local_coarsening", "web", "videos"
)


def load_ring_crop(step: dict, cond: str, half_xy: float = 0.085, half_z: float = 0.030):
    """Extract points and normalized RGB in a wide box around the ring center before projection."""
    center = np.asarray(step["ring"], dtype=np.float32) - np.asarray(
        step["centre"], dtype=np.float32
    )
    n = int(step["n"][cond])
    raw = base64.b64decode(step["b64"][cond])
    pts = np.frombuffer(raw[: 12 * n], dtype=np.float32).reshape(n, 3) - center
    rgb = np.frombuffer(raw[12 * n : 15 * n], dtype=np.uint8).reshape(n, 3) / 255.0
    keep = (
        (np.abs(pts[:, 0]) <= half_xy)
        & (np.abs(pts[:, 1]) <= half_xy)
        & (np.abs(pts[:, 2]) <= half_z)
    )
    return pts[keep], rgb[keep]


def project_oblique(pts: np.ndarray, elev_deg: float = 68.0, azim_deg: float = -25.0):
    """Orthographic 3D-to-2D projection with back-to-front depth ordering."""
    az = np.deg2rad(azim_deg)
    el = np.deg2rad(elev_deg)
    ca, sa = np.cos(az), np.sin(az)
    ce, se = np.cos(el), np.sin(el)

    x1 = ca * pts[:, 0] + sa * pts[:, 1]
    y1 = -sa * pts[:, 0] + ca * pts[:, 1]
    z1 = pts[:, 2]

    u = x1
    v = se * y1 + ce * z1
    toward_cam = -ce * y1 + se * z1
    order = np.argsort(toward_cam)
    return u[order], v[order], order


def load_closeup_frame(video_name: str, frame_idx: int) -> np.ndarray:
    """Read a clean 270x270 right-pane close-up frame (free of left-pane overlays)."""
    path = os.path.join(VIDEOS_DIR, video_name)
    cap = cv2.VideoCapture(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, min(frame_idx, total - 1)))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"Failed to read frame {frame_idx} from {path}")
    crop = frame[:, 480:750]
    return cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)


def main() -> None:
    with open(CLOUDS_PATH, "r", encoding="utf-8") as f:
        step0 = json.load(f)["steps"][0]

    pts_orig, rgb_orig = load_ring_crop(step0, "none")
    pts_c20, rgb_c20 = load_ring_crop(step0, "coarse20")

    im_orig = load_closeup_frame("peg_ep1_none.mp4", 98)
    im_c20 = load_closeup_frame("peg_ep1_coarse20.mp4", 80)

    # Sized at 2x CVPR column width (6.56 in -> scaled to ~3.28 in in two-column layout)
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(6.56, 5.55),
        dpi=300,
    )

    col_titles = ["Original input", "Critical region, 20 mm"]
    cloud_data = [
        (pts_orig, rgb_orig),
        (pts_c20, rgb_c20),
    ]

    # Tight square camera-plane crop (+/- 43 mm) around ring center so table fills the frame cleanly
    lim = 0.043
    for col_idx, (pts, rgb) in enumerate(cloud_data):
        ax = axes[0, col_idx]
        u, v, order = project_oblique(pts, elev_deg=68.0, azim_deg=-25.0)
        col_ord = rgb[order]
        ax.set_facecolor("#f8fafc")
        ax.scatter(
            u,
            v,
            c=col_ord,
            s=18,
            alpha=0.95,
            edgecolors="#1e293b",
            linewidths=0.22,
            rasterized=False,
        )
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#cbd5e1")
            sp.set_linewidth(1.0)
        ax.set_title(
            col_titles[col_idx],
            fontsize=13.0,
            fontweight="bold",
            pad=7,
            color="#0f172a",
        )

    # Crisp 20 mm scale bar with soft light card backing inside bottom-left corner of top-left panel
    ax_tl = axes[0, 0]
    pad_box = mpatches.FancyBboxPatch(
        (-0.0405, -0.0405),
        0.027,
        0.0135,
        boxstyle="round,pad=0.001,rounding_size=0.002",
        facecolor="white",
        edgecolor="#cbd5e1",
        linewidth=0.7,
        alpha=0.92,
        zorder=4,
    )
    ax_tl.add_patch(pad_box)
    sb_x0, sb_y0 = -0.037, -0.0365
    ax_tl.plot([sb_x0, sb_x0 + 0.020], [sb_y0, sb_y0], color="#0f172a", lw=2.0, zorder=5)
    ax_tl.plot(
        [sb_x0, sb_x0],
        [sb_y0 - 0.0016, sb_y0 + 0.0016],
        color="#0f172a",
        lw=1.5,
        zorder=5,
    )
    ax_tl.plot(
        [sb_x0 + 0.020, sb_x0 + 0.020],
        [sb_y0 - 0.0016, sb_y0 + 0.0016],
        color="#0f172a",
        lw=1.5,
        zorder=5,
    )
    ax_tl.text(
        sb_x0 + 0.010,
        sb_y0 + 0.0022,
        "20 mm",
        ha="center",
        va="bottom",
        fontsize=9.6,
        fontweight="bold",
        color="#0f172a",
        zorder=5,
    )

    rollouts = [
        (im_orig, "Seated cleanly (success)", "#15803d"),
        (im_c20, "Skewed yaw catches peg (fail)", "#b91c1c"),
    ]
    for col_idx, (im, badge_text, badge_color) in enumerate(rollouts):
        ax = axes[1, col_idx]
        ax.imshow(im)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#cbd5e1")
            sp.set_linewidth(1.0)
        ax.text(
            0.5,
            0.045,
            badge_text,
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            fontsize=9.2,
            fontweight="bold",
            color="white",
            bbox={
                "boxstyle": "round,pad=0.24",
                "facecolor": badge_color,
                "edgecolor": "none",
                "alpha": 0.92,
            },
        )

    plt.subplots_adjust(
        left=0.105, right=0.99, top=0.925, bottom=0.02, wspace=0.055, hspace=0.07
    )

    # Align rotated row labels cleanly to exact row axes centers
    pos_top = axes[0, 0].get_position()
    pos_bot = axes[1, 0].get_position()
    fig.text(
        0.045,
        0.5 * (pos_top.y0 + pos_top.y1),
        "Ring point cloud\n(same observation)",
        rotation=90,
        ha="center",
        va="center",
        fontsize=10.5,
        fontweight="bold",
        color="#334155",
    )
    fig.text(
        0.045,
        0.5 * (pos_bot.y0 + pos_bot.y1),
        "Placement outcome\n(rollout example)",
        rotation=90,
        ha="center",
        va="center",
        fontsize=10.5,
        fontweight="bold",
        color="#334155",
    )

    png_out = os.path.join(OUT_DIR, "fig_local_coarsening.png")
    pdf_out = os.path.join(OUT_DIR, "fig_local_coarsening.pdf")
    fig.savefig(png_out, dpi=300, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(pdf_out, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"Saved:\n  {png_out}\n  {pdf_out}")


if __name__ == "__main__":
    main()
