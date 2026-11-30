"""Compose pipeline_viz.py captures into videos: raw cameras -> fused cloud -> stage-1 / stage-2 re-renders.

usage: python compose_pipeline.py --tag pipeline_ep11 [--hold 2.0]
writes runs/E15_sam2act_local_coarsening/pipeline_videos/ep<N>_<cond>.mp4 and ep<N>_side_by_side.mp4
"""
import argparse
import glob
import json
import os

import cv2
import imageio
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "..", "..", "runs", "E15_sam2act_local_coarsening")
W = 1280
BG = (24, 28, 32)
INK = (230, 236, 240)
MUTED = (150, 160, 168)
ACC = (60, 190, 200)
CAMS = ["front", "left_shoulder", "right_shoulder", "wrist"]
VIEW1 = ["top", "front", "side"]  # order of RVT-2's three orthographic cameras


def text(img, s, xy, scale=0.55, color=INK, thick=1):
    cv2.putText(img, s, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def look_at(eye, target):
    z = np.asarray(target, float) - np.asarray(eye, float)
    z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.stack([x, y, z]), np.asarray(eye, float)  # rows: camera axes in world


def splat(pc, rgb, eye, target, size, fov_deg, px=2, boxes=()):
    """Perspective point splatting with a painter's sort (far first)."""
    Rc, t = look_at(eye, target)
    p = (pc - t) @ Rc.T
    keep = p[:, 2] > 0.05
    p, c = p[keep], rgb[keep]
    w, h = size
    f = 0.5 * w / np.tan(np.radians(fov_deg) / 2)
    u = (f * p[:, 0] / p[:, 2] + w / 2).astype(int)
    v = (f * p[:, 1] / p[:, 2] + h / 2).astype(int)
    order = np.argsort(-p[:, 2])
    img = np.full((h, w, 3), 40, np.uint8)
    for dx in range(px):
        for dy in range(px):
            uu, vv = u[order] + dx, v[order] + dy
            ok = (uu >= 0) & (uu < w) & (vv >= 0) & (vv < h)
            img[vv[ok], uu[ok]] = c[order][ok]
    # critical boxes as wireframes
    for b in boxes:
        R, ctr, half = b[:9].reshape(3, 3), b[9:12], b[12:15]
        corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * half
        cw = corners @ R.T + ctr
        q = (cw - t) @ Rc.T
        if (q[:, 2] <= 0.05).any():
            continue
        uv = np.stack([f * q[:, 0] / q[:, 2] + w / 2, f * q[:, 1] / q[:, 2] + h / 2], 1).astype(int)
        for i in range(8):
            for j in range(i + 1, 8):
                if bin(i ^ j).count("1") == 1:
                    cv2.line(img, tuple(uv[i]), tuple(uv[j]), (255, 140, 0), 1, cv2.LINE_AA)
    return img


def with_heat(rgb, heat, size):
    h = heat.astype(np.float32)
    h = h / (h.max() + 1e-9)
    im = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_NEAREST)
    hm = cv2.resize(h, (size, size), interpolation=cv2.INTER_LINEAR)
    col = cv2.applyColorMap((hm * 255).astype(np.uint8), cv2.COLORMAP_JET)[:, :, ::-1]
    a = (np.clip(hm, 0, 1) * 0.65)[..., None]
    out = (im * (1 - a) + col * a).astype(np.uint8)
    y, x = np.unravel_index(np.argmax(h), h.shape)
    s = size / h.shape[0]
    cv2.circle(out, (int((x + .5) * s), int((y + .5) * s)), 9, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def section(title, body, sub=""):
    bar = np.full((34, W, 3), BG, np.uint8)
    text(bar, title, (16, 23), 0.62, ACC, 1)
    if sub:
        text(bar, sub, (16 + 11 * len(title), 23), 0.5, MUTED)
    pad = (W - body.shape[1]) // 2
    body = np.pad(body, ((0, 0), (pad, W - body.shape[1] - pad), (0, 0)), constant_values=BG[0])
    return np.concatenate([bar, body], 0)


def hgap(imgs, gap=12):
    out = []
    for i, im in enumerate(imgs):
        out.append(im)
        if i < len(imgs) - 1:
            out.append(np.full((im.shape[0], gap, 3), BG, np.uint8))
    return np.concatenate(out, 1)


def labelled(im, s):
    im = im.copy()
    cv2.rectangle(im, (0, 0), (len(s) * 9 + 12, 22), (0, 0, 0), -1)
    text(im, s, (6, 16), 0.48, INK)
    return im


def zoom_cam(z):
    """Follow the critical region: look at the centre of its boxes from the side away from the robot."""
    ctr = z["crit_boxes"][:, 9:12].mean(0)
    span = np.ptp(z["crit_boxes"][:, 9:12], axis=0)[:2].max() if len(z["crit_boxes"]) > 1 else 0.0
    return ctr + np.array([0.30, -0.22, 0.26]) * (1.0 + 2.0 * span), ctr


def frame(z, meta, k, n, cam_full):
    cond, ep = meta["cond"], meta["ep"]
    act = z["act"]
    head = np.full((64, W, 3), BG, np.uint8)
    name = {"none": "unmodified input", "coarse20": "LoD: ring + target-pillar top voxelized to 20 mm"}.get(cond, cond)
    text(head, f"SAM2Act perception pipeline  |  episode {ep}: \"{meta['lang']}\"", (16, 26), 0.66, INK, 1)
    text(head, f"condition: {cond} ({name})   keyframe {k + 1}/{n}   predicted gripper: "
               f"{'open' if round(act[7]) else 'closed'}   predicted xyz (mm): "
               f"{', '.join(str(int(round(1000 * x))) for x in act[:3])}", (16, 52), 0.5, MUTED)
    raw = hgap([labelled(cv2.resize(z[f"raw_{c}"].transpose(1, 2, 0), (296, 296), interpolation=cv2.INTER_NEAREST), c)
                for c in CAMS])
    pc, rgb = z["pc"], z["pc_rgb"]
    full = labelled(splat(pc, rgb, *cam_full, (614, 400), 50, 1), f"whole cloud, {len(pc)} points")
    zoom = labelled(splat(pc, rgb, *zoom_cam(z), (614, 400), 40, 2, z["crit_boxes"]),
                    f"ring + target pillar; {meta['n_crit'][k]} points in the critical region")
    s1 = hgap([labelled(with_heat(z["s1_rgb"][v], z["s1_heat"][v], 400), VIEW1[v]) for v in range(3)])
    s2 = hgap([labelled(with_heat(z["s2_rgb"][v], z["s2_heat"][v], 400), VIEW1[v] + " (zoom x4)") for v in range(3)])
    rows = [head,
            section("1  Raw RLBench cameras", raw, "   4 x 128 px RGB-D (RGB shown); back-projected with depth into one cloud"),
            section("2  Fused point cloud", hgap([full, zoom]), "   what the policy sees; orange = critical-region boxes (the LoD target)"),
            section("3  Stage 1: re-rendered virtual views + heatmap", s1, "   3 orthographic views, 224 px over 1 m (~4.5 mm/px)"),
            section("4  Stage 2: re-rendered around the stage-1 estimate + heatmap", s2, "   zoom x4, ~1.1 mm/px; this picks the keypose")]
    img = np.concatenate(rows, 0)
    return img[: img.shape[0] // 2 * 2]


def end_card(shape, meta):
    img = np.full(shape, BG, np.uint8)
    ok = meta["success"]
    text(img, f"episode {meta['ep']} | {meta['cond']}: {'SUCCESS' if ok else 'FAIL'} after {meta['n_kf']} keyframes",
         (60, shape[0] // 2 - 10), 1.1, (90, 200, 120) if ok else (240, 110, 100), 2)
    text(img, "re-run for this video; the planner is not seeded, so outcomes can differ from the logged runs",
         (60, shape[0] // 2 + 40), 0.6, MUTED)
    return img


FULL_CAM = (np.array([1.35, -0.55, 1.55]), np.array([0.2, 0.0, 0.82]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--hold", type=float, default=2.0)
    ap.add_argument("--fps", type=int, default=15)
    args = ap.parse_args()
    root = os.path.join(RUNS, args.tag)
    summ = {m["cond"]: m for m in json.load(open(os.path.join(root, "summary.json")))}
    out_dir = os.path.join(RUNS, "pipeline_videos")
    os.makedirs(out_dir, exist_ok=True)
    frames_by = {}
    for cond, meta in summ.items():
        files = sorted(glob.glob(os.path.join(root, cond, "kf*.npz")), key=lambda f: int(f.split("kf")[-1][:-4]))
        zs = [dict(np.load(f)) for f in files]
        # points inside the critical boxes in the cloud the policy actually saw
        meta["n_crit"] = []
        for z in zs:
            pc = z["pc"]
            inside = np.zeros(len(pc), bool)
            for b in z["crit_boxes"]:
                R, ctr, half = b[:9].reshape(3, 3), b[9:12], b[12:15]
                inside |= (np.abs((pc - ctr) @ R) <= half).all(1)
            meta["n_crit"].append(int(inside.sum()))
        frames = []
        for k, z in enumerate(zs):
            frames.append(frame(z, meta, k, len(zs), FULL_CAM))
        frames_by[cond] = (frames, meta)
        seq = [f for f in frames for _ in range(int(args.hold * args.fps))]
        seq += [end_card(frames[0].shape, meta)] * int(1.5 * args.fps)
        path = os.path.join(out_dir, f"ep{meta['ep']}_{cond}.mp4")
        imageio.mimwrite(path, seq, fps=args.fps, codec="libx264", quality=7, macro_block_size=2, pixelformat="yuv420p")
        print(path, len(seq), frames[0].shape)
    if len(frames_by) == 2:
        (fa, ma), (fb, mb) = frames_by.values()
        n = max(len(fa), len(fb))
        seq = []
        for k in range(n):
            a, b = fa[min(k, len(fa) - 1)], fb[min(k, len(fb) - 1)]
            sb = np.concatenate([a, np.full((a.shape[0], 16, 3), 255, np.uint8), b], 1)
            sb = cv2.resize(sb, (sb.shape[1] * 3 // 5 // 2 * 2, sb.shape[0] * 3 // 5 // 2 * 2), interpolation=cv2.INTER_AREA)
            seq += [sb] * int(args.hold * args.fps)
        ea = cv2.resize(end_card(fa[0].shape, ma), (fa[0].shape[1] * 3 // 5, fa[0].shape[0] * 3 // 5))
        eb = cv2.resize(end_card(fb[0].shape, mb), (fb[0].shape[1] * 3 // 5, fb[0].shape[0] * 3 // 5))
        end = np.concatenate([ea, np.full((ea.shape[0], seq[0].shape[1] - ea.shape[1] - eb.shape[1], 3), 255, np.uint8), eb], 1)
        seq += [end[: seq[0].shape[0], : seq[0].shape[1]]] * int(1.5 * args.fps)
        path = os.path.join(out_dir, f"ep{ma['ep']}_side_by_side.mp4")
        imageio.mimwrite(path, seq, fps=args.fps, codec="libx264", quality=7, macro_block_size=2, pixelformat="yuv420p")
        print(path, len(seq), seq[0].shape)


if __name__ == "__main__":
    main()
