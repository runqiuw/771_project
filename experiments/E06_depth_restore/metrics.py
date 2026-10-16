"""Per-cylinder metrics, same definitions as experiments/E04_stereo_depth_probe/probe.py plus bg-filled.

For a predicted depth map D (metres, left-IR frame, 0 = invalid) and one cylinder:
  mask           ideal segmentation of the cylinder
  frac_valid     mask pixels with D > 0
  frac_correct   mask pixels with |D - ideal| < tol (5 mm)
  frac_bg        mask pixels whose depth is closer to the background (the same view rendered
                 without cylinders) than to the cylinder: D > (ideal + bg) / 2
  frac_fg        valid mask pixels NOT background-filled (the cylinder is "present", maybe biased)
  frac_20mm      mask pixels with |D - ideal| < 20 mm
  frac_hole      mask pixels with D == 0
  med_err_mm     median(D - ideal) over valid mask pixels
  retention      back-projected points within r+1 mm of the axis / same count from ideal depth
  near / halo    back-projected points at r+1..r+5 mm / r+5..r+20 mm from the axis (fattening /
                 flying points), divided by the ideal on-cylinder count
"""
import json

import numpy as np

TOL = 0.005
DELTA = 0.001


def load(path):
    z = np.load(path, allow_pickle=False)
    d = {k: z[k] for k in z.files}
    d["meta"] = json.loads(str(d["meta"]))
    return d


def backproject_world(depth, K, cam_pose_mat, y0=0, x0=0):
    """(y0, x0): offset of a crop inside the full image."""
    H, W = depth.shape
    v, u = np.mgrid[y0:y0 + H, x0:x0 + W].astype(np.float32)
    z = depth.astype(np.float32)
    x_cv = (u + 0.5 - K[0, 2]) * z / K[0, 0]
    y_cv = (v + 0.5 - K[1, 2]) * z / K[1, 1]
    T = cam_pose_mat.astype(np.float32)
    p = np.stack([z, -x_cv, -y_cv], -1)
    return p @ T[:3, :3].T + T[:3, 3]


def roi(rec, margin_x=200, margin_y=60):
    """Image window containing every pixel whose ray can pass within 2 cm of a cylinder axis:
    2 cm spans at most 674 * 0.02 / 0.1 = 135 px (D405 at 0.1 m), so a 200 px margin suffices."""
    cyl = np.isin(rec["seg"], rec["meta"]["cyl_ids"])
    ys, xs = np.nonzero(cyl)
    H, W = cyl.shape
    y0, y1 = max(ys.min() - margin_y, 0), min(ys.max() + margin_y + 1, H)
    x0, x1 = max(xs.min() - margin_x, 0), min(xs.max() + margin_x + 1, W)
    return y0, y1, x0, x1


def radial_sets(P, valid, xy, r, cyl_len):
    rad = np.linalg.norm(P[..., :2] - xy, axis=-1)
    inz = valid & (P[..., 2] > 0.005) & (P[..., 2] < cyl_len - 0.002)
    on = inz & (rad <= r + DELTA)
    near = inz & (rad > r + DELTA) & (rad <= r + 0.005)
    halo = inz & (rad > r + 0.005) & (rad <= r + 0.02)
    return on, near, halo


def cylinder_metrics(pred, rec):
    """pred: HxW depth (m). rec: loaded frame dict. Returns a list of per-cylinder dicts."""
    meta = rec["meta"]
    K = np.asarray(meta["K"])
    T = np.asarray(meta["cam_pose"])
    if "_roi" not in rec:
        rec["_roi"] = roi(rec)
    y0, y1, x0, x1 = rec["_roi"]
    sl = (slice(y0, y1), slice(x0, x1))
    ideal, bg, seg = rec["ideal"][sl], rec["bg"][sl], rec["seg"][sl]
    pred = np.where(np.isfinite(pred), pred, 0).astype(np.float32)[sl]
    if "_Pi" not in rec:
        rec["_Pi"] = backproject_world(ideal, K, T, y0, x0)
    Pi = rec["_Pi"]
    Pp = backproject_world(pred, K, T, y0, x0)
    cam_pos = np.asarray(meta["cam_pos"])
    out = []
    for cid, d, xy in zip(meta["cyl_ids"], meta["cyl_d"], meta["cyl_xy"]):
        xy = np.asarray(xy)
        r = d / 2
        mask = seg == cid
        n = max(int(mask.sum()), 1)
        valid = mask & (pred > 0)
        err = (pred - ideal)[valid]
        bgf = valid & (pred > 0.5 * (ideal + bg)) & (bg > 0)
        on_i, _, _ = radial_sets(Pi, ideal > 0, xy, r, meta["cyl_len"])
        on_p, near_p, halo_p = radial_sets(Pp, pred > 0, xy, r, meta["cyl_len"])
        n_on_i = max(int(on_i.sum()), 1)
        true_dist = float(np.linalg.norm(np.r_[xy, meta["cyl_len"] / 2] - cam_pos))
        out.append(dict(
            diam_mm=d * 1000, width_px=d * K[0, 0] / true_dist, n_mask=int(mask.sum()),
            frac_valid=valid.sum() / n,
            frac_correct=(valid & (np.abs(pred - ideal) < TOL)).sum() / n,
            frac_bg=bgf.sum() / n,
            frac_fg=(valid & ~bgf).sum() / n,
            frac_20mm=(valid & (np.abs(pred - ideal) < 0.02)).sum() / n,
            frac_hole=(mask & (pred <= 0)).sum() / n,
            med_err_mm=float(np.median(err) * 1000) if err.size else float("nan"),
            retention=on_p.sum() / n_on_i, near=near_p.sum() / n_on_i, halo=halo_p.sum() / n_on_i,
            n_on_ideal=int(on_i.sum()),
        ))
    return out


def scene_metrics(pred, rec, tol=0.01):
    """Whole-image sanity numbers (all ideal-valid pixels): fraction within tol, median |err|."""
    ideal = rec["ideal"]
    m = ideal > 0
    v = m & (pred > 0)
    e = np.abs(pred - ideal)[v]
    return dict(scene_valid=v.sum() / m.sum(), scene_within_1cm=(v & (np.abs(pred - ideal) < tol)).sum() / m.sum(),
                scene_med_abs_mm=float(np.median(e) * 1000) if e.size else float("nan"))
