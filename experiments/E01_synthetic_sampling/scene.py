"""Synthetic table-top scenes rendered by pinhole ray casting.

Scene (world frame, metres, table top at z = 0, centred at the origin):
  part 0 table      0.8 x 0.6 m plane
  part 1 robot      two gripper fingers (cylinders r = 8 mm) next to ee_pos
  part 2 box        10 x 8 x 10 cm axis-aligned box
  part 3 cyl_table  thin cylinder lying on the table
  part 4 cyl_air    thin cylinder elevated and tilted (e.g. a held needle)
Critical geometry = parts 3 and 4. Task segmentation (seg_mask) = parts >= 2.

Two cameras: a far scene camera (0.6-1.0 m from the workspace centre) and a
near wrist camera (0.1-0.3 m from the elevated cylinder's tip). Depth is the
first hit of the ray through each pixel centre (no anti-aliasing), like a
rasterised simulator depth buffer, so point density comes from projection
geometry and thin structures can fall between pixel rays (sensor loss).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

PART_NAMES = ["table", "robot", "box", "cyl_table", "cyl_air"]
CAM_NAMES = ["scene", "wrist"]


@dataclass
class Cylinder:
    center: np.ndarray
    axis: np.ndarray  # unit
    length: float
    radius: float
    part: int

    def as_row(self):
        return np.r_[self.center, self.axis, self.length, self.radius, self.part]


@dataclass
class Camera:
    pos: np.ndarray
    target: np.ndarray
    fov_deg: float
    res: int

    def rays(self):
        f = self.target - self.pos
        f = f / np.linalg.norm(f)
        up = np.array([0, 0, 1.0]) if abs(f[2]) < 0.99 else np.array([0, 1.0, 0])
        x = np.cross(f, up); x /= np.linalg.norm(x)
        y = np.cross(x, f)
        h = np.tan(np.radians(self.fov_deg) / 2)
        u = (np.arange(self.res) + 0.5) / self.res * 2 - 1
        U, V = np.meshgrid(u * h, -u * h)
        d = f[None] + U.reshape(-1, 1) * x[None] + V.reshape(-1, 1) * y[None]
        return d / np.linalg.norm(d, axis=1, keepdims=True), x, f


def _hit_plane_rect(o, d, xlim, ylim):
    with np.errstate(divide="ignore", invalid="ignore"):
        t = -o[2] / d[:, 2]
    p = o + t[:, None] * d
    ok = (t > 0) & (p[:, 0] >= xlim[0]) & (p[:, 0] <= xlim[1]) & (p[:, 1] >= ylim[0]) & (p[:, 1] <= ylim[1])
    return np.where(ok, t, np.inf)


def _hit_box(o, d, lo, hi):
    with np.errstate(divide="ignore", invalid="ignore"):
        inv = 1.0 / d
        t1, t2 = (lo - o) * inv, (hi - o) * inv
    tmin = np.nanmax(np.minimum(t1, t2), axis=1)
    tmax = np.nanmin(np.maximum(t1, t2), axis=1)
    ok = (tmax >= tmin) & (tmin > 0)
    return np.where(ok, tmin, np.inf)


def _hit_cylinder(o, d, c: Cylinder):
    a = c.axis
    w = o - c.center
    wa, da = w @ a, d @ a
    wp = w - wa * a
    dp = d - da[:, None] * a[None]
    A = np.einsum("ij,ij->i", dp, dp)
    B = 2 * dp @ wp
    C = wp @ wp - c.radius ** 2
    disc = B * B - 4 * A * C
    best = np.full(len(d), np.inf)
    with np.errstate(invalid="ignore", divide="ignore"):
        sq = np.sqrt(np.maximum(disc, 0))
        for t in ((-B - sq) / (2 * A), (-B + sq) / (2 * A)):
            ok = (disc >= 0) & (t > 0) & (np.abs(wa + t * da) <= c.length / 2)
            best = np.where(ok & (t < best), t, best)
        for s in (-1, 1):  # end caps
            t = (s * c.length / 2 - wa) / da
            q = wp + t[:, None] * dp
            ok = (t > 0) & (np.einsum("ij,ij->i", q, q) <= c.radius ** 2)
            best = np.where(ok & (t < best), t, best)
    return best


def dist_to_cylinder_surface(p, c: Cylinder):
    """Euclidean distance from points p (n,3) to the closed cylinder surface."""
    w = p - c.center
    s = w @ c.axis
    rho = np.linalg.norm(w - s[:, None] * c.axis[None], axis=1)
    h = c.length / 2
    ds = np.abs(s) - h  # >0 beyond the caps
    dr = rho - c.radius
    outside = np.sqrt(np.maximum(dr, 0) ** 2 + np.maximum(ds, 0) ** 2)
    inside = np.minimum(np.abs(dr), np.abs(ds))  # inside the solid
    return np.where((dr <= 0) & (ds <= 0), inside, outside)


def surface_samples(c: Cylinder, spacing=0.0005):
    """Dense samples on the lateral surface (GT critical surface for coverage)."""
    n_len = max(int(c.length / spacing), 2)
    n_circ = max(int(2 * np.pi * c.radius / spacing), 6)
    s = np.linspace(-c.length / 2, c.length / 2, n_len)
    th = np.linspace(0, 2 * np.pi, n_circ, endpoint=False)
    a = c.axis
    e1 = np.cross(a, [0, 0, 1.0] if abs(a[2]) < 0.9 else [1.0, 0, 0]); e1 /= np.linalg.norm(e1)
    e2 = np.cross(a, e1)
    S, T = np.meshgrid(s, th)
    pts = (c.center[None] + S.reshape(-1, 1) * a[None]
           + c.radius * (np.cos(T).reshape(-1, 1) * e1[None] + np.sin(T).reshape(-1, 1) * e2[None]))
    return pts


class Scene:
    TABLE_X, TABLE_Y = (-0.4, 0.4), (-0.3, 0.3)
    BOX_LO, BOX_HI = np.array([0.08, 0.05, 0.0]), np.array([0.18, 0.13, 0.10])

    def __init__(self, diameter_m: float, seed: int, scene_res=224, wrist_res=128,
                 scene_fov=45.0, wrist_fov=75.0):
        rng = np.random.default_rng(seed)
        r = diameter_m / 2
        # cylinder lying on the table
        yaw = rng.uniform(0, np.pi)
        L1 = rng.uniform(0.10, 0.20)
        c1 = Cylinder(np.array([rng.uniform(-0.15, 0.0), rng.uniform(-0.15, -0.05), r]),
                      np.array([np.cos(yaw), np.sin(yaw), 0.0]), L1, r, 3)
        # elevated, tilted cylinder
        yaw2, tilt = rng.uniform(0, 2 * np.pi), np.radians(rng.uniform(20, 60))
        ax2 = np.array([np.cos(yaw2) * np.cos(tilt), np.sin(yaw2) * np.cos(tilt), np.sin(tilt)])
        L2 = rng.uniform(0.10, 0.20)
        ctr2 = np.array([rng.uniform(-0.1, 0.05), rng.uniform(0.0, 0.1), rng.uniform(0.06, 0.12)])
        c2 = Cylinder(ctr2, ax2, L2, r, 4)
        self.cyls = [c1, c2]
        tip = ctr2 + ax2 * L2 / 2 * (1 if ax2[2] > 0 else -1)  # upper end ("needle tip")
        self.tip = tip
        # scene camera: far
        az, el = rng.uniform(-0.6, 0.6) + np.pi, np.radians(rng.uniform(30, 60))
        dist = rng.uniform(0.6, 1.0)
        look = np.array([0.0, 0.0, 0.05])
        self.scene_cam = Camera(look + dist * np.array([np.cos(az) * np.cos(el), np.sin(az) * np.cos(el), np.sin(el)]),
                                look, scene_fov, scene_res)
        # wrist camera: near the elevated tip, looking at it
        wd = rng.uniform(0.10, 0.30)
        waz, wel = rng.uniform(0, 2 * np.pi), np.radians(rng.uniform(45, 80))
        wpos = tip + wd * np.array([np.cos(waz) * np.cos(wel), np.sin(waz) * np.cos(wel), np.sin(wel)])
        self.wrist_cam = Camera(wpos, tip, wrist_fov, wrist_res)
        # end effector 6 cm in front of the wrist camera along its view axis;
        # fingers either side of it (visible to the wrist camera = self-points)
        _, xw, fw = self.wrist_cam.rays()
        self.ee_pos = wpos + 0.06 * fw
        self.fingers = [Cylinder(self.ee_pos + s * 0.035 * xw - 0.015 * fw, fw, 0.05, 0.008, 1) for s in (-1, 1)]

    def _cast(self, cam: Camera):
        d, _, _ = cam.rays()
        o = cam.pos
        hits = [(_hit_plane_rect(o, d, self.TABLE_X, self.TABLE_Y), 0),
                (_hit_box(o, d, self.BOX_LO, self.BOX_HI), 2)]
        hits += [(_hit_cylinder(o, d, c), c.part) for c in self.cyls + self.fingers]
        T = np.stack([h[0] for h in hits])
        k = np.argmin(T, axis=0)
        t = T[k, np.arange(len(d))]
        ok = np.isfinite(t)
        part = np.array([h[1] for h in hits])[k]
        return (o + t[ok, None] * d[ok]), part[ok]

    def render(self):
        """Returns dict in PRELIM_PLAN 6 schema (+ GT cylinder parameters)."""
        pts, parts, cams = [], [], []
        for ci, cam in enumerate([self.scene_cam, self.wrist_cam]):
            p, part = self._cast(cam)
            pts.append(p); parts.append(part); cams.append(np.full(len(p), ci))
        pts, parts, cams = np.concatenate(pts), np.concatenate(parts), np.concatenate(cams)
        return dict(points=pts.astype(np.float32), cam_id=cams.astype(np.int8),
                    cam_names=CAM_NAMES, ee_pos=self.ee_pos.astype(np.float32),
                    part_id=parts.astype(np.int16), part_names=PART_NAMES,
                    critical=parts >= 3,
                    gt_cylinders=np.stack([c.as_row() for c in self.cyls]))

    def dist_to_critical(self, p):
        return np.min([dist_to_cylinder_surface(p, c) for c in self.cyls], axis=0)

    def gt_surface(self, spacing=0.0005):
        return np.concatenate([surface_samples(c, spacing) for c in self.cyls])
