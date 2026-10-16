"""Thin-structure labelling from GT masks + depth (no model needed).

Local width ("local thickness") at an object pixel p = width of the largest disk that
(a) fits inside the object region and (b) contains p.  Computed exactly at half-pixel
radius resolution by thresholded EDT + dilation, capped at CAP_PX (pixels wider than
that are labelled "> cap").

Pixel-centre convention: for a straight band n px wide, the EDT at its centre line is
(n+1)/2, so width_px = 2*dt - 1  (1-px line -> 1, 3-px line -> 3).

Region boundaries are (i) non-object pixels and (ii) GT depth discontinuities inside the
object class (all objects share label 150, so touching objects would otherwise merge).
The image border is NOT a boundary (objects cut by the frame are not thin).
"""
import numpy as np
import cv2
from scipy import ndimage

OBJECT, ROBOT, TABLE = 150, 100, 50
CAP_PX = 16.0
PX_BINS = [0, 3, 5, 8, 16, np.inf]          # strata on apparent width (px)
PX_NAMES = ['<3', '3-5', '5-8', '8-16', '>16']
MM_BINS = [0, 2, 5, 10, 20, np.inf]         # strata on physical width (mm)
MM_NAMES = ['<2', '2-5', '5-10', '10-20', '>20']


def depth_edges(depth, rel=0.02, abs_m=0.005):
    """Pixels with a 4-neighbour GT depth jump > max(abs_m, rel*z)."""
    e = np.zeros(depth.shape, bool)
    for dy, dx in ((0, 1), (1, 0)):
        a = depth[: depth.shape[0] - dy, : depth.shape[1] - dx]
        b = depth[dy:, dx:]
        jump = np.abs(a - b) > np.maximum(abs_m, rel * np.minimum(a, b))
        e[: depth.shape[0] - dy, : depth.shape[1] - dx] |= jump & (a > b)  # mark the farther
        e[dy:, dx:] |= jump & (b > a)
    return e


def _disk(rad):
    k = int(np.ceil(rad))
    yy, xx = np.mgrid[-k:k + 1, -k:k + 1]
    return ((yy ** 2 + xx ** 2) <= rad ** 2 + 1e-6).astype(np.uint8)


def local_width_px(region, cap=CAP_PX):
    """Local thickness (px, 0.5-px resolution) of a boolean region; > cap -> inf.

    Done on a 2x nearest-upsampled mask so that even and odd widths are treated alike:
    an n-px band becomes 2n up-pixels, whose max EDT is n, and every up-pixel covered by
    a disk of radius (r - 0.5) centred at an EDT >= r pixel gets width r (original px).
    """
    pad = 1
    # outside-of-image counts as inside the region (not a boundary)
    r = np.pad(region, pad, mode='edge')
    up = np.kron(r, np.ones((2, 2), bool))
    dt = ndimage.distance_transform_edt(up)
    width = np.zeros(up.shape, np.float32)
    rmax = int(np.ceil(cap)) + 1
    for rad in range(1, rmax + 1):             # increasing -> later overwrite = max
        centres = dt >= rad
        if not centres.any():
            break
        cover = cv2.dilate(centres.astype(np.uint8), _disk(rad - 0.5)) > 0
        width[cover & up] = rad if rad < rmax else np.inf
    # back to original grid: max over each 2x2 block
    width = width.reshape(up.shape[0] // 2, 2, up.shape[1] // 2, 2).max(axis=(1, 3))
    width = width[pad:-pad, pad:-pad] / 1.0
    width[width > cap] = np.inf
    width[~region] = 0
    return width


def label_image(mask, depth, fx, cls=OBJECT):
    """Returns dict with per-pixel width_px, width_mm and stratum ids (-1 = not class)."""
    region = (mask == cls) & (depth > 0)
    region_cut = region & ~depth_edges(depth)
    w = local_width_px(region_cut)
    # depth-edge pixels themselves: give them the width of their neighbourhood
    edge_px = region & ~region_cut
    if edge_px.any():
        wm = np.where(region_cut, w, 0).astype(np.float32)
        wm[np.isinf(wm)] = 1e4
        nb = cv2.dilate(wm, np.ones((3, 3), np.uint8))
        w[edge_px] = np.where(nb[edge_px] >= 1e4, np.inf, np.maximum(nb[edge_px], 1))
    w[~region] = 0
    w_mm = np.where(region, w * depth / fx * 1000.0, 0)
    s_px = np.full(mask.shape, -1, np.int8)
    s_mm = np.full(mask.shape, -1, np.int8)
    s_px[region] = np.digitize(w[region], PX_BINS[1:-1])
    s_mm[region] = np.digitize(w_mm[region], MM_BINS[1:-1])
    # width_mm is only meaningful below the px cap
    s_mm[region & np.isinf(w)] = len(MM_NAMES) - 1
    occl = occluder_adjacent(depth, region, w, (mask == OBJECT) | (mask == ROBOT))
    return dict(width_px=w, width_mm=w_mm, s_px=s_px, s_mm=s_mm, region=region, occl=occl)


def occluder_adjacent(depth, region, w, occ_src, margin=0.01):
    """True where a robot/object surface >= `margin` nearer than the pixel lies within
    (w+1) px, i.e. the pixel's small width may come from being partly occluded (a 'sliver')
    rather than from a thin silhouette against farther background.  The table is not an
    occluder (an oblique table in front of an object is nearer but never covers it).
    Min-filter of size 2*ceil(w)+3, evaluated per width level (1..16 px)."""
    d = np.where((depth > 0) & occ_src, depth, np.inf).astype(np.float32)
    out = np.zeros(depth.shape, bool)
    wf = np.where(np.isinf(w), 0, w)
    for k in np.unique(wf[region & (wf > 0)]):
        sel = region & (wf == k)
        size = int(2 * np.ceil(k) + 3)
        mn = cv2.erode(d, np.ones((size, size), np.uint8))   # min filter
        out[sel] = mn[sel] < depth[sel] - margin
    return out


def background_depth(depth, region, win=21):
    """For each pixel, the max GT depth within a win x win window (the surface 'behind'
    a thin object).  Used to test for background-filled predictions."""
    d = np.where(depth > 0, depth, 0).astype(np.float32)
    return ndimage.maximum_filter(d, size=win)


if __name__ == '__main__':
    # self-test on synthetic bands of known width
    H, W = 120, 200
    m = np.zeros((H, W), np.uint8)
    for i, n in enumerate([1, 2, 3, 5, 8, 12, 30]):
        x0 = 10 + i * 26
        m[10:110, x0:x0 + n] = OBJECT
    d = np.full((H, W), 0.5, np.float32)
    lab = label_image(m, d, fx=500.0)
    for i, n in enumerate([1, 2, 3, 5, 8, 12, 30]):
        x0 = 10 + i * 26
        print(n, np.unique(lab['width_px'][50, x0:x0 + n]), lab['s_px'][50, x0])
