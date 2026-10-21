"""Width-driven stereo depth loss model (E10, calibrated on E04/E06's raw SAPIEN SGM, D415 active).

E04 found that pixels of a thin structure survive active stereo according to the structure's width in
pixels (S-curve), and that lost pixels take the depth of the surface behind them instead of becoming holes.
experiments/E06_depth_restore/scurve_fit.csv (group D415, method raw) fits
    correct(w) = plateau / (1 + exp(-(w - w50) / k)),  w50 = 5.886 px, k = 0.907 px, plateau = 0.917.
Here the plateau is normalised away (wide surfaces keep all pixels): only the width-driven loss is modelled.
"""
from __future__ import annotations

import numpy as np

D415_RAW = dict(w50=5.885533266505581, k=0.9066962588282351, plateau=0.9171528212894182)
RADII = np.arange(1.0, 8.01, 0.5)
W_CAP = 15.0


def scurve_keep(w, w50=D415_RAW["w50"], k=D415_RAW["k"]):
    """Probability that a pixel of a structure w px wide keeps a correct depth (plateau normalised to 1)."""
    return 1.0 / (1.0 + np.exp(-(np.asarray(w, np.float64) - w50) / k))


def local_thickness(mask, radii=RADII, cap=W_CAP):
    """Local thickness in px of a binary image mask: 2r - 1 for the largest inscribed disk (radius r on the
    `radii` grid, measured as distance to the nearest non-mask pixel centre) that covers the pixel.
    Pixels covered by a disk larger than radii[-1] get `cap`. 0 outside the mask."""
    from scipy.ndimage import distance_transform_edt

    mask = np.asarray(mask, bool)
    out = np.zeros(mask.shape, np.float32)
    if not mask.any():
        return out
    ys, xs = np.nonzero(mask)
    pad = int(radii[-1]) + 3
    y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad + 1, mask.shape[0])
    x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad + 1, mask.shape[1])
    m = mask[y0:y1, x0:x1]
    dt = distance_transform_edt(np.pad(m, 1))[1:-1, 1:-1]
    th = np.where(m, 1.0, 0.0).astype(np.float32)
    for r in radii:
        centres = dt >= r
        if not centres.any():
            break
        th[(distance_transform_edt(~centres) < r) & m] = 2 * r - 1
    big = dt > radii[-1]
    if big.any():
        th[(distance_transform_edt(~big) < radii[-1] + 0.5) & m] = cap
    out[y0:y1, x0:x1] = th
    return out


def degrade_points(points, affected, pkeep, bg_points, rng=None, mode="bernoulli"):
    """Apply the loss model to a pixel-ordered cloud.

    points    (M, 3) ideal points, one per pixel; affected (M,) bool: pixels the model applies to
    pkeep     (M,) survival probability per pixel; bg_points (M, 3) point of the surface behind each pixel
    mode      'bernoulli' (independent draw per pixel) or 'threshold' (lost iff pkeep < 0.5)
    Returns (new_points (M, 3), lost (M,) bool). Lost pixels move to their background point; nothing is
    removed, so pixel order and labels are unchanged (a segmentation still calls them object pixels).
    """
    rng = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)
    pkeep = np.asarray(pkeep, np.float64)
    if mode == "bernoulli":
        lost = rng.random(len(pkeep)) >= pkeep
    elif mode == "threshold":
        lost = pkeep < 0.5
    else:
        raise ValueError(mode)
    lost &= np.asarray(affected, bool)
    out = np.array(points, np.float32, copy=True)
    out[lost] = np.asarray(bg_points, np.float32)[lost]
    return out, lost
