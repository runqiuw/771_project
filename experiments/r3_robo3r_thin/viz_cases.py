"""Visualise worst thin-structure cases: RGB, GT depth, predicted depth (aligned), |dz| on
object pixels, and the width map.  Cases = images with >= MIN_THIN pixels of width <= 4 px,
ranked by the fraction of those pixels with NN-recall miss at 5 mm."""
import argparse
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import common

RAW = os.path.join(common.PROJ, 'results', 'r3_robo3r_thin', 'raw')
FIG = os.path.join(common.PROJ, 'results', 'r3_robo3r_thin', 'figs')
MIN_THIN = 40


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', default='robo3r_wq')
    ap.add_argument('--n', type=int, default=6)
    ap.add_argument('--mode', default='worst', choices=['worst', 'random'])
    ap.add_argument('--on_table', action='store_true', help='drop off-table objects (posthoc_offtable.py)')
    args = ap.parse_args()
    im = pd.read_csv(os.path.join(RAW, f'{args.tag}_images.csv'))
    pix = np.load(os.path.join(RAW, f'{args.tag}_thinpix.npz'))
    w = pix['width_px'].astype(np.float32)
    thin = (w <= 4) & ~pix['occl'].astype(bool)          # free-silhouette thin pixels
    if args.on_table:
        thin &= ~np.load(os.path.join(RAW, f'{args.tag}_offtable.npy'))
    df = pd.DataFrame(dict(img=pix['img_id'][thin], miss=(pix['nn_c'][thin].astype(np.float32) >= 0.005),
                           e3=pix['e3'][thin].astype(np.float32)))
    g = df.groupby('img').agg(n=('miss', 'size'), miss=('miss', 'mean'), e3=('e3', 'median'))
    g = g[g.n >= MIN_THIN]
    if args.mode == 'worst':
        g = g.sort_values(['miss', 'e3'], ascending=False)
    else:
        g = g.sample(frac=1.0, random_state=0)
    pred_dir = os.path.join(common.DATA, 'preds', args.tag)
    chosen = []
    for i in g.index:
        r = im.iloc[i]
        p = os.path.join(pred_dir, f'{r.split}_{int(r.scene):04d}_{int(r.frame)}_{int(r.cam)}.npz')
        if os.path.exists(p):
            chosen.append((i, r, p))
        if len(chosen) >= args.n:
            break
    dss = {}
    fig, axes = plt.subplots(len(chosen), 5, figsize=(22, 3.6 * len(chosen)))
    axes = np.atleast_2d(axes)
    for row, (i, r, p) in enumerate(chosen):
        if r.split not in dss:
            dss[r.split] = common.make_dataset(r.split)
        v = common.load_view(dss[r.split], int(r.scene), int(r.frame), int(r.cam))
        rgb = np.asarray(v['img']).transpose(1, 2, 0) if np.asarray(v['img']).shape[0] == 3 else np.asarray(v['img'])
        valid = v['valid_mask'].astype(bool)
        zg = np.where(valid, v['pts3d_cam'][..., 2], np.nan)
        d = np.load(p)
        zp = d['z_pred'].astype(np.float32)
        wpx = d['width_px'].astype(np.float32)
        obj = v['object_mask'] > 0
        # crop around the thin pixels
        import cv2
        tm = ((wpx > 0) & (wpx <= 4)).astype(np.uint8)
        n_cc, lab_cc, st, cen = cv2.connectedComponentsWithStats(tm, connectivity=8)
        k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        cx, cy = [int(x) for x in cen[k]]
        y0, y1 = max(cy - 40, 0), min(cy + 40, zg.shape[0])
        x0, x1 = max(cx - 55, 0), min(cx + 55, zg.shape[1])
        sl = (slice(y0, y1), slice(x0, x1))
        vmin, vmax = np.nanpercentile(zg[sl], 2), np.nanpercentile(zg[sl], 98)
        ax = axes[row]
        ax[0].imshow(np.clip(rgb[sl], 0, 1), interpolation='nearest'); ax[0].set_title(f'{r.split} s{int(r.scene)} f{int(r.frame)} c{int(r.cam)}  free<=4px miss@5mm={g.loc[i, "miss"]:.0%}  z~{np.nanmedian(zg[obj]):.2f}m', fontsize=9)
        ax[1].imshow(zg[sl], vmin=vmin, vmax=vmax, cmap='viridis'); ax[1].set_title('GT depth')
        ax[2].imshow(np.where(valid, zp, np.nan)[sl], vmin=vmin, vmax=vmax, cmap='viridis'); ax[2].set_title('Robo3R depth (S-aligned, GT-mask heads)')
        err = np.where(obj, np.abs(zp - zg) * 1000, np.nan)
        h = ax[3].imshow(err[sl], vmin=0, vmax=30, cmap='magma'); ax[3].set_title('|dz| on object px (mm, clip 30)')
        plt.colorbar(h, ax=ax[3], fraction=0.04)
        wv = np.where(wpx > 0, np.minimum(wpx, 20), np.nan)
        h = ax[4].imshow(wv[sl], vmin=1, vmax=20, cmap='turbo'); ax[4].set_title('GT local width (px; 20 = >16)')
        plt.colorbar(h, ax=ax[4], fraction=0.04)
        for a in ax:
            a.axis('off')
    fig.tight_layout()
    out = os.path.join(FIG, f'{args.mode}{"_ontable" if args.on_table else ""}_thin_{args.tag}.png')
    fig.savefig(out, dpi=80)
    print(out, [(int(r.scene), int(r.frame), int(r.cam), r.split) for _, r, _ in chosen])


if __name__ == '__main__':
    main()
