"""Post-hoc split of the per-pixel records into on-table vs off-table objects.

Some test objects lie outside the table, on the environment-map ground (mask 0, no GT depth).
An object connected component is 'off-table' when > 50 % of its 5-px outer ring is mask 0.
Reloads only GT (no model), joins on (img_id, pix_idx) and writes per-stratum metrics for
both groups.
"""
import argparse
import os

import numpy as np
import pandas as pd
import cv2

import common
from thin_labels import PX_NAMES

RAW = os.path.join(common.PROJ, 'results', 'r3_robo3r_thin', 'raw')
RES = os.path.join(common.PROJ, 'results', 'r3_robo3r_thin')
PX_LABEL = {'<3': '1-2', '3-5': '3-4', '5-8': '5-7', '8-16': '8-16', '>16': '>16'}


def offtable_map(v, return_cc=False):
    obj = (v['object_mask'] > 0).astype(np.uint8)
    env = ~(v['valid_mask'].astype(bool)) & (v['robot_mask'] == 0) & (v['table_mask'] == 0) & (obj == 0)
    n, lab = cv2.connectedComponents(obj, connectivity=8)
    out = np.zeros(obj.shape, bool)
    k5 = np.ones((11, 11), np.uint8)
    for i in range(1, n):
        cc = (lab == i).astype(np.uint8)
        ring = (cv2.dilate(cc, k5) > 0) & (cc == 0)
        if ring.any() and env[ring].mean() > 0.5:
            out[cc > 0] = True
    return (out, lab) if return_cc else out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tags', default='robo3r_wq__notgrip,robo3r_wq__grip')
    ap.add_argument('--name', default='table_offtable_split.csv')
    args = ap.parse_args()
    rows = []
    for tag in args.tags.split(','):
        im = pd.read_csv(os.path.join(RAW, f'{tag}_images.csv'))
        pix = dict(np.load(os.path.join(RAW, f'{tag}_thinpix.npz')))
        off = np.zeros(len(pix['e3']), bool)
        dz_loc = np.full(len(pix['e3']), np.nan, np.float32)   # dz minus the object's median dz
        img_off = []
        dss = {}
        order = np.argsort(pix['img_id'], kind='stable')
        bounds = np.searchsorted(pix['img_id'][order], np.arange(len(im) + 1))
        for i, r in im.iterrows():
            if r.split not in dss:
                dss[r.split] = common.make_dataset(r.split)
            v = common.load_view(dss[r.split], int(r.scene), int(r.frame), int(r.cam))
            om, cc = offtable_map(v, return_cc=True)
            sel = order[bounds[i]:bounds[i + 1]]
            off[sel] = om.ravel()[pix['pix_idx'][sel]]
            ccs = cc.ravel()[pix['pix_idx'][sel]]
            dzs = pix['dz'][sel].astype(np.float32)
            for c in np.unique(ccs):
                m = ccs == c
                dz_loc[sel[m]] = dzs[m] - np.median(dzs[m])
            img_off.append(int(om.sum()))
        im['offtable_px'] = img_off
        im.to_csv(os.path.join(RAW, f'{tag}_images_offtable.csv'), index=False)
        np.save(os.path.join(RAW, f'{tag}_offtable.npy'), off)
        print(tag, 'images with off-table objects:', (im.offtable_px > 0).mean(), 'queried px off-table:', off.mean())
        pix['off'] = off
        pix['dz_loc'] = dz_loc
        pix['tag'] = tag
        rows.append(pix)
    # pooled metrics
    keys = ['s_px', 'occl', 'e3', 'dz', 'z', 'nn_c', 'off', 'dz_loc']
    P = {k: np.concatenate([np.asarray(p[k]) for p in rows]) for k in keys}
    out = []
    for grp, gsel in (('on-table', ~P['off']), ('off-table', P['off'])):
        for k, nm in enumerate(PX_NAMES):
            for free in (False, True):
                sel = gsel & (P['s_px'] == k)
                if free:
                    sel &= ~P['occl'].astype(bool)
                if sel.sum() < 30:
                    continue
                e3 = P['e3'][sel].astype(np.float32)
                dz = np.abs(P['dz'][sel].astype(np.float32))
                nn = P['nn_c'][sel].astype(np.float32)
                out.append({'group': grp, 'stratum': PX_LABEL[nm] + (' free' if free else ''), 'n': int(sel.sum()),
                            'median e3 (mm)': np.median(e3) * 1000, '|dz|<5mm %': np.mean(dz < 0.005) * 100,
                            '|dz|/z<1% %': np.mean(dz / P['z'][sel].astype(np.float32) < 0.01) * 100,
                            'rec@5 %': np.mean(nn < 0.005) * 100, 'rec@10 %': np.mean(nn < 0.010) * 100,
                            'obj-offset-removed |dz|<5mm %': np.mean(np.abs(P['dz_loc'][sel]) < 0.005) * 100,
                            'obj-offset-removed median |dz| (mm)': np.median(np.abs(P['dz_loc'][sel])) * 1000})
    df = pd.DataFrame(out)
    df.to_csv(os.path.join(RES, args.name), index=False)
    print(df.round(1).to_string())


if __name__ == '__main__':
    main()
