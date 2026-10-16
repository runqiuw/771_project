"""GT-only census of thin structures in the Robo3R-4M test splits (CPU, no model).

Per image (through Robo3R's own 630x476 loader): object-pixel counts per px / mm width
stratum, and the number of thin connected regions (>= MIN_CC pixels with width <= 4 px).
Also the same for the robot class (gripper fingers etc.) for reference.
"""
import argparse
import csv
import os
from multiprocessing import Pool

import numpy as np
import cv2

import common
from thin_labels import label_image, PX_NAMES, MM_NAMES, OBJECT, ROBOT, TABLE

MIN_CC = 10
_DS = {}


def work(item):
    import time
    for attempt in range(20):           # RAM is shared with other sessions: retry on OOM
        try:
            return _work(item)
        except MemoryError:
            time.sleep(15)
    raise MemoryError(item)


def _work(item):
    split, s, f, c = item
    if split not in _DS:
        _DS[split] = common.make_dataset(split)
    v = common.load_view(_DS[split], s, f, c)
    valid = v['valid_mask'].astype(bool)
    cls = np.zeros(valid.shape, np.uint8)
    cls[v['table_mask'] > 0] = TABLE
    cls[v['robot_mask'] > 0] = ROBOT
    cls[v['object_mask'] > 0] = OBJECT
    z = np.where(valid, v['pts3d_cam'][..., 2], 0)
    fx = float(v['camera_intrinsics'][0, 0])
    row = dict(split=split, scene=s, frame=f, cam=c, fx=fx)
    for cname, cid in (('obj', OBJECT), ('rob', ROBOT)):
        lab = label_image(cls, z, fx, cls=cid)
        reg = lab['region']
        row[f'{cname}_npx'] = int(reg.sum())
        for k, nm in enumerate(PX_NAMES):
            row[f'{cname}_px_{nm}'] = int(((lab['s_px'] == k) & reg).sum())
        for k, nm in enumerate(PX_NAMES):
            row[f'{cname}_pxfree_{nm}'] = int(((lab['s_px'] == k) & reg & ~lab['occl']).sum())
        for k, nm in enumerate(MM_NAMES):
            row[f'{cname}_mmfree_{nm}'] = int(((lab['s_mm'] == k) & reg & ~lab['occl']).sum())
        thinf = (reg & (lab['width_px'] <= 4) & ~lab['occl']).astype(np.uint8)
        n, _, st, _ = cv2.connectedComponentsWithStats(thinf, connectivity=8)
        row[f'{cname}_thinfree_cc'] = int((st[1:, cv2.CC_STAT_AREA] >= MIN_CC).sum())
        for k, nm in enumerate(MM_NAMES):
            row[f'{cname}_mm_{nm}'] = int(((lab['s_mm'] == k) & reg).sum())
        thin = (reg & (lab['width_px'] <= 4)).astype(np.uint8)
        n, _, st, _ = cv2.connectedComponentsWithStats(thin, connectivity=8)
        row[f'{cname}_thin_cc'] = int((st[1:, cv2.CC_STAT_AREA] >= MIN_CC).sum())
        if cname == 'obj':
            zz = z[reg]
            row['obj_zmed'] = float(np.median(zz)) if zz.size else np.nan
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--frames', default='0,5')
    ap.add_argument('--cams', default='0,1,2,3')
    ap.add_argument('--procs', type=int, default=10)
    ap.add_argument('--out', default=os.path.join(common.PROJ, 'results', 'r3_robo3r_thin', 'raw',
                                                  'gt_census.csv'))
    args = ap.parse_args()
    items = [(sp, s, f, c) for sp in ('notgrip', 'grip') for s in range(1000)
             for f in map(int, args.frames.split(',')) for c in map(int, args.cams.split(','))]
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    rows = []
    with Pool(args.procs) as pool:
        for i, r in enumerate(pool.imap_unordered(work, items, chunksize=16)):
            rows.append(r)
            if i % 1000 == 0:
                print(i, len(items), flush=True)
    with open(args.out, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print('done', len(rows))


if __name__ == '__main__':
    main()
