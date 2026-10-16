"""Sanity check + decomposition of the paper's global point error by GT class.

For each image: recompute the paper metric (mean per-coordinate L1 over valid pixels after
the per-image optimal scale S from Robo3R's PointLoss) by hand and compare with the value
returned by Robo3RLoss; then split it into table / robot / object pixels.
"""
import argparse
import csv
import os

import numpy as np
import torch

import common
from run_eval import Items, collate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='robo3r_wq')
    ap.add_argument('--n_scenes', type=int, default=25)
    ap.add_argument('--out', default=os.path.join(common.PROJ, 'results', 'r3_robo3r_thin', 'raw'))
    args = ap.parse_args()
    from robo3r.models.loss_eval import Robo3RLoss
    crit = Robo3RLoss()
    model = common.build_model(args.model)
    rows = []
    for split in ('notgrip', 'grip'):
        items = [(s, f, c) for s in range(3, 1000, 40)[: args.n_scenes] for f in (2, 7) for c in (0, 1, 2, 3)]
        dl = torch.utils.data.DataLoader(Items(split, items, False), batch_size=4, num_workers=2,
                                         collate_fn=collate)
        for batch in dl:
            imgs = batch['img'][:, None].cuda()
            with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                pred = model(imgs, other={'robot_qpos': batch['robot_qpos'][:, None].cuda()})
            masks = {k: batch[f'{k}_mask'][:, None].bool().cuda() for k in ('robot', 'object', 'table')}
            if args.model == 'pi3':
                lp = pred['local_points'].float()
            else:
                lp = torch.zeros_like(pred['local_points']).float()
                for k in ('robot', 'object', 'table'):
                    lp[masks[k]] = pred[f'{k}_point'][masks[k]].float()
            gv = {k: batch[k].cuda() if isinstance(batch[k], torch.Tensor) else batch[k] for k in batch}
            for b in range(imgs.shape[0]):
                one = {k: (x[b:b + 1] if isinstance(x, torch.Tensor) else [x[b]]) for k, x in gv.items()}
                pb = {'local_points': lp[b:b + 1].clone(), 'camera_poses': pred['camera_poses'][b:b + 1].float(),
                      'scale': pred['scale'][b:b + 1].float(), 'abs_pose': pred['abs_pose'][b:b + 1].float()}
                with torch.autocast('cuda', enabled=False):
                    det = crit(dict(pb), [one])
                    g = crit.prepare_gt([one])
                    _, S = crit.point_loss(dict(pb), g)
                P = (lp[b, 0] * S.view(-1)[0]).cpu().numpy()
                G = batch['pts3d_cam'][b].numpy()
                valid = batch['valid_mask'][b].numpy().astype(bool)
                r = dict(split=split, scene=int(batch['item'][b][0]), frame=int(batch['item'][b][1]),
                         cam=int(batch['item'][b][2]), paper=det['local_pts_loss'],
                         mine=float(np.abs(P - G)[valid].mean()))
                for k in ('table', 'robot', 'object'):
                    m = valid & (batch[f'{k}_mask'][b].numpy() > 0)
                    r[f'n_{k}'] = int(m.sum())
                    r[f'l1_{k}'] = float(np.abs(P - G)[m].mean()) if m.any() else np.nan
                    r[f'e3_{k}'] = float(np.linalg.norm(P - G, axis=-1)[m].mean()) if m.any() else np.nan
                    r[f'e3med_{k}'] = float(np.median(np.linalg.norm(P - G, axis=-1)[m])) if m.any() else np.nan
                rows.append(r)
    out = os.path.join(args.out, f'classwise_{args.model}.csv')
    with open(out, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    import pandas as pd
    d = pd.DataFrame(rows)
    print(d[['paper', 'mine']].describe())
    print('max |paper-mine|', (d.paper - d.mine).abs().max())
    for k in ('table', 'robot', 'object'):
        print(k, 'pixel share', d[f'n_{k}'].sum() / d[['n_table', 'n_robot', 'n_object']].sum().sum(),
              'L1 mean (mm)', d[f'l1_{k}'].mean() * 1000, 'e3 mean', d[f'e3_{k}'].mean() * 1000,
              'e3 median-of-medians', d[f'e3med_{k}'].median() * 1000)


if __name__ == '__main__':
    main()
