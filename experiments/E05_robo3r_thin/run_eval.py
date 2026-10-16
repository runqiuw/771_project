"""Thin-structure-stratified evaluation of Robo3R / pi3 on the Robo3R-4M test splits.

For every (scene, frame, camera) image:
  1. load it through Robo3R's own ThreeDP4MWAI pipeline (630x476, their resize/crop);
  2. run the model monocularly (B images x N=1 view, bf16 autocast as in eval.py);
  3. combine robot/object/table head outputs with the GT masks exactly as eval.py:133-137
     (pi3: its generic local_points);
  4. per-image optimal scale S via Robo3R's own PointLoss (loss_eval.py:33-75) and the
     paper's global metric (mean per-coordinate L1 over valid pixels, metres);
  5. per-stratum stats on object pixels, strata from thin_labels.label_image.
Writes <out>/<tag>_images.csv, <tag>_strata.csv, <tag>_thinpix.npz (+ optional preds).
"""
import argparse
import csv
import os
import time

import numpy as np
import cv2
import torch
from concurrent.futures import ProcessPoolExecutor
from scipy.spatial import cKDTree

import common
from thin_labels import (label_image, background_depth, PX_NAMES, MM_NAMES, OBJECT, ROBOT,
                         TABLE)

TAUS = (0.002, 0.005, 0.010)      # metres
NN_UB = 0.05                      # KD-tree distance upper bound (m)
BIG_SUB = 3000                    # subsample of the widest stratum for NN queries


def parse_list(s):
    return [int(x) for x in s.split(',')] if s else []


def collate(views):
    out = {}
    for k in views[0]:
        x = views[0][k]
        if isinstance(x, np.ndarray):
            out[k] = torch.from_numpy(np.stack([v[k] for v in views]))
        elif isinstance(x, torch.Tensor):
            out[k] = torch.stack([v[k] for v in views])
        elif isinstance(x, (int, float, np.floating, np.integer, bool)):
            out[k] = torch.tensor([v[k] for v in views])
        else:
            out[k] = [v[k] for v in views]
    return out


class Items(torch.utils.data.Dataset):
    def __init__(self, split, items, paper_mode):
        self.split, self.items, self.paper_mode = split, items, paper_mode
        self.ds = None

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        if self.ds is None:
            self.ds = common.make_dataset(self.split, paper_mode=self.paper_mode)
        s, f, c = self.items[i]
        v = common.load_view(self.ds, s, f, c)
        v['item'] = np.array([s, f, c])
        return v


def strata_stats(name_list, sid, mask_ok, e3, l1, dz, nn_c, nn_c_pm, nn_a, objprob, bg_t, bg_ok):
    rows = []
    for k, nm in enumerate(name_list):
        sel = (sid == k) & mask_ok
        n = int(sel.sum())
        if n == 0:
            continue
        r = dict(stratum=nm, n=n, sum_e3=float(e3[sel].sum()), sum_l1=float(l1[sel].sum()),
                 sum_absdz=float(np.abs(dz[sel]).sum()), sum_dz=float(dz[sel].sum()),
                 n_objpred=int((objprob[sel] > 0.5).sum()))
        for t in TAUS:
            r[f'acc_{int(t*1000)}mm'] = int((e3[sel] < t).sum())
        # NN-based numbers are on the (possibly subsampled) query set: nn arrays are nan
        # where not queried
        q = sel & ~np.isnan(nn_c)
        r['nq'] = int(q.sum())
        r['sum_nn_c'] = float(np.minimum(nn_c[q], NN_UB).sum())
        r['sum_nn_c_pm'] = float(np.minimum(nn_c_pm[q], NN_UB).sum())
        r['sum_nn_a'] = float(np.minimum(nn_a[q], NN_UB).sum())
        for t in TAUS:
            r[f'rec_{int(t*1000)}mm'] = int((nn_c[q] < t).sum())
            r[f'recpm_{int(t*1000)}mm'] = int((nn_c_pm[q] < t).sum())
        b = sel & bg_ok
        r['n_bg'] = int(b.sum())
        r['n_bgfill'] = int((bg_t[b] > 0.5).sum())
        rows.append(r)
    return rows


def analyze(v, P, pred_cls, objprob, S, fx, rng, P_pm=None):
    """v: single-view numpy dict; P: aligned predicted cam-frame points (H,W,3)."""
    G = v['pts3d_cam']
    valid = v['valid_mask'].astype(bool)
    cls = np.zeros(valid.shape, np.uint8)
    cls[v['table_mask'] > 0] = TABLE
    cls[v['robot_mask'] > 0] = ROBOT
    cls[v['object_mask'] > 0] = OBJECT
    zg = G[..., 2]
    lab = label_image(cls, np.where(valid, zg, 0), fx)
    region = lab['region'] & valid

    e3 = np.linalg.norm(P - G, axis=-1)
    l1 = np.abs(P - G).mean(-1)
    dz = P[..., 2] - zg

    # queries: all object pixels below the cap + a subsample of the widest stratum
    q = region & (lab['s_px'] < len(PX_NAMES) - 1)
    wide = np.flatnonzero(region & (lab['s_px'] == len(PX_NAMES) - 1))
    if len(wide) > BIG_SUB:
        wide = rng.choice(wide, BIG_SUB, replace=False)
    qf = q.ravel().copy()
    qf[wide] = True
    q = qf.reshape(q.shape)
    nn_c = np.full(valid.shape, np.nan, np.float32)
    nn_c_pm = np.full(valid.shape, np.nan, np.float32)
    nn_a = np.full(valid.shape, np.nan, np.float32)
    if q.any():
        # restrict clouds to +-20 px around the queries (20 px at 1.3 m ~ 7 cm > NN_UB)
        near = cv2.dilate(q.astype(np.uint8), np.ones((41, 41), np.uint8)) > 0
        cloud_gm = P[valid & near]                           # GT-mask-combined prediction
        pm = (pred_cls > 0) & near                           # predicted-mask cloud
        cloud_pm = (P if P_pm is None else P_pm)[pm] if pm.any() else np.zeros((1, 3), np.float32) + 1e3
        gt_cloud = G[valid & near]
        gq = G[q]
        nn_c[q] = cKDTree(cloud_gm).query(gq, distance_upper_bound=NN_UB, workers=-1)[0]
        nn_c_pm[q] = cKDTree(cloud_pm).query(gq, distance_upper_bound=NN_UB, workers=-1)[0]
        nn_a[q] = cKDTree(gt_cloud).query(P[q], distance_upper_bound=NN_UB, workers=-1)[0]

    zbg = background_depth(np.where(valid, zg, 0), region)
    gap = zbg - zg
    bg_ok = region & (gap > 0.02)
    bg_t = np.where(bg_ok, (P[..., 2] - zg) / np.maximum(gap, 1e-6), np.nan)

    rows = []
    s_free = np.where(lab['occl'], -1, lab['s_px'])   # silhouette-thin only (no nearer occluder)
    for kind, sid, names in (('px', lab['s_px'], PX_NAMES), ('mm', lab['s_mm'], MM_NAMES),
                             ('pxfree', s_free, PX_NAMES)):
        for r in strata_stats(names, sid, region, e3, l1, dz, nn_c, nn_c_pm, nn_a, objprob,
                              bg_t, bg_ok):
            r['kind'] = kind
            rows.append(r)

    thin = q  # all queried pixels (every pixel <= 16 px + BIG_SUB sample of > 16 px)
    pix = dict(s_mm=lab['s_mm'][thin], s_px=lab['s_px'][thin], occl=lab['occl'][thin],
               pix_idx=np.flatnonzero(thin).astype(np.int32),width_px=lab['width_px'][thin].astype(np.float16),
               width_mm=lab['width_mm'][thin].astype(np.float16),
               z=zg[thin].astype(np.float16), e3=e3[thin].astype(np.float16),
               dz=dz[thin].astype(np.float16), nn_c=nn_c[thin].astype(np.float16),
               nn_c_pm=nn_c_pm[thin].astype(np.float16), bg_t=bg_t[thin].astype(np.float16),
               objprob=objprob[thin].astype(np.float16))
    n_thin = {nm: int(((lab['s_px'] == k) & region).sum()) for k, nm in enumerate(PX_NAMES)}
    return rows, pix, n_thin, lab


def job(meta, v, P, pc, op, P_pm, ppath, do_analysis=True):
    if not do_analysis:
        return meta, [], {}, {}
    rng = np.random.default_rng(meta['scene'] * 100 + meta['frame'] * 10 + meta['cam'])
    rows, pix, n_thin, lab = analyze(v, P, pc, op, meta['S'], meta['fx'], rng, P_pm)
    if ppath and (n_thin['<3'] + n_thin['3-5']) >= 30:
        np.savez_compressed(ppath, z_pred=P[..., 2].astype(np.float16), pred_cls=pc,
                            width_px=np.where(np.isinf(lab['width_px']), 99, lab['width_px']).astype(np.float16))
    return meta, rows, pix, n_thin


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='robo3r_wq', choices=list(common.WEIGHTS))
    ap.add_argument('--splits', default='notgrip,grip')
    ap.add_argument('--scene_start', type=int, default=0)
    ap.add_argument('--n_scenes', type=int, default=100)
    ap.add_argument('--scene_stride', type=int, default=10)
    ap.add_argument('--frames', default='0,5')
    ap.add_argument('--cams', default='0,1,2,3')
    ap.add_argument('--bs', type=int, default=4)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--paper_mode', action='store_true')
    ap.add_argument('--out', default=os.path.join(common.RES, 'raw'))
    ap.add_argument('--save_pred', default=os.path.join(common.DATA, 'preds'))
    ap.add_argument('--tag', default=None)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--analysis_procs', type=int, default=3)
    args = ap.parse_args()

    tag = args.tag or f"{args.model}{'_paper' if args.paper_mode else ''}"
    os.makedirs(args.out, exist_ok=True)
    pred_dir = os.path.join(args.save_pred, tag) if args.save_pred else None
    if pred_dir:
        os.makedirs(pred_dir, exist_ok=True)

    from robo3r.models.loss_eval import Robo3RLoss
    crit = Robo3RLoss()
    model = common.build_model(args.model)
    torch.backends.cuda.matmul.allow_tf32 = True

    img_rows, strat_rows, pix_all = [], [], {}
    pool = ProcessPoolExecutor(args.analysis_procs)
    futs = []

    def collect(res):
        meta, rows, pix, n_thin = res
        img_rows.append(dict(meta, **{f'npx_{k}': n for k, n in n_thin.items()}))
        for r in rows:
            r.update(split=meta['split'], scene=meta['scene'], frame=meta['frame'], cam=meta['cam'])
            strat_rows.append(r)
        for k, x in pix.items():
            pix_all.setdefault(k, []).append(x)
        if pix:
            pix_all.setdefault('img_id', []).append(np.full(len(pix['e3']), len(img_rows) - 1, np.int32))
    t_model = 0.0
    n_done = 0
    t_start = time.time()
    torch.cuda.reset_peak_memory_stats()
    for split in args.splits.split(','):
        scenes = list(range(args.scene_start, 1000, args.scene_stride))[: args.n_scenes]
        items = [(s, f, c) for s in scenes for f in parse_list(args.frames)
                 for c in parse_list(args.cams)]
        if args.paper_mode:  # eval.py: one random camera per (scene, frame)
            items = [(s, f, 0) for s in scenes for f in parse_list(args.frames)]
        if args.limit:
            items = items[: args.limit]
        dl = torch.utils.data.DataLoader(Items(split, items, args.paper_mode), batch_size=args.bs,
                                         num_workers=args.workers, collate_fn=collate,
                                         persistent_workers=False)
        for batch in dl:
            imgs = batch['img'][:, None].cuda()
            qpos = batch['robot_qpos'][:, None].cuda()
            torch.cuda.synchronize()
            t0 = time.time()
            with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                pred = model(imgs, other={'robot_qpos': qpos})
            torch.cuda.synchronize()
            t_model += time.time() - t0

            # --- combine heads with GT masks as eval.py:133-137 ---
            rm = batch['robot_mask'][:, None].bool().cuda()
            om = batch['object_mask'][:, None].bool().cuda()
            tm = batch['table_mask'][:, None].bool().cuda()
            if args.model == 'pi3':
                lp = pred['local_points'].float()
                pred_cls = torch.ones_like(om, dtype=torch.uint8)  # pi3: every pixel predicted
                objprob = torch.full(om.shape, float('nan'), device=om.device)
            else:
                lp = torch.zeros_like(pred['local_points']).float()
                lp[rm] = pred['robot_point'][rm].float()
                lp[om] = pred['object_point'][om].float()
                lp[tm] = pred['table_point'][tm].float()
                probs = torch.stack([pred['table_mask'], pred['robot_mask'], pred['object_mask']], -1).float()
                pmax, parg = probs.max(-1)
                pred_cls = torch.where(pmax > 0.5, parg + 1, 0).to(torch.uint8)
                # predicted-mask cloud: each pixel uses the head of its predicted class
                heads = torch.stack([pred['table_point'], pred['robot_point'], pred['object_point']], -2).float()
                lp_pm = torch.gather(heads, -2, parg[..., None, None].expand(*parg.shape, 1, 3)).squeeze(-2)
                objprob = pred['object_mask'].float()

            # --- paper metric with their criterion (needs list-of-views of batched tensors) ---
            gt_view = {k: batch[k].cuda() if isinstance(batch[k], torch.Tensor) else batch[k]
                       for k in batch}
            gt_view['img'] = imgs[:, 0]
            gt_view['dataset'] = batch['dataset']
            p_in = {'local_points': lp, 'camera_poses': pred['camera_poses'].float(),
                    'scale': pred['scale'].float(), 'abs_pose': pred['abs_pose'].float()}
            # per-image (B=1 slices) so we get per-image metric and per-image S
            for b in range(imgs.shape[0]):
                one = {k: (x[b:b + 1] if isinstance(x, torch.Tensor) else [x[b]]) for k, x in gt_view.items()}
                pb = {k: x[b:b + 1].clone() for k, x in p_in.items()}
                with torch.autocast('cuda', enabled=False):
                    det = crit(dict(pb), [one])
                    g = crit.prepare_gt([one])
                    _, S = crit.point_loss(dict(pb), g)
                S = float(S.view(-1)[0])
                s, f, c = [int(x) for x in batch['item'][b]]
                P = (lp[b, 0] * S).cpu().numpy()
                # predicted-mask cloud: head chosen by the predicted class (inference.py style)
                P_pm = None if args.model == 'pi3' else (lp_pm[b, 0] * S).cpu().numpy()
                v = {k: (batch[k][b].numpy() if isinstance(batch[k], torch.Tensor) else batch[k][b])
                     for k in ('pts3d_cam', 'valid_mask', 'robot_mask', 'object_mask', 'table_mask',
                               'camera_intrinsics')}
                pred_scale = float(pred['scale'].view(imgs.shape[0], -1)[b, 0])
                meta = dict(split=split, scene=s, frame=f, cam=c, S=S, pred_scale=pred_scale,
                            point_err=det['local_pts_loss'], scale_err=det['scale_loss'],
                            fx=float(v['camera_intrinsics'][0, 0]))
                ppath = os.path.join(pred_dir, f'{split}_{s:04d}_{f}_{c}.npz') if pred_dir else None
                futs.append(pool.submit(job, meta, v, P, pred_cls[b, 0].cpu().numpy(),
                                        objprob[b, 0].cpu().numpy(), P_pm, ppath,
                                        not args.paper_mode))
            while len(futs) > 16 or (futs and futs[0].done()):
                collect(futs.pop(0).result())
            n_done += imgs.shape[0]
            if n_done % 40 < imgs.shape[0]:
                el = time.time() - t_start
                print(f'[{tag}] {split} {n_done} imgs  {el:.0f}s total  model {t_model/n_done:.3f}s/img  '
                      f'peak {torch.cuda.max_memory_allocated()/2**30:.2f} GiB  '
                      f'mean point_err {np.mean([r["point_err"] for r in img_rows])*1000:.2f} mm', flush=True)

    for fu in futs:
        collect(fu.result())
    pool.shutdown()
    el = time.time() - t_start
    with open(os.path.join(args.out, f'{tag}_images.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(img_rows[0]))
        w.writeheader(); w.writerows(img_rows)
    keys = sorted({k for r in strat_rows for k in r})
    if strat_rows:
      with open(os.path.join(args.out, f'{tag}_strata.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader(); w.writerows(strat_rows)
    if pix_all:
      os.makedirs(common.RUNS, exist_ok=True)
      np.savez_compressed(os.path.join(common.RUNS, f'{tag}_thinpix.npz'),
                        **{k: np.concatenate(v) for k, v in pix_all.items()})
    with open(os.path.join(args.out, f'{tag}_timing.txt'), 'w') as fh:
        fh.write(f'images {n_done}\nwall_s {el:.1f}\nmodel_s {t_model:.1f}\nmodel_s_per_img {t_model/max(n_done,1):.4f}\n'
                 f'peak_alloc_GiB {torch.cuda.max_memory_allocated()/2**30:.3f}\n'
                 f'peak_reserved_GiB {torch.cuda.max_memory_reserved()/2**30:.3f}\nargs {vars(args)}\n')
    print('done', tag, n_done, f'{el:.0f}s')


if __name__ == '__main__':
    main()
