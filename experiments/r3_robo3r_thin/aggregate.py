"""Aggregate raw per-image / per-stratum CSVs into tables (markdown) and figures."""
import glob
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import common
from thin_labels import PX_NAMES, MM_NAMES

RES = os.path.join(common.PROJ, 'results', 'r3_robo3r_thin')
RAW = os.path.join(RES, 'raw')
FIG = os.path.join(RES, 'figs')
TAUS = (2, 5, 10)
PX_LABEL = {'<3': '1-2', '3-5': '3-4', '5-8': '5-7', '8-16': '8-16', '>16': '>16'}


def md_table(df, floatfmt='{:.1f}'):
    cols = list(df.columns)
    out = ['| ' + ' | '.join(str(c) for c in cols) + ' |', '|' + '---|' * len(cols)]
    for _, r in df.iterrows():
        out.append('| ' + ' | '.join(floatfmt.format(x) if isinstance(x, (float, np.floating)) else str(x)
                                     for x in r.values) + ' |')
    return '\n'.join(out)


def strata_table(st, kind, names):
    rows = []
    for nm in names:
        d = st[(st.kind == kind) & (st.stratum == nm)]
        if d.empty:
            continue
        n, nq = d.n.sum(), d.nq.sum()
        r = {'stratum': PX_LABEL.get(nm, nm) if kind in ('px', 'pxfree') else nm, 'images': d[['split', 'scene', 'frame', 'cam']].drop_duplicates().shape[0],
             'pixels': int(n),
             'L1 (mm)': d.sum_l1.sum() / n * 1000, 'e3 (mm)': d.sum_e3.sum() / n * 1000,
             '|dz| (mm)': d.sum_absdz.sum() / n * 1000, 'dz bias (mm)': d.sum_dz.sum() / n * 1000}
        for t in TAUS:
            r[f'acc@{t}'] = d[f'acc_{t}mm'].sum() / n * 100
        for t in TAUS:
            r[f'rec@{t}'] = d[f'rec_{t}mm'].sum() / nq * 100 if nq else np.nan
        r['recPM@5'] = d['recpm_5mm'].sum() / nq * 100 if nq else np.nan
        r['Chamfer (mm)'] = (d.sum_nn_c.sum() + d.sum_nn_a.sum()) / (2 * nq) * 1000 if nq else np.nan
        r['objmask%'] = d.n_objpred.sum() / n * 100
        r['bgfill%'] = d.n_bgfill.sum() / d.n_bg.sum() * 100 if d.n_bg.sum() else np.nan
        r['n_bg'] = int(d.n_bg.sum())
        rows.append(r)
    return pd.DataFrame(rows)


def census_tables(c):
    out = []
    tot_img = len(c)
    for cname, title in (('obj', 'object'), ('rob', 'robot')):
        row_px = {f'{PX_LABEL[nm]} px': c[f'{cname}_px_{nm}'].sum() for nm in PX_NAMES}
        tot = c[f'{cname}_npx'].sum()
        frac = {k: v / tot * 100 for k, v in row_px.items()}
        out.append((title, tot, row_px, frac,
                    {f'{nm} mm': c[f'{cname}_mm_{nm}'].sum() / tot * 100 for nm in MM_NAMES},
                    (c[f'{cname}_px_<3'] >= 50).mean() * 100,
                    (c[f'{cname}_thin_cc'] > 0).mean() * 100, c[f'{cname}_thin_cc'].mean()))
    return tot_img, out


def main():
    os.makedirs(FIG, exist_ok=True)
    lines = []
    # ---------- census ----------
    cpath = os.path.join(RAW, 'gt_census.csv')
    if os.path.exists(cpath):
        c = pd.read_csv(cpath)
        n_img, rows = census_tables(c)
        lines.append(f'## census ({n_img} images)\n')
        for title, tot, cnt, frac, mmfrac, f50, fcc, mcc in rows:
            lines.append(f'**{title}** total px {tot:,}; px-strata %: ' +
                         ', '.join(f'{k} {v:.2f}' for k, v in frac.items()) +
                         '; mm-strata %: ' + ', '.join(f'{k} {v:.2f}' for k, v in mmfrac.items()) +
                         f'; images with >=50 px of 1-2px width: {f50:.1f}%; images with a thin (<=4px, >=10px) region: {fcc:.1f}%; mean #regions {mcc:.2f}\n')
        for cname in ('obj', 'rob'):
            if f'{cname}_pxfree_<3' in c:
                tot = c[f'{cname}_npx'].sum()
                lines.append(f'{cname} FREE-silhouette (no nearer robot/object within w+1 px) px-strata %: ' +
                             ', '.join(f'{PX_LABEL[nm]} {c[f"{cname}_pxfree_{nm}"].sum()/tot*100:.3f}' for nm in PX_NAMES) +
                             '; mm-strata %: ' + ', '.join(f'{nm} {c[f"{cname}_mmfree_{nm}"].sum()/tot*100:.3f}' for nm in MM_NAMES) +
                             f'; images with a free thin (<=4px, >=10px) region: {(c[f"{cname}_thinfree_cc"] > 0).mean()*100:.1f}% '
                             f'(total regions {c[f"{cname}_thinfree_cc"].sum()})\n')
                lines.append(f'{cname} absolute pixel counts: ' + ', '.join(f'{PX_LABEL[nm]} {c[f"{cname}_px_{nm}"].sum():,} (free {c[f"{cname}_pxfree_{nm}"].sum():,})' for nm in PX_NAMES) +
                             '; mm: ' + ', '.join(f'{nm} {c[f"{cname}_mm_{nm}"].sum():,} (free {c[f"{cname}_mmfree_{nm}"].sum():,})' for nm in MM_NAMES) + '\n')
        lines.append(f"object median depth (m): {c.obj_zmed.median():.3f} (p10 {c.obj_zmed.quantile(.1):.3f}, p90 {c.obj_zmed.quantile(.9):.3f}); fx median {c.fx.median():.1f}\n")
        lines.append(f"=> 1 px at median depth = {c.obj_zmed.median()/c.fx.median()*1000:.2f} mm\n")
        for sp in ('notgrip', 'grip'):
            d = c[c.split == sp]
            lines.append(f'{sp}: obj px 1-2 px stratum {d["obj_px_<3"].sum()/d.obj_npx.sum()*100:.2f}%, <2mm {d["obj_mm_<2"].sum()/d.obj_npx.sum()*100:.3f}%, 2-5mm {d["obj_mm_2-5"].sum()/d.obj_npx.sum()*100:.2f}%\n')
        # figure: histogram of thin-pixel counts per image
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
        for sp in ('notgrip', 'grip'):
            d = c[c.split == sp]
            ax[0].hist(d['obj_px_<3'] + d['obj_px_3-5'], bins=np.arange(0, 600, 10), histtype='step', label=sp)
            ax[1].hist(d.obj_zmed.dropna(), bins=50, histtype='step', label=sp)
        ax[0].set_xlabel('object pixels with width <= 4 px (per image)'); ax[0].set_ylabel('#images'); ax[0].legend()
        ax[1].set_xlabel('median object depth (m)'); ax[1].legend()
        fig.tight_layout(); fig.savefig(os.path.join(FIG, 'census.png'), dpi=110); plt.close(fig)

    # ---------- per model ----------
    stereo = pd.read_csv(os.path.join(common.PROJ, 'results', 'depth_probe', 'summary.csv'))
    curves = {}
    groups = {}
    for p in sorted(glob.glob(os.path.join(RAW, '*_images.csv'))):
        t = os.path.basename(p)[:-len('_images.csv')]
        groups.setdefault(t.split('__')[0], []).append(t)
    for tag, parts in groups.items():
        im = pd.concat([pd.read_csv(os.path.join(RAW, f'{t}_images.csv')) for t in parts], ignore_index=True)
        lines.append(f'\n## {tag}: {len(im)} images\n')
        for sp, d in im.groupby('split'):
            lines.append(f'- {sp}: paper point err (mean of per-image L1) = {d.point_err.mean()*1000:.2f} mm '
                         f'(median {d.point_err.median()*1000:.2f}); scale err = {d.scale_err.mean():.4f}; n={len(d)}\n')
        lines.append(f'- all: point err {im.point_err.mean()*1000:.2f} mm; scale err {im.scale_err.mean():.4f}\n')
        if tag.endswith('_paper'):
            continue
        st = pd.concat([pd.read_csv(os.path.join(RAW, f'{t}_strata.csv')) for t in parts], ignore_index=True)
        for kind, names in (('px', PX_NAMES), ('mm', MM_NAMES), ('pxfree', PX_NAMES)):
            t = strata_table(st, kind if kind != 'pxfree' else 'pxfree', names)
            lines.append(f'\n### {tag} strata by {kind}\n\n' + md_table(t) + '\n')
            t.to_csv(os.path.join(RES, f'table_{tag}_{kind}.csv'), index=False)
        # continuous curves from per-pixel records
        pz = [np.load(os.path.join(RAW, f'{t}_thinpix.npz')) for t in parts]
        pix = {k: np.concatenate([z[k] for z in pz]) for k in pz[0].files}
        w = pix['width_px'].astype(np.float32)
        nn = pix['nn_c'].astype(np.float32)
        nnpm = pix['nn_c_pm'].astype(np.float32)
        e3 = pix['e3'].astype(np.float32)
        bgt = pix['bg_t'].astype(np.float32)
        occl = pix['occl'].astype(bool)
        dz = np.abs(pix['dz'].astype(np.float32))
        z = pix['z'].astype(np.float32)
        wb = np.where(np.isinf(w), 20, w)          # >16 px plotted at 20
        ws = np.array(list(range(1, 17)) + [20])

        def frac(cond, extra=None):
            out = []
            for k in ws:
                sel = (wb == k) if extra is None else (wb == k) & extra
                out.append(np.mean(cond[sel]) if sel.sum() >= 50 else np.nan)
            return np.array(out) * 100
        curves[tag] = dict(
            w=ws, n=[int((wb == k).sum()) for k in ws],
            rec5=frac(nn < 0.005), rec10=frac(nn < 0.010), rec5pm=frac(nnpm < 0.005),
            rec5free=frac(nn < 0.005, ~occl),
            dz5=frac(dz < 0.005), dz5free=frac(dz < 0.005, ~occl), dzrel=frac(dz / z < 0.01),
            bgt=bgt[~np.isnan(bgt) & (w <= 4)], bgtfree=bgt[~np.isnan(bgt) & (w <= 4) & ~occl])
        lines.append(f'\nper-width (px) n: {curves[tag]["n"]}\n')
        med = []
        occl = pix['occl'].astype(bool)
        for k, nm in enumerate(PX_NAMES):
            for free in (False, True):
                sel = (pix['s_px'] == k) & (~occl if free else True)
                if sel.sum() == 0:
                    continue
                med.append({'stratum': PX_LABEL[nm] + (' free' if free else ''), 'n (queried)': int(sel.sum()),
                            'median e3 (mm)': float(np.median(e3[sel])) * 1000,
                            'p90 e3 (mm)': float(np.percentile(e3[sel], 90)) * 1000,
                            'median NN-compl (mm)': float(np.median(np.minimum(nn[sel], 0.05))) * 1000,
                            'median dz (mm)': float(np.median(pix['dz'][sel].astype(np.float32))) * 1000})
        lines.append(f'\n### {tag} medians (per-pixel)\n\n' + md_table(pd.DataFrame(med)) + '\n')
        pd.DataFrame(med).to_csv(os.path.join(RES, f'table_{tag}_medians.csv'), index=False)

    if curves:
        fig, ax = plt.subplots(1, 3, figsize=(18, 4.6))
        act = stereo[stereo.config.str.contains('active|D415', case=False) & ~((stereo.config == 'D415_disp128') & (stereo.dist < 0.4))]
        for tag, cv in curves.items():
            l, = ax[0].plot(cv['w'], cv['dz5'], 'o-', label=f'{tag}: |dz|<5 mm (all)')
            ax[0].plot(cv['w'], cv['dz5free'], 'd--', c=l.get_color(), label=f'{tag}: |dz|<5 mm (free silhouette)')
            ax[0].plot(cv['w'], cv['dzrel'], 's:', c=l.get_color(), label=f'{tag}: |dz|/z<1%')
            l, = ax[1].plot(cv['w'], cv['rec5'], 'o-', label=f'{tag}: NN-recall@5 mm')
            ax[1].plot(cv['w'], cv['rec10'], 's--', c=l.get_color(), label=f'{tag}: NN-recall@10 mm')
            ax[1].plot(cv['w'], cv['rec5free'], 'd-.', c=l.get_color(), label=f'{tag}: @5 mm, free silhouette')
        ax[0].scatter(act.width_px, act.frac_mask_correct * 100, c='k', marker='x',
                      label='SAPIEN active stereo 0.3-0.6 m: |dz|<5 mm (depth_probe)')
        for a, t in zip(ax[:2], ('per-pixel depth accuracy vs apparent width', 'GT->pred NN completeness vs width')):
            a.set_xlabel('apparent local width (px); 20 = >16 px'); a.set_ylabel('%'); a.set_title(t)
            a.set_ylim(0, 100); a.legend(fontsize=6.5); a.grid(alpha=.3)
        for tag, cv in curves.items():
            if len(cv['bgt']):
                l = ax[2].hist(np.clip(cv['bgt'], -0.5, 1.5), bins=80, histtype='step', density=True, label=f'{tag} all')[2][0]
                ax[2].hist(np.clip(cv['bgtfree'], -0.5, 1.5), bins=80, histtype='step', density=True, ls='--',
                           color=l.get_edgecolor(), label=f'{tag} free silhouette')
        ax[2].axvline(0, c='g', ls=':'); ax[2].axvline(1, c='r', ls=':')
        ax[2].set_xlabel('t = (z_pred - z_gt)/(z_bg - z_gt), width <= 4 px; 0 = correct, 1 = background (clipped)')
        ax[2].set_title('background-fill check'); ax[2].legend(fontsize=7)
        fig.tight_layout(); fig.savefig(os.path.join(FIG, 'recall_vs_width.png'), dpi=110); plt.close(fig)
        for tag, cv in curves.items():
            lines.append(f'\n{tag} curves (w=1..16,>16): ' + '; '.join(f"{k}=" + ','.join(f'{x:.1f}' for x in cv[k]) for k in ('dz5', 'dz5free', 'dzrel', 'rec5', 'rec10', 'rec5free')))
            lines.append(f'{tag} bg_t (w<=4): frac t>0.5 {np.mean(cv["bgt"] > 0.5)*100:.1f}% (free {np.mean(cv["bgtfree"] > 0.5)*100:.1f}%), '
                         f't<-0.5 {np.mean(cv["bgt"] < -0.5)*100:.1f}% (free {np.mean(cv["bgtfree"] < -0.5)*100:.1f}%), '
                         f'|t|<0.25 {np.mean(np.abs(cv["bgt"]) < 0.25)*100:.1f}%\n')

    with open(os.path.join(RES, 'summary_auto.md'), 'w', encoding='utf8') as fh:
        fh.write('\n'.join(lines))
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
