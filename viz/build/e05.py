"""E05: Robo3R thin-structure eval -> census / strata / bg_t json, scatter of images, and case selection.
Case images (RGB/GT/pred crops) are exported by e05_cases.py, which needs the envs/robo3r python (cv2 + torch dataset class)."""
import os
import subprocess

import numpy as np

from common import EXP, PROJ, RUNS, DATA, read_csv, write_json, OUT

E05 = os.path.join(EXP, "E05_robo3r_thin")
RAW = os.path.join(E05, "raw")
TAGS = {"robo3r_wq": "Robo3R wQpos", "robo3r_woq": "Robo3R woQpos", "pi3": "π3 零样本"}
SPLITS = ["notgrip", "grip"]
OFFTABLE_FILES = {"robo3r_wq": "table_offtable_split.csv", "robo3r_woq": "table_offtable_split_robo3r_woq.csv",
                  "pi3": "table_offtable_split_pi3.csv"}
PXB = ["<3", "3-5", "5-8", "8-16", ">16"]
MMB = ["<2", "2-5", "5-10", "10-20", ">20"]


def census():
    rows = read_csv(os.path.join(RAW, "gt_census.csv"))
    n_img = len(rows)

    def tot(k):
        return float(sum(r[k] or 0 for r in rows))
    npx = tot("obj_npx")
    out = dict(n_images=n_img, obj_pixels=npx,
               px_all=[tot(f"obj_px_{b}") / npx for b in PXB], px_free=[tot(f"obj_pxfree_{b}") / npx for b in PXB],
               mm_all=[tot(f"obj_mm_{b}") / npx for b in MMB], mm_free=[tot(f"obj_mmfree_{b}") / npx for b in MMB],
               mm_all_px=[tot(f"obj_mm_{b}") for b in MMB], mm_free_px=[tot(f"obj_mmfree_{b}") for b in MMB],
               px_bins=PXB, mm_bins=MMB)
    z = np.array([r["obj_zmed"] for r in rows if r["obj_zmed"]], dtype=float)
    z = z[np.isfinite(z) & (z > 0)]
    h, e = np.histogram(z, bins=np.arange(0.3, 2.45, 0.05))
    out["z_hist"] = dict(edges=e.tolist(), counts=h.tolist(), median=float(np.median(z)),
                         p10=float(np.percentile(z, 10)), p90=float(np.percentile(z, 90)))
    fx = np.array([r["fx"] for r in rows], dtype=float)
    h, e = np.histogram(fx, bins=np.arange(fx.min() // 5 * 5, fx.max() + 6, 5))
    out["fx_hist"] = dict(edges=e.tolist(), counts=h.tolist(), median=float(np.median(fx)))
    out["mm_per_px"] = float(np.median(z) / np.median(fx) * 1000)
    out["img_with_thin_cc"] = float(np.mean([(r["obj_thin_cc"] or 0) > 0 for r in rows]))
    out["img_with_thin_free_cc"] = float(np.mean([(r["obj_thinfree_cc"] or 0) > 0 for r in rows]))
    return out


def strata():
    out = {}
    for tag in TAGS:
        o = {}
        for kind in ("px", "pxfree", "mm", "pxmm_free"):
            p = os.path.join(E05, f"table_{tag}_{kind}.csv")
            if os.path.exists(p):
                o[kind] = read_csv(p)
        p = os.path.join(E05, f"table_{tag}_medians.csv")
        if os.path.exists(p):
            o["medians"] = read_csv(p)
        p = os.path.join(E05, OFFTABLE_FILES[tag])
        if os.path.exists(p):
            o["offtable"] = read_csv(p)
        out[tag] = o
    return out


def bg_hist(report):
    edges = np.linspace(-2, 2, 81)
    out, curves = {}, {}
    for tag in TAGS:
        acc = {k: np.zeros(80) for k in ("thin", "thin_free", "wide")}
        cn = {k: np.zeros(17) for k in ("n", "n_free", "dz5", "dz5free", "dzrel", "rec5", "rec10", "rec5free")}
        st = {k: dict(n=0, lt_m05=0, gt_p05=0, mid=0) for k in acc}
        for sp in SPLITS:
            p = os.path.join(RUNS, "E05_robo3r_thin", f"{tag}__{sp}_thinpix.npz")
            if not os.path.exists(p):
                continue
            z = np.load(p)
            w = z["width_px"].astype(np.float32)
            t = z["bg_t"].astype(np.float32)
            occl = z["occl"].astype(bool)
            fin = np.isfinite(t)
            wb = np.where(np.isinf(w), 20, np.clip(np.rint(w), 1, 20)).astype(int)
            wi = np.where(wb == 20, 16, wb - 1)               # bin 0..15 = 1..16 px, bin 16 = >16
            dz = np.abs(z["dz"].astype(np.float32))
            zz = z["z"].astype(np.float32)
            nn = z["nn_c"].astype(np.float32)
            fr = ~occl
            for key, cond, sel in (("dz5", dz < 0.005, None), ("dz5free", dz < 0.005, fr),
                                   ("dzrel", dz / zz < 0.01, None), ("rec5", nn < 0.005, None),
                                   ("rec10", nn < 0.010, None), ("rec5free", nn < 0.005, fr)):
                m = np.ones(len(w), bool) if sel is None else sel
                cn[key] += np.bincount(wi[m], weights=cond[m], minlength=17)
            cn["n"] += np.bincount(wi, minlength=17)
            cn["n_free"] += np.bincount(wi[fr], minlength=17)
            groups = {"thin": (w <= 4) & fin, "thin_free": (w <= 4) & ~occl & fin, "wide": (w > 16) & fin}
            for k, m in groups.items():
                tt = t[m]
                acc[k] += np.histogram(np.clip(tt, -2, 2), bins=edges)[0]
                s = st[k]
                s["n"] += len(tt)
                s["lt_m05"] += int((tt < -0.5).sum())
                s["gt_p05"] += int((tt > 0.5).sum())
                s["mid"] += int((np.abs(tt) < 0.25).sum())
        curves[tag] = dict(w=list(range(1, 17)) + [20], n=cn["n"].tolist())
        for key in ("dz5", "dzrel", "rec5", "rec10"):
            curves[tag][key] = [100 * a / b if b >= 50 else None for a, b in zip(cn[key], cn["n"])]
        for key in ("dz5free", "rec5free"):
            curves[tag][key] = [100 * a / b if b >= 50 else None for a, b in zip(cn[key], cn["n_free"])]
        out[tag] = {k: dict(counts=acc[k].tolist(), n=st[k]["n"],
                            frac_gt_p05=st[k]["gt_p05"] / max(st[k]["n"], 1),
                            frac_lt_m05=st[k]["lt_m05"] / max(st[k]["n"], 1),
                            frac_mid=st[k]["mid"] / max(st[k]["n"], 1)) for k in acc}
    report.append("bg_t share t>0.5: " + ", ".join(
        f"{t}: thin {out[t]['thin']['frac_gt_p05']:.3f} free {out[t]['thin_free']['frac_gt_p05']:.3f}"
        f" |t|<.25 {out[t]['thin']['frac_mid']:.3f}  t<-.5 {out[t]['thin']['frac_lt_m05']:.3f}/{out[t]['thin_free']['frac_lt_m05']:.3f}"
        for t in out))
    write_json("e05/curves.json", dict(tags=curves))
    return dict(edges=edges.tolist(), tags=out)


def images_and_cases(report, n_worst=20, n_rand=20):
    """Scatter data for robo3r_wq (every image) + the ~40 images exported for the viewer."""
    tag = "robo3r_wq"
    ims = []
    for sp in SPLITS:
        ims_sp = read_csv(os.path.join(RAW, f"{tag}__{sp}_images.csv"))
        ims.append((sp, ims_sp))
    pix = {}
    for sp in SPLITS:
        z = np.load(os.path.join(RUNS, "E05_robo3r_thin", f"{tag}__{sp}_thinpix.npz"))
        off = np.load(os.path.join(RAW, f"{tag}__{sp}_offtable.npy"))
        w = z["width_px"].astype(np.float32)
        thin = w <= 4
        free = thin & ~z["occl"].astype(bool)
        n_img = len(ims[0][1] if sp == SPLITS[0] else ims[1][1])
        iid = z["img_id"]
        n_thin = np.bincount(iid[thin], minlength=n_img)
        n_free = np.bincount(iid[free], minlength=n_img)
        ontab = free & ~off
        n_on = np.bincount(iid[ontab], minlength=n_img)
        miss = ontab & (z["nn_c"].astype(np.float32) >= 0.005)
        n_miss = np.bincount(iid[miss], minlength=n_img)
        e3 = z["e3"].astype(np.float32)
        med_e3 = np.full(n_img, np.nan)
        order = np.argsort(iid[ontab], kind="stable")
        ids_s, e3_s = iid[ontab][order], e3[ontab][order]
        starts = np.searchsorted(ids_s, np.arange(n_img))
        ends = np.searchsorted(ids_s, np.arange(n_img), side="right")
        for i in np.flatnonzero(n_on >= 1):
            med_e3[i] = np.median(e3_s[starts[i]:ends[i]])
        pix[sp] = dict(n_thin=n_thin, n_free=n_free, n_on=n_on, miss=n_miss / np.maximum(n_on, 1), med_e3=med_e3)
    pred_root = os.path.join(DATA, "robo3r", "preds", f"{tag}__")
    pts, pool = [], []
    for sp, rows in ims:
        for i, r in enumerate(rows):
            has_pred = os.path.exists(f"{pred_root}{sp}/{sp}_{int(r['scene']):04d}_{int(r['frame'])}_{int(r['cam'])}.npz")
            p = pix[sp]
            rec = dict(split=sp, scene=int(r["scene"]), frame=int(r["frame"]), cam=int(r["cam"]), i=i,
                       point_err_mm=r["point_err"] * 1000, n_thin=int(p["n_thin"][i]), n_free=int(p["n_free"][i]),
                       n_on=int(p["n_on"][i]), miss=float(p["miss"][i]),
                       med_e3_mm=None if np.isnan(p["med_e3"][i]) else float(p["med_e3"][i]) * 1000, pred=has_pred)
            pts.append(rec)
            if has_pred and rec["n_on"] >= 40:
                pool.append(len(pts) - 1)
    # worst = highest NN-miss fraction then e3 (same ranking as experiments/E05_robo3r_thin/viz_cases.py --mode worst --on_table)
    worst = sorted(pool, key=lambda j: (pts[j]["miss"], pts[j]["med_e3_mm"] or 0), reverse=True)[:n_worst]
    rng = np.random.default_rng(0)
    rest = [j for j in pool if j not in set(worst)]
    rand = sorted(rng.choice(rest, size=min(n_rand, len(rest)), replace=False).tolist())
    cases = []
    for kind, js in (("worst", worst), ("random", rand)):
        for j in js:
            pts[j]["case"] = f"{kind}_{len(cases):02d}"
            pts[j]["kind"] = kind
            cases.append(pts[j])
    report.append(f"E05 cases: {len(worst)} worst + {len(rand)} random of pool {len(pool)}; scatter images {len(pts)}")
    return pts, cases


def build(only_charts=False):
    report = []
    write_json("e05/census.json", census())
    write_json("e05/strata.json", dict(tags=TAGS, data=strata()))
    write_json("e05/bgt.json", bg_hist(report))
    pts, cases = images_and_cases(report)
    cols = ["split", "scene", "frame", "cam", "point_err_mm", "n_thin", "n_free", "n_on", "miss", "med_e3_mm", "pred", "case", "kind"]
    write_json("e05/images.json", dict(cols=cols, rows=[[p.get(c) for c in cols] for p in pts]))
    for line in report:
        print("  E05", line)
    if only_charts:
        return
    py = os.path.join(PROJ, "envs", "robo3r", "Scripts", "python.exe")
    if not os.path.exists(py):
        print("  E05: envs/robo3r python missing, skipping case export")
        return
    write_json("e05/_cases_in.json", dict(cases=cases))
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    subprocess.check_call([py, os.path.join(os.path.dirname(os.path.abspath(__file__)), "e05_cases.py"), OUT], env=env)
    os.remove(os.path.join(OUT, "e05", "_cases_in.json"))
