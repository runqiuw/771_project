"""Export E05 case crops (RGB / GT depth / predicted depth / object+thin mask).
Run with envs/robo3r python (uses Robo3R's own dataset class on CPU, exactly like experiments/E05_robo3r_thin/viz_cases.py).
Usage: e05_cases.py <viz/site/data dir>   (reads e05/_cases_in.json)"""
import importlib.util
import json
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(os.path.dirname(HERE))
spec = importlib.util.spec_from_file_location("vizcommon", os.path.join(HERE, "common.py"))
vc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vc)
sys.path.insert(0, os.path.join(PROJ, "experiments", "E05_robo3r_thin"))
import common as ec  # noqa: E402

HALF_X, HALF_Y = 100, 75


def main():
    cases = json.load(open(os.path.join(vc.OUT, "e05", "_cases_in.json"), encoding="utf-8"))["cases"]
    tag = "robo3r_wq"
    dss, out = {}, []
    for c in cases:
        sp = c["split"]
        if sp not in dss:
            dss[sp] = ec.make_dataset(sp)
        v = ec.load_view(dss[sp], c["scene"], c["frame"], c["cam"])
        rgb = np.asarray(v["img"])
        if rgb.shape[0] == 3:
            rgb = rgb.transpose(1, 2, 0)
        rgb = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)
        valid = v["valid_mask"].astype(bool)
        zg = np.where(valid, v["pts3d_cam"][..., 2], 0.0)
        obj = np.asarray(v["object_mask"]) > 0
        d = np.load(os.path.join(ec.DATA, "preds", f"{tag}__{sp}", f"{sp}_{c['scene']:04d}_{c['frame']}_{c['cam']}.npz"))
        zp = np.where(valid, d["z_pred"].astype(np.float32), 0.0)
        wpx = d["width_px"].astype(np.float32)
        thin = (wpx > 0) & (wpx <= 4)
        n_cc, _, st, cen = cv2.connectedComponentsWithStats(thin.astype(np.uint8), connectivity=8)
        if n_cc > 1:
            k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
            cx, cy = [int(x) for x in cen[k]]
        else:
            cx, cy = zg.shape[1] // 2, zg.shape[0] // 2
        H, W = zg.shape
        y0 = min(max(cy - HALF_Y, 0), H - 2 * HALF_Y)
        x0 = min(max(cx - HALF_X, 0), W - 2 * HALF_X)
        sl = (slice(y0, y0 + 2 * HALF_Y), slice(x0, x0 + 2 * HALF_X))
        seg = np.zeros(zg.shape, np.uint8)
        seg[obj] = 1
        seg[thin & obj] = 2
        mm = lambda a: np.clip(np.rint(a * 1000), 0, 65535).astype(np.uint16)
        hdr = dict(key=c["case"], split=sp, scene=c["scene"], frame=c["frame"], cam=c["cam"], w=2 * HALF_X,
                   h=2 * HALF_Y, x0=int(x0), y0=int(y0), full=[W, H], units="mm", kind=c["kind"])
        vc.write_pack(f"e05/cases/{c['case']}.bin", hdr,
                      [("rgb", np.ascontiguousarray(rgb[sl])), ("gt", mm(zg[sl])), ("pred", mm(zp[sl])),
                       ("seg", seg[sl])])
        out.append(dict(case=c["case"], split=sp, scene=c["scene"], frame=c["frame"], cam=c["cam"]))
        print(f"  E05 case {c['case']} {sp} s{c['scene']} f{c['frame']} c{c['cam']}", flush=True)
    vc.write_json("e05/cases.json", dict(cases=out, crop=[2 * HALF_X, 2 * HALF_Y]))


if __name__ == "__main__":
    main()
