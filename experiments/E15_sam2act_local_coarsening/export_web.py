"""Export E15 runs for the browser page (viz/index.html).

Writes a self-contained local site to runs/E15_sam2act_local_coarsening/web/ (index.html, data/, videos/, figs/),
served by the "e15-viz" entry in .claude/launch.json (http://localhost:8772). Contents of data/:
- episodes.json  every closed-loop episode (compact per-keyframe arrays) + teacher-forced keyframe-0 shifts
- clouds.json  example clouds from peg_tf episode 0, cropped around the ring and the target pillar;
  per keyframe and condition a base64 blob of float32 xyz followed by uint8 rgb
- videos.json    the re-recorded cases (record_cases.py) with their own outcome and the logged tallies
usage (WSL env): python export_web.py
"""
import base64
import glob
import shutil
import json
import os
from collections import defaultdict

import numpy as np

from analyze import RUNS, peg_release, sym_deg

SITE = os.path.join(RUNS, "web")
OUT = os.path.join(SITE, "data")
CLOUD_CONDS = ["none", "coarse2", "coarse5", "coarse10", "coarse20", "ctrl10", "ctrl20", "drop"]
CROP = 0.12  # m, radius kept around the ring and the target-pillar top
TASK_SHORT = {"insert_onto_square_peg": "peg", "place_shape_in_shape_sorter": "shape", "stack_cups": "cups"}


def ring_pillar_yaw(st, i):
    """Ring yaw vs target pillar after the release move at step i (needs pillar_quat; r2 and later)."""
    from scipy.spatial.transform import Rotation as R
    if "pillar_quat" not in st[i]["sim"]:
        return None
    ring = R.from_quat(st[i]["sim"]["ring_quat"])
    dg = R.from_quat(st[i]["pred"][3:7]) * R.from_quat(st[i - 1]["pred"][3:7]).inv()
    y = ((dg * ring) * R.from_quat(st[i]["sim"]["pillar_quat"]).inv()).as_euler("xyz", degrees=True)[2] % 90
    return round(float(min(y, 90 - y)), 1)


def episode_row(r, tag):
    task = r["task"]
    st = r["steps"]
    row = {"tag": tag, "task": TASK_SHORT[task], "cond": r["cond"], "rep": r["rep"], "ep": r["ep"],
           "var": r["variation"], "lang": r["lang"], "ok": bool(r["success"]), "n": len(st),
           "err": r.get("error")}
    # per keyframe: predicted xyz (mm), gripper open, and the main object's xyz (mm) before the action
    obj_key = {"insert_onto_square_peg": "ring_pos", "place_shape_in_shape_sorter": "shape_pos"}.get(task)
    row["k"] = [[round(1000 * x) for x in s["pred"][:3]] + [int(round(s["pred"][7]))]
                + ([round(1000 * x) for x in s["sim"][obj_key]] if obj_key else []) for s in st]
    if task == "insert_onto_square_peg":
        row["goal"] = [round(1000 * x) for x in st[0]["sim"]["pillar_pos"]]
        row["yaw0"] = round(sym_deg(st[0]["pred"][3:7], r["gt_keyposes"][0][3:7]), 1)
        phase, off = peg_release(r)
        row["phase"] = phase
        row["off"] = None if not np.isfinite(off) else round(off, 1)
        row["yawrel"] = None
        for i in range(1, len(st)):
            if st[i]["sim"]["ring_pos"][2] > 0.8 and round(st[i]["pred"][7]) == 1 and round(st[i - 1]["pred"][7]) == 0:
                row["yawrel"] = ring_pillar_yaw(st, i)
                break
    elif task == "place_shape_in_shape_sorter":
        row["goal"] = [round(1000 * x) for x in st[0]["sim"]["drop_pos"]]
        row["tight"] = r["variation"] in (0, 1, 2)
    return row


def main():
    os.makedirs(OUT, exist_ok=True)
    eps, tf = [], {}
    for d in sorted(glob.glob(os.path.join(RUNS, "*"))):
        tag = os.path.basename(d)
        f = os.path.join(d, "episodes.jsonl")
        if tag in ("web", "logs", "videos") or not os.path.exists(f):
            continue
        recs = [json.loads(l) for l in open(f, encoding="utf-8")]
        if recs and recs[0]["mode"] == "closed":
            eps += [episode_row(r, tag) for r in recs]
        elif recs:
            # teacher-forced: keyframe-0 translation / rotation change vs none, per condition
            sk = 4 if recs[0]["task"] == "insert_onto_square_peg" else 1
            conds = sorted(set.intersection(*[set(s["preds"]) for r in recs for s in r["steps"]]))
            out = {}
            for c in conds:
                mv = [1000 * float(np.linalg.norm(np.asarray(r["steps"][0]["preds"][c]["pred"][:3]) -
                                                  np.asarray(r["steps"][0]["preds"]["none"]["pred"][:3]))) for r in recs]
                rot = [sym_deg(r["steps"][0]["preds"][c]["pred"][3:7], r["steps"][0]["preds"]["none"]["pred"][3:7], sk)
                       for r in recs]
                out[c] = {"mv": [round(x, 1) for x in mv], "rot": [round(x, 1) for x in rot]}
            tf[tag] = {"task": TASK_SHORT[recs[0]["task"]], "n": len(recs), "k0": out}
    json.dump({"episodes": eps, "tf": tf}, open(os.path.join(OUT, "episodes.json"), "w"), separators=(",", ":"))
    print(len(eps), "closed episodes;", list(tf))

    # clouds: peg_tf episode 0, keyframes 0-3
    rec = json.loads(open(os.path.join(RUNS, "peg_tf", "episodes.jsonl"), encoding="utf-8").readline())
    meta = {"ep": rec["ep"], "lang": rec["lang"], "conds": CLOUD_CONDS, "steps": []}
    for k in range(4):
        sim = rec["steps"][k]["sim"]
        ring, pil = np.asarray(sim["ring_pos"]), np.asarray(sim["pillar_pos"]) + [0, 0, 0.06]
        centre = (ring + pil) / 2
        smeta = {"k": k, "ring": ring.tolist(), "pillar": pil.tolist(), "centre": centre.tolist(), "n": {}, "b64": {}}
        for c in CLOUD_CONDS:
            z = np.load(os.path.join(RUNS, "peg_tf", f"cloud_ep{rec['ep']}_s{k}_{c}.npz"))
            pc, rgb = z["pc"].astype(np.float32), z["rgb"]
            keep = (np.linalg.norm(pc - ring, axis=1) < CROP) | (np.linalg.norm(pc - pil, axis=1) < CROP)
            pc, rgb = pc[keep] - centre.astype(np.float32), (np.clip(rgb[keep], 0, 1) * 255).astype(np.uint8)
            blob = np.ascontiguousarray(pc).tobytes() + np.ascontiguousarray(rgb).tobytes()
            smeta["b64"][c] = base64.b64encode(blob).decode("ascii")
            smeta["n"][c] = int(len(pc))
        meta["steps"].append(smeta)
    json.dump(meta, open(os.path.join(OUT, "clouds.json"), "w"))
    print("clouds", [s["n"] for s in meta["steps"]][:1], os.path.getsize(os.path.join(OUT, "clouds.json")) // 1024, "KB")

    # videos
    vf = os.path.join(RUNS, "videos", "episodes.jsonl")
    if os.path.exists(vf):
        tally = defaultdict(list)
        for e in eps:
            if e["task"] == "peg" and e["tag"].startswith("peg_closed"):
                tally[(e["ep"], e["cond"])].append(int(e["ok"]))
        vids = []
        for l in open(vf, encoding="utf-8"):
            r = json.loads(l)
            t = tally[(r["ep"], r["cond"])]
            st, rel = r["steps"], None
            for i in range(1, len(st)):  # same release definition as the analysis
                if st[i]["sim"]["ring_pos"][2] > 0.8 and round(st[i]["pred"][7]) == 1 and round(st[i - 1]["pred"][7]) == 0:
                    rel = ring_pillar_yaw(st, i)
                    break
            vids.append({"ep": r["ep"], "cond": r["cond"], "file": r["video"], "ok": bool(r["success"]),
                         "yaw": rel, "final_yaw": round(r["final_yaw_deg"], 1), "n": r["n_steps"], "lang": r["lang"],
                         "logged": [sum(t), len(t)]})
        json.dump(vids, open(os.path.join(OUT, "videos.json"), "w"), indent=0)
        print(len(vids), "videos")

    # page, videos and figures next to the data, so the folder is the whole site
    here = os.path.dirname(os.path.abspath(__file__))
    shutil.copy(os.path.join(here, "viz", "index.html"), SITE)
    for sub, src, pat in [("videos", os.path.join(RUNS, "videos"), "*.mp4"),
                          ("figs", os.path.join(here, "figs"), "*_summary.png")]:
        os.makedirs(os.path.join(SITE, sub), exist_ok=True)
        for f in glob.glob(os.path.join(src, pat)):
            shutil.copy(f, os.path.join(SITE, sub))
    shutil.copy(os.path.join(here, "figs", "sorter_plate.png"), os.path.join(SITE, "figs"))


if __name__ == "__main__":
    main()
