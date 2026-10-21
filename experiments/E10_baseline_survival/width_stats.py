"""E10: sensor-pitch width and survival probability of the critical parts per camera and phase
(from render_degrade.py output + E07 clouds).  python experiments/E10_baseline_survival/width_stats.py"""
import glob, json, os, sys
from collections import defaultdict
import numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
from lodsampling.io import load_cloud
acc = defaultdict(list)
for f in sorted(glob.glob(os.path.join(ROOT, "runs/E10_baseline_survival/degrade/*.npz"))):
    stem = os.path.basename(f)[:-4]
    z = np.load(f); d = load_cloud(os.path.join(ROOT, "runs/E07_temporal_anchor/clouds", stem + "_r128.npz"))
    task = stem.split("_")[0]; ph = d["meta"]["phase"]
    names = list(d["part_names"])
    for p in (["needle", "needle_tip", "ring_rim"] if task == "threading" else ["nut_rim", "peg_square"]):
        for c, cam in enumerate(("agentview", "wrist")):
            m = (d["part_id"] == names.index(p)) & (d["cam_id"] == c)
            if m.any():
                acc[(task, p, cam, ph)].append((m.sum(), z["wmean"].reshape(-1)[m].astype(float).mean(),
                                                z["pkeep_s1.0"].reshape(-1)[m].astype(float).mean(),
                                                z["pkeep_s0.663"].reshape(-1)[m].astype(float).mean()))
print("| task | part | camera | phase | frames with part | px at 128 (mean) | width at D415 pitch (px) | p_keep 1280 | p_keep 848 |")
print("|---|---|---|---|---|---|---|---|---|")
for k in sorted(acc, key=lambda k: (k[0], k[1], k[2], ["reach", "transport", "align", "insert"].index(k[3]))):
    v = np.array(acc[k])
    print(f"| {k[0]} | {k[1]} | {k[2]} | {k[3]} | {len(v)} | {v[:,0].mean():.0f} | {v[:,1].mean():.1f} | {v[:,2].mean():.2f} | {v[:,3].mean():.2f} |")
