"""E11: why grasps fail. Per episode: min distance gripper site -> needle centre before the
first gripper closure, gripper-site distance at the closing frame, whether the needle moved
(> 1 cm) at all; same on the E09 demos. Prints a markdown table (appended to tables.md by hand)."""
import glob, os, sys
import numpy as np
PROJ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
def diag(z):
    g, pc, op = z["grip_pos"].astype(float), z["part_center"].astype(float), z["open"].astype(float)
    d = np.linalg.norm(g - pc, axis=1)
    o0 = op[:5].max()
    closed = np.nonzero(op < 0.5 * o0)[0]
    tc = int(closed[0]) if len(closed) else -1
    moved = np.linalg.norm(pc - pc[0], axis=1).max()
    return dict(dmin=d.min(), dclose=d[tc] if tc >= 0 else np.nan, tclose=tc,
                moved=moved, closed=tc >= 0, zrise=pc[:, 2].max() - pc[0, 2])
def pct(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    return " / ".join(f"{np.percentile(x, q):.1f}" for q in (10, 50, 90)) if len(x) else "-"
rows = {}
rows["demos 0–99"] = [diag(dict(np.load(f"{PROJ}/runs/E09_demo_audit/raw/threading_{i}.npz"))) for i in range(100)]
for v in sys.argv[1:]:
    rows[v] = [diag(dict(np.load(p))) for p in sorted(glob.glob(f"{PROJ}/runs/E11_baseline_training/eval_{v}/rollout_*.npz"))]
print("| source | n | gripper closes (< 50 % open) | min grip-site→needle-centre mm p10/p50/p90 | same at closing frame | first close frame p50 | needle moved > 1 cm | needle rises > 2 cm |")
print("|---|---|---|---|---|---|---|---|")
for k, R in rows.items():
    print(f"| {k} | {len(R)} | {np.mean([r['closed'] for r in R]):.2f} | {pct([r['dmin']*1e3 for r in R])} | "
          f"{pct([r['dclose']*1e3 for r in R])} | {np.median([r['tclose'] for r in R if r['closed']]) if any(r['closed'] for r in R) else '-'} | "
          f"{np.mean([r['moved'] > 0.01 for r in R]):.2f} | {np.mean([r['zrise'] > 0.02 for r in R]):.2f} |")
