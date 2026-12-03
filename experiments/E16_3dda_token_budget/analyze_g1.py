"""E16 Gate G1 statistical analysis and Go/No-Go verdict."""
import argparse
import glob
import json
import math
import os
from collections import defaultdict

import numpy as np
from scipy.stats import binomtest


def wilson_ci(k: int, n: int, z: float = 1.959964):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return max(0.0, center - half), min(1.0, center + half)


def paired_mcnemar_p(a_dict, b_dict):
    """Exact two-sided McNemar test on paired (rep, ep) keys."""
    keys = sorted(set(a_dict.keys()) & set(b_dict.keys()))
    n01 = sum(1 for k in keys if (not a_dict[k]) and b_dict[k])
    n10 = sum(1 for k in keys if a_dict[k] and (not b_dict[k]))
    if n01 + n10 == 0:
        return 1.0, n10, n01, len(keys)
    p = float(binomtest(min(n01, n10), n01 + n10, 0.5, alternative="two-sided").pvalue)
    return p, n10, n01, len(keys)


def episode_clustered_perm_p(a_dict, b_dict, n_perm: int = 20000, seed: int = 0):
    """Exact-style paired sign-flip test clustered over the 25 initial episodes."""
    keys = sorted(set(a_dict.keys()) & set(b_dict.keys()))
    ep_diffs = defaultdict(list)
    for rep, ep in keys:
        ep_diffs[ep].append(int(b_dict[(rep, ep)]) - int(a_dict[(rep, ep)]))
    eps = sorted(ep_diffs.keys())
    diffs = np.array([np.mean(ep_diffs[e]) for e in eps], dtype=np.float64)
    obs = float(np.mean(diffs))
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(diffs)))
    perm_means = (signs * diffs[None, :]).mean(axis=1)
    p = float((np.abs(perm_means) >= abs(obs) - 1e-12).mean())
    return obs, p, len(eps)


def load_closed_runs(paths):
    by_cond = defaultdict(dict)
    meta = defaultdict(list)
    for pat in paths:
        for fp in sorted(glob.glob(pat)):
            with open(fp) as f:
                for line in f:
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    label = r["cond"] + ("+nobypass" if not r.get("bypass_fps", False) else "+nofps")
                    key = (int(r["rep"]), int(r["ep"]))
                    by_cond[label][key] = bool(r["success"])
                    meta[label].append(r)
    return by_cond, meta


def summarize_offline_cov(cov_path: str):
    if not cov_path or not os.path.exists(cov_path):
        return
    stats = defaultdict(lambda: defaultdict(list))
    with open(cov_path) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            for kf in r["keyframes"]:
                for cond, info in kf["conds"].items():
                    stats[cond]["n_crit_raw"].append(info["n_crit_raw"])
                    stats[cond]["n_crit_kept"].append(info["n_crit_kept"])
                    stats[cond]["n_ctrl_kept"].append(info["n_ctrl_kept"])
                    stats[cond]["n_crit_post_fps"].append(info["n_crit_post_fps"])
                    stats[cond]["n_ctrl_post_fps"].append(info["n_ctrl_post_fps"])
                    if "n_fg_kept" in info:
                        stats[cond]["n_fg_kept"].append(info["n_fg_kept"])
                        stats[cond]["n_fg_post_fps"].append(info.get("n_fg_post_fps", 0))
                    stats[cond]["n_kept"].append(info["n_kept"])
                    stats[cond]["n_post_fps"].append(info["n_post_fps"])
                    if "err_deg" in info:
                        stats[cond]["err_deg"].append(info["err_deg"])
                        stats[cond]["err_mm"].append(info["err_mm"])

    has_fg = any("n_fg_kept" in d for d in stats.values())
    print("\n## Offline Token Coverage (all keyframes across 25 test episodes)")
    if has_fg:
        print("| Condition | Kept | FG Kept (med / mean) | Crit Kept (med / mean) | Ctrl Box (med / mean) | Post-FPS | FG Post-FPS (med / mean) | Crit Post-FPS (med / mean) |")
        print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    else:
        print("| Condition | Kept | Crit Kept (med / mean) | Ctrl Kept (med / mean) | Post-FPS | Crit Post-FPS (med / mean) |")
        print("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for cond in sorted(stats.keys()):
        d = stats[cond]
        if has_fg:
            fg_k = f"{np.median(d['n_fg_kept']):.1f} / {np.mean(d['n_fg_kept']):.1f}" if d["n_fg_kept"] else "—"
            fg_p = f"{np.median(d['n_fg_post_fps']):.1f} / {np.mean(d['n_fg_post_fps']):.1f}" if d["n_fg_post_fps"] else "—"
            print(
                f"| `{cond}` | {int(np.median(d['n_kept']))} | {fg_k} | "
                f"{np.median(d['n_crit_kept']):.1f} / {np.mean(d['n_crit_kept']):.1f} | "
                f"{np.median(d['n_ctrl_kept']):.1f} / {np.mean(d['n_ctrl_kept']):.1f} | "
                f"{int(np.median(d['n_post_fps']))} | {fg_p} | "
                f"{np.median(d['n_crit_post_fps']):.1f} / {np.mean(d['n_crit_post_fps']):.1f} |"
            )
        else:
            print(
                f"| `{cond}` | {int(np.median(d['n_kept']))} | "
                f"{np.median(d['n_crit_kept']):.1f} / {np.mean(d['n_crit_kept']):.1f} | "
                f"{np.median(d['n_ctrl_kept']):.1f} / {np.mean(d['n_ctrl_kept']):.1f} | "
                f"{int(np.median(d['n_post_fps']))} | "
                f"{np.median(d['n_crit_post_fps']):.1f} / {np.mean(d['n_crit_post_fps']):.1f} |"
            )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--closed", nargs="*", default=[], help="glob(s) to episodes.jsonl")
    ap.add_argument("--baseline", default="dense+nobypass")
    ap.add_argument("--cov", default="", help="optional path to offline_cov.jsonl")
    args = ap.parse_args()

    if args.closed:
        by_cond, meta = load_closed_runs(args.closed)
        base = by_cond.get(args.baseline, {})
        base_n = len(base)
        base_k = sum(base.values())
        base_sr = base_k / base_n if base_n else 0.0

        print("## Closed-Loop Gate G1 Results")
        print("| Condition | Succ / N | SR | 95% Wilson CI | Delta vs Base | McNemar p | 25-ep Cluster p | Mean Wall (s) |")
        print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for label in sorted(by_cond.keys()):
            d = by_cond[label]
            n = len(d)
            k = sum(d.values())
            sr = k / n if n else 0.0
            lo, hi = wilson_ci(k, n)
            wall = np.mean([r["wall_s"] for r in meta[label]]) if meta[label] else 0.0
            if label == args.baseline or not base:
                delta_s, pm_s, pc_s = "—", "—", "—"
            else:
                p_mc, n10, n01, npaired = paired_mcnemar_p(base, d)
                diff, p_cl, neps = episode_clustered_perm_p(base, d)
                delta_s = f"{100.0 * diff:+.1f} pp ({n10}L/{n01}W)"
                pm_s = f"{p_mc:.4f}"
                pc_s = f"{p_cl:.4f}"
            print(
                f"| `{label}` | {k}/{n} | {100.0 * sr:.1f}% | "
                f"[{100.0 * lo:.1f}%, {100.0 * hi:.1f}%] | {delta_s} | {pm_s} | {pc_s} | {wall:.1f} |"
            )

        # Gate G1 verdict
        print("\n## Gate G1 Check")
        g1_base_ok = base_n >= 75 and base_sr >= 0.55
        print(f"- Criterion 1 (Official 20% FPS wxyz >= 55% on 75 eps): {base_k}/{base_n} ({100*base_sr:.1f}%) -> {'PASS' if g1_base_ok else 'PENDING/FAIL'}")
        g1_drop_candidates = []
        for label, d in sorted(by_cond.items()):
            if not label.startswith("uniform_"):
                continue
            n = len(d)
            k = sum(d.values())
            sr = k / n if n else 0.0
            p_mc, _, _, _ = paired_mcnemar_p(base, d)
            diff, p_cl, _ = episode_clustered_perm_p(base, d)
            drop_pp = -100.0 * diff
            ok = (n >= 75) and (drop_pp >= 15.0) and (p_cl < 0.05) and (sr >= 0.10)
            if ok:
                g1_drop_candidates.append(label)
            print(
                f"- Criterion 2 (`{label}`): SR={100*sr:.1f}%, drop={drop_pp:+.1f} pp, "
                f"p_mcnemar={p_mc:.4f}, p_cluster={p_cl:.4f} -> {'PASS' if ok else 'NO'}"
            )
        print(f"- **Overall G1 Closed-Loop Verdict**: {'PASS (ready for Colab H100 FT)' if (g1_base_ok and g1_drop_candidates) else 'NOT YET PASSED'}")

    summarize_offline_cov(args.cov)


if __name__ == "__main__":
    main()
