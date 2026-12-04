"""Deterministic paired statistical analysis & failure diagnostics for E16 v2
(RLBench · 3D Diffuser Actor · insert_onto_square_peg · VLM-LoD @ N=204, Hook H2).

Unlike v1's analyze_plan1_final.py (which filtered out bypass_fps=True), this script:
  - Loads reused v1 `dense` (bypass_fps=False, 4096->819) alongside all three v2 arms
    (`feat_fps_204`, `vlm_lod_fixed_204`, `vlm_lod_stage_204`; bypass_fps=True, Hook H2, N=204).
  - Verifies strict (rep, ep) & variation pairing across all 4 arms (75 paired trials = 25 episode clusters x 3 reps).
  - Computes:
      * Per-arm k/n, SR%, nominal 95% Wilson CI, per-rep [r0, r1, r2], mean steps & wall time
      * Primary paired contrasts with Holm-Bonferroni correction across the 2 pre-registered hypotheses:
          (H1) vlm_lod_fixed_204 vs feat_fps_204
          (H2) vlm_lod_stage_204 vs vlm_lod_fixed_204
      * Secondary / descriptive paired contrasts:
          vlm_lod_stage_204 vs feat_fps_204, plus all 3 compressed arms vs reused dense
      * Deterministic 25-episode clustered sign-flip permutation test (n_perm=100,000, seed=0, +1)
      * 25-cluster bootstrap 95% CI (n_boot=20,000, seed=0)
      * Exact two-sided McNemar test + W/L pairs
      * Failure breakdown (Grasp failure vs Place/Insertion failure, final ring-to-pillar XY error,
        grasp yaw error mod 90 deg)
      * Token retention & online VLM tracker diagnostics (realized strict ROI counts, total ROI counts,
        oracle crit_kept, stage_flag=0 vs 1 splits, and online vlm_held latch rate)
  - Exports compact per-episode archive `results/insert_peg_v2_step10000.jsonl` (225 records)
    and full machine-readable summary `results/v2_stats_summary.json`.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import binomtest


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
RUNS = ROOT / "runs" / "E16_3dda_token_budget"


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return max(0.0, center - half), min(1.0, center + half)


def load_arm(path: Path, expected_cond: str, expected_bypass_fps: bool) -> Dict[Tuple[int, int], dict]:
    rows: Dict[Tuple[int, int], dict] = {}
    with open(path, "r", encoding="utf-8") as f:
        for ln, line in enumerate(f, start=1):
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("cond") != expected_cond:
                continue
            assert r.get("task") == "insert_onto_square_peg", f"{path}:{ln} bad task {r.get('task')}"
            assert bool(r.get("bypass_fps", False)) is expected_bypass_fps, (
                f"{path}:{ln} bypass_fps={r.get('bypass_fps')} != {expected_bypass_fps}"
            )
            key = (int(r["rep"]), int(r["ep"]))
            assert key not in rows, f"Duplicate key {key} in {path}:{ln}"
            rows[key] = r
    return rows


def assert_paired(by_cond: Dict[str, Dict[Tuple[int, int], dict]], conds: Sequence[str]) -> List[Tuple[int, int]]:
    ref_keys = sorted(by_cond[conds[0]].keys())
    assert len(ref_keys) == 75, f"Expected 75 keys for {conds[0]}, got {len(ref_keys)}"
    ref_vars = {k: int(by_cond[conds[0]][k]["variation"]) for k in ref_keys}
    for c in conds[1:]:
        ks = sorted(by_cond[c].keys())
        assert ks == ref_keys, f"Key mismatch {conds[0]} ({len(ref_keys)}) vs {c} ({len(ks)})"
        for k in ref_keys:
            assert int(by_cond[c][k]["variation"]) == ref_vars[k], f"Variation mismatch at {k} for {c}"
    return ref_keys


def paired_stats(
    arm_a: Dict[Tuple[int, int], dict],
    arm_b: Dict[Tuple[int, int], dict],
    keys: Sequence[Tuple[int, int]],
    n_perm: int = 100000,
    n_boot: int = 20000,
    seed: int = 0,
) -> dict:
    wins = sum(1 for k in keys if bool(arm_a[k]["success"]) and not bool(arm_b[k]["success"]))
    losses = sum(1 for k in keys if (not bool(arm_a[k]["success"])) and bool(arm_b[k]["success"]))
    p_mc = 1.0 if (wins + losses == 0) else float(
        binomtest(min(wins, losses), wins + losses, 0.5, alternative="two-sided").pvalue
    )

    ep_diffs = defaultdict(list)
    for rep, ep in keys:
        ep_diffs[ep].append(int(bool(arm_a[(rep, ep)]["success"])) - int(bool(arm_b[(rep, ep)]["success"])))
    eps = sorted(ep_diffs.keys())
    diffs = np.array([np.mean(ep_diffs[e]) for e in eps], dtype=np.float64)
    obs = float(np.mean(diffs))

    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(diffs)))
    perm_means = (signs * diffs[None, :]).mean(axis=1)
    exceed = int(np.sum(np.abs(perm_means) >= abs(obs) - 1e-12))
    p_cluster = float((exceed + 1) / (n_perm + 1))

    boot_idx = rng.integers(0, len(diffs), size=(n_boot, len(diffs)))
    boot_means = diffs[boot_idx].mean(axis=1)
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])

    return {
        "n_paired": len(keys),
        "n_clusters": len(eps),
        "delta": obs,
        "delta_pp": round(100.0 * obs, 3),
        "boot_ci95_pp": [round(100.0 * float(ci_lo), 3), round(100.0 * float(ci_hi), 3)],
        "wins": wins,
        "losses": losses,
        "p_mcnemar": p_mc,
        "p_cluster": p_cluster,
    }


def holm_adjust(pvals: Sequence[float]) -> List[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * pvals[idx])
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj


def _quat_yaw_deg(q_xyzw: Sequence[float]) -> float:
    q = np.asarray(q_xyzw, dtype=np.float64)
    if np.linalg.norm(q) < 1e-9:
        return 0.0
    euler = Rotation.from_quat(q / np.linalg.norm(q)).as_euler("xyz", degrees=True)
    return float(euler[2])


def _yaw_err_mod90(deg_a: float, deg_b: float) -> float:
    d = abs((deg_a - deg_b + 180.0) % 360.0 - 180.0)
    # Square ring has 4-fold symmetry (90 deg)
    m = d % 90.0
    return float(min(m, 90.0 - m))


def arm_diagnostics(rows: Dict[Tuple[int, int], dict], keys: Sequence[Tuple[int, int]]) -> dict:
    n = len(keys)
    k_succ = sum(int(bool(rows[k]["success"])) for k in keys)
    lo, hi = wilson_ci(k_succ, n)
    reps = sorted({r for r, _ in keys})
    by_rep = [sum(int(bool(rows[k]["success"])) for k in keys if k[0] == r) for r in reps]

    steps_all = [int(rows[k]["n_steps"]) for k in keys]
    steps_succ = [int(rows[k]["n_steps"]) for k in keys if bool(rows[k]["success"])]
    wall_all = [float(rows[k].get("wall_s", 0.0)) for k in keys]
    n_errors = sum(1 for k in keys if rows[k].get("error") is not None)

    # Grasp vs Place breakdown (lifted >= 4cm above initial ring_pos[2])
    n_lifted = 0
    n_fail_grasp = 0
    n_fail_place = 0
    final_xy_fail_mm = []
    final_xy_fail_place_mm = []
    grasp_yaw_errs = []

    # Online VLM & token stats
    ep_vlm_latched = 0
    ep_vlm_latched_when_lifted = 0
    ep_vlm_false_latch_when_not_lifted = 0

    tok_kept, tok_post, crit_raw, crit_kept = [], [], [], []
    stage_stats = {0: defaultdict(list), 1: defaultdict(list)}

    for k in keys:
        r = rows[k]
        steps = r.get("steps", [])
        if not steps:
            continue
        z0 = float(steps[0]["sim"]["ring_pos"][2])
        max_z = max(float(s["sim"]["ring_pos"][2]) for s in steps)
        if r.get("final_sim") and "ring_pos" in r["final_sim"]:
            max_z = max(max_z, float(r["final_sim"]["ring_pos"][2]))
        lifted = (max_z - z0) >= 0.04
        if lifted:
            n_lifted += 1
        if not bool(r["success"]):
            fsim = r.get("final_sim") or steps[-1]["sim"]
            d_xy = float(np.linalg.norm(
                np.asarray(fsim["ring_pos"][:2]) - np.asarray(fsim["pillar_pos"][:2])
            )) * 1000.0
            final_xy_fail_mm.append(d_xy)
            if lifted:
                n_fail_place += 1
                final_xy_fail_place_mm.append(d_xy)
            else:
                n_fail_grasp += 1

        # Grasp yaw error at first step where gripper closes (raw_gripper_open < 0.5)
        for s in steps:
            g_open = s.get("raw_gripper_open")
            if g_open is not None and float(g_open) < 0.5:
                tip_yaw = _quat_yaw_deg(s["sim"]["tip_quat"])
                ring_yaw = _quat_yaw_deg(s["sim"]["ring_quat"])
                grasp_yaw_errs.append(_yaw_err_mod90(tip_yaw, ring_yaw))
                break

        any_vlm_held = any(bool(s.get("vlm_held", False)) for s in steps)
        if any_vlm_held:
            ep_vlm_latched += 1
            if lifted:
                ep_vlm_latched_when_lifted += 1
            else:
                ep_vlm_false_latch_when_not_lifted += 1

        for s in steps:
            inf = s.get("info", {})
            if "n_kept" in inf:
                tok_kept.append(float(inf["n_kept"]))
            if "n_post_fps" in inf:
                tok_post.append(float(inf["n_post_fps"]))
            if "n_crit_raw" in inf:
                crit_raw.append(float(inf["n_crit_raw"]))
            if "n_crit_kept" in inf:
                crit_kept.append(float(inf["n_crit_kept"]))
            if "stage_flag" in inf:
                sf = int(inf["stage_flag"])
                for key_m in (
                    "q_ring", "q_pil", "q_bg",
                    "n_vlm_ring_raw", "n_vlm_pil_raw",
                    "n_vlm_ring_strict_kept", "n_vlm_pil_strict_kept",
                    "n_vlm_ring_kept", "n_vlm_pil_kept", "n_vlm_bg_kept",
                    "n_crit_raw", "n_crit_kept",
                ):
                    if key_m in inf:
                        stage_stats[sf][key_m].append(float(inf[key_m]))

    def _mean(xs):
        return round(float(np.mean(xs)), 2) if xs else None

    def _med(xs):
        return round(float(np.median(xs)), 2) if xs else None

    stage_summary = {}
    for sf in (0, 1):
        if stage_stats[sf]:
            stage_summary[f"stage_{sf}"] = {
                "n_steps": len(stage_stats[sf]["q_ring"]),
                **{m: {"mean": _mean(v), "median": _med(v)} for m, v in stage_stats[sf].items()},
            }

    return {
        "succ": k_succ,
        "n": n,
        "sr_pct": round(100.0 * k_succ / n, 2),
        "wilson_ci95_pct": [round(100.0 * lo, 2), round(100.0 * hi, 2)],
        "by_rep": by_rep,
        "mean_steps_all": _mean(steps_all),
        "mean_steps_succ": _mean(steps_succ),
        "mean_wall_s": _mean(wall_all),
        "n_mover_errors": n_errors,
        "n_lifted": n_lifted,
        "grasp_lift_rate_pct": round(100.0 * n_lifted / n, 2),
        "place_given_lift_pct": round(100.0 * k_succ / max(n_lifted, 1), 2),
        "n_fail_total": n - k_succ,
        "n_fail_grasp": n_fail_grasp,
        "n_fail_place": n_fail_place,
        "fail_final_xy_median_mm": _med(final_xy_fail_mm),
        "fail_place_final_xy_median_mm": _med(final_xy_fail_place_mm),
        "grasp_yaw_err_mod90_median_deg": _med(grasp_yaw_errs),
        "vlm_held_latch_eps": ep_vlm_latched,
        "vlm_held_latch_rate_pct": round(100.0 * ep_vlm_latched / n, 2),
        "vlm_held_latched_and_lifted": ep_vlm_latched_when_lifted,
        "vlm_held_latched_no_lift": ep_vlm_false_latch_when_not_lifted,
        "tokens": {
            "n_kept_mean": _mean(tok_kept),
            "n_post_fps_mean": _mean(tok_post),
            "n_crit_raw_mean": _mean(crit_raw),
            "n_crit_kept_mean": _mean(crit_kept),
            "crit_recall_pct": round(100.0 * (sum(crit_kept) / max(sum(crit_raw), 1.0)), 2) if crit_raw else None,
        },
        "stage_breakdown": stage_summary,
    }


def export_compact_v2_jsonl(by_cond: Dict[str, Dict[Tuple[int, int], dict]], out_path: Path) -> None:
    """Export compact 225-row archive (all 3 v2 arms) into results/ for git version control."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fout:
        for cond in ("feat_fps_204", "vlm_lod_fixed_204", "vlm_lod_stage_204"):
            for key in sorted(by_cond[cond].keys()):
                r = by_cond[cond][key]
                steps = r.get("steps", [])
                z0 = float(steps[0]["sim"]["ring_pos"][2]) if steps else 0.0
                max_z = max([float(s["sim"]["ring_pos"][2]) for s in steps] + [float((r.get("final_sim") or {}).get("ring_pos", [0, 0, z0])[2])]) if steps else z0
                compact = {
                    "task": r["task"],
                    "mode": r["mode"],
                    "cond": r["cond"],
                    "hook": r.get("hook", "H2"),
                    "bypass_fps": bool(r.get("bypass_fps", True)),
                    "checkpoint": r.get("checkpoint", "step_10000.pth"),
                    "vlm_cache_sha256": r.get("vlm_cache_sha256"),
                    "rep": int(r["rep"]),
                    "ep": int(r["ep"]),
                    "variation": int(r["variation"]),
                    "success": bool(r["success"]),
                    "n_steps": int(r["n_steps"]),
                    "error": r.get("error"),
                    "wall_s": r.get("wall_s"),
                    "lifted_4cm": bool((max_z - z0) >= 0.04),
                    "vlm_held_any": bool(any(bool(s.get("vlm_held", False)) for s in steps)),
                    "step_infos": [
                        {
                            "step": s["step"],
                            "stage_flag": s.get("stage_flag"),
                            "vlm_held": s.get("vlm_held"),
                            "n_kept": s.get("info", {}).get("n_kept"),
                            "n_post_fps": s.get("info", {}).get("n_post_fps"),
                            "n_crit_raw": s.get("info", {}).get("n_crit_raw"),
                            "n_crit_kept": s.get("info", {}).get("n_crit_kept"),
                            "n_vlm_ring_strict_kept": s.get("info", {}).get("n_vlm_ring_strict_kept"),
                            "n_vlm_pil_strict_kept": s.get("info", {}).get("n_vlm_pil_strict_kept"),
                            "n_vlm_ring_kept": s.get("info", {}).get("n_vlm_ring_kept"),
                            "n_vlm_pil_kept": s.get("info", {}).get("n_vlm_pil_kept"),
                        }
                        for s in steps
                    ],
                }
                fout.write(json.dumps(compact) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dense-jsonl", default=str(RUNS / "ft_n1024_step10k_dense" / "episodes.jsonl"))
    ap.add_argument("--feat-fps-jsonl", default=str(RUNS / "ft_v2_feat_fps_204_step10k" / "episodes.jsonl"))
    ap.add_argument("--fixed-jsonl", default=str(RUNS / "ft_v2_vlm_lod_fixed_204_step10k" / "episodes.jsonl"))
    ap.add_argument("--stage-jsonl", default=str(RUNS / "ft_v2_vlm_lod_stage_204_step10k" / "episodes.jsonl"))
    ap.add_argument("--out-jsonl", default=str(HERE / "results" / "insert_peg_v2_step10000.jsonl"))
    ap.add_argument("--out-json", default=str(HERE / "results" / "v2_stats_summary.json"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    by_cond = {
        "dense": load_arm(Path(args.dense_jsonl), "dense", False),
        "feat_fps_204": load_arm(Path(args.feat_fps_jsonl), "feat_fps_204", True),
        "vlm_lod_fixed_204": load_arm(Path(args.fixed_jsonl), "vlm_lod_fixed_204", True),
        "vlm_lod_stage_204": load_arm(Path(args.stage_jsonl), "vlm_lod_stage_204", True),
    }
    conds = ["dense", "feat_fps_204", "vlm_lod_fixed_204", "vlm_lod_stage_204"]
    keys = assert_paired(by_cond, conds)

    diag = {c: arm_diagnostics(by_cond[c], keys) for c in conds}

    primary_pairs = [
        ("vlm_lod_fixed_204", "feat_fps_204"),
        ("vlm_lod_stage_204", "vlm_lod_fixed_204"),
    ]
    desc_pairs = [
        ("vlm_lod_stage_204", "feat_fps_204"),
        ("vlm_lod_fixed_204", "dense"),
        ("vlm_lod_stage_204", "dense"),
        ("feat_fps_204", "dense"),
    ]

    prim_stats = [paired_stats(by_cond[a], by_cond[b], keys, seed=args.seed) for a, b in primary_pairs]
    holm_p = holm_adjust([r["p_cluster"] for r in prim_stats])
    comparisons = {}
    for (a, b), r, hp in zip(primary_pairs, prim_stats, holm_p):
        r["role"] = "primary"
        r["p_holm"] = hp
        comparisons[f"{a}_vs_{b}"] = r
    for a, b in desc_pairs:
        r = paired_stats(by_cond[a], by_cond[b], keys, seed=args.seed)
        r["role"] = "descriptive"
        r["p_holm"] = None
        comparisons[f"{a}_vs_{b}"] = r

    # Export compact archive & stats summary
    export_compact_v2_jsonl(by_cond, Path(args.out_jsonl))
    summary = {
        "task": "insert_onto_square_peg",
        "n_paired": len(keys),
        "n_clusters": 25,
        "reps": [0, 1, 2],
        "seed": args.seed,
        "n_perm": 100000,
        "n_boot": 20000,
        "arms": diag,
        "comparisons": comparisons,
    }
    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Print clean markdown tables
    print("\n## E16 v2 Closed-Loop Success Rates (n=75 = 25 eps x 3 reps, step_10000.pth)\n")
    print("| Condition | Succ / N | SR | 95% Wilson CI | By Rep | Lift% | Place|Lift | Fail(G/P) | CritKept | VLM Latch |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for c in conds:
        d = diag[c]
        lo, hi = d["wilson_ci95_pct"]
        ck = d["tokens"]["n_crit_kept_mean"]
        cr = d["tokens"]["crit_recall_pct"]
        vl = f"{d['vlm_held_latch_eps']}/75 ({d['vlm_held_latch_rate_pct']:.1f}%)" if "vlm_lod" in c else "—"
        print(
            f"| `{c}` | **{d['succ']} / {d['n']}** | **{d['sr_pct']:.1f}%** | `[{lo:.1f}%, {hi:.1f}%]` | "
            f"`{d['by_rep']}` | {d['grasp_lift_rate_pct']:.1f}% | {d['place_given_lift_pct']:.1f}% | "
            f"{d['n_fail_grasp']}G/{d['n_fail_place']}P | {ck} ({cr}%) | {vl} |"
        )

    print("\n## Paired Statistical Tests (25-cluster sign-flip perm n=100k, seed=0, +1)\n")
    print("| Comparison | Role | Delta | Cluster Boot 95% CI | W / L | Cluster Perm p | Holm-adj p | McNemar p |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for name, r in comparisons.items():
        a, b = name.split("_vs_")
        hp = f"**{r['p_holm']:.5f}**" if r["p_holm"] is not None else "—"
        lo, hi = r["boot_ci95_pp"]
        print(
            f"| `{a}` vs `{b}` | {r['role']} | **{r['delta_pp']:+.1f} pp** | `[{lo:+.1f}, {hi:+.1f}] pp` | "
            f"`{r['wins']}W / {r['losses']}L` | `{r['p_cluster']:.5f}` | {hp} | `{r['p_mcnemar']:.6g}` |"
        )

    print(f"\nExported compact archive -> {args.out_jsonl}")
    print(f"Exported JSON summary    -> {args.out_json}")


if __name__ == "__main__":
    main()
