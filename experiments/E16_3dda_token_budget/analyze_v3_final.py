"""Deterministic paired statistical analysis & failure diagnostics for E16 v3
(RLBench · 3D Diffuser Actor · insert_onto_square_peg · Zero-Oracle VLM-LoD vs Stride-2 @ Hook H1 1024 -> 204).

All 5 arms share exact Hook H1 protocol (bypass_fps=False, stock 5x FPS, step_10000.pth,
batch_size=32, lr=5e-5, bf16, wxyz, max_steps=25, n=75 = 25 test episode clusters x 3 reps):
  - Reused v1 `dense` (4096 -> 819): full visual field reference
  - Reused v1 `uniform_1024` (1024 -> 204): random compression baseline
  - New v3 `stride2_1024` (1024 -> 204): deterministic 16x16 spatial downsampling baseline
  - New v3 `vlm_lod_h1_1024` (1024 -> 204): zero-oracle VLM + rigid ring tracker LoD (primary method)
  - Reused v1 `lod_1024` (1024 -> 204): simulator-oracle LoD upper-bound reference

Pre-registered primary family (Holm-Bonferroni across these 2 contrasts ONLY):
  (H1) vlm_lod_h1_1024 vs stride2_1024
  (H2) vlm_lod_h1_1024 vs uniform_1024

Descriptive reference contrasts:
  vlm_lod_h1_1024 vs lod_1024 (oracle gap), vlm_lod_h1_1024 vs dense,
  stride2_1024 vs uniform_1024, stride2_1024 vs dense, stride2_1024 vs lod_1024.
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


def load_arm(path: Path, expected_cond: str, expected_bypass_fps: bool = False) -> Dict[Tuple[int, int], dict]:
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


def exact_cluster_signflip_p(diffs: np.ndarray) -> Tuple[float, int]:
    """Exact two-sided sign-flip permutation p-value over all 2^nz sign assignments of non-zero clusters."""
    nz = diffs[np.abs(diffs) > 1e-12]
    m = int(nz.size)
    if m == 0:
        return 1.0, 0
    obs = abs(float(np.sum(nz)))
    tol = 1e-12
    # Chunked exact bitmask enumeration (m <= 25; for m <= 21 runs in <0.1s)
    total = 1 << m
    chunk = 1 << 18
    shifts = np.arange(m, dtype=np.uint32)
    exceed = 0
    for start in range(0, total, chunk):
        end = min(total, start + chunk)
        masks = np.arange(start, end, dtype=np.uint32)[:, None]
        signs = np.where((masks >> shifts[None, :]) & 1, 1.0, -1.0)
        sums = np.abs(signs @ nz)
        exceed += int(np.sum(sums >= obs - tol))
    return float(exceed / total), m


def paired_stats(
    arm_a: Dict[Tuple[int, int], dict],
    arm_b: Dict[Tuple[int, int], dict],
    keys: Sequence[Tuple[int, int]],
    n_perm: int = 100000,
    n_boot: int = 20000,
    seed: int = 0,
    override_b_success: Dict[Tuple[int, int], bool] | None = None,
) -> dict:
    def _succ_b(k: Tuple[int, int]) -> bool:
        if override_b_success is not None and k in override_b_success:
            return bool(override_b_success[k])
        return bool(arm_b[k]["success"])

    wins = sum(1 for k in keys if bool(arm_a[k]["success"]) and not _succ_b(k))
    losses = sum(1 for k in keys if (not bool(arm_a[k]["success"])) and _succ_b(k))
    p_mc = 1.0 if (wins + losses == 0) else float(
        binomtest(min(wins, losses), wins + losses, 0.5, alternative="two-sided").pvalue
    )

    ep_diffs = defaultdict(list)
    pooled_diffs = []
    for rep, ep in keys:
        k = (rep, ep)
        d = int(bool(arm_a[k]["success"])) - int(_succ_b(k))
        ep_diffs[ep].append(d)
        pooled_diffs.append(d)
    eps = sorted(ep_diffs.keys())
    diffs = np.array([np.mean(ep_diffs[e]) for e in eps], dtype=np.float64)
    obs = float(np.mean(diffs))
    obs_pooled = float(np.mean(pooled_diffs))

    p_cluster_exact, n_nonzero = exact_cluster_signflip_p(diffs)

    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(diffs)))
    perm_means = (signs * diffs[None, :]).mean(axis=1)
    exceed = int(np.sum(np.abs(perm_means) >= abs(obs) - 1e-12))
    p_cluster_mc = float((exceed + 1) / (n_perm + 1))

    boot_idx = rng.integers(0, len(diffs), size=(n_boot, len(diffs)))
    boot_means = diffs[boot_idx].mean(axis=1)
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])

    return {
        "n_paired": len(keys),
        "n_clusters": len(eps),
        "n_nonzero_clusters": n_nonzero,
        "delta": obs,
        "delta_pp": round(100.0 * obs, 3),
        "delta_pooled_pp": round(100.0 * obs_pooled, 3),
        "boot_ci95_pp": [round(100.0 * float(ci_lo), 3), round(100.0 * float(ci_hi), 3)],
        "wins": wins,
        "losses": losses,
        "p_mcnemar_unclustered": p_mc,
        "p_cluster_exact": p_cluster_exact,
        "p_cluster_mc": p_cluster_mc,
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

    n_lifted = 0
    n_fail_grasp = 0
    n_fail_place = 0
    final_xy_fail_mm = []
    final_xy_fail_place_mm = []
    grasp_yaw_errs = []
    step2_yaw_errs = []

    ep_vlm_latched = 0
    ep_vlm_latched_when_lifted = 0
    ep_vlm_false_latch_when_not_lifted = 0

    tok_kept, tok_post, crit_raw, crit_kept, crit_post = [], [], [], [], []
    step0_crit_post, step4_crit_post = [], []
    by_step_crit = {st: {"raw": [], "kept": [], "post": []} for st in range(5)}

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

        for s in steps:
            if s.get("step") == 2 and "sim" in s:
                step2_yaw_errs.append(_yaw_err_mod90(
                    _quat_yaw_deg(s["sim"]["tip_quat"]),
                    _quat_yaw_deg(s["sim"]["ring_quat"]),
                ))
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
                if s.get("step") in by_step_crit:
                    by_step_crit[s["step"]]["raw"].append(float(inf["n_crit_raw"]))
            if "n_crit_kept" in inf:
                crit_kept.append(float(inf["n_crit_kept"]))
                if s.get("step") in by_step_crit:
                    by_step_crit[s["step"]]["kept"].append(float(inf["n_crit_kept"]))
            if "n_crit_post_fps" in inf:
                v = float(inf["n_crit_post_fps"])
                crit_post.append(v)
                if s.get("step") in by_step_crit:
                    by_step_crit[s["step"]]["post"].append(v)
                if s.get("step") == 0:
                    step0_crit_post.append(v)
                elif s.get("step") == 4:
                    step4_crit_post.append(v)

    def _mean(xs):
        return round(float(np.mean(xs)), 2) if xs else None

    def _med(xs):
        return round(float(np.median(xs)), 2) if xs else None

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
        "step2_yaw_err_mod90_median_deg": _med(step2_yaw_errs),
        "vlm_held_latch_eps": ep_vlm_latched,
        "vlm_held_latch_rate_pct": round(100.0 * ep_vlm_latched / n, 2),
        "vlm_held_latched_and_lifted": ep_vlm_latched_when_lifted,
        "vlm_held_latched_no_lift": ep_vlm_false_latch_when_not_lifted,
        "tokens": {
            "n_kept_mean": _mean(tok_kept),
            "n_post_fps_mean": _mean(tok_post),
            "n_crit_raw_mean": _mean(crit_raw),
            "n_crit_kept_mean": _mean(crit_kept),
            "crit_kept_recall_pct": round(100.0 * (sum(crit_kept) / max(sum(crit_raw), 1.0)), 2) if crit_raw else None,
            "n_crit_post_fps_mean": _mean(crit_post),
            "step0_crit_post_fps_mean": _mean(step0_crit_post),
            "step4_crit_post_fps_mean": _mean(step4_crit_post),
            "by_step_0_4": {
                str(st): {
                    "raw_mean": _mean(d["raw"]),
                    "kept_mean": _mean(d["kept"]),
                    "post_fps_mean": _mean(d["post"]),
                }
                for st, d in by_step_crit.items()
            },
        },
    }


def export_compact_v3_jsonl(
    by_cond: Dict[str, Dict[Tuple[int, int], dict]],
    out_path: Path,
    conds_to_export: Sequence[str] = ("stride2_1024", "vlm_lod_h1_1024"),
) -> None:
    """Export compact paired archive into results/ for git version control."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fout:
        for cond in conds_to_export:
            for key in sorted(by_cond[cond].keys()):
                r = by_cond[cond][key]
                steps = r.get("steps", [])
                z0 = float(steps[0]["sim"]["ring_pos"][2]) if steps else 0.0
                max_z = max(
                    [float(s["sim"]["ring_pos"][2]) for s in steps]
                    + [float((r.get("final_sim") or {}).get("ring_pos", [0, 0, z0])[2])]
                ) if steps else z0
                compact = {
                    "task": r["task"],
                    "mode": r["mode"],
                    "cond": r["cond"],
                    "hook": r.get("hook", "H1"),
                    "bypass_fps": bool(r.get("bypass_fps", False)),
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
                            "vlm_held": s.get("vlm_held"),
                            "n_kept": s.get("info", {}).get("n_kept"),
                            "n_post_fps": s.get("info", {}).get("n_post_fps"),
                            "n_crit_raw": s.get("info", {}).get("n_crit_raw"),
                            "n_crit_kept": s.get("info", {}).get("n_crit_kept"),
                            "n_crit_post_fps": s.get("info", {}).get("n_crit_post_fps"),
                        }
                        for s in steps
                    ],
                }
                fout.write(json.dumps(compact) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--from-results",
        action="store_true",
        help="Recompute headline 5-arm paired SRs, 95%% Wilson CIs, exact 2^nz cluster permutation p-values, "
             "Holm adjustments, and n=70 sensitivity checks strictly from tracked results/*.jsonl (no runs/ needed).",
    )
    ap.add_argument("--dense-jsonl", default=str(RUNS / "ft_n1024_step10k_dense" / "episodes.jsonl"))
    ap.add_argument("--uniform-jsonl", default=str(RUNS / "ft_n1024_step10k_uniform_1024" / "episodes.jsonl"))
    ap.add_argument("--oracle-jsonl", default=str(RUNS / "ft_n1024_step10k_lod_1024" / "episodes.jsonl"))
    ap.add_argument("--stride2-jsonl", default=str(RUNS / "ft_v3_stride2_1024_step10k" / "episodes.jsonl"))
    ap.add_argument("--vlm-h1-jsonl", default=str(RUNS / "ft_v3_vlm_lod_h1_1024_step10k" / "episodes.jsonl"))
    ap.add_argument("--vlm-checker-2048-jsonl", default=str(RUNS / "ft_v3_vlm_checker_2048_step10k" / "episodes.jsonl"))
    ap.add_argument("--checker-2048-jsonl", default=str(RUNS / "ft_v3_checker_2048_step10k" / "episodes.jsonl"))
    ap.add_argument("--out-jsonl", default=str(HERE / "results" / "insert_peg_v3_step10000.jsonl"))
    ap.add_argument("--out-2048-jsonl", default=str(HERE / "results" / "insert_peg_v3_2048_step10000.jsonl"))
    ap.add_argument("--out-json", default=str(HERE / "results" / "v3_stats_summary.json"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if args.from_results:
        ft_path = HERE / "results" / "insert_peg_ft_step10000.jsonl"
        v3_path = HERE / "results" / "insert_peg_v3_step10000.jsonl"
        by_cond = {
            "dense": load_arm(ft_path, "dense", False),
            "lod_1024": load_arm(ft_path, "lod_1024", False),
            "vlm_lod_h1_1024": load_arm(v3_path, "vlm_lod_h1_1024", False),
            "stride2_1024": load_arm(v3_path, "stride2_1024", False),
            "uniform_1024": load_arm(ft_path, "uniform_1024", False),
        }
        conds = ["dense", "lod_1024", "vlm_lod_h1_1024", "stride2_1024", "uniform_1024"]
        keys = assert_paired(by_cond, conds)

        print("\n## Verified Closed-Loop Success Rates (recomputed from tracked results/*.jsonl, n=75)\n")
        print("| Condition | Succ / N | SR | 95% Wilson CI | By Rep | Mover Errs |")
        print("| :--- | :---: | :---: | :---: | :---: | :---: |")
        for c in conds:
            k_succ = sum(int(bool(by_cond[c][k]["success"])) for k in keys)
            lo, hi = wilson_ci(k_succ, len(keys))
            by_rep = [sum(int(bool(by_cond[c][k]["success"])) for k in keys if k[0] == r) for r in (0, 1, 2)]
            n_err = sum(1 for k in keys if by_cond[c][k].get("error") is not None)
            print(
                f"| `{c}` | **{k_succ} / {len(keys)}** | **{100.0 * k_succ / len(keys):.1f}%** | "
                f"`[{100.0 * lo:.2f}%, {100.0 * hi:.2f}%]` | `{by_rep}` | {n_err} |"
            )

        primary_pairs = [("vlm_lod_h1_1024", "stride2_1024"), ("vlm_lod_h1_1024", "uniform_1024")]
        desc_pairs = [("vlm_lod_h1_1024", "lod_1024"), ("vlm_lod_h1_1024", "dense")]
        prim = [paired_stats(by_cond[a], by_cond[b], keys, seed=args.seed) for a, b in primary_pairs]
        holm_ex = holm_adjust([r["p_cluster_exact"] for r in prim])
        print("\n## Paired Exact 2^nz 25-Scene Cluster Permutation Tests\n")
        print("| Comparison | Role | Delta | 25-Cluster Boot 95% CI | W / L | Exact Cluster p | Holm-adj p |")
        print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
        for (a, b), r, hp in zip(primary_pairs, prim, holm_ex):
            lo, hi = r["boot_ci95_pp"]
            print(
                f"| `{a}` vs `{b}` | primary | **{r['delta_pp']:+.1f} pp** | `[{lo:+.1f}, {hi:+.1f}] pp` | "
                f"`{r['wins']}W / {r['losses']}L` | `{r['p_cluster_exact']:.5f}` | **{hp:.5f}** |"
            )
        for a, b in desc_pairs:
            r = paired_stats(by_cond[a], by_cond[b], keys, seed=args.seed)
            lo, hi = r["boot_ci95_pp"]
            print(
                f"| `{a}` vs `{b}` | descriptive | **{r['delta_pp']:+.1f} pp** | `[{lo:+.1f}, {hi:+.1f}] pp` | "
                f"`{r['wins']}W / {r['losses']}L` | `{r['p_cluster_exact']:.5f}` | — |"
            )

        stride2_err_keys = [k for k in keys if by_cond["stride2_1024"][k].get("error") is not None]
        keys_no_err = [k for k in keys if k not in set(stride2_err_keys)]
        se_grid = paired_stats(by_cond["vlm_lod_h1_1024"], by_cond["stride2_1024"], keys_no_err, seed=args.seed)
        se_unif = paired_stats(by_cond["vlm_lod_h1_1024"], by_cond["uniform_1024"], keys_no_err, seed=args.seed)
        se_holm = holm_adjust([se_grid["p_cluster_exact"], se_unif["p_cluster_exact"]])
        print("\n## Sensitivity Check (excluding stride2's 5 below-floor mover errors, n=70)\n")
        print(f"  vlm_lod_h1_1024 vs stride2_1024: delta={se_grid['delta_pp']:+.2f}pp W/L={se_grid['wins']}/{se_grid['losses']} p_exact={se_grid['p_cluster_exact']:.5f} p_holm={se_holm[0]:.5f}")
        print(f"  vlm_lod_h1_1024 vs uniform_1024: delta={se_unif['delta_pp']:+.2f}pp W/L={se_unif['wins']}/{se_unif['losses']} p_exact={se_unif['p_cluster_exact']:.5f} p_holm={se_holm[1]:.5f}")
        return

    by_cond = {
        "dense": load_arm(Path(args.dense_jsonl), "dense", False),
        "uniform_1024": load_arm(Path(args.uniform_jsonl), "uniform_1024", False),
        "stride2_1024": load_arm(Path(args.stride2_jsonl), "stride2_1024", False),
        "vlm_lod_h1_1024": load_arm(Path(args.vlm_h1_jsonl), "vlm_lod_h1_1024", False),
        "lod_1024": load_arm(Path(args.oracle_jsonl), "lod_1024", False),
    }
    conds = ["dense", "uniform_1024", "stride2_1024", "vlm_lod_h1_1024", "lod_1024"]
    has_2048 = Path(args.vlm_checker_2048_jsonl).is_file() and Path(args.checker_2048_jsonl).is_file()
    if has_2048:
        by_cond["vlm_checker_2048"] = load_arm(Path(args.vlm_checker_2048_jsonl), "vlm_checker_2048", False)
        by_cond["checker_2048"] = load_arm(Path(args.checker_2048_jsonl), "checker_2048", False)
        conds_all = ["dense", "vlm_checker_2048", "checker_2048", "lod_1024", "vlm_lod_h1_1024", "stride2_1024", "uniform_1024"]
    else:
        conds_all = list(conds)
    keys = assert_paired(by_cond, conds_all)

    diag = {c: arm_diagnostics(by_cond[c], keys) for c in conds_all}

    primary_pairs = [
        ("vlm_lod_h1_1024", "stride2_1024"),
        ("vlm_lod_h1_1024", "uniform_1024"),
    ]
    desc_pairs = [
        ("vlm_lod_h1_1024", "lod_1024"),
        ("vlm_lod_h1_1024", "dense"),
        ("stride2_1024", "uniform_1024"),
        ("stride2_1024", "dense"),
        ("stride2_1024", "lod_1024"),
    ]

    prim_stats = [paired_stats(by_cond[a], by_cond[b], keys, seed=args.seed) for a, b in primary_pairs]
    holm_exact = holm_adjust([r["p_cluster_exact"] for r in prim_stats])
    holm_mc = holm_adjust([r["p_cluster_mc"] for r in prim_stats])
    comparisons = {}
    for (a, b), r, hp_ex, hp_mc in zip(primary_pairs, prim_stats, holm_exact, holm_mc):
        r["role"] = "primary"
        r["p_holm_exact"] = hp_ex
        r["p_holm_mc"] = hp_mc
        comparisons[f"{a}_vs_{b}"] = r
    for a, b in desc_pairs:
        r = paired_stats(by_cond[a], by_cond[b], keys, seed=args.seed)
        r["role"] = "descriptive"
        r["p_holm_exact"] = None
        r["p_holm_mc"] = None
        comparisons[f"{a}_vs_{b}"] = r

    # Pre-registered audit sensitivity analyses for stride2_1024's 5 step-1 workspace-floor mover errors
    stride2_err_keys = [k for k in keys if by_cond["stride2_1024"][k].get("error") is not None]
    keys_no_err = [k for k in keys if k not in set(stride2_err_keys)]
    keys_no_ep0 = [k for k in keys if k[1] != 0]
    flip_override = {k: True for k in stride2_err_keys}
    sens_excl_stride = paired_stats(by_cond["vlm_lod_h1_1024"], by_cond["stride2_1024"], keys_no_err, seed=args.seed)
    sens_excl_unif = paired_stats(by_cond["vlm_lod_h1_1024"], by_cond["uniform_1024"], keys_no_err, seed=args.seed)
    sens_excl_holm = holm_adjust([sens_excl_stride["p_cluster_exact"], sens_excl_unif["p_cluster_exact"]])
    sens_excl_stride["p_holm_exact"] = sens_excl_holm[0]
    sens_excl_unif["p_holm_exact"] = sens_excl_holm[1]

    sens_flip_stride = paired_stats(
        by_cond["vlm_lod_h1_1024"], by_cond["stride2_1024"], keys, seed=args.seed, override_b_success=flip_override
    )
    sens_flip_holm = holm_adjust([sens_flip_stride["p_cluster_exact"], comparisons["vlm_lod_h1_1024_vs_uniform_1024"]["p_cluster_exact"]])
    sens_flip_stride["p_holm_exact"] = sens_flip_holm[0]

    sensitivity = {
        "stride2_mover_error_keys": [list(k) for k in stride2_err_keys],
        "vlm_vs_stride2_exclude_5_errors": sens_excl_stride,
        "vlm_vs_uniform_on_n70_subset": sens_excl_unif,
        "vlm_vs_stride2_leave_out_ep0": paired_stats(by_cond["vlm_lod_h1_1024"], by_cond["stride2_1024"], keys_no_ep0, seed=args.seed),
        "vlm_vs_stride2_flip_5_errors_to_success": sens_flip_stride,
    }

    # Optional descriptive cross-generation check vs v2 H2 vlm_lod_fixed_204 (confounded; for honest reporting)
    v2_fixed_path = RUNS / "ft_v2_vlm_lod_fixed_204_step10k" / "episodes.jsonl"
    if v2_fixed_path.is_file():
        v2_fixed = load_arm(v2_fixed_path, "vlm_lod_fixed_204", True)
        v2_desc = paired_stats(by_cond["vlm_lod_h1_1024"], v2_fixed, keys, seed=args.seed)
        v2_desc["role"] = "descriptive_cross_generation_confounded"
        sensitivity["v3_vlm_h1_vs_v2_vlm_h2_fixed"] = v2_desc

    comparisons_2048 = {}
    if has_2048:
        pairs_2048 = [
            ("vlm_checker_2048", "checker_2048", "tier2048_primary"),
            ("vlm_checker_2048", "vlm_lod_h1_1024", "tier2048_descriptive"),
            ("vlm_checker_2048", "dense", "tier2048_descriptive"),
            ("checker_2048", "stride2_1024", "tier2048_descriptive"),
            ("checker_2048", "vlm_lod_h1_1024", "tier2048_descriptive"),
            ("checker_2048", "dense", "tier2048_descriptive"),
        ]
        for a, b, role in pairs_2048:
            r = paired_stats(by_cond[a], by_cond[b], keys, seed=args.seed)
            r["role"] = role
            r["p_holm_exact"] = None
            r["p_holm_mc"] = None
            comparisons_2048[f"{a}_vs_{b}"] = r
        export_compact_v3_jsonl(by_cond, Path(args.out_2048_jsonl), ("vlm_checker_2048", "checker_2048"))

    export_compact_v3_jsonl(by_cond, Path(args.out_jsonl), ("stride2_1024", "vlm_lod_h1_1024"))
    summary = {
        "task": "insert_onto_square_peg",
        "protocol": "Hook H1 (bypass_fps=False, stock 5x FPS, step_10000.pth)",
        "n_paired": len(keys),
        "n_clusters": 25,
        "reps": [0, 1, 2],
        "seed": args.seed,
        "n_perm_mc": 100000,
        "n_boot": 20000,
        "primary_family": [f"{a}_vs_{b}" for a, b in primary_pairs],
        "arms": diag,
        "comparisons": comparisons,
        "comparisons_2048": comparisons_2048,
        "sensitivity": sensitivity,
    }
    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n## E16 v3 Hook H1 Closed-Loop Success Rates (n=75 = 25 eps x 3 reps, step_10000.pth)\n")
    print("| Condition | Succ / N | SR | 95% Wilson CI | By Rep | Lift% | Place|Lift | Fail(G/P) | Step2 Yaw | CritKept (PostFPS) | VLM Latch |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for c in conds_all:
        d = diag[c]
        lo, hi = d["wilson_ci95_pct"]
        ck = d["tokens"]["n_crit_kept_mean"]
        cp = d["tokens"]["n_crit_post_fps_mean"]
        vl = f"{d['vlm_held_latch_eps']}/75 ({d['vlm_held_latch_rate_pct']:.1f}%)" if ("vlm_" in c) else "—"
        print(
            f"| `{c}` | **{d['succ']} / {d['n']}** | **{d['sr_pct']:.1f}%** | `[{lo:.1f}%, {hi:.1f}%]` | "
            f"`{d['by_rep']}` | {d['grasp_lift_rate_pct']:.1f}% | {d['place_given_lift_pct']:.1f}% | "
            f"{d['n_fail_grasp']}G/{d['n_fail_place']}P | {d['step2_yaw_err_mod90_median_deg']:.2f}° | {ck} ({cp}) | {vl} |"
        )

    print("\n## Paired Statistical Tests — 25% Tier (Exact 2^nz cluster sign-flip; MC n=100k seed=0)\n")
    print("| Comparison | Role | Delta | Cluster Boot 95% CI | W / L | Exact Cluster p | Holm-adj p | Unclustered McNemar p |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for name, r in comparisons.items():
        a, b = name.split("_vs_")
        hp = f"**{r['p_holm_exact']:.5f}**" if r["p_holm_exact"] is not None else "—"
        lo, hi = r["boot_ci95_pp"]
        print(
            f"| `{a}` vs `{b}` | {r['role']} | **{r['delta_pp']:+.1f} pp** | `[{lo:+.1f}, {hi:+.1f}] pp` | "
            f"`{r['wins']}W / {r['losses']}L` | `{r['p_cluster_exact']:.5f}` | {hp} | `{r['p_mcnemar_unclustered']:.6g}` |"
        )

    if comparisons_2048:
        print("\n## Paired Statistical Tests — 50% Tier (2048 -> 409, Exact 2^nz cluster sign-flip)\n")
        print("| Comparison | Role | Delta | Cluster Boot 95% CI | W / L | Exact Cluster p | Unclustered McNemar p |")
        print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
        for name, r in comparisons_2048.items():
            a, b = name.split("_vs_")
            lo, hi = r["boot_ci95_pp"]
            print(
                f"| `{a}` vs `{b}` | {r['role']} | **{r['delta_pp']:+.1f} pp** | `[{lo:+.1f}, {hi:+.1f}] pp` | "
                f"`{r['wins']}W / {r['losses']}L` | `{r['p_cluster_exact']:.5f}` | `{r['p_mcnemar_unclustered']:.6g}` |"
            )

    print("\n## Sensitivity & Cross-Gen Checks\n")
    for k, v in sensitivity.items():
        if isinstance(v, dict) and "p_cluster_exact" in v:
            print(
                f"  {k:44s}: n={v['n_paired']} ({v['n_clusters']}c/{v['n_nonzero_clusters']}nz) "
                f"delta={v['delta_pp']:+.2f}pp (pooled={v['delta_pooled_pp']:+.2f}pp) "
                f"W/L={v['wins']}/{v['losses']} p_exact={v['p_cluster_exact']:.5f} p_holm={v.get('p_holm_exact')}"
            )

    print(f"\nExported compact archive -> {args.out_jsonl}")
    print(f"Exported JSON summary    -> {args.out_json}")


if __name__ == "__main__":
    main()
