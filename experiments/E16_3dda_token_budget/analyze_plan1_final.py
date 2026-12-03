"""Deterministic paired statistical analysis for Plan 1 (RLBench · 3D Diffuser Actor).

Verifies strict episode/key uniqueness and pairing integrity across arms, then
computes:
  - Per-arm k/n, SR%, nominal 95% Wilson CI, and per-rep success counts
  - Primary test: two-sided 25-episode clustered sign-flip permutation test
    (n_perm=100,000, pinned seed=0, +1 correction)
  - 95% cluster-bootstrap CI for paired delta (n_boot=20,000, pinned seed=0)
  - Holm-Bonferroni correction across the two primary contrasts (LoD vs Uniform,
    LoD vs LoD-ctrl) within each task/endpoint
  - Secondary sensitivity check: exact two-sided McNemar p-value & W/L pairs
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
from scipy.stats import binomtest


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return max(0.0, center - half), min(1.0, center + half)


def load_verified_rows(
    jsonl_specs: Sequence[str],
    expected_task: str | None = None,
    allowed_reps: Sequence[int] | None = None,
    allowed_conds: Sequence[str] | None = None,
) -> Dict[str, Dict[Tuple[int, int], dict]]:
    """Load JSONL rows while asserting zero duplicate keys and single task/checkpoint per arm.

    Each entry in `jsonl_specs` is either `<path>` or `<cond1,cond2>=<path>` to
    explicitly select which conditions are loaded from that file (no silent overwrites).
    """
    by_cond: Dict[str, Dict[Tuple[int, int], dict]] = defaultdict(dict)
    tasks = set()
    ckpts_by_cond: Dict[str, set] = defaultdict(set)
    for spec in jsonl_specs:
        if "=" in spec and not Path(spec).exists():
            cond_prefix, path_str = spec.split("=", 1)
            file_conds = {c.strip() for c in cond_prefix.split(",") if c.strip()}
            jsonl_path = Path(path_str)
        else:
            file_conds = None
            jsonl_path = Path(spec)
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                if not line.strip():
                    continue
                r = json.loads(line)
                if expected_task and r.get("task") != expected_task:
                    raise ValueError(f"{jsonl_path}:{line_no} task={r.get('task')!r} != {expected_task!r}")
                rep = int(r["rep"])
                ep = int(r["ep"])
                cond = str(r["cond"])
                if file_conds is not None and cond not in file_conds:
                    continue
                if allowed_reps is not None and rep not in allowed_reps:
                    continue
                if allowed_conds is not None and cond not in allowed_conds:
                    continue
                if bool(r.get("bypass_fps", False)):
                    continue
                key = (rep, ep)
                if key in by_cond[cond]:
                    raise ValueError(f"Duplicate key {(cond, rep, ep)} at {jsonl_path}:{line_no}")
                by_cond[cond][key] = r
                tasks.add(r.get("task"))
                ckpts_by_cond[cond].add(r.get("checkpoint") or "diffuser_actor_peract.pth")
    if len(tasks) > 1:
        raise ValueError(f"Multiple tasks across inputs: {tasks}")
    for c, cs in ckpts_by_cond.items():
        if len(cs) > 1:
            raise ValueError(f"Multiple checkpoints for cond={c!r}: {cs}")
    return by_cond


def assert_paired_integrity(by_cond: Dict[str, Dict[Tuple[int, int], dict]], conds: Sequence[str]) -> List[Tuple[int, int]]:
    """Assert identical (rep, ep) keys and per-episode variations across all arms."""
    ref_keys = sorted(by_cond[conds[0]].keys())
    ref_vars = {k: by_cond[conds[0]][k].get("variation") for k in ref_keys}
    for c in conds[1:]:
        ks = sorted(by_cond[c].keys())
        if ks != ref_keys:
            raise ValueError(f"Key mismatch between {conds[0]} ({len(ref_keys)}) and {c} ({len(ks)})")
        for k in ref_keys:
            if by_cond[c][k].get("variation") != ref_vars[k]:
                raise ValueError(f"Variation mismatch at {k} between {conds[0]} and {c}")
    return ref_keys


def paired_stats(
    arm_a: Dict[Tuple[int, int], dict],
    arm_b: Dict[Tuple[int, int], dict],
    keys: Sequence[Tuple[int, int]],
    n_perm: int = 100000,
    n_boot: int = 20000,
    seed: int = 0,
) -> dict:
    """Compute paired (arm_a - arm_b) delta, cluster permutation p (+1), cluster bootstrap CI, and McNemar p."""
    wins = sum(1 for k in keys if bool(arm_a[k]["success"]) and not bool(arm_b[k]["success"]))
    losses = sum(1 for k in keys if (not bool(arm_a[k]["success"])) and bool(arm_b[k]["success"]))
    p_mc = 1.0 if (wins + losses == 0) else float(binomtest(min(wins, losses), wins + losses, 0.5, alternative="two-sided").pvalue)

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
        "boot_ci95": (float(ci_lo), float(ci_hi)),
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


def format_block(
    title: str,
    by_cond: Dict[str, Dict[Tuple[int, int], dict]],
    conds: Sequence[str],
    primary_pairs: Sequence[Tuple[str, str]],
    descriptive_pairs: Sequence[Tuple[str, str]] = (),
    var_filter: Iterable[int] | None = None,
    seed: int = 0,
) -> str:
    keys = assert_paired_integrity(by_cond, conds)
    if var_filter is not None:
        vset = set(var_filter)
        keys = [k for k in keys if by_cond[conds[0]][k].get("variation") in vset]
    reps = sorted({r for r, _ in keys})
    lines = [f"### {title} (n={len(keys)}, reps={reps}, clusters={len({e for _, e in keys})})", ""]
    lines.append("| Condition | Succ / N | SR | Nominal 95% Wilson CI | By Rep |")
    lines.append("| :--- | :---: | :---: | :---: | :---: |")
    for c in conds:
        k_tot = sum(int(bool(by_cond[c][k]["success"])) for k in keys)
        n_tot = len(keys)
        lo, hi = wilson_ci(k_tot, n_tot)
        by_rep = [sum(int(bool(by_cond[c][k]["success"])) for k in keys if k[0] == r) for r in reps]
        lines.append(f"| `{c}` | **{k_tot} / {n_tot}** | **{100*k_tot/n_tot:.1f}%** | `[{100*lo:.1f}%, {100*hi:.1f}%]` | `{by_rep}` |")

    if primary_pairs or descriptive_pairs:
        lines.append("")
        lines.append("| Comparison | Role | Paired Delta | Cluster Boot 95% CI | W / L | Primary Cluster Perm $p$ (+1, seed=0) | Holm-adj $p$ | Secondary McNemar $p$ |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        prim_res = [paired_stats(by_cond[a], by_cond[b], keys, seed=seed) for a, b in primary_pairs]
        holm_p = holm_adjust([r["p_cluster"] for r in prim_res]) if prim_res else []
        for (a, b), r, hp in zip(primary_pairs, prim_res, holm_p):
            lo, hi = r["boot_ci95"]
            lines.append(
                f"| **`{a}` vs `{b}`** | Primary | **{100*r['delta']:+.1f} pp** | `[{100*lo:+.1f}, {100*hi:+.1f}] pp` | "
                f"`{r['wins']}W / {r['losses']}L` | **`{r['p_cluster']:.5f}`** | **`{hp:.5f}`** | `{r['p_mcnemar']:.6g}` |"
            )
        for a, b in descriptive_pairs:
            r = paired_stats(by_cond[a], by_cond[b], keys, seed=seed)
            lo, hi = r["boot_ci95"]
            lines.append(
                f"| `{a}` vs `{b}` | Descriptive | {100*r['delta']:+.1f} pp | `[{100*lo:+.1f}, {100*hi:+.1f}] pp` | "
                f"`{r['wins']}W / {r['losses']}L` | `{r['p_cluster']:.5f}` | — | `{r['p_mcnemar']:.6g}` |"
            )
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", type=str, nargs="+", required=True)
    ap.add_argument("--task", type=str, required=True)
    ap.add_argument("--conds", type=str, required=True)
    ap.add_argument("--lod", type=str, required=True)
    ap.add_argument("--uniform", type=str, required=True)
    ap.add_argument("--ctrl", type=str, required=True)
    ap.add_argument("--dense", type=str, default="dense")
    ap.add_argument("--reps", type=str, default="0,1,2")
    ap.add_argument("--vars", type=str, default="", help="Optional comma-separated variation filter")
    ap.add_argument("--title", type=str, default="Results")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    conds = [c.strip() for c in args.conds.split(",") if c.strip()]
    reps = [int(x) for x in args.reps.split(",") if x.strip()]
    var_filter = [int(x) for x in args.vars.split(",") if x.strip()] if args.vars else None
    by_cond = load_verified_rows(args.jsonl, expected_task=args.task, allowed_reps=reps, allowed_conds=conds)
    primary = [(args.lod, args.uniform), (args.lod, args.ctrl)]
    desc = []
    if args.dense in by_cond:
        desc.append((args.lod, args.dense))
    desc.append((args.ctrl, args.uniform))
    print(format_block(args.title, by_cond, conds, primary, desc, var_filter=var_filter, seed=args.seed))


if __name__ == "__main__":
    main()
