"""Oracle-State DP3 Upper-Bound Probe for Gate G2-b Round-2 Review.

Tests whether the exact 500 `peg2mm_pd_ee_delta_pose.h5` demos + `pd_ee_delta_pose`
controller + official DP3 ConditionalUnet1D (512, 1024, 2048) + DDIMScheduler can
solve PegInsertionSide2mm-v1 and PegInsertionSide3mm-v1 when given exact simulator
GT geometric state (34D, zero point-cloud perception error).

Execution note (2026-12-01, Colab Tesla T4 FP32):
  - Replay (4 CPU workers, 500/500 eps): 319.7s
  - Training (8,000 steps, batch_size=128, best_val=0.00338@7k): 5,065.9s (~84 min)
  - Eval (`PegInsertionSide2mm-v1`, exec_steps=8): stopped early at 30/50 (5,499.8s,
    ~183 s/ep) after hitting 4/30 (13.3%) final insertion (25/30 grasp; interim
    one-sided binomial p=0.00151 vs 40% pass bar). `2mm exec=2` and `3mm exec=8`
    were not run; stdout is archived in `g2b_results/oracle_state_dp3_t4_stdout.txt`.

Zero edits to E16 core pipeline or upstream 3D-Diffusion-Policy.
"""
from __future__ import annotations

import argparse
import collections
import copy
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import envs_ms  # noqa: E402
from step1_generate_and_convert import load_nested_dict_h5  # noqa: E402
from step3_train_dp3_g2b import (  # noqa: E402
    _ensure_dp3_importable,
    build_official_dp3_policy,
    set_all_seeds,
)
from step4_eval_dp3_g2b import derive_diffusion_inference_seed  # noqa: E402


def extract_oracle_state(env) -> np.ndarray:
    """Return 34D GT state: agent_pos(16) + peg_pose(7) + peg_half_sizes(3) + hole_pose(7) + hole_r(1)."""
    base = env.unwrapped
    agent_pos = envs_ms.extract_agent_pos(env)[0].astype(np.float32)  # (16,)
    peg_pose = envs_ms._to_numpy(base.peg.pose.raw_pose)[0].astype(np.float32)  # (7,)
    peg_hs = envs_ms._to_numpy(base.peg_half_sizes)[0].astype(np.float32)  # (3,)
    hole_pose = envs_ms._to_numpy(base.box_hole_pose.raw_pose)[0].astype(np.float32)  # (7,)
    hole_r = np.array([float(envs_ms._to_numpy(base.box_hole_radii)[0])], dtype=np.float32)  # (1,)
    return np.concatenate([agent_pos, peg_pose, peg_hs, hole_pose, hole_r], axis=-1)


def _replay_worker(worker_args: tuple) -> List[tuple]:
    """Replay a disjoint chunk of episodes in a clean spawned process (avoids SAPIEN pthread-key leak)."""
    import gymnasium as gym
    import h5py

    traj_h5, chunk_keys, worker_id = worker_args
    env = gym.make(
        "PegInsertionSide2mm-v1",
        num_envs=1,
        obs_mode="none",
        reward_mode="none",
        control_mode="pd_ee_delta_pose",
        render_mode=None,
        sim_backend="physx_cpu",
        render_backend="none",
        reconfiguration_freq=1,
    )
    out: List[tuple] = []
    t0 = time.perf_counter()
    try:
        with h5py.File(traj_h5, "r") as hf:
            for j, (orig_idx, tk) in enumerate(chunk_keys):
                grp = hf[tk]
                seed = int(grp.attrs["seed"])
                acts = grp["actions"][:].astype(np.float32)
                init_state = load_nested_dict_h5(grp["init_state"])
                env.reset(seed=seed)
                env.unwrapped.set_state_dict(init_state)

                ep_st = np.empty((len(acts), 34), dtype=np.float32)
                for s_i, act in enumerate(acts):
                    ep_st[s_i] = extract_oracle_state(env)
                    env.step(act)
                end_m = envs_ms.compute_peg_stage_metrics(env, env_idx=0)
                if not end_m["success"]:
                    raise RuntimeError(f"Replay failed on {tk} (seed={seed})!")
                out.append((orig_idx, seed, ep_st, acts))
                if (j + 1) % 50 == 0 or (j + 1) == len(chunk_keys):
                    print(f"[Oracle Replay w{worker_id}] {j+1}/{len(chunk_keys)} eps | {time.perf_counter()-t0:.1f}s", flush=True)
    finally:
        env.close()
    return out


def build_oracle_zarr(traj_h5: str, out_zarr: Path, max_traj: int = 0, num_workers: int = 4) -> Dict[str, Any]:
    """Replay verified H5 demos in parallel spawned CPU workers (0 rendering) and write 34D oracle Zarr."""
    from concurrent.futures import ProcessPoolExecutor
    import h5py
    import multiprocessing as mp
    import shutil
    import zarr

    if out_zarr.exists():
        shutil.rmtree(out_zarr)

    with h5py.File(traj_h5, "r") as hf:
        keys = sorted(hf.keys(), key=lambda s: int(s.split("_")[1]))
        if max_traj > 0:
            keys = keys[:max_traj]

    indexed = list(enumerate(keys))
    n_w = max(1, min(int(num_workers), len(indexed)))
    chunks = [indexed[i::n_w] for i in range(n_w)]
    t0 = time.perf_counter()

    all_recs: List[tuple] = []
    if n_w > 1:
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=n_w, mp_context=ctx) as ex:
            for part in ex.map(_replay_worker, [(traj_h5, ch, wid) for wid, ch in enumerate(chunks)]):
                all_recs.extend(part)
    else:
        all_recs.extend(_replay_worker((traj_h5, indexed, 0)))

    all_recs.sort(key=lambda x: x[0])
    states_all = [r[2] for r in all_recs]
    actions_all = [r[3] for r in all_recs]
    ep_seeds = [r[1] for r in all_recs]
    ep_ends: List[int] = []
    total_steps = 0
    for acts in actions_all:
        total_steps += len(acts)
        ep_ends.append(total_steps)
    print(f"[Oracle Replay] Done {len(ep_ends)} eps ({total_steps} frames) in {time.perf_counter()-t0:.1f}s ({n_w} workers)", flush=True)

    st_cat = np.concatenate(states_all, axis=0)
    act_cat = np.concatenate(actions_all, axis=0)
    pc_dummy = np.zeros((total_steps, 1, 3), dtype=np.float32)

    root = zarr.open(str(out_zarr), mode="w")
    data = root.create_group("data")
    meta = root.create_group("meta")
    data.array("state", data=st_cat, chunks=(512, 34), dtype=np.float32)
    data.array("action", data=act_cat, chunks=(512, 7), dtype=np.float32)
    data.array("point_cloud", data=pc_dummy, chunks=(512, 1, 3), dtype=np.float32)
    meta.array("episode_ends", data=np.asarray(ep_ends, dtype=np.int64))
    return {"n_episodes": len(ep_ends), "total_steps": total_steps, "ep_ends": ep_ends, "ep_seeds": ep_seeds}


def eval_oracle_policy(
    policy,
    env_id: str,
    seeds: Sequence[int],
    exec_steps: int,
    n_obs_steps: int,
    max_steps: int,
    device: torch.device,
) -> Dict[str, Any]:
    """Zero-render CPU closed-loop evaluation of oracle-state DP3 policy."""
    import gymnasium as gym

    env = gym.make(
        env_id,
        num_envs=1,
        obs_mode="none",
        reward_mode="none",
        control_mode="pd_ee_delta_pose",
        render_mode=None,
        sim_backend="physx_cpu",
        render_backend="none",
        reconfiguration_freq=1,
    )
    policy.eval()
    pc_zero = torch.zeros((1, n_obs_steps, 1, 3), device=device, dtype=torch.float32)
    records: List[Dict[str, Any]] = []
    t0 = time.perf_counter()

    try:
        for s_idx, seed in enumerate(seeds):
            env.reset(seed=int(seed), options={"reconfigure": True})
            peg_r_mm = float(envs_ms._to_numpy(env.unwrapped.peg_half_sizes)[0][1]) * 1000.0
            st_hist = collections.deque(maxlen=n_obs_steps)
            st0 = extract_oracle_state(env)
            for _ in range(n_obs_steps):
                st_hist.append(st0)

            ever_grasp = False
            ever_near = False
            ever_strict = False
            ever_tight = False
            ever_succ = False
            streak = 0
            step = 0
            dec_idx = 0
            last_m: Dict[str, Any] = {}

            while step < max_steps:
                st_t = torch.from_numpy(np.stack(list(st_hist), axis=0)[None, ...]).to(device=device, dtype=torch.float32)
                inf_seed = derive_diffusion_inference_seed([int(seed)], dec_idx)
                fork_devs = [device] if device.type == "cuda" else []
                with torch.random.fork_rng(devices=fork_devs), torch.no_grad():
                    torch.manual_seed(inf_seed)
                    if device.type == "cuda":
                        torch.cuda.manual_seed(inf_seed)
                    act_seq = policy.predict_action({"point_cloud": pc_zero, "agent_pos": st_t})["action"].detach().cpu().numpy()
                dec_idx += 1

                for a_i in range(exec_steps):
                    if step >= max_steps:
                        break
                    env.step(act_seq[0, a_i, :])
                    step += 1
                    m = envs_ms.compute_peg_stage_metrics(env, env_idx=0)
                    last_m = m
                    if m["is_grasped"]:
                        ever_grasp = True
                    if m["is_near_hole"]:
                        ever_near = True
                    if m["is_aligned_strict"]:
                        ever_strict = True
                    if m["is_grasped"] and m["lateral_err_m"] <= 0.002 and np.degrees(m["ang_err_rad"]) <= 3.0:
                        ever_tight = True
                    if m["success"]:
                        ever_succ = True
                        streak += 1
                    else:
                        streak = 0
                    st_hist.append(extract_oracle_state(env))

            records.append(
                {
                    "seed": int(seed),
                    "peg_radius_mm": round(peg_r_mm, 3),
                    "success_final": bool(last_m.get("success", False)),
                    "success_ever": bool(ever_succ),
                    "final_streak": int(streak),
                    "ever_grasped": bool(ever_grasp),
                    "ever_near_hole": bool(ever_near),
                    "ever_aligned_strict": bool(ever_strict),
                    "ever_tight_2mm_3deg": bool(ever_tight),
                    "final_lat_mm": round(float(last_m.get("lateral_err_m", 0.0)) * 1000.0, 2),
                    "final_ang_deg": round(float(np.degrees(last_m.get("ang_err_rad", 0.0))), 2),
                }
            )
            if (s_idx + 1) % 10 == 0 or (s_idx + 1) == len(seeds):
                kf = sum(r["success_final"] for r in records)
                ke = sum(r["success_ever"] for r in records)
                kg = sum(r["ever_grasped"] for r in records)
                print(
                    f"[Oracle Eval {env_id} exec={exec_steps}] {s_idx+1}/{len(seeds)} | "
                    f"final={kf}/{s_idx+1} ({kf/(s_idx+1):.1%}) | ever={ke}/{s_idx+1} | grasp={kg}/{s_idx+1} | "
                    f"{time.perf_counter()-t0:.1f}s",
                    flush=True,
                )
    finally:
        env.close()

    def _agg(sub: List[Dict[str, Any]]) -> Dict[str, Any]:
        n = len(sub)
        if n == 0:
            return {"n": 0}
        return {
            "n": n,
            "success_final": int(sum(r["success_final"] for r in sub)),
            "success_final_rate": round(sum(r["success_final"] for r in sub) / n, 4),
            "success_ever": int(sum(r["success_ever"] for r in sub)),
            "grasp_rate": round(sum(r["ever_grasped"] for r in sub) / n, 4),
            "near_hole_rate": round(sum(r["ever_near_hole"] for r in sub) / n, 4),
            "align_strict_rate": round(sum(r["ever_aligned_strict"] for r in sub) / n, 4),
            "tight_2mm_3deg_rate": round(sum(r["ever_tight_2mm_3deg"] for r in sub) / n, 4),
        }

    return {
        "env_id": env_id,
        "exec_steps": exec_steps,
        "wall_sec": round(time.perf_counter() - t0, 2),
        "all": _agg(records),
        "r_le_21mm": _agg([r for r in records if r["peg_radius_mm"] <= 21.0]),
        "r_gt_21mm": _agg([r for r in records if r["peg_radius_mm"] > 21.0]),
        "episodes": records,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Decisive <20-min Oracle-State DP3 upper-bound probe")
    p.add_argument("--dp3-repo", type=str, required=True)
    p.add_argument("--traj-h5", type=str, required=True)
    p.add_argument("--manifest", type=str, required=True, help="Step 2 dataset_manifest.json for exact train/val split")
    p.add_argument("--work-dir", type=str, default="/content/oracle_probe")
    p.add_argument("--out-json", type=str, required=True)
    p.add_argument("--max-steps", type=int, default=12000)
    p.add_argument("--val-every-steps", type=int, default=1000)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--num-eval", type=int, default=50)
    p.add_argument("--start-seed", type=int, default=100000)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    set_all_seeds(args.seed)
    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    zarr_path = work / "oracle_state_2mm.zarr"

    manifest = json.load(open(args.manifest, "r", encoding="utf-8"))
    train_idx = [int(i) for i in manifest["train_indices"]]
    val_idx = [int(i) for i in manifest["val_indices"]]

    info = build_oracle_zarr(args.traj_h5, zarr_path)
    _ensure_dp3_importable(args.dp3_repo)

    from diffusers.optimization import get_scheduler
    from diffusion_policy_3d.common.pytorch_util import dict_apply
    from diffusion_policy_3d.common.sampler import SequenceSampler
    from diffusion_policy_3d.dataset.metaworld_dataset import MetaworldDataset
    from diffusion_policy_3d.model.common.normalizer import LinearNormalizer
    from diffusion_policy_3d.model.diffusion.ema_model import EMAModel

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dataset = MetaworldDataset(zarr_path=str(zarr_path), horizon=16, pad_before=1, pad_after=7, seed=42, val_ratio=0.0)
    n_eps = int(dataset.replay_buffer.n_episodes)
    train_mask = np.zeros(n_eps, dtype=bool)
    train_mask[train_idx] = True
    val_mask = np.zeros(n_eps, dtype=bool)
    val_mask[val_idx] = True

    dataset.train_mask = train_mask
    dataset.sampler = SequenceSampler(dataset.replay_buffer, sequence_length=16, pad_before=1, pad_after=7, episode_mask=train_mask)
    val_dataset = copy.copy(dataset)
    val_dataset.train_mask = val_mask
    val_dataset.sampler = SequenceSampler(dataset.replay_buffer, sequence_length=16, pad_before=1, pad_after=7, episode_mask=val_mask)

    # Fit train-only LinearNormalizer(mode='limits') on 34D state + 7D action, identity dummy PC bounds
    ep_ends = np.asarray(dataset.replay_buffer.episode_ends[:], dtype=np.int64)
    all_st = np.asarray(dataset.replay_buffer["state"][:], dtype=np.float32)
    all_act = np.asarray(dataset.replay_buffer["action"][:], dtype=np.float32)
    tr_st = np.concatenate([all_st[(0 if i == 0 else int(ep_ends[i - 1])) : int(ep_ends[i])] for i in train_idx], axis=0)
    tr_act = np.concatenate([all_act[(0 if i == 0 else int(ep_ends[i - 1])) : int(ep_ends[i])] for i in train_idx], axis=0)
    norm = LinearNormalizer()
    norm.fit(
        data={
            "point_cloud": np.array([[-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]], dtype=np.float32),
            "agent_pos": np.stack([tr_st.min(axis=0), tr_st.max(axis=0)], axis=0),
            "action": np.stack([tr_act.min(axis=0), tr_act.max(axis=0)], axis=0),
        },
        last_n_dims=1,
        mode="limits",
    )

    policy = build_official_dp3_policy(
        n_points=1, state_dim=34, action_dim=7, horizon=16, n_obs_steps=2, n_action_steps=8, encoder_output_dim=64
    )
    policy.set_normalizer(norm)
    policy.to(device)
    ema_model = copy.deepcopy(policy).to(device)
    ema = EMAModel(model=ema_model, update_after_step=0, inv_gamma=1.0, power=0.75, min_value=0.0, max_value=0.9999)

    train_loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=1, pin_memory=True)

    opt = torch.optim.AdamW(policy.parameters(), lr=1e-4, betas=(0.95, 0.999), eps=1e-8, weight_decay=1e-6)
    sched = get_scheduler("cosine", optimizer=opt, num_warmup_steps=500, num_training_steps=args.max_steps)

    best_val = float("inf")
    best_step = -1
    best_ema_sd = None
    val_curve: List[Dict[str, Any]] = []
    step = 0
    t_tr0 = time.perf_counter()

    while step < args.max_steps:
        policy.train()
        for batch in train_loader:
            batch = dict_apply(batch, lambda x: x.to(device, non_blocking=True))
            loss, _ = policy.compute_loss(batch)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            ema.step(policy)
            step += 1

            if step % args.val_every_steps == 0 or step == args.max_steps:
                ema_model.eval()
                vls = []
                with torch.no_grad():
                    for vb in val_loader:
                        vb = dict_apply(vb, lambda x: x.to(device, non_blocking=True))
                        vl, _ = ema_model.compute_loss(vb)
                        vls.append(float(vl.item()))
                vl_mean = float(np.mean(vls))
                val_curve.append({"step": step, "train_loss": round(float(loss.item()), 6), "val_loss": round(vl_mean, 6)})
                if vl_mean < best_val:
                    best_val = vl_mean
                    best_step = step
                    best_ema_sd = {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()}
                print(
                    f"[Oracle Train] step={step:05d}/{args.max_steps} train={float(loss.item()):.5f} "
                    f"val={vl_mean:.5f} (best={best_val:.5f}@{best_step}) t={time.perf_counter()-t_tr0:.1f}s",
                    flush=True,
                )
            if step >= args.max_steps:
                break

    if best_ema_sd is not None:
        ema_model.load_state_dict(best_ema_sd)
    ema_model.to(device)
    ema_model.eval()

    eval_seeds = [args.start_seed + i for i in range(args.num_eval)]
    res_2mm_e8 = eval_oracle_policy(ema_model, "PegInsertionSide2mm-v1", eval_seeds, exec_steps=8, n_obs_steps=2, max_steps=300, device=device)
    res_2mm_e2 = eval_oracle_policy(ema_model, "PegInsertionSide2mm-v1", eval_seeds, exec_steps=2, n_obs_steps=2, max_steps=300, device=device)
    res_3mm_e8 = eval_oracle_policy(ema_model, "PegInsertionSide3mm-v1", eval_seeds, exec_steps=8, n_obs_steps=2, max_steps=300, device=device)

    out_payload = {
        "probe": "oracle_state_dp3_ceiling",
        "state_dim": 34,
        "n_episodes_replayed": info["n_episodes"],
        "train_wall_sec": round(time.perf_counter() - t_tr0, 1),
        "best_val_loss": round(best_val, 6),
        "best_val_step": best_step,
        "val_curve": val_curve,
        "eval_2mm_exec8": res_2mm_e8,
        "eval_2mm_exec2": res_2mm_e2,
        "eval_3mm_exec8": res_3mm_e8,
    }
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")

    print("\n=== ORACLE STATE DP3 CEILING SUMMARY ===", flush=True)
    for tag, r in [("2mm exec=8", res_2mm_e8), ("2mm exec=2", res_2mm_e2), ("3mm exec=8", res_3mm_e8)]:
        print(
            f"  {tag:10s} | ALL={r['all']['success_final']}/{r['all']['n']} ({r['all']['success_final_rate']:.1%}) "
            f"[grasp={r['all']['grasp_rate']:.1%}, strict={r['all']['align_strict_rate']:.1%}, tight={r['all']['tight_2mm_3deg_rate']:.1%}] | "
            f"r<=21mm={r['r_le_21mm']['success_final']}/{r['r_le_21mm']['n']} ({r['r_le_21mm']['success_final_rate']:.1%})",
            flush=True,
        )
    print(f"Saved: {out_p}", flush=True)


if __name__ == "__main__":
    main()
