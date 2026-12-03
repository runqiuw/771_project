"""E16 v2 Stage 3 Preflight Verification Suite (Gates G-A, G-B, G-C, G-D).

Must pass 100% locally before launching Stage 4 Colab fine-tuning:
  G-A: Condition dispatch guards + unpatched stock DiffuserActor vs dense H1/H2 bit-for-bit identity
  G-B: Adversarial masked feature-space FPS (empty/sparse/tied) + all 624 train/val keyframes sweep
  G-C: Causal grasp-anchored ring tracker across all 125 train+val episodes + miss-grasp/release tests
       + ZERO-ORACLE selection invariance (bit-for-bit identical indices & outputs)
  G-D: Resize(0.75, 1.25) augmentation invariance + bf16 finite forward/backward + 3-arm CLI smoke
       (feat_fps_204, vlm_lod_fixed_204, vlm_lod_stage_204) + checkpoint metadata & mismatch guards.
"""
from __future__ import annotations

import blosc
import glob
import json
import math
import os
import pickle
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "third_party" / "3d_diffuser_actor"))

import token_budget
import vlm_tracker
from datasets.utils import Resize
from diffuser_actor.trajectory_optimization.diffuser_actor import DiffuserActor
from stage1_h2_budget_check import build_unpatched_stock_actor, stock_encode_inputs_cpu_dgl


CACHE_PATH = HERE / "vlm_grounding_cache.json"
DATA_DIR = ROOT / "data" / "e16_insert_peg_256"
BOUNDS_FILE = ROOT / "third_party" / "3d_diffuser_actor" / "tasks" / "18_peract_tasks_location_bounds.json"
INIT_CKPT = ROOT / "runs" / "E16_3dda_token_budget" / "ft_ckpts" / "dense" / "step_10000.pth"


def gate_a(device: str):
    print("\n=== GATE G-A: Condition Dispatch & Unpatched Stock Identity ===")
    assert not token_budget.is_v2_cond("dense")
    assert not token_budget.is_v2_cond("fps_204")
    assert not token_budget.is_v2_cond("lod_1024")
    for c in ("feat_fps_204", "vlm_lod_fixed_204", "vlm_lod_stage_204"):
        assert token_budget.is_v2_cond(c), c

    # Build unpatched stock actor + patched copy
    stock = build_unpatched_stock_actor(str(INIT_CKPT), str(BOUNDS_FILE), device)
    patched = build_unpatched_stock_actor(str(INIT_CKPT), str(BOUNDS_FILE), device)
    token_budget.install(patched)

    instr_dict = pickle.load(open(DATA_DIR / "instructions_insert_onto_square_peg.pkl", "rb"))["insert_onto_square_peg"]
    ep = pickle.loads(blosc.decompress(open(DATA_DIR / "train" / "ep007.dat", "rb").read()))
    rgb = torch.from_numpy(ep["rgbs"][0]).unsqueeze(0).float().to(device) / 255.0
    pcd = torch.from_numpy(ep["pcds"][0]).unsqueeze(0).float().to(device)
    gh = np.stack([ep["curr_grippers"][0]] * 3, axis=0)
    cg = torch.from_numpy(gh).unsqueeze(0).float().to(device)
    ins = instr_dict[ep["variation"]][0]
    ins = torch.from_numpy(ins) if isinstance(ins, np.ndarray) else ins
    ins = ins.unsqueeze(0).float().to(device) if ins.ndim == 2 else ins[:1].float().to(device)

    pcd_norm = torch.permute(stock.normalize_pos(torch.permute(pcd.clone(), [0, 1, 3, 4, 2])), [0, 1, 4, 2, 3])
    cg6 = cg[..., :7].clone()
    cg6[..., :3] = stock.normalize_pos(cg6[..., :3])
    cg6 = stock.convert_rot(cg6)

    with torch.no_grad():
        out_stock = stock_encode_inputs_cpu_dgl(stock, rgb, pcd_norm, ins, cg6)
        token_budget.STATE.update(cond="dense", bypass_fps=False, crit=[], ctrl=[], ctrlbig=[])
        out_patched = patched.encode_inputs(rgb, pcd_norm, ins, cg6)
        md = max(float((a - b).abs().max().item()) for a, b in zip(out_stock, out_patched))
        print(f"  [G-A] dense max|delta| vs genuinely unpatched stock DiffuserActor: {md:.2e}")
        assert md == 0.0, f"dense mismatch: {md}"

        # Verify bypass_fps=False raises on v2 cond
        token_budget.STATE.update(cond="feat_fps_204", bypass_fps=False)
        try:
            patched.encode_inputs(rgb, pcd_norm, ins, cg6)
            raise RuntimeError("Expected AssertionError for v2 with bypass_fps=False!")
        except AssertionError:
            print("  [G-A] bypass_fps=False guard on v2 cond: PASS")

    del stock, patched
    torch.cuda.empty_cache()


def gate_b(device: str):
    print("\n=== GATE G-B: Adversarial Masked Feature FPS & 624-Keyframe Sweep ===")
    # 1. Adversarial synthetic batch: empty, singleton, under-quota, tied zeros, exact, over-quota
    torch.manual_seed(0)
    B, M, C = 6, 64, 16
    feats = torch.randn((B, M, C), device=device)
    feats[3] = 0.0  # all tied identical features!
    mask = torch.zeros((B, M), dtype=torch.bool, device=device)
    # b=0: empty (0 valid)
    # b=1: singleton at index 17
    mask[1, 17] = True
    # b=2: under-quota (2 valid at 5, 42; k=5)
    mask[2, [5, 42]] = True
    # b=3: tied zeros (10 valid at 10..19; k=5)
    mask[3, 10:20] = True
    # b=4: exact quota (5 valid at 3, 8, 12, 50, 63; k=5)
    mask[4, [3, 8, 12, 50, 63]] = True
    # b=5: over-quota (all 64 valid; k=5)
    mask[5] = True

    out1 = token_budget.batched_masked_feature_fps(feats, mask, 5)
    out2 = token_budget.batched_masked_feature_fps(feats, mask, 5)
    exp_lens = [0, 1, 2, 5, 5, 5]
    for b, (s1, s2, el) in enumerate(zip(out1, out2, exp_lens)):
        assert torch.equal(s1, s2), f"Non-deterministic at b={b}"
        assert s1.numel() == el, f"b={b}: got len {s1.numel()} != {el} ({s1.tolist()})"
        assert len(torch.unique(s1)) == el, f"Duplicates at b={b}: {s1.tolist()}"
        if el > 0:
            assert bool(mask[b, s1].all().item()), f"Selected unmasked index at b={b}: {s1.tolist()}"
    assert out1[1].tolist() == [17]
    assert set(out1[2].tolist()) == {5, 42}
    assert out1[3].tolist() == [10, 11, 12, 13, 14], f"Tied canonical order mismatch: {out1[3].tolist()}"
    print("  [G-B] Adversarial masked FPS (empty/singleton/under/tied/exact/over): PASS")

    # 2. Full 624-keyframe sweep across all 100 train + 25 val episodes
    cache_data, sha = vlm_tracker.load_vlm_cache(CACHE_PATH)
    print(f"  [G-B] Loaded VLM cache sha256={sha[:16]}...")
    total_kf = 0
    open_ring_q, open_pil_q, closed_ring_q, closed_pil_q = [], [], [], []
    rng = torch.Generator(device=device).manual_seed(42)

    for split in ("train", "val"):
        for fp in sorted(glob.glob(str(DATA_DIR / split / "ep*.dat"))):
            ep = pickle.loads(blosc.decompress(open(fp, "rb").read()))
            ep_idx = int(ep.get("episode", int(Path(fp).stem.replace("ep", ""))))
            s0_r, s0_p, _ = vlm_tracker.get_vlm_scene_boxes(cache_data, split, ep_idx, expected_variation=int(ep["variation"]))
            tr = vlm_tracker.track_vlm_episode(s0_r, s0_p, ep["curr_grippers"])
            T = ep["rgbs"].shape[0]
            # Batch all T keyframes of this episode
            pcds = torch.from_numpy(ep["pcds"]).float().to(device)  # (T, 4, 3, 256, 256)
            p32 = torch.nn.functional.interpolate(
                pcds.reshape(T * 4, 3, 256, 256), size=(32, 32), mode="bilinear"
            ).reshape(T, 4, 3, 32, 32).permute(0, 1, 3, 4, 2).reshape(T, 4096, 3)
            fake_f = torch.randn((T, 4096, 32), generator=rng, device=device)
            r_boxes = [x["ring_box"] for x in tr]
            p_boxes = [x["pillar_box"] for x in tr]
            s_flags = [x["stage_flag"] for x in tr]

            for cond in ("feat_fps_204", "vlm_lod_fixed_204", "vlm_lod_stage_204"):
                idx, info = token_budget.select_v2_token_indices(
                    fake_f, p32, cond, vlm_ring_boxes=r_boxes, vlm_pillar_boxes=p_boxes, stage_flags=s_flags
                )
                assert idx.shape == (T, 204)
                assert bool((idx[:, 1:] > idx[:, :-1]).all().item())
                if cond == "vlm_lod_stage_204":
                    # Check realized per-object LoD quotas on each frame individually via B=1 info
                    for t in range(T):
                        _, it = token_budget.select_v2_token_indices(
                            fake_f[t : t + 1], p32[t : t + 1], cond,
                            vlm_ring_boxes=[r_boxes[t]], vlm_pillar_boxes=[p_boxes[t]], stage_flags=[s_flags[t]],
                        )
                        if s_flags[t] == 0:
                            open_ring_q.append(it["n_vlm_ring_kept"])
                            open_pil_q.append(it["n_vlm_pil_kept"])
                        else:
                            closed_ring_q.append(it["n_vlm_ring_kept"])
                            closed_pil_q.append(it["n_vlm_pil_kept"])
                        # Also verify 100% of strict pillar_top tokens (up to q_pil) were preserved!
                        assert it["n_vlm_pil_strict_kept"] == min(it["n_vlm_pil_raw"], it["q_pil"])
            total_kf += T

    print(
        f"  [G-B] Swept {total_kf} train+val keyframes across all 3 v2 conds: 100% exact 204 unique indices!\n"
        f"        vlm_lod_stage_204 realized LoD quotas | "
        f"open (n={len(open_ring_q)}): ring med={np.median(open_ring_q):.1f}, pil med={np.median(open_pil_q):.1f} | "
        f"closed (n={len(closed_ring_q)}): ring med={np.median(closed_ring_q):.1f}, pil med={np.median(closed_pil_q):.1f}"
    )
    assert total_kf >= 620
    assert np.median(open_ring_q) == 48.0 and np.median(open_pil_q) == 16.0
    assert np.median(closed_ring_q) == 16.0 and np.median(closed_pil_q) == 48.0


def gate_c(device: str):
    print("\n=== GATE G-C: Causal Ring Tracking Replay & Zero-Oracle Invariance ===")
    cache_data, _ = vlm_tracker.load_vlm_cache(CACHE_PATH)
    latched_eps = 0
    total_eps = 0
    ring_errs_mm = []
    pil_errs_mm = []
    closed_ring_recalls = []

    for split in ("train", "val"):
        for fp in sorted(glob.glob(str(DATA_DIR / split / "ep*.dat"))):
            ep = pickle.loads(blosc.decompress(open(fp, "rb").read()))
            ep_idx = int(ep.get("episode", int(Path(fp).stem.replace("ep", ""))))
            s0_r, s0_p, _ = vlm_tracker.get_vlm_scene_boxes(cache_data, split, ep_idx, expected_variation=int(ep["variation"]))
            tr = vlm_tracker.track_vlm_episode(s0_r, s0_p, ep["curr_grippers"])
            total_eps += 1
            if any(x["held"] for x in tr):
                latched_eps += 1
            for t, x in enumerate(tr):
                ora_r, ora_p = ep["crit_boxes"][t]
                r_err = float(np.linalg.norm(x["ring_box"][1] - np.asarray(ora_r[1], dtype=np.float32))) * 1000.0
                p_err = float(np.linalg.norm(x["pillar_box"][1] - np.asarray(ora_p[1], dtype=np.float32))) * 1000.0
                ring_errs_mm.append(r_err)
                pil_errs_mm.append(p_err)
                if x["stage_flag"] == 1:
                    pcd = torch.from_numpy(ep["pcds"][t]).float().to(device)
                    p32 = torch.nn.functional.interpolate(pcd, size=(32, 32), mode="bilinear").permute(0, 2, 3, 1).reshape(-1, 3)
                    m_ora = token_budget.in_boxes(p32, [ora_r])
                    m_vlm = token_budget.in_boxes(p32, [x["ring_box"]])
                    n_ora = int(m_ora.sum().item())
                    if n_ora > 0:
                        closed_ring_recalls.append(int((m_ora & m_vlm).sum().item()) / n_ora)

    print(
        f"  [G-C] Causal tracking across {total_eps} episodes: latched={latched_eps}/{total_eps}, "
        f"ring_err med={np.median(ring_errs_mm):.2f}mm (max={np.max(ring_errs_mm):.2f}mm), "
        f"pil_err med={np.median(pil_errs_mm):.2f}mm, closed_ring_recall={np.mean(closed_ring_recalls):.3f}"
    )
    assert latched_eps == total_eps, f"Missed grasp latch: {latched_eps}/{total_eps}"
    assert np.median(ring_errs_mm) <= 5.0, f"Ring tracking error too high: {np.median(ring_errs_mm)}"

    # Online tracker edge cases: miss-grasp (>10cm away) must NOT latch; release must freeze (not snap back)
    r0 = (np.eye(3, dtype=np.float32), np.array([0.2, 0.0, 0.78], dtype=np.float32), np.array([0.05, 0.05, 0.03], dtype=np.float32))
    p0 = (np.eye(3, dtype=np.float32), np.array([0.3, 0.1, 0.85], dtype=np.float32), np.array([0.03, 0.03, 0.03], dtype=np.float32))
    trk = vlm_tracker.StatefulVlmRingTracker(r0, p0, grasp_radius_m=0.10)
    # Miss-grasp at 0.50m away
    rb, _, sf, held = trk.update(np.array([0.7, 0.0, 1.2, 0, 0, 0, 1], dtype=np.float32), 0.0)
    assert not held and sf == 1 and np.allclose(rb[1], r0[1]), "Mid-air miss-grasp should NOT latch!"
    # Real grasp near ring
    rb, _, sf, held = trk.update(np.array([0.21, 0.0, 0.80, 0, 0, 0, 1], dtype=np.float32), 0.0)
    assert held
    # Move ring +0.15m in z
    rb, _, sf, held = trk.update(np.array([0.21, 0.0, 0.95, 0, 0, 0, 1], dtype=np.float32), 0.0)
    assert held and np.allclose(rb[1], [0.2, 0.0, 0.93], atol=1e-5)
    # Release -> must freeze at [0.2, 0.0, 0.93], NOT snap back to [0.2, 0.0, 0.78]!
    rb, _, sf, held = trk.update(np.array([0.21, 0.0, 1.10, 0, 0, 0, 1], dtype=np.float32), 1.0)
    assert not held and sf == 0 and np.allclose(rb[1], [0.2, 0.0, 0.93], atol=1e-5), "Release must freeze!"
    print("  [G-C] Online tracker edge cases (miss-grasp proximity gate + release freeze): PASS")

    # Zero-oracle selection invariance test through REAL hooked DiffuserActor.encode_inputs
    model = build_unpatched_stock_actor(str(INIT_CKPT), str(BOUNDS_FILE), device)
    token_budget.install(model)
    instr_dict = pickle.load(open(DATA_DIR / "instructions_insert_onto_square_peg.pkl", "rb"))["insert_onto_square_peg"]
    ep = pickle.loads(blosc.decompress(open(DATA_DIR / "train" / "ep007.dat", "rb").read()))
    s0_r, s0_p, _ = vlm_tracker.get_vlm_scene_boxes(cache_data, "train", 7, expected_variation=int(ep["variation"]))
    tr = vlm_tracker.track_vlm_episode(s0_r, s0_p, ep["curr_grippers"])
    fi = 3  # closed frame
    rgb = torch.from_numpy(ep["rgbs"][fi]).unsqueeze(0).float().to(device) / 255.0
    pcd = torch.from_numpy(ep["pcds"][fi]).unsqueeze(0).float().to(device)
    gh = np.stack([ep["curr_grippers"][max(0, fi - (2 - h))] for h in range(3)], axis=0)
    cg = torch.from_numpy(gh).unsqueeze(0).float().to(device)
    ins = instr_dict[ep["variation"]][0]
    ins = torch.from_numpy(ins) if isinstance(ins, np.ndarray) else ins
    ins = ins.unsqueeze(0).float().to(device) if ins.ndim == 2 else ins[:1].float().to(device)
    pcd_norm = torch.permute(model.normalize_pos(torch.permute(pcd.clone(), [0, 1, 3, 4, 2])), [0, 1, 4, 2, 3])
    cg6 = cg[..., :7].clone()
    cg6[..., :3] = model.normalize_pos(cg6[..., :3])
    cg6 = model.convert_rot(cg6)

    fake_oracle = [(np.eye(3, dtype=np.float32), np.array([9.9, 9.9, 9.9], dtype=np.float32), np.array([0.01, 0.01, 0.01], dtype=np.float32))]
    with torch.no_grad():
        token_budget.STATE.update(
            cond="vlm_lod_stage_204", bypass_fps=True, capture_idx=True,
            vlm_ring=[tr[fi]["ring_box"]], vlm_pillar=[tr[fi]["pillar_box"]], stage_flags=[tr[fi]["stage_flag"]],
            crit=[ep["crit_boxes"][fi]], ctrl=[], ctrlbig=[],
        )
        out_real_ora = model.encode_inputs(rgb, pcd_norm, ins, cg6)
        idx_real_ora = token_budget.STATE["last_idx"].clone()

        token_budget.STATE.update(crit=[], ctrl=[], ctrlbig=[])
        out_zero_ora = model.encode_inputs(rgb, pcd_norm, ins, cg6)
        idx_zero_ora = token_budget.STATE["last_idx"].clone()

        token_budget.STATE.update(crit=[fake_oracle], ctrl=[fake_oracle], ctrlbig=[fake_oracle])
        out_junk_ora = model.encode_inputs(rgb, pcd_norm, ins, cg6)
        idx_junk_ora = token_budget.STATE["last_idx"].clone()

    assert torch.equal(idx_real_ora, idx_zero_ora) and torch.equal(idx_real_ora, idx_junk_ora)
    md1 = max(float((a - b).abs().max().item()) for a, b in zip(out_real_ora, out_zero_ora))
    md2 = max(float((a - b).abs().max().item()) for a, b in zip(out_real_ora, out_junk_ora))
    assert md1 == 0.0 and md2 == 0.0
    print(f"  [G-C] Zero-oracle selection invariance (real vs empty vs junk oracle): idx exact=True, max|delta|={max(md1,md2):.2e} -> PASS")
    token_budget.STATE["capture_idx"] = False
    del model
    torch.cuda.empty_cache()


def gate_d(device: str):
    print("\n=== GATE G-D: Resize(0.75, 1.25) Invariance & 3-Arm End-to-End CLI Smoke ===")
    # 1. Resize(0.75, 1.25) invariance across 20 random rescalings
    cache_data, _ = vlm_tracker.load_vlm_cache(CACHE_PATH)
    ep = pickle.loads(blosc.decompress(open(DATA_DIR / "train" / "ep007.dat", "rb").read()))
    s0_r, s0_p, _ = vlm_tracker.get_vlm_scene_boxes(cache_data, "train", 7, expected_variation=int(ep["variation"]))
    resize = Resize(scales=(0.75, 1.25))
    rgb0 = torch.from_numpy(ep["rgbs"][0]).float() / 255.0
    pcd0 = torch.from_numpy(ep["pcds"][0]).float()
    min_r, min_p = 9999, 9999
    for s in range(20):
        torch.manual_seed(s)
        out = resize(rgb=rgb0.unsqueeze(0), pcd=pcd0.unsqueeze(0))
        p_aug = out["pcd"][0].to(device)
        p32 = torch.nn.functional.interpolate(p_aug, size=(32, 32), mode="bilinear").permute(0, 2, 3, 1).reshape(1, 4096, 3)
        f_dum = torch.randn((1, 4096, 16), device=device)
        idx, info = token_budget.select_v2_token_indices(
            f_dum, p32, "vlm_lod_stage_204", vlm_ring_boxes=[s0_r], vlm_pillar_boxes=[s0_p], stage_flags=[0]
        )
        assert idx.shape == (1, 204) and bool((idx[:, 1:] > idx[:, :-1]).all().item())
        min_r = min(min_r, info["n_vlm_ring_kept"])
        min_p = min(min_p, info["n_vlm_pil_kept"])
    print(f"  [G-D] Resize(0.75, 1.25) x20 draws: exact 204 unique, min_ring_kept={min_r}, min_pil_kept={min_p} -> PASS")

    # 2. End-to-end finetune_e16.py CLI smoke for all 3 v2 arms (bf16, bypass-fps, strict ckpt reload, resume guard)
    smoke_root = Path("/tmp/e16_v2_preflight_smoke")
    shutil.rmtree(smoke_root, ignore_errors=True)
    smoke_root.mkdir(parents=True, exist_ok=True)
    py = sys.executable

    for cond in ("feat_fps_204", "vlm_lod_fixed_204", "vlm_lod_stage_204"):
        out_dir = smoke_root / cond
        cmd = [
            py, str(HERE / "finetune_e16.py"),
            "--cond", cond,
            "--data-dir", str(DATA_DIR),
            "--init-ckpt", str(INIT_CKPT),
            "--out-dir", str(out_dir),
            "--quaternion-format", "wxyz",
            "--bypass-fps",
            "--train-iters", "5",
            "--val-freq", "5",
            "--save-freq", "5",
            "--batch-size", "4",
            "--num-workers", "0",
            "--bf16",
        ]
        if cond.startswith("vlm_lod_"):
            cmd += ["--vlm-cache", str(CACHE_PATH)]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            print(res.stdout[-2000:])
            print(res.stderr[-2000:])
            raise RuntimeError(f"Smoke failed for {cond} (rc={res.returncode})")

        log_rows = [json.loads(l) for l in open(out_dir / "train_log.jsonl") if l.strip()]
        assert any(r.get("step") == 0 and "val_loss" in r for r in log_rows)
        assert any(r.get("step") == 5 and "train_loss" in r for r in log_rows)
        for r in log_rows:
            for k in ("train_loss", "val_loss"):
                if k in r:
                    assert math.isfinite(r[k]), f"Non-finite {k} for {cond}"

        st = torch.load(out_dir / "step_00005.pth", map_location="cpu")
        assert st["cond"] == cond
        assert st["hook"] == "H2"
        assert st["bypass_fps"] is True
        if cond.startswith("vlm_lod_"):
            assert st["vlm_cache_sha256"] is not None
        bn_tr = int(st["weight"]["encoder.backbone.bn1.num_batches_tracked"].item())
        assert bn_tr == 600000, f"CLIP BN unfrozen: {bn_tr}"
        print(f"  [G-D] CLI smoke {cond:18s}: rc=0, finite loss, hook=H2, CLIP BN={bn_tr} -> PASS")

    # 3. Verify --resume condition mismatch guard fails cleanly!
    bad_cmd = [
        py, str(HERE / "finetune_e16.py"),
        "--cond", "vlm_lod_fixed_204",
        "--data-dir", str(DATA_DIR),
        "--init-ckpt", str(INIT_CKPT),
        "--out-dir", str(smoke_root / "vlm_lod_stage_204"),
        "--vlm-cache", str(CACHE_PATH),
        "--quaternion-format", "wxyz",
        "--bypass-fps",
        "--train-iters", "10",
        "--batch-size", "4",
        "--num-workers", "0",
        "--resume",
    ]
    bad_res = subprocess.run(bad_cmd, capture_output=True, text=True)
    assert bad_res.returncode != 0, "Expected --resume cond mismatch to fail!"
    print("  [G-D] --resume condition mismatch guard: PASS")


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running E16 v2 Stage 3 Preflight Suite on {device}...")
    gate_a(device)
    gate_b(device)
    gate_c(device)
    gate_d(device)
    print("\nALL STAGE 3 PREFLIGHT GATES (G-A, G-B, G-C, G-D) PASSED 100%!")


if __name__ == "__main__":
    main()
