"""E16: Single-GPU (Colab H100) fine-tuning script for 3D Diffuser Actor under
locked token budget N* (e.g., dense, uniform_1024, lod_1024, lodctrl_1024).

Minimal-diff design:
- Initializes strictly from official diffuser_actor_peract.pth (wxyz quaternions).
- Zero network architecture changes: only attaches token_budget.py's 1-point gather
  hook after context_feats = rearrange(rgb_feats_pyramid[0]) / context = pcd_pyramid[0].
- Uses the exact same world-frame ROI boxes (regions.InsertPeg) recorded during
  256x256 dataset generation, which remain invariant under official Resize(0.75, 1.25).
- Uses our verified bit-for-bit PyTorch GPU FPS (no broken data.dgl.ai wheel needed).
- Saves checkpoints compatible with run_e16.py (strict=True) straight to --out-dir
  (e.g. Google Drive) and supports full resume.
"""
import argparse
import glob
import json
import os
import pickle
import random
import sys
import time
from pathlib import Path

import blosc
import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import types

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
DDA_DIR = os.path.join(ROOT, "third_party", "3d_diffuser_actor")

sys.path.insert(0, HERE)
sys.path.insert(0, DDA_DIR)

import token_budget

# On Colab H100 (CUDA 12.x + PyTorch 2.x, where data.dgl.ai is unreachable),
# stub dgl.geometry with our bit-for-bit verified PyTorch float64 GPU FPS.
try:
    import dgl.geometry  # noqa: F401
except Exception:
    _dgl = types.ModuleType("dgl")
    _dgl_geo = types.ModuleType("dgl.geometry")
    _dgl_geo.farthest_point_sampler = token_budget.gpu_farthest_point_sampler
    _dgl.geometry = _dgl_geo
    sys.modules["dgl"] = _dgl
    sys.modules["dgl.geometry"] = _dgl_geo

from datasets.utils import Resize
from diffuser_actor.trajectory_optimization.diffuser_actor import DiffuserActor
from utils.common_utils import count_parameters, get_gripper_loc_bounds


class E16KeyframeDataset(Dataset):
    """Loads blosc-compressed 256x256 keyframe episodes with exact ROI boxes into RAM."""

    def __init__(
        self,
        split_dir: str,
        instructions: dict,
        task: str = "insert_onto_square_peg",
        num_history: int = 3,
        training: bool = True,
        image_rescale=(0.75, 1.25),
    ):
        self.training = training
        self.num_history = num_history
        self.instructions = instructions[task]
        self.resize = Resize(scales=image_rescale) if (training and image_rescale != (1.0, 1.0)) else None

        files = sorted(glob.glob(os.path.join(split_dir, "ep*.dat")))
        assert files, f"No ep*.dat files found in {split_dir}"

        self.samples = []
        for fp in files:
            with open(fp, "rb") as f:
                ep = pickle.loads(blosc.decompress(f.read()))
            T = ep["rgbs"].shape[0]
            curr = ep["curr_grippers"]  # (T, 8)
            tgt = ep["target_actions"]  # (T, 8)
            for t in range(T):
                hist_idx = [max(0, t - (num_history - 1 - k)) for k in range(num_history)]
                self.samples.append({
                    "rgb": ep["rgbs"][t],                        # (4, 3, 256, 256) uint8
                    "pcd": ep["pcds"][t],                        # (4, 3, 256, 256) float32
                    "curr_gripper": curr[hist_idx].copy(),       # (3, 8) float32
                    "target_action": tgt[t : t + 1].copy(),      # (1, 8) float32
                    "variation": int(ep["variation"]),
                    "crit_boxes": ep["crit_boxes"][t],
                    "ctrl_boxes": ep["ctrl_boxes"][t],
                    "ctrlbig_boxes": ep["ctrlbig_boxes"][t],
                })
        print(f"[DATA] {split_dir}: {len(files)} episodes -> {len(self.samples)} keyframes", flush=True)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        rgb = torch.from_numpy(s["rgb"]).float() / 255.0  # (4, 3, 256, 256) in [0, 1]
        pcd = torch.from_numpy(s["pcd"]).float()          # (4, 3, 256, 256) world meters

        if self.resize is not None:
            out = self.resize(rgb=rgb.unsqueeze(0), pcd=pcd.unsqueeze(0))
            rgb = out["rgb"][0]
            pcd = out["pcd"][0]

        var_instrs = self.instructions[s["variation"]]
        instr = random.choice(var_instrs) if self.training else var_instrs[0]

        return {
            "rgb": rgb,
            "pcd": pcd,
            "curr_gripper": torch.from_numpy(s["curr_gripper"]).float(),
            "target_action": torch.from_numpy(s["target_action"]).float(),
            "instr": instr.float(),
            "crit_boxes": s["crit_boxes"],
            "ctrl_boxes": s["ctrl_boxes"],
            "ctrlbig_boxes": s["ctrlbig_boxes"],
        }


def collate_e16(batch):
    return {
        "rgb": torch.stack([b["rgb"] for b in batch], dim=0),
        "pcd": torch.stack([b["pcd"] for b in batch], dim=0),
        "curr_gripper": torch.stack([b["curr_gripper"] for b in batch], dim=0),
        "target_action": torch.stack([b["target_action"] for b in batch], dim=0),
        "instr": torch.stack([b["instr"] for b in batch], dim=0),
        "crit_boxes": [b["crit_boxes"] for b in batch],
        "ctrl_boxes": [b["ctrl_boxes"] for b in batch],
        "ctrlbig_boxes": [b["ctrlbig_boxes"] for b in batch],
    }


def _atomic_save(obj, path: str) -> None:
    """Atomically save a checkpoint to avoid corruption on mid-write Colab disconnect (P1-2)."""
    tmp_path = f"{path}.tmp"
    torch.save(obj, tmp_path)
    os.replace(tmp_path, path)


def build_optimizer(model, lr: float, wd: float = 5e-4):
    no_decay = ("bias", "LayerNorm.weight", "LayerNorm.bias")
    groups = [
        {"params": [], "weight_decay": 0.0, "lr": lr},
        {"params": [], "weight_decay": wd, "lr": lr},
    ]
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if any(nd in name for nd in no_decay):
            groups[0]["params"].append(p)
        else:
            groups[1]["params"].append(p)
    return optim.AdamW(groups)


@torch.no_grad()
def evaluate_val_loss(model, val_loader, cond: str, crit_cap: float, bypass_fps: bool, device: str, seed: int = 0, repeats: int = 4):
    model.eval()
    losses = []
    crit_kept_all, crit_post_all = [], []
    rng_state = torch.random.get_rng_state()
    cuda_state = torch.cuda.get_rng_state(device) if torch.cuda.is_available() else None
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    for r in range(repeats):
        for i, batch in enumerate(val_loader):
            B = batch["rgb"].shape[0]
            token_budget.STATE.update(
                cond=cond,
                crit=batch["crit_boxes"],
                ctrl=batch["ctrl_boxes"],
                ctrlbig=batch["ctrlbig_boxes"],
                crit_cap=crit_cap,
                bypass_fps=bypass_fps,
                seed=10000 * (r + 1) + i,
            )
            traj_mask = torch.zeros((B, 1), dtype=torch.bool, device=device)
            loss = model(
                batch["target_action"].to(device, non_blocking=True),
                traj_mask,
                batch["rgb"].to(device, non_blocking=True),
                batch["pcd"].to(device, non_blocking=True),
                batch["instr"].to(device, non_blocking=True),
                batch["curr_gripper"].to(device, non_blocking=True),
                run_inference=False,
            )
            losses.append(float(loss.item()))
            crit_kept_all.append(token_budget.STATE["log"].get("n_crit_kept", 0))
            crit_post_all.append(token_budget.STATE["log"].get("n_crit_post_fps", 0))

    torch.random.set_rng_state(rng_state)
    if cuda_state is not None:
        torch.cuda.set_rng_state(cuda_state, device)
    model.train()
    model.encoder.backbone.eval()
    return float(np.mean(losses)), float(np.mean(crit_kept_all)), float(np.mean(crit_post_all))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond", required=True, help="dense | uniform_1024 | lod_1024 | lodctrl_1024 | lodctrlbig_1024")
    ap.add_argument("--data-dir", required=True, help="dir containing train/, val/, instructions_insert_onto_square_peg.pkl")
    ap.add_argument("--init-ckpt", required=True, help="path to official diffuser_actor_peract.pth")
    ap.add_argument("--out-dir", required=True, help="output dir (e.g. Google Drive folder)")
    ap.add_argument("--bounds-file", default=os.path.join(DDA_DIR, "tasks", "18_peract_tasks_location_bounds.json"))
    ap.add_argument("--task", default="insert_onto_square_peg")
    ap.add_argument("--quaternion-format", default="wxyz")
    ap.add_argument("--fps-factor", type=int, default=5)
    ap.add_argument("--bypass-fps", action="store_true")
    ap.add_argument("--crit-cap", type=float, default=0.5)
    ap.add_argument("--train-iters", type=int, default=12000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--wd", type=float, default=5e-4)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--image-rescale", default="0.75,1.25")
    ap.add_argument("--val-freq", type=int, default=1000)
    ap.add_argument("--save-freq", type=int, default=2000)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--bf16", action="store_true", help="enable bfloat16 autocast on H100 (FPS stays float64)")
    args = ap.parse_args()

    assert args.quaternion_format == "wxyz", "Official diffuser_actor_peract.pth MUST be fine-tuned with wxyz!"
    os.makedirs(args.out_dir, exist_ok=True)

    # P1-2: Validate --resume checkpoint condition BEFORE touching train_args.json or model state
    last_ckpt = os.path.join(args.out_dir, "last.pth")
    resume_state = None
    if args.resume and os.path.exists(last_ckpt):
        resume_state = torch.load(last_ckpt, map_location="cpu")
        ckpt_cond = resume_state.get("cond")
        assert ckpt_cond == args.cond, (
            f"--resume cond mismatch in {last_ckpt}: checkpoint has cond={ckpt_cond!r}, "
            f"CLI requested cond={args.cond!r}. Use a clean --out-dir per condition!"
        )

    args_payload = dict(vars(args))
    args_payload["eval_protocol"] = {
        "primary_ckpt": f"step_{args.train_iters:05d}.pth",
        "supplementary_ckpt": "best.pth",
        "rule": (
            "Primary 75-ep comparison evaluates the equal-budget endpoint checkpoint "
            f"(step_{args.train_iters:05d}.pth) to avoid diffusion-loss vs closed-loop selection bias; "
            "best.pth (lowest val_loss) is logged as supplementary diagnostic."
        ),
    }
    args_tmp = os.path.join(args.out_dir, "train_args.json.tmp")
    with open(args_tmp, "w") as f:
        json.dump(args_payload, f, indent=2)
    os.replace(args_tmp, os.path.join(args.out_dir, "train_args.json"))

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    device = "cuda" if torch.cuda.is_available() else "cpu"
    instr_path = os.path.join(args.data_dir, f"instructions_{args.task}.pkl")
    with open(instr_path, "rb") as f:
        instructions = pickle.load(f)

    scales = tuple(float(x) for x in args.image_rescale.split(","))
    train_ds = E16KeyframeDataset(
        os.path.join(args.data_dir, "train"), instructions, task=args.task, training=True, image_rescale=scales
    )
    val_ds = E16KeyframeDataset(
        os.path.join(args.data_dir, "val"), instructions, task=args.task, training=False, image_rescale=(1.0, 1.0)
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
        collate_fn=collate_e16,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=min(16, len(val_ds)),
        shuffle=False,
        num_workers=0,
        pin_memory=True,
        drop_last=False,
        collate_fn=collate_e16,
    )

    bounds = get_gripper_loc_bounds(args.bounds_file, task=None, buffer=0.04)
    model = DiffuserActor(
        backbone="clip",
        image_size=(256, 256),
        embedding_dim=120,
        num_vis_ins_attn_layers=2,
        use_instruction=True,
        fps_subsampling_factor=args.fps_factor,
        gripper_loc_bounds=bounds,
        rotation_parametrization="6D",
        quaternion_format=args.quaternion_format,
        diffusion_timesteps=100,
        nhist=3,
        relative=False,
        lang_enhanced=False,
    )
    print(f"[MODEL] Trainable params: {count_parameters(model):,}", flush=True)

    # Load pretrained weights strictly
    init_sd_raw = torch.load(args.init_ckpt, map_location="cpu")["weight"]
    init_sd = {k[7:] if k.startswith("module.") else k: v for k, v in init_sd_raw.items()}
    missing, unexpected = model.load_state_dict(init_sd, strict=True)
    assert not missing and not unexpected, (missing, unexpected)
    del init_sd_raw, init_sd

    model.to(device)
    token_budget.install(model)
    optimizer = build_optimizer(model, lr=args.lr, wd=args.wd)

    start_step = 0
    best_val = float("inf")
    if resume_state is not None:
        model.load_state_dict(resume_state["weight"], strict=True)
        if "optimizer" in resume_state:
            optimizer.load_state_dict(resume_state["optimizer"])
        start_step = int(resume_state.get("iter", 0))
        best_val = float(resume_state.get("best_val", float("inf")))
        print(f"[RESUME] Resumed from {last_ckpt} at step {start_step} (cond={args.cond}, best_val={best_val:.4f})", flush=True)
        del resume_state

    log_path = os.path.join(args.out_dir, "train_log.jsonl")
    log_f = open(log_path, "a")

    # Initial val check before fine-tuning (P1-1: record step=0 in train_log.jsonl & initialize best_val)
    if start_step == 0:
        vloss, ck, cp = evaluate_val_loss(model, val_loader, args.cond, args.crit_cap, args.bypass_fps, device)
        print(f"[VAL step=0] cond={args.cond} val_loss={vloss:.4f} crit_kept={ck:.1f} crit_post_fps={cp:.1f}", flush=True)
        log_f.write(json.dumps({"step": 0, "val_loss": vloss, "crit_kept": ck, "crit_post_fps": cp}) + "\n")
        log_f.flush()
        best_val = vloss
        _atomic_save(
            {"weight": model.state_dict(), "iter": 0, "best_val": best_val, "cond": args.cond},
            os.path.join(args.out_dir, "best.pth"),
        )

    model.train()
    model.encoder.backbone.eval()
    data_iter = iter(train_loader)
    t_window = time.time()
    loss_accum = []

    for step in range(start_step + 1, args.train_iters + 1):
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(train_loader)
            batch = next(data_iter)

        B = batch["rgb"].shape[0]
        token_budget.STATE.update(
            cond=args.cond,
            crit=batch["crit_boxes"],
            ctrl=batch["ctrl_boxes"],
            ctrlbig=batch["ctrlbig_boxes"],
            crit_cap=args.crit_cap,
            bypass_fps=args.bypass_fps,
            seed=args.seed * 1_000_000 + step,
        )

        optimizer.zero_grad(set_to_none=True)
        traj_mask = torch.zeros((B, 1), dtype=torch.bool, device=device)
        with torch.amp.autocast("cuda", enabled=args.bf16, dtype=torch.bfloat16):
            loss = model(
                batch["target_action"].to(device, non_blocking=True),
                traj_mask,
                batch["rgb"].to(device, non_blocking=True),
                batch["pcd"].to(device, non_blocking=True),
                batch["instr"].to(device, non_blocking=True),
                batch["curr_gripper"].to(device, non_blocking=True),
                run_inference=False,
            )
        loss.backward()
        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()
        loss_accum.append(float(loss.item()))

        if step % 100 == 0 or step == args.train_iters:
            dt = time.time() - t_window
            its = len(loss_accum) / max(dt, 1e-6)
            mean_l = float(np.mean(loss_accum))
            info = token_budget.STATE["log"]
            print(
                f"[TRAIN step={step:05d}/{args.train_iters}] cond={args.cond} "
                f"loss={mean_l:.4f} it/s={its:.2f} crit={info.get('n_crit_kept','-')}/{info.get('n_crit_raw','-')} "
                f"fg={info.get('n_fg_kept','-')} "
                f"postfps={info.get('n_crit_post_fps','-')}/{info.get('n_post_fps','-')}",
                flush=True,
            )
            log_f.write(json.dumps({"step": step, "train_loss": mean_l, "it_per_s": round(its, 3)}) + "\n")
            log_f.flush()
            loss_accum = []
            t_window = time.time()

        if step % args.val_freq == 0 or step == args.train_iters:
            vloss, ck, cp = evaluate_val_loss(model, val_loader, args.cond, args.crit_cap, args.bypass_fps, device)
            print(
                f"[VAL step={step:05d}] cond={args.cond} val_loss={vloss:.4f} "
                f"crit_kept={ck:.1f} crit_post_fps={cp:.1f}",
                flush=True,
            )
            log_f.write(json.dumps({"step": step, "val_loss": vloss, "crit_kept": ck, "crit_post_fps": cp}) + "\n")
            log_f.flush()
            if vloss < best_val:
                best_val = vloss
                _atomic_save(
                    {"weight": model.state_dict(), "iter": step, "best_val": best_val, "cond": args.cond},
                    os.path.join(args.out_dir, "best.pth"),
                )

        if step % args.save_freq == 0 or step == args.train_iters:
            ckpt_obj = {
                "weight": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "iter": step,
                "best_val": best_val,
                "cond": args.cond,
            }
            _atomic_save(ckpt_obj, last_ckpt)
            _atomic_save(
                {"weight": model.state_dict(), "iter": step, "best_val": best_val, "cond": args.cond},
                os.path.join(args.out_dir, f"step_{step:05d}.pth"),
            )
            print(f"[SAVE] Saved checkpoint at step {step} -> {args.out_dir}", flush=True)

    log_f.close()
    print("[DONE] Fine-tuning complete.", flush=True)


if __name__ == "__main__":
    main()
