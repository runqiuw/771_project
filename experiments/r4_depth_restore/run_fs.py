"""FoundationStereo on the rendered IR pairs (left/right IR, uint8 grey -> 3 channels).

Mirrors third_party/FoundationStereo/scripts/run_demo.py: cfg.yaml next to the checkpoint,
cv2.resize by --scale, InputPadder(divis_by=32), autocast, forward(test_mode=True),
remove_invisible (u - disp < 0 -> invalid), depth = fx*scale*B/disp. The low-res depth is
upsampled back to 1280x720 with nearest neighbour for evaluation.

Utils.py of the repo imports open3d/pandas/trimesh (no py3.13 wheels needed here); only two
helpers from it are used by core/extractor.py, so a stub module with verbatim copies of
those two functions is injected instead of editing the third-party code.
"""
import argparse
import os
import sys
import types

import numpy as np
import torch
import cv2

import common

FS = os.path.join(common.PROJ, "third_party", "FoundationStereo")


def _stub_utils():
    m = types.ModuleType("Utils")

    def freeze_model(model):  # Utils.py:79
        model = model.eval()
        for p in model.parameters():
            p.requires_grad = False
        for p in model.buffers():
            p.requires_grad = False
        return model

    def get_resize_keep_aspect_ratio(H, W, divider=16, max_H=1232, max_W=1232):  # Utils.py:89
        assert max_H % divider == 0
        assert max_W % divider == 0

        def round_by_divider(x):
            return int(np.ceil(x / divider) * divider)
        H_resize = round_by_divider(H)
        W_resize = round_by_divider(W)
        if H_resize > max_H or W_resize > max_W:
            if H_resize > W_resize:
                W_resize = round_by_divider(W_resize * max_H / H_resize)
                H_resize = max_H
            else:
                H_resize = round_by_divider(H_resize * max_W / W_resize)
                W_resize = max_W
        return int(H_resize), int(W_resize)

    m.freeze_model = freeze_model
    m.get_resize_keep_aspect_ratio = get_resize_keep_aspect_ratio
    sys.modules["Utils"] = m


def main(a):
    _stub_utils()
    sys.path.insert(0, FS)
    from omegaconf import OmegaConf
    from core.utils.utils import InputPadder
    from core.foundation_stereo import FoundationStereo

    ckpt_path = os.path.join(FS, "pretrained_models", a.ckpt, "model_best_bp2.pth")
    cfg = OmegaConf.load(os.path.join(os.path.dirname(ckpt_path), "cfg.yaml"))
    if "vit_size" not in cfg:
        cfg["vit_size"] = "vitl"
    cfg["valid_iters"] = a.iters
    model = FoundationStereo(cfg)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])
    model.cuda().eval()
    torch.autograd.set_grad_enabled(False)
    print("loaded", ckpt_path, "vit", cfg["vit_size"], flush=True)

    method = a.name or f"fs_{a.ckpt}_s{a.scale}"
    torch.cuda.reset_peak_memory_stats()
    for name in common.frames(a.filter):
        if common.done(method, name) and not a.overwrite:
            continue
        rec = common.load(name)
        K = np.asarray(rec["meta"]["K"])
        B = rec["meta"]["baseline"]
        H0, W0 = rec["ir_l"].shape
        imgs = []
        for ir in (rec["ir_l"], rec["ir_r"]):
            im = np.repeat(ir[..., None], 3, -1)
            im = cv2.resize(im, fx=a.scale, fy=a.scale, dsize=None)
            imgs.append(torch.as_tensor(im).cuda().float()[None].permute(0, 3, 1, 2))
        H, W = imgs[0].shape[-2:]
        torch.cuda.synchronize()
        with common.Timer() as t:
            padder = InputPadder(imgs[0].shape, divis_by=32, force_square=False)
            i0, i1 = padder.pad(*imgs)
            with torch.amp.autocast("cuda", enabled=True):
                if a.hiera:
                    disp = model.run_hierachical(i0, i1, iters=a.iters, test_mode=True, small_ratio=0.5)
                else:
                    disp = model.forward(i0, i1, iters=a.iters, test_mode=True)
            disp = padder.unpad(disp.float()).cpu().numpy().reshape(H, W)
            torch.cuda.synchronize()
        xx = np.arange(W)[None, :].repeat(H, 0)
        disp[xx - disp < 0] = np.inf  # remove_invisible, as run_demo.py
        with np.errstate(divide="ignore"):
            depth = K[0, 0] * a.scale * B / disp
        depth[~np.isfinite(depth) | (depth <= 0)] = 0
        depth = cv2.resize(depth.astype(np.float32), (W0, H0), interpolation=cv2.INTER_NEAREST)
        common.save_pred(method, name, depth, t.s)
        del i0, i1, imgs
        torch.cuda.empty_cache()  # without this ViT-L full-res spills into shared memory after frame 1
        print(f"{method} {name} {t.s:.2f}s peak={torch.cuda.max_memory_allocated()/2**30:.2f}GB", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="11-33-40")
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--iters", type=int, default=32)
    ap.add_argument("--hiera", type=int, default=0)
    ap.add_argument("--filter", default="")
    ap.add_argument("--name", default="")
    ap.add_argument("--overwrite", action="store_true")
    main(ap.parse_args())
