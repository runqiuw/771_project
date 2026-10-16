"""Camera Depth Model (CDM, ByteDance Seed 2025) on RGB + raw stereo depth.

Follows third_party/manip-as-in-sim-suite/cdm/infer.py:
  infer.py:226-243   RGBDDepth(vitl, features=256, out_channels=[256,512,1024,1024]); checkpoint
                     dict 'model' -> strip 'module.' (k[7:]); load_state_dict(strict=False)
  infer.py:266       rgb = cv2.imread(...)[:, :, ::-1]  (RGB order), then dpt.py:306 applies
                     cv2.COLOR_BGR2RGB again, so the network actually receives BGR. We pass the
                     RGB array exactly like infer.py does, to reproduce the released behaviour.
  infer.py:281-282   model input is inverse depth (0 where raw depth invalid)
  dpt.py:290-298     resize keep-aspect, lower_bound=input_size, multiple of 14, cubic for RGB
  dpt.py:284         output upsampled to input size with nearest
  infer.py:393       prediction is inverse depth -> depth = 1 / pred
Camera choice: D415 scenes use the D435 checkpoint (no D415 CDM is released; both are
active-stereo RealSense with projector, 50 vs 55 mm baseline); D405 scenes use the D405 one.
"""
import argparse
import os
import sys

import numpy as np
import torch

import common

CDM = os.path.join(common.PROJ, "third_party", "manip-as-in-sim-suite", "cdm")
CFG = dict(encoder="vitl", features=256, out_channels=[256, 512, 1024, 1024])


def build(cam):
    sys.path.insert(0, CDM)
    from rgbddepth.dpt import RGBDDepth
    model = RGBDDepth(**CFG)
    ck = torch.load(os.path.join(CDM, "weights", cam, f"cdm_{cam}.ckpt"), map_location="cpu", weights_only=False)
    if "model" in ck:
        states = {k[7:]: v for k, v in ck["model"].items()}
    elif "state_dict" in ck:
        states = {k[9:]: v for k, v in ck["state_dict"].items()}
    else:
        states = ck
    msg = model.load_state_dict(states, strict=False)
    print(cam, "missing:", len(msg.missing_keys), msg.missing_keys[:5], "unexpected:", len(msg.unexpected_keys),
          msg.unexpected_keys[:5], flush=True)
    del ck
    return model.cuda().eval()


def main(a):
    method = f"cdm_s{a.input_size}" + ("" if a.prompt == "raw" else f"_{a.prompt}prompt") + ("_truergb" if a.true_rgb else "")
    models = {}
    for name in common.frames(a.filter):
        if common.done(method, name) and not a.overwrite:
            continue
        rec = common.load(name)
        cam = "d405" if rec["meta"]["config"].startswith("D405") else "d435"
        if cam not in models:
            models.clear()
            torch.cuda.empty_cache()
            models[cam] = build(cam)
        src = rec["stereo"] if a.prompt == "raw" else rec["ideal"]  # diagnostic: perfect prompt
        raw = np.where(src > 0, src, 0).astype(np.float32)
        simi = np.zeros_like(raw)
        simi[raw > 0] = 1.0 / raw[raw > 0]
        torch.cuda.synchronize()
        with common.Timer() as t:
            with torch.no_grad(), torch.amp.autocast("cuda", enabled=bool(a.fp16)):
                pred = models[cam].infer_image(rec["rgb"][..., ::-1].copy() if a.true_rgb else rec["rgb"], simi, input_size=a.input_size)
            torch.cuda.synchronize()
        pred = pred.astype(np.float32)
        depth = np.zeros_like(pred)
        depth[pred > 0] = 1.0 / pred[pred > 0]
        common.save_pred(method, name, depth, t.s)
        print(f"{method} {name} {t.s:.2f}s peak={torch.cuda.max_memory_allocated()/2**30:.2f}GB", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_size", type=int, default=518)
    ap.add_argument("--prompt", default="raw", choices=["raw", "ideal"])
    ap.add_argument("--true_rgb", type=int, default=0, help="1: undo the double BGR/RGB swap of infer.py")
    ap.add_argument("--fp16", type=int, default=0)
    ap.add_argument("--filter", default="")
    ap.add_argument("--overwrite", action="store_true")
    main(ap.parse_args())
