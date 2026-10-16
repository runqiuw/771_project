"""SwinDRNet (DREDS, ECCV 2022) on RGB + raw stereo depth.

Preprocessing follows third_party/DREDS/SwinDRNet (test path):
  datasets/datasets.py:129-134  augs_test = iaa.Resize(224x224, interpolation='nearest') on RGB and depth
  datasets/datasets.py:309      depth <= 0 -> 0 (metres, no other normalisation)
  datasets/datasets.py:350-351  ToTensor(rgb uint8 -> [0,1]); ToTensor(depth)
  trainer.py:357                pred_ds, ... = model(rgbs, sim_ds)
  inference.py:121, trainer.py:57  SwinDRNet(config, img_size=224, num_classes=9),
                                load_state_dict(torch.load(model.pth)['model_state_dict'])
Modes:
  full  official protocol: whole 1280x720 frame squeezed to 224x224, output resized back
        (nearest). DREDS sim frames are 640x360 and the real STD set 1280x720 (trainer.py:79-85),
        so this is how the authors run it on D415 data.
  tile  extra: 224x224 crops at native resolution (no downscaling), 6x4 overlapping tiles
        covering the frame, overlaps averaged. Tests whether the 5.7x squeeze is what kills thin
        structures; objects then look ~2.9x wider than in training (domain shift in scale).
"""
import argparse
import os
import sys
from types import SimpleNamespace

import cv2
import numpy as np
import torch

import common

DR = os.path.join(common.PROJ, "third_party", "DREDS", "SwinDRNet")


def build():
    sys.path.insert(0, DR)
    from networks.SwinDRNet import SwinDRNet
    from config import get_config
    args = SimpleNamespace(cfg=os.path.join(DR, "configs", "swin_tiny_patch4_window7_224_lite.yaml"),
                           opts=None, batch_size=1, zip=True, cache_mode="part", resume=None,
                           accumulation_steps=None, use_checkpoint=False, amp_opt_level="O1", tag=None,
                           eval=False, throughput=False)
    config = get_config(args)
    net = SwinDRNet(config, img_size=224, num_classes=9).cuda()
    sd = torch.load(os.path.join(DR, "models", "model.pth"), map_location="cpu", weights_only=False)
    msg = net.load_state_dict(sd["model_state_dict"])
    print("load:", msg, flush=True)
    return net.eval()


def run_net(net, rgb, depth):
    """rgb: N,224,224,3 uint8; depth: N,224,224 float (m). Returns N,224,224."""
    r = torch.from_numpy(rgb).cuda().float().permute(0, 3, 1, 2) / 255.0
    d = torch.from_numpy(depth).cuda().float()[:, None]
    with torch.no_grad():
        pred = net(r, d)[0]
    return pred[:, 0].cpu().numpy()


def main(a):
    net = build()
    method = f"swindr_{a.mode}"
    for name in common.frames(a.filter):
        if common.done(method, name) and not a.overwrite:
            continue
        rec = common.load(name)
        rgb, raw = rec["rgb"], np.where(rec["stereo"] > 0, rec["stereo"], 0).astype(np.float32)
        H, W = raw.shape
        torch.cuda.synchronize()
        with common.Timer() as t:
            if a.mode == "full":
                r = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_NEAREST)[None]
                d = cv2.resize(raw, (224, 224), interpolation=cv2.INTER_NEAREST)[None]
                out = run_net(net, r, d)[0]
                out = cv2.resize(out, (W, H), interpolation=cv2.INTER_NEAREST)
            else:
                xs = np.linspace(0, W - 224, 6).round().astype(int)
                ys = np.linspace(0, H - 224, 4).round().astype(int)
                boxes = [(y, x) for y in ys for x in xs]
                r = np.stack([rgb[y:y + 224, x:x + 224] for y, x in boxes])
                d = np.stack([raw[y:y + 224, x:x + 224] for y, x in boxes])
                preds = run_net(net, r, d)
                acc = np.zeros((H, W), np.float64)
                cnt = np.zeros((H, W), np.float64)
                for (y, x), p in zip(boxes, preds):
                    acc[y:y + 224, x:x + 224] += p
                    cnt[y:y + 224, x:x + 224] += 1
                out = (acc / np.maximum(cnt, 1)).astype(np.float32)
            torch.cuda.synchronize()
        common.save_pred(method, name, out, t.s)
        print(f"{method} {name} {t.s:.3f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="full", choices=["full", "tile"])
    ap.add_argument("--filter", default="")
    ap.add_argument("--overwrite", action="store_true")
    main(ap.parse_args())
