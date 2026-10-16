"""Read/write the PRELIM_PLAN 6 point-cloud npz schema."""
from __future__ import annotations

import json

import numpy as np

REQUIRED = ("points", "cam_id", "cam_names", "ee_pos", "part_id", "part_names", "critical", "meta")


def save_cloud(path, *, points, cam_id, cam_names, ee_pos, part_id, part_names,
               critical, meta: dict, rgb=None, **extra):
    d = dict(points=np.asarray(points, np.float32), cam_id=np.asarray(cam_id, np.int8),
             cam_names=np.asarray(cam_names, dtype=str), ee_pos=np.asarray(ee_pos, np.float32),
             part_id=np.asarray(part_id, np.int16), part_names=np.asarray(part_names, dtype=str),
             critical=np.asarray(critical, bool), meta=np.asarray(json.dumps(meta)))
    if rgb is not None:
        d["rgb"] = np.asarray(rgb, np.uint8)
    d.update(extra)
    np.savez_compressed(path, **d)


def load_cloud(path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    missing = [k for k in REQUIRED if k not in d]
    if missing:
        raise KeyError(f"{path}: missing keys {missing}")
    d["meta"] = json.loads(str(d["meta"]))
    d["seg_mask"] = d["part_id"] >= 2          # task objects
    d["self_mask"] = d["part_id"] == 1         # robot / gripper
    return d
