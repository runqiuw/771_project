"""Re-render selected E14 Step 0 rollouts offscreen (CPU, MUJOCO_GL=glx / llvmpipe) by replaying the saved
actions from the saved post-grasp start state. Nothing is trained or evaluated; the replay is
deterministic (verified: max tip error 0.0 mm against the logged tip).

Per example (policy rollout + expert rollout on the same start state) writes, under
runs/E14_relpose_sensitivity/viz/<seed>/:
  <seed>.mp4        2 rows (policy, expert) x 4 views (context, side, top, head-on), every 2nd step, 10 fps
  <seed>_strip.png  6 frames per run, side / top / head-on, from first approach within 6 cm to the end
Views are placed in the ring frame (a = hole axis, u, v = in-plane axes, approach side sigma): the camera
look-at follows the tip but stays near the ring so the opening is always in frame.
  side     looks along the ring's horizontal in-plane axis: hole axis horizontal, tip approaches from the left
  top      looks straight down: same orientation
  head-on  camera behind the ring looking back along the hole axis: the needle tip comes toward the camera
  context  wide oblique view

Run (WSL, Adapt3R venv):
  MUJOCO_GL=glx LP_NUM_THREADS=2 python render_examples.py [--workers 3] [--seeds 200000 ...]
"""
import argparse
import os
import sys
import time
from multiprocessing import Pool

import cv2
import imageio
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from common import *  # noqa: E402,F401
from examples import EXAMPLES  # noqa: E402
import postgrasp as PG  # noqa: E402

TW, TH = 360, 272
_env = None
_rend = None


def get_env():
    global _env, _rend
    if _env is None:
        import mujoco
        from robosuite import load_controller_config
        from mimicgen.envs.robosuite.threading import Threading_D1
        cc = load_controller_config(default_controller="OSC_POSE")
        _env = Threading_D1(robots="Panda", gripper_types="PandaGripper", controller_configs=cc,
                            has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False,
                            hard_reset=False)
        PG.setup(_env)
        _rend = mujoco.Renderer(_env.sim.model._model, TH, TW)
    return _env, _rend


def cams(z, k, sg):
    """Four free cameras for frame k from the logged ring frame / tip."""
    import mujoco
    c, tip, R = z["center"][k].astype(float), z["tip"][k].astype(float), z["R"][k].astype(float)
    a = R[:, 0] * sg
    az = np.degrees(np.arctan2(-a[0], a[1]))                       # side / top: tip enters from the left
    d = tip - c
    near = c + 0.5 * d * min(1.0, 0.05 / max(np.linalg.norm(d), 1e-6))
    out = []

    def mk(lookat, dist, azim, elev):
        cam = mujoco.MjvCamera()
        cam.lookat[:] = lookat
        cam.distance, cam.azimuth, cam.elevation = dist, azim, elev
        return cam

    mid = c + 0.5 * d * min(1.0, 0.25 / max(np.linalg.norm(d), 1e-6))
    out.append(mk(mid, 0.55, az + 35.0, -22.0))                    # context
    out.append(mk(near, 0.13, az, -3.0))                           # side
    out.append(mk(near, 0.13, az, -89.0))                          # top
    fh = a                                                         # head-on: camera behind the ring, looking toward the approach side
    out.append(mk(near, 0.13, np.degrees(np.arctan2(fh[1], fh[0])), -6.0))
    return out


def label(img, txt, org=(5, 14), col=(255, 255, 255)):
    cv2.putText(img, txt, org, cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(img, txt, org, cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1, cv2.LINE_AA)
    return img


def replay(seed, split, run, shrink=0.0, every=2):
    """Frames dict {k: [4 views]} for frames k = 0, every, ... and the last one."""
    env, rend = get_env()
    st = start_info(split)[seed]
    sg = int(st["side"])
    PG.reset_to(env, seed, st["state"], shrink)
    z = run["z"]
    n = len(z["actions"])
    S = ring_series(z, sg)
    d = env.sim.data._data
    frames = {}
    for k in range(n + 1):
        if k > 0:
            env.step(z["actions"][k - 1])
        if k % every == 0 or k == n:
            views = []
            for ci, cam in enumerate(cams(z, k, sg)):
                rend.update_scene(d, camera=cam)
                img = np.ascontiguousarray(rend.render())
                views.append(img)
            frames[k] = views
    return frames, S


NAMES = ("context", "side", "top", "head-on")


def tile_frame(views, k, S, who, z):
    row = []
    for i, v in enumerate(views):
        v = v.copy()
        label(v, NAMES[i], (5, 14))
        if i == 0:
            kk = min(k, len(S["u"]) - 1)
            label(v, f"{who} step {k}", (5, TH - 22))
            label(v, f"d={S['dist'][kk]:.0f} u={S['u'][kk]:.1f} v={S['v'][kk]:.1f} mm tilt={S['tilt'][kk]:.1f}", (5, TH - 7))
            if kk < len(z["contact"]) and z["contact"][kk]:
                cv2.rectangle(v, (0, 0), (TW - 1, TH - 1), (255, 40, 40), 4)
        row.append(v)
    return np.concatenate(row, 1)


def run_example(ex):
    seed, split, cat, _ = ex
    out_dir = os.path.join(VIZ_RUNS, str(seed))
    os.makedirs(out_dir, exist_ok=True)
    mp4 = os.path.join(out_dir, f"{seed}.mp4")
    t0 = time.time()
    if split == "test":
        pol, exp = load("eval/pol_c3")[seed], load("expert/test_c3")[seed]
    else:
        pol, exp = load("eval/pol_c3_traininits")[seed], load("expert/demo_c3")[seed]
    st_split = "test" if split == "test" else "demo"
    fp, Sp = replay(seed, st_split, pol)
    fe, Se = replay(seed, st_split, exp)
    ks_p, ks_e = sorted(fp), sorted(fe)
    n = max(len(ks_p), len(ks_e))
    w = imageio.get_writer(mp4, fps=10, codec="libx264", pixelformat="yuv420p", macro_block_size=16,
                           ffmpeg_params=["-crf", "26"])
    for j in range(n):
        kp, ke = ks_p[min(j, len(ks_p) - 1)], ks_e[min(j, len(ks_e) - 1)]
        img = np.concatenate([tile_frame(fp[kp], kp, Sp, "policy", pol["z"]),
                              tile_frame(fe[ke], ke, Se, "expert", exp["z"])], 0)
        w.append_data(img)
    w.close()

    # strips: 6 frames from "first within 60 mm of the entry face" to the end
    def strip(fr, S, who, run):
        ks = sorted(fr)
        near = [k for k in ks if abs(S["dist"][min(k, len(S["dist"]) - 1)]) < 60 and k > 0]
        k0 = near[0] if near else ks[len(ks) // 2]
        sel = sorted({min(ks, key=lambda q: abs(q - t)) for t in np.linspace(k0, ks[-1], 6)})
        rows = []
        for vi in (1, 2, 3):
            tiles = []
            for k in sel:
                t = cv2.resize(fr[k][vi], (TW * 2 // 3, TH * 2 // 3), interpolation=cv2.INTER_AREA)
                kk = min(k, len(S["u"]) - 1)
                label(t, f"{who} {NAMES[vi]} t={k}", (3, 12))
                if vi == 1:
                    label(t, f"d={S['dist'][kk]:.0f} u={S['u'][kk]:.0f} v={S['v'][kk]:.0f}", (3, 24), (255, 255, 120))
                if run["z"]["contact"][min(k, len(run["z"]["contact"]) - 1)]:
                    cv2.rectangle(t, (0, 0), (t.shape[1] - 1, t.shape[0] - 1), (255, 40, 40), 3)
                tiles.append(t)
            rows.append(np.concatenate(tiles, 1))
        return np.concatenate(rows, 0)
    imageio.imwrite(os.path.join(out_dir, f"{seed}_strip.png"),
                    np.concatenate([strip(fp, Sp, "policy", pol), np.full((6, TW * 2 // 3 * 6, 3), 255, np.uint8),
                                    strip(fe, Se, "expert", exp)], 0))
    return seed, time.time() - t0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--seeds", type=int, nargs="*")
    a = ap.parse_args()
    todo = [e for e in EXAMPLES if not a.seeds or e[0] in a.seeds]
    t0 = time.time()
    with Pool(a.workers) as p:
        for seed, sec in p.imap_unordered(run_example, todo):
            print(f"rendered {seed} in {sec:.0f}s (total {time.time() - t0:.0f}s)", flush=True)
