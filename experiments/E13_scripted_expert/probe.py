"""E13 one-off probe: env construction without cameras, init-state geometry, controller limits."""
import sys
import numpy as np
import torch
PROJ = "/mnt/d/scripts/771 project"
sys.path.insert(0, f"{PROJ}/src")
from robosuite import load_controller_config
from mimicgen.envs.robosuite.threading import Threading_D1
from lodsampling.entry_plane import threading_state

cc = load_controller_config(default_controller="OSC_POSE")
print(cc)
env = Threading_D1(robots="Panda", gripper_types="PandaGripper", controller_configs=cc,
                   has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False)
inits = torch.load(f"{PROJ}/third_party/Adapt3R/adapt3r/envs/mimicgen/init_states/threading_d1.init", weights_only=False)
print("n init", len(inits), np.asarray(inits[0]).shape, "hard_reset", env.hard_reset)
env.reset()
env.sim.set_state_from_flattened(inits[0]); env.sim.forward()
for _ in range(5): obs, *_ = env.step(np.zeros(7))
sim = env.sim; m = sim.model
S = threading_state(sim)
for k, v in S.items(): print(k, np.round(v, 4))
gs = m.site_name2id("gripper0_grip_site")
print("grip pos", sim.data.site_xpos[gs], "\ngrip mat\n", sim.data.site_xmat[gs].reshape(3, 3).round(3))
for b in ("gripper0_leftfinger", "gripper0_rightfinger", "gripper0_eef"):
    print(b, sim.data.body_xpos[m.body_name2id(b)].round(4))
print("handle", sim.data.geom_xpos[m.geom_name2id("needle_obj_handle")].round(4))
print("obs keys", list(obs.keys())); print("object-state", obs["object-state"].round(3))
names = [m.geom_id2name(g) for g in range(m.ngeom)]
print([n for n in names if n and ("ring" in n or "needle" in n)][:8], len([n for n in names if n and "ring" in n]))
print("timestep", m.opt.timestep, "control_freq", env.control_freq)
