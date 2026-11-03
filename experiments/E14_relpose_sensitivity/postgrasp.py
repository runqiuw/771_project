"""E14 Step 0: post-grasp start states for Threading D1, episode reset from them, and the per-step
log shared by the expert demos and the policy rollouts.

Post-grasp state for seed s (build_state):
  1. np.random.seed(s); env.reset() -> a fresh D1 placement (needle and tripod drawn from D1's own
     bounds, mimicgen threading.py:513-537; ring pose: x 25 cm, y 10 cm, yaw 30-150 deg).
  2. 5 zero-action steps, then E13's expert (pre, descend, close, lift) until it leaves `lift`:
     grip site at ring height + 6 cm with the needle in a handle pinch. This is the post-grasp point.
  3. In-hand perturbation, drawn from np.random.default_rng(s) (IN_HAND): the needle body is moved in
     the grip-site frame along the needle axis (dy) and vertically (dz) and pitched about the pinch
     axis (theta, about the grip-site origin). These three keep the handle faces in the pad planes,
     so the pinch stays a valid contact (pads 16 mm on a 40 mm handle cube). Rejected if the needle
     then touches anything but the fingers.
  4. 10 settle steps (arm still, gripper closed); rejected if the grasp is lost. The flattened sim
     state after the settle is the saved start state, with the realized needle-in-grip pose.

Episode reset from a saved state (reset_to): np.random.seed(s); env.reset(); set the state; set
the gripper's internal command to closed (robosuite keeps it outside the sim state); apply the ring
shrink; 5 steps with zero arm action and the gripper closed (MimicGenWrapper uses 5 zero steps;
a zero gripper action would keep the command, closed is used to be explicit).
"""
import os
import sys

import numpy as np
from scipy.spatial.transform import Rotation as Rot

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(os.path.dirname(HERE))
E13 = os.path.join(PROJ, "experiments", "E13_scripted_expert")
for p in (os.path.join(PROJ, "src"), os.path.join(PROJ, "third_party", "Adapt3R"), E13):
    if p not in sys.path:
        sys.path.insert(0, p)
from expert import Expert, RingShrink  # noqa: E402
from run import make_env, through_now, PHASES  # noqa: E402
from lodsampling.entry_plane import THREADING, threading_state  # noqa: E402

RUNS = os.path.join(PROJ, "runs", "E14_relpose_sensitivity")
# uniform half-ranges of the in-hand perturbation (grip-site frame: y = needle axis, z = vertical,
# x = pinch axis). E13 expert slip after lift p50 1.9 / p90 3.9 mm; demos 8.8 mm, tilt p50 6 deg.
IN_HAND = dict(dy=0.006, dz=0.004, theta_deg=5.0)
# disjoint seed blocks: demo inits, policy-test inits, Step 2 estimator episodes (reserved)
SEEDS = dict(demo=100000, test=200000, estim=300000)
CLOSED = np.array([-1.0, 1.0])            # PandaGripper.current_action when fully closed
ZERO_CLOSED = np.r_[np.zeros(6), 1.0]


def setup(env):
    env._shrink = RingShrink(env.sim)
    m = env.sim.model
    env._needle = {m.geom_name2id(n) for n in ("needle_obj_needle", "needle_obj_handle")}
    env._ring = {g for g in env._shrink.ids if not m.geom_id2name(g).endswith("_vis")}
    env._fingers = {g for g in range(m.ngeom) if (m.geom_id2name(g) or "").startswith("gripper0_")}
    env._gs = m.site_name2id("gripper0_grip_site")
    j = m.joint_name2id("needle_obj_joint0")
    env._nq = m.jnt_qposadr[j]
    env._nv = m.jnt_dofadr[j]
    env._nb = m.body_name2id("needle_obj_root") if "needle_obj_root" in m.body_names else m.jnt_bodyid[j]
    return env


def new_env():
    return setup(make_env())


def grip_frame(env):
    d = env.sim.data
    return d.site_xpos[env._gs].copy(), d.site_xmat[env._gs].reshape(3, 3).copy()


def needle_in_grip(env):
    """Needle body pose in the grip-site frame: position (3,), rotation vector (3,)."""
    pg, Rg = grip_frame(env)
    d = env.sim.data
    p = d.body_xpos[env._nb]
    Rb = d.body_xmat[env._nb].reshape(3, 3)
    return Rg.T @ (p - pg), Rot.from_matrix(Rg.T @ Rb).as_rotvec()


def needle_contacts(env, allowed):
    d = env.sim.data
    for j in range(d.ncon):
        g1, g2 = d.contact[j].geom1, d.contact[j].geom2
        if g1 in env._needle and g2 not in env._needle and g2 not in allowed:
            return True
        if g2 in env._needle and g1 not in env._needle and g1 not in allowed:
            return True
    return False


def perturb_in_hand(env, dy, dz, theta):
    """Move the needle body by (0, dy, dz) and rotate it by theta about the pinch (x) axis, both in
    the grip-site frame; zero its velocity."""
    pg, Rg = grip_frame(env)
    d = env.sim.data
    q = d.qpos
    p = q[env._nq:env._nq + 3].copy()
    Rb = Rot.from_quat(np.r_[q[env._nq + 4:env._nq + 7], q[env._nq + 3]]).as_matrix()   # wxyz
    Rx = Rot.from_rotvec([theta, 0, 0]).as_matrix()
    p_new = pg + Rg @ (Rx @ (Rg.T @ (p - pg)) + np.array([0.0, dy, dz]))
    R_new = Rg @ Rx @ Rg.T @ Rb
    xyzw = Rot.from_matrix(R_new).as_quat()
    q[env._nq:env._nq + 3] = p_new
    q[env._nq + 3:env._nq + 7] = np.r_[xyzw[3], xyzw[:3]]
    d.qvel[env._nv:env._nv + 6] = 0
    env.sim.forward()


def build_state(env, seed, max_steps=250):
    """Returns a dict (ok, reason, state, realized in-hand pose, ...) for one seed."""
    np.random.seed(seed)
    env.reset()
    env._shrink.apply(env.sim, 0.0)
    for _ in range(5):
        env.step(np.zeros(7))
    ex = Expert(env)
    step = 0
    for step in range(1, max_steps + 1):
        env.step(ex.act(step))
        if ex.phase == "stage":
            break
    out = dict(seed=seed, ok=False, reason="", lift_steps=step)
    if ex.phase != "stage":
        out["reason"] = "no_lift"
        return out
    if not env._check_grasp(gripper=env.robots[0].gripper, object_geoms=env.needle):
        out["reason"] = "no_grasp_after_lift"
        return out
    pos0, rv0 = needle_in_grip(env)
    rng = np.random.default_rng(seed)
    dy, dz = rng.uniform(-1, 1, 2) * [IN_HAND["dy"], IN_HAND["dz"]]
    theta = np.radians(rng.uniform(-1, 1) * IN_HAND["theta_deg"])
    perturb_in_hand(env, dy, dz, theta)
    if needle_contacts(env, env._fingers):
        out["reason"] = "perturb_collision"
        return out
    env.robots[0].gripper.current_action = CLOSED.copy()
    for _ in range(10):
        env.step(ZERO_CLOSED)
    if not env._check_grasp(gripper=env.robots[0].gripper, object_geoms=env.needle):
        out["reason"] = "grasp_lost_in_settle"
        return out
    pos1, rv1 = needle_in_grip(env)
    S = threading_state(env.sim)
    out.update(ok=True, state=env.sim.get_state().flatten().copy(), dy=dy, dz=dz, theta=theta,
               pos_pre=pos0, rv_pre=rv0, pos_post=pos1, rv_post=rv1, side=Expert(env).choose_side(S),
               tip=S["tip"], center=S["center"], ring_R=S["R"], grip_pos=grip_frame(env)[0])
    return out


def reset_to(env, seed, state, shrink):
    np.random.seed(seed)
    env.reset()
    env.sim.set_state_from_flattened(state)
    env.sim.forward()
    env.robots[0].gripper.current_action = CLOSED.copy()
    env._shrink.apply(env.sim, shrink)
    raw = None
    for _ in range(5):
        raw, _, _, _ = env.step(ZERO_CLOSED)
    return raw


def expert_from_state(env):
    """E13 expert resumed at its `stage` phase (needle already in hand)."""
    ex = Expert(env)
    ex.side = ex.choose_side(threading_state(env.sim))
    ex.phase, ex.grip = "stage", 1.0
    return ex


class Log:
    """Per-step state log, E13 run.py's fields (tip, axis, side, center, R, part_center, grip_pos,
    grip_mat, finger opening, needle-ring contact, grasp, lax, strict through)."""
    KEYS = ("tip", "axis", "side", "center", "R", "part_center")

    def __init__(self, env, shrink):
        self.env, self.hole_half = env, THREADING["hole_half"] - shrink
        m = env.sim.model
        self.fj = [m.jnt_qposadr[m.joint_name2id(n)] for n in m.joint_names
                   if n.startswith("gripper0_finger_joint")]
        self.rec = {k: [] for k in self.KEYS + ("grip_pos", "grip_mat", "open", "contact", "grasp", "lax", "through")}

    def __call__(self):
        env, rec = self.env, self.rec
        S = threading_state(env.sim)
        for k in self.KEYS:
            rec[k].append(S[k])
        d = env.sim.data
        rec["grip_pos"].append(d.site_xpos[env._gs].copy())
        rec["grip_mat"].append(d.site_xmat[env._gs].reshape(3, 3).copy())
        rec["open"].append(sum(abs(d.qpos[q]) for q in self.fj))
        c = any((d.contact[j].geom1 in env._needle and d.contact[j].geom2 in env._ring) or
                (d.contact[j].geom2 in env._needle and d.contact[j].geom1 in env._ring) for j in range(d.ncon))
        rec["contact"].append(c)
        rec["grasp"].append(bool(env._check_grasp(gripper=env.robots[0].gripper, object_geoms=env.needle)))
        rec["lax"].append(bool(env._check_success()))
        th = through_now(S, self.hole_half, THREADING["face"])
        rec["through"].append(th)
        return th

    def arrays(self):
        return {k: np.asarray(v, bool if k in ("contact", "grasp", "lax", "through") else np.float32)
                for k, v in self.rec.items()}


def lowdim_obs(env, raw):
    """Training-format low-dim obs from a robosuite observation dict (keys as the processed hdf5)."""
    from adapt3r.utils.geometry import posRotMat2Mat, quat2mat
    eef = env.sim.data.body("gripper0_eef")
    hand_mat = posRotMat2Mat(eef.xpos, quat2mat(eef.xquat))
    return dict(robot0_eef_pos=np.asarray(raw["robot0_eef_pos"]), robot0_eef_quat=np.asarray(raw["robot0_eef_quat"]),
                robot0_gripper_qpos=np.asarray(raw["robot0_gripper_qpos"]), object=np.asarray(raw["object-state"]),
                hand_mat=hand_mat.astype(np.float32), hand_mat_inv=np.linalg.inv(hand_mat).astype(np.float32))
