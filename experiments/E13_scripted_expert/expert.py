"""E13: scripted expert for MimicGen Threading D1 with privileged per-step state, plus the
offset / hole-clearance perturbations used by the precision sweep.

Controller: robosuite OSC_POSE, delta mode (as the MimicGen demos and the E11/E12 policies). Every
step the expert reads the true needle pose (geom `needle_obj_needle`) and the ring frame
(`lodsampling.entry_plane.threading_state`), so slip of the needle in the grasp is corrected: the
desired needle pose is mapped to a desired gripper pose through the *current* gripper->needle
transform.

Phases (target = grip-site pose; position step clipped to `vmax`, rotation step to `wmax`):
  pre      above the handle centre (+10 cm), fingers closing across the needle axis, pointing down
  descend  grip site at the handle centre
  close    gripper closes, 12 steps
  lift     straight up to ring height + 6 cm
  stage    needle axis along the ring axis, tip 10 cm out on the approach side, 6 cm above
  align    tip at the pre-contact pose: `standoff` (20 mm) outside the opening face, on the hole
           axis + the injected lateral offset (du, dv) in the ring frame. Leaves when the tip is
           within 0.5 mm of the target and the axis within 0.5 deg (or after 80 steps).
  insert   tip moves along the hole axis to 70 mm past the ring centre, lateral target unchanged
           (the injected offset is held, not corrected), 4 mm/step max.
The approach side is the side of the ring that faces the robot base (choose_side).

Ring geometry (mimicgen ring_tripod.py): 6x6 grid of 10x4x4 mm blocks with the inner 4x4 removed,
opening 16 mm square (half 8 mm), 10 mm deep; needle 10 mm square section -> 3 mm clearance per
side. `shrink` (m) moves every ring block (collision + visual geom) towards the hole axis by that
amount, so the opening becomes 16 - 2*shrink mm while the ring centre and depth stay put.
"""
import numpy as np
from scipy.spatial.transform import Rotation as Rot

from lodsampling.entry_plane import THREADING, threading_state

FACE = THREADING["face"]


def _rotvec(R):
    return Rot.from_matrix(R).as_rotvec()


def _min_rot(a, b):
    """Rotation matrix taking unit vector a to unit vector b along the shortest arc."""
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    v, c = np.cross(a, b), float(np.dot(a, b))
    s = np.linalg.norm(v)
    if s < 1e-9:
        if c > 0:
            return np.eye(3)
        p = np.cross(a, [1.0, 0, 0]) if abs(a[0]) < 0.9 else np.cross(a, [0, 1.0, 0])
        return Rot.from_rotvec(np.pi * p / np.linalg.norm(p)).as_matrix()
    return Rot.from_rotvec(v / s * np.arctan2(s, c)).as_matrix()


class RingShrink:
    """Move the ring blocks of the tripod towards the hole axis by `shrink` metres."""

    def __init__(self, sim):
        m = sim.model
        self.ids = [g for g in range(m.ngeom) if (m.geom_id2name(g) or "").startswith("tripod_obj_ring_")]
        self.pos0 = m.geom_pos[self.ids].copy()
        coll = [g for g in self.ids if not m.geom_id2name(g).endswith("_vis")]
        self.c = m.geom_pos[coll].mean(0)            # ring centre in the tripod body frame

    def apply(self, sim, shrink):
        m = sim.model
        d = self.pos0 - self.c                       # body frame: x = hole axis, y / z in the face
        new = self.pos0.copy()
        top = np.abs(d[:, 2]) > np.abs(d[:, 1]) - 1e-6     # top / bottom rows (incl. corners)
        new[top, 2] -= np.sign(d[top, 2]) * shrink
        new[~top, 1] -= np.sign(d[~top, 1]) * shrink
        m.geom_pos[self.ids] = new
        sim.forward()


class Expert:
    def __init__(self, env, offset=(0.0, 0.0), standoff=0.020, vmax=0.015, wmax=0.15,
                 insert_v=0.004, tol_pos=5e-4, tol_ang=0.5, align_max=80, kp=3.0, kr=2.0):
        self.env, self.sim = env, env.sim
        m = self.sim.model
        self.gs = m.site_name2id("gripper0_grip_site")
        self.gn = m.geom_name2id("needle_obj_needle")
        self.gh = m.geom_name2id("needle_obj_handle")
        self.offset = np.asarray(offset, float)
        self.standoff, self.vmax, self.wmax, self.insert_v = standoff, vmax, wmax, insert_v
        self.tol_pos, self.tol_ang, self.align_max = tol_pos, tol_ang, align_max
        self.kp, self.kr = kp, kr        # the OSC moves ~1/4 of a commanded delta per step
        self.phase, self.t_phase, self.side = "pre", 0, None
        self.grip = -1.0
        self.log = []                                 # (step, phase) at every phase change

    # ---- state ------------------------------------------------------------------------------
    def grip_pose(self):
        d = self.sim.data
        return d.site_xpos[self.gs].copy(), d.site_xmat[self.gs].reshape(3, 3).copy()

    def needle_pose(self, S):
        """Tip position and needle rotation (geom frame)."""
        return S["tip"].copy(), self.sim.data.geom_xmat[self.gn].reshape(3, 3).copy()

    # ---- action from a desired grip-site pose ---------------------------------------------
    def to_action(self, p_des, R_des, vmax=None):
        p, R = self.grip_pose()
        dp = p_des - p
        n = np.linalg.norm(dp)
        vmax = self.vmax if vmax is None else vmax
        if n > vmax:
            dp *= vmax / n
        dr = _rotvec(R_des @ R.T)
        a = np.linalg.norm(dr)
        if a > self.wmax:
            dr *= self.wmax / a
        return np.concatenate([np.clip(self.kp * dp / 0.05, -1, 1), np.clip(self.kr * dr / 0.5, -1, 1),
                               [self.grip]])

    def choose_side(self, S):
        """Approach side of the ring: the one facing the robot base (gripper stays reachable)."""
        base = self.sim.data.body_xpos[self.sim.model.body_name2id("robot0_base")]
        d = np.dot(base - S["center"], S["R"][:, 0])
        return float(np.sign(d) or 1.0)

    def grasp_frame(self):
        """Grip-site rotation for a top-down grasp across the needle axis. Of the two finger
        directions, take the one that keeps the wrist joint (q7) closest to the middle of its
        range both at the grasp and after the needle is turned onto the ring axis. With the
        gripper pointing down, a world-yaw change dy moves q7 by about -dy."""
        S = threading_state(self.sim)
        z = np.array([0.0, 0, -1.0])
        d = S["axis"].copy()
        d[2] = 0
        d /= np.linalg.norm(d)
        tgt = -self.side * S["R"][:, 0]
        psi = np.arctan2(np.cross(d, tgt)[2], np.dot(d, tgt))       # needle yaw still to come
        _, R = self.grip_pose()
        q7 = self.sim.data.qpos[self.env.robots[0]._ref_joint_pos_indexes[6]]
        best = None
        for x in (np.cross(d, [0, 0, 1.0]), -np.cross(d, [0, 0, 1.0])):
            g = np.arctan2(np.cross(R[:, 0], x)[2], np.dot(R[:, 0], x))
            cost = max(abs(q7 - g), abs(q7 - g - psi))
            if best is None or cost < best[0]:
                best = (cost, x)
        x = best[1]
        return np.stack([x, np.cross(z, x), z], 1)

    def needle_target(self, S, s_along):
        """Desired needle (tip, rotation): tip at centre + side*s_along*a + lateral offset."""
        a, u, v = S["R"][:, 0], S["R"][:, 1], S["R"][:, 2]
        tip_des = S["center"] + self.side * s_along * a + self.offset[0] * u + self.offset[1] * v
        tip, Rn = self.needle_pose(S)
        R1 = _min_rot(S["axis"], -self.side * a) @ Rn
        # roll: bring the needle cross-section axis onto the nearest of +-u, +-v
        sd = R1 @ (Rn.T @ S["side"])
        ax = -self.side * a
        best = max((u, -u, v, -v), key=lambda w: np.dot(w, sd))
        sd_p = sd - np.dot(sd, ax) * ax
        ang = np.arctan2(np.dot(np.cross(sd_p, best), ax), np.dot(sd_p, best))
        R_des = Rot.from_rotvec(ax * ang).as_matrix() @ R1
        return tip_des, R_des

    def grip_for_needle(self, S, tip_des, Rn_des):
        """Grip-site pose that puts the needle at (tip_des, Rn_des) given the current grasp."""
        p_g, R_g = self.grip_pose()
        tip, Rn = self.needle_pose(S)
        R_x, p_x = R_g.T @ Rn, R_g.T @ (tip - p_g)
        R_gd = Rn_des @ R_x.T
        return tip_des - R_gd @ p_x, R_gd

    def _next(self, phase, step):
        self.phase, self.t_phase = phase, 0
        self.log.append((step, phase))

    # ---- policy -----------------------------------------------------------------------------
    def act(self, step):
        S = threading_state(self.sim)
        self.t_phase += 1
        p, R = self.grip_pose()
        handle = self.sim.data.geom_xpos[self.gh].copy()
        ph = self.phase
        if ph == "pre":
            if self.side is None:
                self.side = self.choose_side(S)
                self.R_grasp = self.grasp_frame()        # fixed: the needle has not moved yet
            tgt = handle + [0, 0, 0.10]
            act = self.to_action(tgt, self.R_grasp)
            ang = np.degrees(np.linalg.norm(_rotvec(self.R_grasp @ R.T)))
            if (np.linalg.norm(tgt - p) < 0.01 and ang < 3) or self.t_phase > 80:
                self._next("descend", step)
            return act
        if ph == "descend":
            act = self.to_action(handle, self.R_grasp, vmax=0.01)
            if np.linalg.norm(handle - p) < 0.004 or self.t_phase > 50:
                self._next("close", step)
            return act
        if ph == "close":
            self.grip = 1.0
            act = self.to_action(handle, self.R_grasp, vmax=0.005)
            if self.t_phase >= 12:
                self.lift_xy = p[:2].copy()
                self._next("lift", step)
            return act
        if ph == "lift":
            tgt = np.r_[self.lift_xy, S["center"][2] + 0.06]
            act = self.to_action(tgt, R)
            if abs(tgt[2] - p[2]) < 0.01 or self.t_phase > 40:
                self._next("stage", step)
            return act
        if ph == "stage":
            tip_des, Rn_des = self.needle_target(S, 0.10)
            tip_des = tip_des - self.offset[0] * S["R"][:, 1] - self.offset[1] * S["R"][:, 2] + [0, 0, 0.06]
            pg, Rg = self.grip_for_needle(S, tip_des, Rn_des)
            act = self.to_action(pg, Rg)
            err = np.linalg.norm(tip_des - S["tip"])
            ang = np.degrees(np.linalg.norm(_rotvec(Rn_des @ self.needle_pose(S)[1].T)))
            if (err < 0.01 and ang < 3) or self.t_phase > 80:
                self._next("align", step)
            return act
        if ph == "align":
            tip_des, Rn_des = self.needle_target(S, FACE + self.standoff)
            pg, Rg = self.grip_for_needle(S, tip_des, Rn_des)
            act = self.to_action(pg, Rg, vmax=0.01)
            err = np.linalg.norm(tip_des - S["tip"])
            ang = np.degrees(np.linalg.norm(_rotvec(Rn_des @ self.needle_pose(S)[1].T)))
            if (err < self.tol_pos and ang < self.tol_ang) or self.t_phase > self.align_max:
                self.s_insert = FACE + self.standoff
                self._next("insert", step)
            return act
        # insert: advance the along-axis target, hold the lateral target
        self.s_insert = max(self.s_insert - self.insert_v, -0.07)
        tip_des, Rn_des = self.needle_target(S, self.s_insert)
        pg, Rg = self.grip_for_needle(S, tip_des, Rn_des)
        return self.to_action(pg, Rg, vmax=0.01)
