"""Entry-plane alignment metric for peg-in-hole style tasks (E09).

The event is the first *inward* crossing of a plane placed `eps` outside the opening of the
hole, with the plane normal along the hole axis. At that instant we record where the inserted
part is in the plane (offsets along the two in-plane axes of the target frame), its rotation
about its own axis ("roll", folded to [-45, 45] deg for square sections), its tilt against the
hole axis and its speed. A per-axis box test then asks whether the offset is inside a virtual
ring of half-width r (3 / 1 / 0.5 mm), and a square-in-square test asks whether the whole
cross-section fits through the opening.

Pure numpy, no simulator import. Two state extractors (`threading_state`, `square_state`) read
a robosuite / MimicGen `sim` (MjSim-like: sim.model, sim.data) so policy rollouts can reuse
exactly the same definitions as the demo audit (experiments/E09_demo_audit/).

Conventions
-----------
Per frame t the caller supplies
    tip[t]    (3,)   point of the inserted part that crosses the plane (needle free end;
                     nut bottom-face centre)
    axis[t]   (3,)   unit axis of the inserted part (sign irrelevant for tilt)
    side[t]   (3,)   unit cross-section axis of the inserted part (for roll)
    center[t] (3,)   hole-axis point at the middle of the opening depth (ring centre;
                     for Square: peg top centre, see square_state)
    R[t]      (3,3)  target frame, columns [a, u, v]: a = hole axis, u / v = in-plane axes
The plane on side sigma (+1 / -1) is {x : sigma * (x - center) . a = face + eps}, where `face`
is the distance from `center` to the opening face (ring: half depth 5 mm; peg: 0, the centre
is put on the peg top). An inward crossing on side sigma happens between frames t-1 and t when
sigma * s[t-1] > face + eps >= sigma * s[t], s = (tip - center) . a. Crossing values are
linearly interpolated between the two frames.
"""
from __future__ import annotations

import numpy as np

RINGS_MM = (3.0, 1.0, 0.5)


# ---------------------------------------------------------------------------------------------
# geometry helpers
# ---------------------------------------------------------------------------------------------
def _unit(x):
    x = np.asarray(x, np.float64)
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def roll_angle(side, axis, u, sym=90.0):
    """Rotation (deg) of the part's cross-section axis `side` about the part axis, measured
    against the target in-plane axis `u` projected into the cross-section plane.
    Folded to [-sym/2, sym/2) (sym = 90 for a square section)."""
    axis, side, u = _unit(axis), _unit(side), np.asarray(u, np.float64)
    up = u - np.sum(u * axis, -1, keepdims=True) * axis
    up = _unit(up)
    ang = np.degrees(np.arctan2(np.sum(np.cross(up, side) * axis, -1), np.sum(up * side, -1)))
    return (ang + sym / 2) % sym - sym / 2


def tilt_angle(axis, a):
    """Angle (deg) between the part axis and the hole axis, sign of either ignored."""
    c = np.abs(np.sum(_unit(axis) * _unit(a), -1))
    return np.degrees(np.arccos(np.clip(c, 0.0, 1.0)))


def square_fit_margin(off_uv, theta_deg, w, H):
    """Per-axis clearance (m) of a square of half-width `w`, centred at `off_uv` (in the hole
    frame) and rotated by theta about its centre, inside an axis-aligned square opening of
    half-width H. Positive on both axes = fits. Returns (..., 2)."""
    th = np.radians(np.asarray(theta_deg, np.float64))
    ext = w * (np.abs(np.cos(th)) + np.abs(np.sin(th)))
    return H - np.abs(np.asarray(off_uv, np.float64)) - ext[..., None]


def in_box(off_uv, r):
    """Per-axis box test |du| <= r and |dv| <= r."""
    off_uv = np.asarray(off_uv, np.float64)
    return np.all(np.abs(off_uv) <= r, axis=-1)


# ---------------------------------------------------------------------------------------------
# the event
# ---------------------------------------------------------------------------------------------
def entry_crossing(tip, axis, side, center, R, face, eps=1e-3, dt=0.05, window=0.02,
                   speed_gate=np.inf, sides=None, skip=0, hole_half=None):
    """First inward crossing of the entry plane (see module doc).

    window      only crossings with |u|, |v| <= window (m) at the crossing count; a plane
                crossing beside the hole is not an approach to it.
    speed_gate  only crossings with tip speed (m/s, backward difference over the crossing
                interval) <= speed_gate count; the search continues past faster ones.
    skip        ignore crossings before this frame.
    sides       plane sides to search; None = only the side the tip starts on (sign of s[0]),
                so a tip that slips past the opening and comes back from behind is not an entry.
    hole_half   if given, `through` also requires |u|, |v| < hole_half beyond the far face
                (the tip is really in / past the opening, not beside the target).
    Returns a dict (reached False if none). Offsets du / dv in metres, angles in degrees.
    """
    tip, center, R = (np.asarray(x, np.float64) for x in (tip, center, R))
    a, u, v = R[:, :, 0], R[:, :, 1], R[:, :, 2]
    rel = tip - center
    s = np.sum(rel * a, -1)
    du_all, dv_all = np.sum(rel * u, -1), np.sum(rel * v, -1)
    h = face + eps
    speed = np.r_[np.nan, np.linalg.norm(np.diff(tip, axis=0), axis=1) / dt]
    if sides is None:
        sides = (int(np.sign(s[0]) or 1),)
    best = None
    for sg in sides:
        ss = sg * s
        hit = np.nonzero((ss[:-1] > h) & (ss[1:] <= h))[0] + 1
        for t in hit:
            if t < max(skip, 1):
                continue
            f = (ss[t - 1] - h) / (ss[t - 1] - ss[t])          # fraction of interval t-1 -> t
            du = du_all[t - 1] + f * (du_all[t] - du_all[t - 1])
            dv = dv_all[t - 1] + f * (dv_all[t] - dv_all[t - 1])
            if max(abs(du), abs(dv)) > window or speed[t] > speed_gate:
                continue
            if best is None or t - 1 + f < best["t"]:
                best = dict(t=t - 1 + f, frame=int(t), sign=int(sg), du=float(du), dv=float(dv),
                            speed=float(speed[t]))
            break
    if best is None:
        return dict(reached=False, t=np.nan, frame=-1, sign=0, du=np.nan, dv=np.nan,
                    speed=np.nan, roll=np.nan, tilt=np.nan, through=False, t_through=-1)
    t, sg = best["frame"], best["sign"]
    best["reached"] = True
    best["roll"] = float(roll_angle(side[t], axis[t], u[t]))
    best["tilt"] = float(tilt_angle(axis[t], a[t]))
    # tilt split per in-plane axis: lateral drift per unit of travel along the hole axis
    ax = _unit(axis[t])
    ax = ax * np.sign(np.dot(ax, -sg * a[t]) or 1.0)          # point it inward
    best["slope_u"] = float(np.dot(ax, u[t]) / max(np.dot(ax, -sg * a[t]), 1e-6))
    best["slope_v"] = float(np.dot(ax, v[t]) / max(np.dot(ax, -sg * a[t]), 1e-6))
    # does the tip go on through the opening (to the far face) later?
    beyond = sg * s[t:] < -face
    if hole_half is not None:
        beyond &= (np.abs(du_all[t:]) < hole_half) & (np.abs(dv_all[t:]) < hole_half)
    best["through"] = bool(np.any(beyond))
    best["t_through"] = int(t + np.argmax(beyond)) if beyond.any() else -1
    return best


def all_crossings(tip, axis, side, center, R, face, **kw):
    """Every qualifying inward crossing, in time order (repeated entry_crossing with skip)."""
    out, skip = [], 0
    while True:
        ev = entry_crossing(tip, axis, side, center, R, face, skip=skip, **kw)
        if not ev["reached"]:
            return out
        out.append(ev)
        skip = ev["frame"] + 1


def fit_margins(ev, w, H, depth=0.0, hole_frame_rot=False):
    """Per-axis clearance (m) at the crossing.
    fit_roll: cross-section at the crossing with its roll, no tilt.
    fit_tilt: additionally the lateral drift over `depth` of travel along the part axis
              (slope_u/v * depth), i.e. straight insertion through the full opening depth.
    hole_frame_rot: offsets are expressed in a frame rotated by roll (Square: the hole is in
              the held nut, so the peg offset is rotated into the nut frame)."""
    off = np.array([ev["du"], ev["dv"]])
    if hole_frame_rot:
        th = np.radians(ev["roll"])
        c, s_ = np.cos(th), np.sin(th)
        off = np.array([c * off[0] + s_ * off[1], -s_ * off[0] + c * off[1]])
    m_roll = square_fit_margin(off, ev["roll"], w, H)
    drift = depth * np.abs(np.array([ev["slope_u"], ev["slope_v"]]))
    if hole_frame_rot:
        drift = np.abs(np.array([[c, s_], [-s_, c]])) @ drift
    return m_roll, m_roll - drift


# ---------------------------------------------------------------------------------------------
# simulator state extractors (robosuite / MimicGen sim; nothing imported here)
# ---------------------------------------------------------------------------------------------
THREADING = dict(face=0.005, hole_half=0.008, part_half=0.005, depth=0.010)
# Square: nut hole half-width 22.75 mm (robosuite square-nut.xml walls at +-0.03325, half
# thickness 0.0105), peg half-width 16 mm (pegs_arena.xml peg1 box 0.016 x 0.016 x 0.1),
# nut thickness 20 mm (half 0.01).
SQUARE = dict(face=0.0, hole_half=0.02275, part_half=0.016, depth=0.020)


def _geom_frame(sim, gid):
    return sim.data.geom_xpos[gid].copy(), sim.data.geom_xmat[gid].reshape(3, 3).copy()


def threading_state(sim, n_ring=20):
    """One frame of Threading state: tip, axis, side, center, R (+ needle centre)."""
    m = sim.model
    gn, gh = m.geom_name2id("needle_obj_needle"), m.geom_name2id("needle_obj_handle")
    c, Rn = _geom_frame(sim, gn)
    half = m.geom_size[gn]
    k = int(np.argmax(half))                       # long axis (local y, half 0.06)
    ax = Rn[:, k]
    hdir = np.sign(np.dot(sim.data.geom_xpos[gh] - c, ax))
    axis = -hdir * ax                              # from handle towards the free end
    tip = c + half[k] * axis
    side = Rn[:, (k + 1) % 3]
    ids = [m.geom_name2id(f"tripod_obj_ring_{i}") for i in range(n_ring)]
    center = sim.data.geom_xpos[ids].mean(0)
    Rr = sim.data.geom_xmat[ids[0]].reshape(3, 3)  # ring geoms: identity quat in the object;
    # local x = through-hole axis (10 mm thick), local y / z = the 6x6 block grid of the face
    return dict(tip=tip, axis=axis, side=side, center=center, R=Rr.copy(), part_center=c)


def square_state(sim):
    """One frame of Square state. The nut is the part carrying the hole and the peg is
    fixed, so the crossing point is the nut bottom-face centre and `center` is the peg top
    centre (face = 0)."""
    m = sim.model
    b = m.body_name2id("SquareNut_main")
    Rn = sim.data.body_xmat[b].reshape(3, 3).copy()
    pn = sim.data.body_xpos[b].copy()
    nz = Rn[:, 2]
    g0 = m.geom_name2id("SquareNut_g0")
    tip = pn - np.sign(nz[2] or 1.0) * m.geom_size[g0][2] * nz   # bottom-face centre
    pb = m.body_name2id("peg1")
    pg = [g for g in range(m.ngeom) if m.geom_bodyid[g] == pb and m.geom_contype[g]][0]
    pc, Rp = _geom_frame(sim, pg)
    center = pc + m.geom_size[pg][2] * Rp[:, 2]                  # peg top centre
    # target frame columns [a, u, v] = peg [z, x, y]
    return dict(tip=tip, axis=nz, side=Rn[:, 0], center=center, R=Rp[:, [2, 0, 1]].copy(),
                part_center=pn)
