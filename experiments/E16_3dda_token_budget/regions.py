"""Critical / control regions from simulator object poses (PyRep handles by name).

Each region is a list of world-frame oriented boxes (R, t, half_extents), built
from an object's local bounding box and its current pose, recomputed before
every act() so boxes follow moving objects (e.g. the ring in the gripper).
boxes() returns (critical, control, big control).
"""
import numpy as np
from pyrep.objects.dummy import Dummy
from pyrep.objects.shape import Shape
from scipy.spatial.transform import Rotation

MARGIN = 0.01  # m, added on every side of an object box
PILLAR_TOP = 0.05  # m, top part of the target pillar that counts as critical
RIM_H = 0.02  # m, top band of a cup that counts as its rim


def _pose(obj):
    p = obj.get_pose()  # x y z qx qy qz qw
    return Rotation.from_quat(p[3:]).as_matrix(), np.asarray(p[:3])


def obj_box(obj, margin=MARGIN, zrange=None):
    """Box of obj's local bbox (optionally limited to a local z range)."""
    b = np.asarray(obj.get_bounding_box())  # minx maxx miny maxy minz maxz (local)
    lo, hi = b[0::2].copy(), b[1::2].copy()
    if zrange is not None:
        lo[2], hi[2] = max(lo[2], zrange[0]), min(hi[2], zrange[1])
    R, t = _pose(obj)
    c_local = (lo + hi) / 2
    return R, t + R @ c_local, (hi - lo) / 2 + margin


def moved_box(box, R_new, t_new):
    """Same half extents, new pose."""
    return R_new, t_new, box[2]


def top_box(obj, height=PILLAR_TOP, margin=MARGIN):
    b = np.asarray(obj.get_bounding_box())
    return obj_box(obj, margin, zrange=(b[5] - height, b[5]))


def bottom_box(obj, height, margin=MARGIN):
    b = np.asarray(obj.get_bounding_box())
    return obj_box(obj, margin, zrange=(b[4], b[4] + height))


def tip_state():
    p = Dummy("Panda_tip").get_pose()
    return {"tip_pos": list(p[:3]), "tip_quat": list(p[3:])}


class InsertPeg:
    """insert_onto_square_peg: critical = ring + target pillar top.
    Control = top of one distractor pillar (same box size as the target-pillar box)
    + a ring-sized box on the other distractor pillar's top (equal total volume).
    Big control = both distractor pillars, whole."""

    def __init__(self):
        self.ring = Shape("square_ring")
        self.pillars = [Shape("pillar%d" % i) for i in range(3)]
        self.centre = Dummy("success_centre")

    def target_index(self):
        c = np.asarray(self.centre.get_position())[:2]
        d = [np.linalg.norm(np.asarray(p.get_position())[:2] - c) for p in self.pillars]
        return int(np.argmin(d))

    def boxes(self):
        ti = self.target_index()
        tgt = self.pillars[ti]
        dis = [p for i, p in enumerate(self.pillars) if i != ti]
        ring_b = obj_box(self.ring)
        pil_b = top_box(tgt)
        crit = [ring_b, pil_b]
        ctrl_a = top_box(dis[0])
        top_b = top_box(dis[1])
        ctrl_b = moved_box(ring_b, top_b[0], top_b[1])  # ring-sized box at pillar top
        big = [obj_box(p) for p in dis]  # whole distractor pillars
        return crit, [ctrl_a, ctrl_b], big

    def state(self):
        ti = self.target_index()
        R, t = _pose(self.ring)
        return {
            "target": ti,
            "ring_pos": t.tolist(),
            "ring_quat": list(self.ring.get_quaternion()),
            "pillar_pos": list(self.pillars[ti].get_position()),
            "pillar_quat": list(self.pillars[ti].get_quaternion()),
            **tip_state(),
        }


SHAPE_NAMES = ["cube", "cylinder", "triangular_prism", "star", "moon"]
# control shape for each target: the closest in size (clearance_sorter.json)
SORT_CTRL = {0: 1, 1: 0, 2: 0, 3: 4, 4: 3}


class SortShape:
    """place_shape_in_shape_sorter: critical = target shape + its hole (a box on the
    sorter's top plate around <shape>_drop_point). Control = the closest-sized other
    shape + its hole; big control = all four other shapes + their holes."""

    HOLE_HALF = np.array([0.03, 0.03, 0.02])  # m, in-plate half sizes and half thickness

    def __init__(self, variation):
        self.var = variation
        self.shapes = [Shape(n) for n in SHAPE_NAMES]
        self.drops = [Dummy("%s_drop_point" % n) for n in SHAPE_NAMES]
        vis = Shape("shape_sorter_visual")  # the top plate with the holes (sorter is static)
        v, _, _ = vis.get_mesh_data()
        Rv, tv = _pose(vis)
        w = v @ Rv.T + tv
        ax = int(np.argmin(np.ptp(v, axis=0)))
        up = Rv[:, ax] if Rv[2, ax] > 0 else -Rv[:, ax]
        others = [Rv[:, i] for i in range(3) if i != ax]
        self.R_plate = np.stack([others[0], np.cross(up, others[0]), up], 1)
        self.top = float((w @ up).max())
        self.up = up

    def hole_box(self, i):
        dp = np.asarray(self.drops[i].get_position())
        c = dp - (dp @ self.up - self.top) * self.up
        return self.R_plate, c, self.HOLE_HALF

    def boxes(self):
        t = self.var
        c = SORT_CTRL[t]
        others = [i for i in range(5) if i != t]
        return ([obj_box(self.shapes[t]), self.hole_box(t)],
                [obj_box(self.shapes[c]), self.hole_box(c)],
                [obj_box(self.shapes[i]) for i in others] + [self.hole_box(i) for i in others])

    def state(self):
        t = self.var
        s = self.shapes[t]
        return {"shape_pos": list(s.get_position()), "shape_quat": list(s.get_quaternion()),
                "drop_pos": list(self.drops[t].get_position()), **tip_state()}


class StackCups:
    """stack_cups: critical = rims (top RIM_H band) of all three cups; control = the
    bottom RIM_H band of the same cups (equal volume, same objects, non-rim)."""

    def __init__(self):
        self.cups = [Shape("cup%d_visual" % i) for i in (1, 2, 3)]

    def boxes(self):
        crit = [top_box(c, RIM_H) for c in self.cups]
        ctrl = [bottom_box(c, RIM_H) for c in self.cups]
        return crit, ctrl, [obj_box(c) for c in self.cups]

    def state(self):
        return {"cup_pos": [list(c.get_position()) for c in self.cups], **tip_state()}


def make(task_name, variation):
    if task_name == "insert_onto_square_peg":
        return InsertPeg()
    if task_name == "place_shape_in_shape_sorter":
        return SortShape(variation)
    if task_name == "stack_cups":
        return StackCups()
    raise NotImplementedError(task_name)
