"""One-off probe of object structure (ring / pillars / sorter): children, mesh sizes, primitive types."""
import sys

import numpy as np
from pyrep.const import ObjectType
from pyrep.objects.object import Object
from pyrep.objects.shape import Shape
from rlbench.action_modes.action_mode import MoveArmThenGripper
from rlbench.action_modes.arm_action_modes import JointVelocity
from rlbench.action_modes.gripper_action_modes import Discrete
from rlbench.backend.utils import task_file_to_task_class
from rlbench.environment import Environment
from rlbench.observation_config import ObservationConfig


def show(name):
    o = Object.get_object(name)
    print("==", name, o.get_type(), "pos", np.round(o.get_position(), 4))
    for c in [o] + o.get_objects_in_tree(exclude_base=True):
        line = f"  {c.get_name():30s} {c.get_type()}"
        if c.get_type() == ObjectType.SHAPE:
            s = Shape(c.get_handle())
            v, idx, _ = s.get_mesh_data()
            lo, hi = v.min(0), v.max(0)
            line += f" verts={len(v)} tris={len(idx)//3} ext_mm={np.round(1000*(hi-lo),1)} vis={s.is_renderable()} resp={s.is_respondable()}"
        print(line)


oc = ObservationConfig()
oc.set_all(False)
env = Environment(MoveArmThenGripper(JointVelocity(), Discrete()), obs_config=oc, headless=True)
env.launch()
for task, names in [("insert_onto_square_peg", ["square_ring", "pillar0"]),
                    ("place_shape_in_shape_sorter", ["shape_sorter", "cube"])]:
    t = env.get_task(task_file_to_task_class(task))
    t.reset()
    for n in names:
        show(n)
    if task == "insert_onto_square_peg":
        s = Shape("square_ring")
        v, idx, _ = s.get_mesh_data()
        c = (v.max(0) + v.min(0)) / 2
        r = np.max(np.abs(v[:, :2] - c[:2]), axis=1)
        print("ring vertex max(|x|,|y|) mm, sorted unique:", np.unique(np.round(1000 * r, 1))[:20])
    else:
        s = Shape("shape_sorter")
        v, idx, _ = s.get_mesh_data()
        print("sorter z levels (mm, local):", np.unique(np.round(1000 * v[:, 2], 0)))
env.shutdown()
