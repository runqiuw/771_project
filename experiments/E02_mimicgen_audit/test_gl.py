import os, time
import robosuite.utils.binding_utils as bu
from robosuite.utils.binding_utils import MjSim
import mujoco
xml = "<mujoco><worldbody><light pos='0 0 1'/><geom type='sphere' size='.1'/><camera name='c' pos='0 -1 0' xyaxes='1 0 0 0 0 1'/></worldbody></mujoco>"
sim = MjSim.from_xml_string(xml); bu.MjRenderContextOffscreen(sim, device_id=0)
sim.render(width=128, height=128, camera_name="c")
from OpenGL import GL
print(os.environ.get("MUJOCO_GL"), GL.glGetString(GL.GL_RENDERER))
t = time.time()
for i in range(100): sim.render(width=256, height=256, camera_name="c", depth=True)
print("100 renders 256", time.time() - t)
