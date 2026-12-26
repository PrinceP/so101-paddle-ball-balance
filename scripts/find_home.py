"""Scan bent arm poses and report the ones that keep the paddle face level."""
import mujoco
import numpy as np

from so101_balance import scene

m = scene.load_model()
d = mujoco.MjData(m)
g = m.geom(scene.BLADE_GEOM).id
qadr = [m.joint(j).qposadr[0] for j in scene.ARM_JOINTS]

def blade(q2, q3, q4):
    d.qpos[qadr] = [0, q2, q3, q4, 0]
    mujoco.mj_forward(m, d)
    return d.geom_xpos[g].copy(), d.geom_xmat[g].reshape(3, 3)[:, 2].copy()

for q2 in (-1.2, -0.9, -0.6, -0.3):
    for q3 in (0.6, 0.9, 1.3):
        q4 = -(q2 + q3)
        p, n = blade(q2, q3, q4)
        print(f"q2={q2:+.1f} q3={q3:+.1f} q4={q4:+.2f} blade_pos={np.round(p,3)} normal={np.round(n,3)}")
