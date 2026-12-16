import hei_robot_mujoco_physics_scene as physics
import mujoco as mj
import numpy as np

WHITE = (0.90, 0.90, 0.87, 1)


def box(parent, pos, size, color=WHITE, contact=True, **kwargs):
    g = parent.add_geom(
        type=mj.mjtGeom.mjGEOM_BOX,
        pos=pos,
        size=np.array(size) / 2,
        rgba=color,
        contype=1 if contact else 0,
        conaffinity=6 if contact else 0,
        **kwargs,
    )
    if contact:
        physics._enable_contact(g, friction=(0.8, 0.01, 0.001))
    return g
