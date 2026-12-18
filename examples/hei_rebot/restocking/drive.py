"""Planar traction for the holonomic HEI base. The mobile URDF constrains roll, pitch and height."""

import mujoco as mj
import numpy as np

from ..robot import driver
from ..sim import BASE


def add_base_motors(spec):
    """Append velocity servos. Traction limits (N, N, Nm) and gains are simulation estimates."""
    for axis, gain, force in zip(BASE, (700, 700, 25), (25, 25, 4), strict=True):
        actuator = spec.add_actuator(
            name=f"hei_physics_{axis}",
            trntype=mj.mjtTrn.mjTRN_JOINT,
            target=axis,
            forcelimited=True,
            forcerange=[-force, force],
        )
        actuator.set_to_velocity(kv=gain)


class BaseDrive:
    def __init__(self, model):
        self.positions = np.array([model.joint(name).qposadr[0] for name in BASE])
        self.motors = np.array([model.actuator(f"hei_physics_{name}").id for name in BASE])

    def command(self, data, target, velocity):
        """Track the moving reference, limiting correction speed even when stalled."""
        command = velocity + 25 * (target - data.qpos[self.positions])
        ratio = np.linalg.norm(command[:2]) / driver.chassis_max_linear_m_s
        if ratio > 1:
            command[:2] /= ratio
        limit = driver.chassis_max_yaw_rad_s
        command[2] = min(limit, max(-limit, command[2]))
        data.ctrl[self.motors] = command
