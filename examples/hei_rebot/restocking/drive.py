"""Planar traction for the holonomic HEI base. The mobile URDF constrains roll, pitch and height."""

import mujoco as mj
import numpy as np

from ..robot import driver
from ..sim import BASE
from .wheels import WheelDrive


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
        self.model = model
        self.wheels = None
        self.dt = model.opt.timestep
        self.time = None
        self.pending = np.zeros(3)
        self.positions = np.array([model.joint(name).qposadr[0] for name in BASE])
        self.motors = np.array([model.actuator(f"hei_physics_{name}").id for name in BASE])

    def enable_wheels(self):
        """Switch this station's private model from velocity to direct force actuators."""
        self.wheels = WheelDrive()
        self.dofs = np.array([self.model.joint(name).dofadr[0] for name in BASE])
        self.model.actuator_gainprm[self.motors, 0] = 1
        self.model.actuator_biasprm[self.motors] = 0
        # The four traction limits replace the three axis limits. Clipping
        # again in world axes would break the reaction torque at the wheels.
        self.model.actuator_forcelimited[self.motors] = False

    def apply_wheels(self, data):
        """Convert delayed world velocity controls to force once, just before mj_step."""
        data.ctrl[self.motors] = self.wheels.step(
            self.dt, data.qpos[self.positions[2]], data.ctrl[self.motors], data.qvel[self.dofs]
        )

    def command(self, data, target, velocity):
        """Track the moving reference, limiting correction speed even when stalled."""
        command = velocity + 25 * (target - data.qpos[self.positions])
        ratio = np.linalg.norm(command[:2]) / driver.chassis_max_linear_m_s
        if ratio > 1:
            command[:2] /= ratio
        limit = driver.chassis_max_yaw_rad_s
        command[2] = min(limit, max(-limit, command[2]))
        # _apply_pose can run several times at the same simulation time.
        # Only the last command of the preceding physics tick was integrated.
        if self.time != data.time:
            self.previous = self.pending
            self.time = data.time
        yaw = data.qpos[self.positions[2]]
        c, s = np.cos(yaw), np.sin(yaw)
        rotation = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
        body = rotation @ command
        # Preserve a rigid planar twist. For the O-type wheel matrix the
        # largest absolute wheel command equals the scaled body's L1 norm.
        body /= max(1.0, driver.peak_wheel_speed(body) / driver.chassis_max_wheel_speed_rad_s)
        delta = body - self.previous
        budget = self.dt * driver.chassis_max_wheel_accel_rad_s2
        self.pending = self.previous + delta / max(1.0, driver.peak_wheel_speed(delta) / budget)
        data.ctrl[self.motors] = rotation.T @ self.pending
