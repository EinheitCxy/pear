"""Reduced planar wheel dynamics in HEI motor coordinates (RF, RR, LR, LF)."""

import numpy as np

from ..robot import driver

# Effective rolling Jacobian from the existing host conversion, not measured
# wheel radii. J maps body twist to rad/s and J.T maps wheel torques to wrench.
ROLLING = driver._WHEELS * [
    driver.chassis_linear_speed_scale,
    driver.chassis_linear_speed_scale,
    driver.chassis_yaw_speed_scale / driver.chassis_max_yaw_rad_s,
]


class WheelDrive:
    """Four independent rotor states with viscous slip and finite ground traction.

    Simulation estimates, assuming equal constant normal loads. These states
    replace ideal planar velocity tracking and do not animate URDF wheel meshes.
    """

    inertia = 0.008  # kg m^2, including reflected motor inertia
    gain = 3.0  # Nm per rad/s
    slip_damping = 0.6  # Nm per rad/s
    torque_limit = 0.9  # Nm
    traction_limit = 0.69  # Nm per wheel, about 25 N total in pure translation

    def __init__(self):
        self.speed = np.zeros(4)
        self.target = np.zeros(4)
        self.torque = np.zeros(4)
        self.slip = np.zeros(4)
        self.traction = np.zeros(4)

    def step(self, dt, yaw, command, measured, *, targets=None):
        """Return the world wrench for this tick and advance the four rotors."""
        c, s = np.cos(yaw), np.sin(yaw)
        rolling = ROLLING @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
        # Independently slew-limited motor speeds need not form a rigid planar twist.
        self.target = rolling @ command if targets is None else targets
        effort = self.gain * (self.target - self.speed)
        self.torque = np.clip(effort, -self.torque_limit, self.torque_limit)
        self.slip = self.speed - rolling @ measured
        self.traction = np.clip(self.slip_damping * self.slip, -self.traction_limit, self.traction_limit)
        self.speed = self.speed + dt / self.inertia * (self.torque - self.traction)
        return rolling.T @ self.traction
