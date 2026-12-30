"""HEI command processing and planar traction. MuJoCo integrates the loaded robot."""

import mujoco as mj
import numpy as np

from ..robot import driver
from ..sim import BASE
from .wheels import ROLLING, WheelDrive

_WHEEL_TO_BODY = np.linalg.pinv(ROLLING)

# Simulation only. Allow one full-speed braking interval of following error
# so the velocity bridge cannot store seconds of motion against a stop.
_LIFT_LEAD_MM = abs(driver.lift_mm_per_rad) * driver.lift_max_speed_rad_s**2 / driver.lift_max_accel_rad_s2


class JointDrive:
    """Causal reference for the two POS_VEL arms and the VEL lift on the motor bus."""

    def __init__(self, positions, dt):
        self.reference = positions.copy()
        self.dt = dt
        self.previous_goal = positions[:12].copy()
        self.holding = np.ones(12, dtype=bool)
        self.arm_velocity = np.zeros(12)
        self.speed_limit = np.tile(driver.arm_velocity_limit_rad_s, 2)
        self.acc = np.tile(driver.arm_acc, 2)
        self.dec = -np.tile(driver.arm_dec, 2)
        self.low, self.high = np.hstack([driver.arm_bounds(side) for side in ("left", "right")])
        self.lift_rad_s = 0.0

    @staticmethod
    def configure_lift(model):
        # The upstream position servo is underdamped on the unloaded URDF.
        # Use critical damping as a simulation assumption, retaining its force limit.
        actuator = model.actuator("hei_physics_lift_joint")
        dof = model.joint("lift_joint").dofadr[0]
        actuator.biasprm[2] = -2 * np.sqrt(actuator.gainprm[0] * model.dof_M0[dof])

    def step(self, packet, hz, measured_mm, elapsed, speed_scale):
        if elapsed is not None:
            self.holding = packet[:12] == self.previous_goal
            self.previous_goal[:] = packet[:12]
            self.lift_rad_s = driver.lift_command(packet[-1] * 1000, measured_mm, self.lift_rad_s, elapsed, speed_scale)
        # Approximate a motor profile by tracking the latest delivered target over
        # one host period. ACC/DEC bound the reference, never contact-driven motion.
        position = self.reference[:12]
        error = packet[:12] - position
        distance = np.where(error >= 0, self.high - position, position - self.low)
        # Brake at a repeated target. A changing trajectory still has to leave
        # room to stop before the joint limit, including the next discrete step.
        distance = np.where(self.holding, np.abs(error), distance)
        braking = np.maximum(0, np.sqrt(2 * self.dec * distance) - self.dec * self.dt)
        braking = np.maximum(braking, np.minimum(distance / self.dt, self.dec * self.dt))
        limit = np.minimum(self.speed_limit, braking)
        desired = np.clip(error * hz, -limit, limit)
        velocity = self.arm_velocity
        delta = desired - velocity
        change = np.where(delta * velocity < 0, self.dec, self.acc) * self.dt
        velocity += np.clip(delta, -change, change)
        position += velocity * self.dt

        # Integrate the held motor speed into the upstream lift position actuator.
        previous = self.reference[-1] * 1000
        delta = self.lift_rad_s * driver.lift_mm_per_rad * self.dt
        z = previous + delta
        # Suppress only excess travel. Never jump to a displaced encoder or
        # impede unwinding when external forces move the carriage.
        if delta > 0:
            z = min(z, max(previous, measured_mm + _LIFT_LEAD_MM))
        elif delta < 0:
            z = max(z, min(previous, measured_mm - _LIFT_LEAD_MM))
        self.reference[-1] = max(driver.lift_min_height_mm, min(driver.lift_max_height_mm, z)) / 1000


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
    wheel_targets = None

    def __init__(self, model):
        self.model = model
        self.wheels = None
        self.body_commands = False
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

    def deliver_wheels(self, data, target, velocity, elapsed):
        """HEI chassis VEL mode, once per received packet after a stationary hold."""
        if self.wheel_targets is None:
            self.wheel_targets = np.zeros(4)
        body = self._body_command(data, target, velocity, self._rotation(data))
        change = elapsed * driver.chassis_max_wheel_accel_rad_s2
        self.wheel_targets = self.wheel_targets + np.clip(ROLLING @ body - self.wheel_targets, -change, change)
        # The projected body velocity is for logging. Preserve all four motor
        # targets for the rotor dynamics, including their non-rigid component.
        self.pending = _WHEEL_TO_BODY @ self.wheel_targets

    def apply_wheels(self, data):
        """Convert delayed world velocity controls to force once, just before mj_step."""
        data.ctrl[self.motors] = self.wheels.step(
            self.dt,
            data.qpos[self.positions[2]],
            data.ctrl[self.motors],
            data.qvel[self.dofs],
            targets=self.wheel_targets,
        )

    def _rotation(self, data):
        yaw = data.qpos[self.positions[2]]
        c, s = np.cos(yaw), np.sin(yaw)
        return np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])

    def _body_command(self, data, target, velocity, rotation):
        # A wheel-speed driver has no absolute position servo. Only the offline
        # trajectory rig still requests position tracking in simulator axes.
        command = velocity.copy() if self.body_commands else velocity + 25 * (target - data.qpos[self.positions])
        ratio = np.linalg.norm(command[:2]) / driver.chassis_max_linear_m_s
        if ratio > 1:
            command[:2] /= ratio
        limit = driver.chassis_max_yaw_rad_s
        command[2] = min(limit, max(-limit, command[2]))
        body = command if self.body_commands else rotation @ command
        return body / max(1.0, driver.peak_wheel_speed(body) / driver.chassis_max_wheel_speed_rad_s)

    def command(self, data, target, velocity):
        """Track the moving reference, limiting correction speed even when stalled."""
        rotation = self._rotation(data)
        if self.wheel_targets is not None:
            data.ctrl[self.motors] = rotation.T @ self.pending
            return
        # _apply_pose can run several times at the same simulation time.
        # Only the last command of the preceding physics tick was integrated.
        if self.time != data.time:
            self.previous = self.pending
            self.time = data.time
        body = self._body_command(data, target, velocity, rotation)
        delta = body - self.previous
        budget = self.dt * driver.chassis_max_wheel_accel_rad_s2
        self.pending = self.previous + delta / max(1.0, driver.peak_wheel_speed(delta) / budget)
        data.ctrl[self.motors] = rotation.T @ self.pending
