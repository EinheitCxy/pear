"""HEI nominal host limits. Source: lipengdong/hei-rebot-lift, config_hei_rebot_lift.py and hei_rebot_lift.py."""

from math import ceil, pi

import numpy as np

arm_velocity_limit_rad_s = (3.0, 3.0, 3.0, 1.8, 2.5, 2.5)
# Nominal ACC and DEC register settings. Firmware response is not measured.
arm_acc = (2.0, 2.0, 2.0, 2.0, 2.0, 2.0)
arm_dec = (-2.0, -2.0, -2.0, -2.0, -2.0, -2.0)
gripper_force_velocity = 1000.0
gripper_current = 500.0
chassis_linear_speed_scale = 9.0
chassis_yaw_speed_scale = 3.0
chassis_max_wheel_speed_rad_s = 9.0
chassis_max_wheel_accel_rad_s2 = 8.0
chassis_max_linear_m_s = 0.30
chassis_max_yaw_rad_s = pi / 6
_WHEELS = np.array([[-1, -1, -1], [-1, 1, -1], [1, 1, -1], [1, -1, -1]])
right_arm_min_rad = (-0.3, -3.14, -3.14, -1.4, -1.57, -3.14, -4.5)
right_arm_max_rad = (1.5, 0.0, 0.0, 1.57, 1.57, 3.14, 0.0)
left_arm_min_rad = (-1.5, -3.14, -3.14, -1.4, -1.57, -3.14, -4.5)
left_arm_max_rad = (0.3, 0.0, 0.0, 1.57, 1.57, 3.14, 0.0)
lift_up_sign = -1.0
lift_lead_mm_per_rev = 10.0
lift_mm_per_rad = lift_up_sign * lift_lead_mm_per_rev / (2 * pi)
lift_max_speed_rad_s = 18.0
lift_max_accel_rad_s2 = 30.0
lift_position_kp_rad_s_per_mm = 0.45
lift_position_tolerance_mm = 1.0
lift_min_height_mm = -700.0
lift_max_height_mm = 0.0
max_loop_freq_hz = 30


def profile(*, bus_enabled: bool) -> str:
    return "hei-sdk-v2" if bus_enabled else "hei-sdk-v1"


def arm_bounds(arm):
    """SDK position limits of the six arm axes, excluding the gripper."""
    if arm == "left":
        return left_arm_min_rad[:6], left_arm_max_rad[:6]
    if arm == "right":
        return right_arm_min_rad[:6], right_arm_max_rad[:6]
    raise ValueError("Expected left or right arm")


def peak_wheel_speed(body):
    """Maximum absolute RF/RR/LR/LF speed for a chassis-frame twist."""
    x, y, omega = body
    return chassis_linear_speed_scale * (abs(x) + abs(y)) + chassis_yaw_speed_scale * abs(omega) / chassis_max_yaw_rad_s


def wheel_speeds(start, points, dt):
    """World path to RF, RR, LR, LF. HEI's adapter normalizes yaw, the SDK applies gain 3."""
    velocity = np.diff(points, axis=0, prepend=[start]) / dt
    yaw = np.r_[start[2], points[:-1, 2]]
    c, s = np.cos(yaw), np.sin(yaw)
    x, y, omega = velocity.T
    # Body velocities already include the two negative teleop input signs.
    body = np.column_stack((c * x + s * y, -s * x + c * y, omega / chassis_max_yaw_rad_s))
    return (body * [chassis_linear_speed_scale, chassis_linear_speed_scale, chassis_yaw_speed_scale]) @ _WHEELS.T


def lift_command(target_mm, measured_mm, previous_rad_s, elapsed_s, speed_scale=1.0):
    """HEI _LiftRuntime.command_position for a connected, homed lift with healthy IO."""
    error = target_mm - measured_mm
    speed_limit = lift_max_speed_rad_s * min(1.0, speed_scale)
    desired = 0.0
    if abs(error) >= lift_position_tolerance_mm:
        desired = max(-speed_limit, min(speed_limit, error * lift_position_kp_rad_s_per_mm / lift_up_sign))
    change = lift_max_accel_rad_s2 * elapsed_s
    return previous_rad_s + max(-change, min(change, desired - previous_rad_s))


def lift_path(start_mm, target_mm, dt, *, speed_scale=1.0):
    """Integrate host lift commands under ideal shaft speed tracking. Yield mm, mm/s."""
    if not all(lift_min_height_mm <= x <= lift_max_height_mm for x in (start_mm, target_mm)):
        raise ValueError("Lift position outside driver range")
    if not 0 < dt <= 1 / max_loop_freq_hz:
        raise ValueError("Expected physics timestep shorter than a host cycle")
    height = start_mm
    velocity = 0.0
    # Start from a stationary, already connected host and a previous zero command.
    period = ceil(1 / (max_loop_freq_hz * dt))
    for tick in range(ceil(60 / dt)):
        if tick % period == 0:
            velocity = lift_command(target_mm, height, velocity, period * dt, speed_scale)
        speed = velocity * lift_mm_per_rad
        height += dt * speed
        yield height, speed
        if speed == 0 and abs(height - target_mm) < lift_position_tolerance_mm:
            return
    raise RuntimeError("Lift did not settle")
