"""HEI nominal host limits. Source: lipengdong/hei-rebot-lift, config_hei_rebot_lift.py and hei_rebot_lift.py."""

from math import ceil, pi

import numpy as np

arm_velocity_limit_rad_s = (3.0, 3.0, 3.0, 1.8, 2.5, 2.5)
arm_kp_apr = (150.0, 200.0, 200.0, 45.0, 50.0, 50.0)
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
lift_max_speed_rad_s = 18.0
lift_max_accel_rad_s2 = 30.0
lift_position_kp_rad_s_per_mm = 0.45
lift_position_tolerance_mm = 1.0
lift_min_height_mm = -700.0
lift_max_height_mm = 0.0
max_loop_freq_hz = 30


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
    change = lift_max_accel_rad_s2 * period * dt
    speed_limit = lift_max_speed_rad_s * min(1.0, speed_scale)
    for tick in range(ceil(60 / dt)):
        if tick % period == 0:
            error = target_mm - height
            desired = 0.0
            if abs(error) >= lift_position_tolerance_mm:
                desired = np.clip(error * lift_position_kp_rad_s_per_mm / lift_up_sign, -speed_limit, speed_limit)
            velocity += float(np.clip(desired - velocity, -change, change))
        speed = velocity * lift_up_sign * lift_lead_mm_per_rev / (2 * pi)
        height += dt * speed
        yield height, speed
        if speed == 0 and abs(height - target_mm) < lift_position_tolerance_mm:
            return
    raise RuntimeError("Lift did not settle")
