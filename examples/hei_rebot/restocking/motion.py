"""Map one reference interval to the HEI carriage, lift or left arm."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from ..navigation._encoders import WheelOdometry
from ..robot import driver
from ..robot.arm_fk import straight_path
from ..robot.channels import motor_targets
from ..robot.kinematics import solve_ik
from ..stt import Segment

STAGES = (
    "settle",
    "base_x",
    "base_y",
    "ready",
    "approach",
    "descend",
    "close",
    "test_lift",
    "clear",
    "clear_carton",
    "align",
    "insert",
    "lower",
    "release",
)
CARRIAGE = ("base_x", "base_y", "clear_carton", "align", "insert")
# High-bay reference only. Raise 270 mm on the column, then 255 mm by arm.
LIFT = {"ready": -0.350, "descend": -0.520, "test_lift": -0.250, "lower": -0.280}
CLEAR_RISE_M = 0.255
TRANSFER = ("clear_carton", "align", "insert", "lower")
DOWN = Rotation.from_euler("z", 90, degrees=True) * Rotation.from_matrix(np.diag([1, -1, -1]))
NOMINAL_SLOT = np.array([0.535, 0.13])


@dataclass
class Motion:
    channel: str
    points: np.ndarray
    opening: float
    phase: str
    arm: str = "left"
    lift_target_mm: float | None = None
    lift_speed_scale: float = 1.0

    @property
    def steps(self):
        return len(self.points)


def ramp(start, end, n, smooth=True):
    t = np.arange(1, n + 1)[:, None] / n
    if smooth:
        t = t * t * (3 - 2 * t)
    return np.atleast_1d(start) + (np.atleast_1d(end) - np.atleast_1d(start)) * t


def duration(seconds, dt):
    return max(1, int(np.ceil(seconds / dt - 1e-9)))


def pose(s):
    origin, rotation = s.pose("left")
    return np.r_[origin, rotation.as_quat()]


def anchor(s, name):
    # Only the insertion endpoint uses the estimated shelf depth.
    x, y = s.slot
    if name == "insert":
        x += s.registration
    return np.array([x, y, s.slot_z, 0, 0, 0, 1])


def reference(s, name, endpoint):
    start = pose(s)
    delta = np.asarray(endpoint) - start[:3]
    if name in CARRIAGE:
        # Limit the first loaded lateral acceleration as we leave the carton.
        factor = 2.6 if name == "clear_carton" else 2.5
        seconds = factor * np.linalg.norm(delta) / driver.chassis_max_linear_m_s
    else:
        seconds = 1.5 * abs(delta[2]) / 0.18
    steps = duration(seconds, s.dt)
    path = np.vstack([start[:3], ramp(start[:3], endpoint, steps)])
    return Segment(
        np.arange(steps + 1) * s.dt,
        np.column_stack([path, np.tile(start[3:], (steps + 1, 1))]),
        anchor(s, name),
        np.zeros(steps + 1),
    )


def transfer(s, name, offset, speed, source):
    """Execute only the still-missing displacement on a retry."""
    current = pose(s)
    if name == "lower" and np.any(offset[:2]) or name != "lower" and offset[2]:
        raise ValueError("offset_outside_motion_plane")
    if source == "script":
        end = current[:3].copy()
        if name == "clear_carton":
            end[1] += s.slot[1] - s.script_reach_xy[1] - s.base_goal[1]
        elif name == "align":
            end[0] += 0.30 - s.script_reach_xy[0] - s.base_goal[0]
        elif name == "insert":
            end[:2] += s.slot + [s.registration, 0] - s.script_reach_xy - s.base_goal[:2]
        else:
            end[2] += s.lower_m - s.height_mm / 1000
        # A generated reference starts at the current pose. Correct its endpoint,
        # so reusing a calibration never causes an initial move in reverse.
        demo = reference(s, name, end + offset)
        offset = [0.0, 0.0, 0.0]
    else:
        demo = s.demos[name]
    live = anchor(s, name)
    adapted = demo.adapt(live_anchor=live, start=current, offset_xyz=offset, speed_scale=speed, dt=s.dt)
    if np.any(adapted.gripper) or np.any(abs(adapted.poses[:, 3:] @ current[3:]) < 1 - 1e-8):
        raise ValueError("changed_grip_or_rotation")
    path = adapted.poses[1:, :3] - current[:3]
    if s.retries.get(name) or (s.decisions and name in s.decisions.completed):
        # Reconnecting to the old start here would pull the bottle back out of the shelf.
        distance = np.linalg.norm(path[-1])
        rate = 0.18 if name == "lower" else 0.04
        n = duration(1.5 * distance / rate / speed, s.dt)
        path = ramp(np.zeros(3), path[-1], n)
    if name == "lower":
        if np.max(abs(path[:, :2])) > 0.002:
            raise ValueError("horizontal_lowering")
        if source == "script":
            return lift_motion(s, name, s.height_mm + path[-1, 2] * 1000, 0, speed)
        return Motion("lift", path[:, 2:] + s.height_mm / 1000, 0, name)
    if np.max(abs(path[:, 2])) > 0.002:
        raise ValueError("vertical_transfer")
    return Motion("base", s.base_goal + np.column_stack([path[:, :2], np.zeros(len(path))]), 0, name)


def plan(s, name, speed, offset, source):
    if name in TRANSFER:
        return [transfer(s, name, offset, speed, source)]
    if np.any(offset) or source != "script":
        raise ValueError("fixed_reference")
    if speed > 1:
        raise ValueError("speed_limit")
    if name in ("settle", "close", "release") and speed != 1:
        raise ValueError("fixed_duration")

    def stationary(phase, seconds, opening):
        return Motion("hold", np.zeros((duration(seconds, s.dt), 0)), opening, phase)

    grip = s.opening["left"]
    if name == "settle":
        return [stationary(name, 0.3, grip)]
    if name == "close":
        return [stationary(name, 0.95, 0)]
    if name == "release":
        return [stationary(name, 0.45, 0.9), lift_motion(s, "retract", -215, 0.9), stationary("verify", 2.5, 0.9)]
    if name == "clear":
        from ..navigation.hei import front_calibration

        target = motor_targets(s)
        camera, _ = front_calibration(target)
        steps = duration(1.5 * CLEAR_RISE_M / 0.10 / speed, s.dt)
        points = straight_path("left", target, camera, [0, 0, CLEAR_RISE_M], DOWN, ramp(0, 1, steps)[:, 0])
        return [Motion("arm", points, grip, name)]
    if name in CARRIAGE:
        dest = s.base_goal.copy()
        axis = int(name == "base_y")
        dest[axis] = s.initial[axis] - s.script_reach_xy[axis]
        n = duration(1.5 * np.linalg.norm(dest - s.base_goal) / driver.chassis_max_linear_m_s / speed, s.dt)
        return [Motion("base", ramp(s.base_goal, dest, n), grip, name)]
    if name == "approach":
        s.fk.qpos[:] = s.data.qpos
        q = solve_ik(
            s.model,
            s.fk,
            s.arms["left"],
            s.pads["left"],
            np.array([0, -2.5, -1.5, 0.53, 0, 0]),
            [*s.initial[:2], s.approach_z],
            DOWN,
        )
        start = s.goals["left"]
        n = duration(1.5 * max(abs(q - start)) / 0.9 / speed, s.dt)
        return [Motion("arm", ramp(start, q, n), 1.0, name), stationary(name, 0.6, 1.0)]
    motions = [lift_motion(s, name, LIFT[name] * 1000, grip, speed)]
    dwell = {"ready": 0.6, "descend": 0.6, "test_lift": 0.5}.get(name)
    if dwell:
        motions.append(stationary(name, dwell, grip))
    return motions


def lift_motion(s, name, target_mm, opening, speed=1.0):
    path = driver.lift_path(s.height_mm, target_mm, s.dt, speed_scale=speed)
    positions = np.fromiter((z / 1000 for z, _ in path), dtype=float)
    return Motion("lift", positions[:, None], opening, name, lift_target_mm=target_mm, lift_speed_scale=speed)


def _smooth_path(start, points, width):
    """Average delayed copies of a position path, preserving both stationary endpoints."""
    path = np.vstack((start, points))
    padded = np.pad(path, ((width - 1, width - 1), (0, 0)), mode="edge")
    total = np.cumsum(padded - start, axis=0)
    result = start + (total[width:] - total[:-width]) / width
    result[-1] = points[-1]
    return result


def base_path(start, delta, dt):
    distance, angle = np.linalg.norm(delta[:2]), abs(delta[2])
    yaw = angle / driver.chassis_max_yaw_rad_s
    linear = np.sqrt(2) * driver.chassis_linear_speed_scale * distance
    wheel_travel = linear + driver.chassis_yaw_speed_scale * yaw
    # The cubic ramp peaks at 1.5/T, with acceleration 6/T². Rotating the
    # world velocity into the chassis frame adds a further |v| * |yaw rate|.
    acceleration = 6 * wheel_travel + 1.5**2 * linear * angle
    seconds = max(
        1.5 * distance / driver.chassis_max_linear_m_s,
        1.5 * yaw,
        1.5 * wheel_travel / driver.chassis_max_wheel_speed_rad_s,
        np.sqrt(acceleration / driver.chassis_max_wheel_accel_rad_s2),
    )
    return ramp(start, start + delta, duration(seconds, dt))


def _limit_base(start, points, dt):
    wheels = driver.wheel_speeds(start, points, dt)
    accel = np.diff(wheels, axis=0, prepend=np.zeros((1, 4)), append=np.zeros((1, 4))) / dt
    if np.max(abs(accel)) > driver.chassis_max_wheel_accel_rad_s2 + 1e-7:
        # A symmetric velocity ramp also handles abrupt joints in imported trajectories.
        span = np.ptp(np.vstack((np.zeros(4), wheels)), axis=0).max()
        width = duration(span / driver.chassis_max_wheel_accel_rad_s2, dt)
        points = _smooth_path(start, points, width)
        wheels = driver.wheel_speeds(start, points, dt)
        accel = np.diff(wheels, axis=0, prepend=np.zeros((1, 4)), append=np.zeros((1, 4))) / dt
    if np.max(abs(wheels)) > driver.chassis_max_wheel_speed_rad_s + 1e-7:
        raise ValueError("wheel_speed")
    if np.max(abs(accel)) > driver.chassis_max_wheel_accel_rad_s2 + 1e-7:
        raise ValueError("wheel_acceleration")
    return points


def preflight(s, motions):
    """Validate actuator targets, without consulting object state or fixture geometry."""
    for motion in motions:
        if motion.channel == "hold":
            continue
        points = motion.points
        if not np.isfinite(points).all():
            raise ValueError("invalid_target")
        if motion.channel == "arm":
            start = s.goals[motion.arm]
            rates = np.asarray(driver.arm_velocity_limit_rad_s)
            low, high = driver.arm_bounds(motion.arm)
        elif motion.channel == "base":
            start = s.base_goal
            points = motion.points = _limit_base(start, points, s.dt)
            rates = np.array([driver.chassis_max_linear_m_s] * 2 + [driver.chassis_max_yaw_rad_s])
        else:
            start = np.array([s.height_mm / 1000])
            low, high = driver.lift_min_height_mm / 1000, driver.lift_max_height_mm / 1000
            lead = driver.lift_lead_mm_per_rev / (2000 * np.pi)
            rates = driver.lift_max_speed_rad_s * lead
            if motion.phase == "lower" and np.max(abs(np.diff(points[:, 0], prepend=start[0]))) > rates * s.dt + 1e-10:
                # A demonstration carries its own timing, unlike a scalar position command.
                motion.points = points = _smooth_path(
                    start, points, duration(np.ptp(np.r_[start, points[:, 0]]) / rates, s.dt)
                )
        if motion.channel != "base" and (np.any(points < low) or np.any(points > high)):
            raise ValueError("joint_limit")
        velocity = np.diff(points, axis=0, prepend=start[None]) / s.dt
        if np.any(abs(velocity) > rates + 1e-7):
            raise ValueError("speed_limit")
        if (
            motion.channel == "base"
            and np.max(np.linalg.norm(velocity[:, :2], axis=1)) > driver.chassis_max_linear_m_s + 1e-7
        ):
            raise ValueError("base_speed")


def _record_evidence(record):
    # Cells translate bad program inputs to ValueError. Private scoring errors belong to the runner.
    try:
        record()
    except (ValueError, LookupError, TypeError, ArithmeticError, RecursionError) as exc:
        raise RuntimeError("Order evidence collection failed") from exc


def observed_step(sim):
    """Share one measurement clock across motion and optional inference waits."""
    decisions = getattr(sim, "decisions", None)
    score = decisions.order_score if decisions else None
    if score is not None:
        _record_evidence(score.begin)
    sim._step()
    if (odometry := getattr(decisions, "odometry", None)) is not None:
        reading = {"ticks": sim.ticks} if isinstance(odometry, WheelOdometry) else sim.state()
        odometry.sample(reading, getattr(sim, "dt", None))
    if score is not None:
        _record_evidence(score.observe)


def run_motion(s, motion):
    s.phase = motion.phase
    s.opening[motion.arm] = motion.opening
    if motion.phase in TRANSFER:
        start = pose(s)
        base, height = s.base_goal.copy(), s.height_mm / 1000
    if motion.channel == "lift":
        s.lift_speed_scale = motion.lift_speed_scale
    poses = []
    for point in motion.points:
        if motion.channel == "base":
            s.base_velocity[:] = (point - s.base_goal) / s.dt
            s.base_goal[:] = point
        elif motion.channel == "lift":
            if s.bus is not None and motion.lift_target_mm is not None:
                # The bus carries height.pos. The ideal path only sets the run
                # duration here. The host closes the loop on measured height.
                s.height_mm = motion.lift_target_mm
            else:
                s.lift_velocity = (point[0] - s.height_mm / 1000) / s.dt
                s.height_mm = float(point[0] * 1000)
        elif motion.channel == "arm":
            s.goals[motion.arm] = point.copy()
        observed_step(s)
        if motion.phase in TRANSFER:
            poses.append(pose(s))
    if poses:
        sample = Segment(
            np.arange(len(poses) + 1) * s.dt,
            np.vstack([start, poses]),
            anchor(s, motion.phase),
            np.full(len(poses) + 1, motion.opening),
        )
        s.attempts[f"{motion.phase}-{s.ticks}"] = sample
        if s.retries.get(motion.phase) or (s.decisions and motion.phase in s.decisions.completed):
            s.recorded.pop(motion.phase, None)
        else:
            # Dynamic finger deflection belongs in the observation, never in the
            # next episode's base or lift command. Reconstruct the commanded TCP.
            commanded = np.tile(start, (len(poses) + 1, 1))
            if motion.channel == "base":
                commanded[1:, :2] += motion.points[:, :2] - base[:2]
            else:
                commanded[1:, 2] += motion.points[:, 0] - height
            s.recorded[motion.phase] = Segment(sample.times, commanded, sample.anchor, sample.gripper)
    s.base_velocity[:] = 0
    s.lift_velocity = 0.0
