"""Offline command assembly in HEI_Rebot_Lift.action_features order."""

from collections.abc import Mapping
from math import cos, isfinite, sin
from numbers import Real

_ARM = ("joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6", "gripper")
VELOCITIES = ("x.vel", "y.vel", "theta.vel")
CHANNELS = tuple(f"{side}_{joint}.pos" for side in ("right", "left") for joint in _ARM) + VELOCITIES + ("height.pos",)
GRIPPER_INDEX = {arm: CHANNELS.index(f"{arm}_gripper.pos") for arm in ("right", "left")}


def motor_targets(sim) -> list[float]:
    """Commanded positions, body velocity and lift in the same order as CHANNELS."""
    from .gripper import TRAVEL_RAD

    target = []
    for side in ("right", "left"):
        target.extend(sim.goals[side].tolist())
        target.append(-TRAVEL_RAD * sim.opening[side])
    target.extend(sim.base_velocity.tolist())
    target.append(float(sim.height_mm))
    return target


def complete_action(previous: Mapping[str, float], patch: Mapping[str, float]) -> dict[str, float]:
    """Hold prior positions and require an explicit base velocity on each command."""
    for source, values in (("previous", previous), ("patch", patch)):
        if not isinstance(values, Mapping):
            raise ValueError(f"{source} must be a channel mapping")
        for name, value in values.items():
            if name not in CHANNELS:
                raise ValueError(f"Unknown channel in {source}: {name!r}")
            if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
                raise ValueError(f"Expected finite number for {source} channel {name}")
    missing = [name for name in CHANNELS if name not in previous]
    if missing:
        raise ValueError(f"Missing previous channels: {', '.join(missing)}")
    return {name: float(patch.get(name, 0.0 if name in VELOCITIES else previous[name])) for name in CHANNELS}


def host_velocity(vx, vy, omega, *, yaw):
    """World SI to nominal HEI host inputs, before saturation and wheel slew."""
    from .driver import chassis_max_yaw_rad_s

    if not all(isfinite(x) for x in (vx, vy, omega, yaw)):
        raise ValueError("Expected finite world velocity and yaw")
    c, s = cos(yaw), sin(yaw)
    return {"x.vel": -c * vx - s * vy, "y.vel": s * vx - c * vy, "theta.vel": omega / chassis_max_yaw_rad_s}


def world_velocity(observation, *, yaw):
    """Invert nominal SDK signs with an independently measured heading (rad)."""
    from .driver import chassis_max_yaw_rad_s

    x, y, w = (observation[k] for k in VELOCITIES)
    if not all(isfinite(v) for v in (x, y, w, yaw)):
        raise ValueError("Expected finite base observation and yaw")
    c, s = cos(yaw), sin(yaw)
    return -c * x + s * y, -s * x - c * y, w * chassis_max_yaw_rad_s


def observation(state, frames, *, now, max_age, max_skew, yaw, sample_times):
    """Validate an offline capture in a common monotonic clock. No synthesized timestamps."""
    import numpy as np

    from ..perception.camera import CAMERAS

    if set(frames) != set(CAMERAS) or any(
        not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.shape != (480, 640, 3)
        for image in frames.values()
    ):
        raise ValueError("Expected three HEI 640x480 RGB frames")
    if set(sample_times) != set((*CHANNELS, *CAMERAS, "yaw")):
        raise ValueError("Missing or unknown sensor timestamp")
    if (
        not all(
            isinstance(t, Real) and not isinstance(t, bool) and isfinite(t)
            for t in (now, max_age, max_skew, *sample_times.values())
        )
        or min(max_age, max_skew) < 0
    ):
        raise ValueError("Invalid timestamp or time tolerance")
    oldest, latest = min(sample_times.values()), max(sample_times.values())
    if latest > now:
        raise ValueError("Sensor sample in the future")
    if now - oldest > max_age:
        raise ValueError("Sensor sample is stale")
    if latest - oldest > max_skew:
        raise ValueError("Excessive sensor skew")
    measured = complete_action(state, {})
    measured.update(zip(VELOCITIES, world_velocity(state, yaw=yaw), strict=True))
    return dict(measured=measured, yaw=yaw, sample_times=dict(sample_times), rgb={k: frames[k].copy() for k in CAMERAS})
