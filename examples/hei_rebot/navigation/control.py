"""Single-consumer HEI navigation commands and measured completion."""

from math import hypot, isfinite, remainder, tau
from numbers import Real

import numpy as np

from ..robot.channels import complete_action, host_velocity
from ..robot.driver import chassis_max_linear_m_s, chassis_max_yaw_rad_s

MAX_AGE = 0.15  # seconds in the shared controller clock
XY_TOLERANCE = 0.04
YAW_TOLERANCE = 0.05
ZERO = (0.0, 0.0, 0.0)


class MotorFeedbackUnavailable(ValueError):
    """The current HEI sample cannot be used for geometry or motion."""


class PredictedCollision(ValueError):
    """A requested velocity would sweep the HEI through measured structure."""


def _finite(value):
    try:
        return isinstance(value, Real) and not isinstance(value, bool) and isfinite(value)
    except OverflowError:
        return False


def _triple(values):
    if isinstance(values, np.ndarray):
        values = values.tolist()
    if not isinstance(values, tuple | list) or len(values) != 3 or not all(map(_finite, values)):
        raise ValueError("Expected three finite numbers")
    return tuple(map(float, values))


def _bounded(velocity):
    x, y, omega = _triple(velocity)
    speed = hypot(x, y)
    if speed > chassis_max_linear_m_s:
        scale = chassis_max_linear_m_s / speed
        x, y = x * scale, y * scale
    return x, y, max(-chassis_max_yaw_rad_s, min(chassis_max_yaw_rad_s, omega))


def host_action(previous, velocity):
    """The source is already in base_footprint, so apply only the SDK signs and scale."""
    return complete_action(previous, host_velocity(*_bounded(velocity), yaw=0.0))


class VelocityLease:
    """One PEAR writer. The action owner supplies a fresh goal ID and handles disconnects."""

    def __init__(self):
        self._goal_id = None
        self._active = False
        self._input_serial = 0
        self._input = None

    def match_input(self, goal_id, response):
        """A repeated smoother token must refer to the same controller sample, including on replay."""
        if "velocity" not in response:
            return not any(k in response for k in ("raw_id", "raw_stamp", "raw_velocity"))
        token = response.get("raw_id")
        stamp = response.get("raw_stamp")
        if not isinstance(token, str) or not token.startswith("hei_raw_") or not _finite(stamp):
            return False
        try:
            serial = int(token[8:])
            source = goal_id, stamp, _triple(response.get("raw_velocity"))
        except ValueError:
            return False
        if token != f"hei_raw_{serial}" or serial <= 0 or serial < self._input_serial:
            return False
        if serial == self._input_serial:
            return source == self._input
        self._input_serial, self._input = serial, source
        return True

    def start(self, goal_id: str, now: float):
        if self._goal_id is not None:
            raise RuntimeError("Previous goal has not released the base")
        if not isinstance(goal_id, str) or not goal_id.strip() or not _finite(now) or now < 0:
            raise ValueError("Invalid goal ID or start time")
        self._goal_id = goal_id
        self._active = True
        self._now = self._raw_stamp = now
        self._stamp = -1.0
        self._velocity = ZERO

    def _advance(self, now):
        if not self._active:
            return False
        if not _finite(now) or now < self._now:
            self.revoke()
            return False
        self._now = now
        return True

    def update(self, goal_id: str, *, stamp: float, raw_stamp: float, velocity, now: float) -> bool:
        if not self._advance(now) or goal_id != self._goal_id:
            return False
        # The smoother may publish several outputs from one input, but cannot extend its deadline.
        if not (
            _finite(stamp)
            and _finite(raw_stamp)
            and self._raw_stamp <= raw_stamp <= stamp <= now < raw_stamp + MAX_AGE
            and self._stamp < stamp
        ):
            return False
        try:
            self._velocity = _bounded(velocity)
        except ValueError:
            return False
        self._stamp, self._raw_stamp = stamp, raw_stamp
        return True

    def sample(self, now: float):
        if self._advance(now) and now < self._raw_stamp + MAX_AGE:
            return self._velocity
        return ZERO

    def discard(self, now: float):
        """Keep the action owner but require a new upstream command after a geometry change."""
        if self._advance(now):
            self._stamp = self._raw_stamp = now
            self._velocity = ZERO

    def revoke(self):
        self._active = False
        self._velocity = ZERO

    def release(self):
        """Called only after the owner has confirmed terminal state and measured rest."""
        if self._active:
            raise RuntimeError("Revoke navigation before releasing the base")
        self._goal_id = None


def receipt(*, receipt_id, target, measured, stopped, status, reason):
    """The session validates the action, map and pose age. Only a stopped pose is final."""
    if status not in ("reached", "failed", "canceled", "unavailable"):
        raise ValueError("Unknown navigation status")
    if stopped is not None and not isinstance(stopped, bool):
        raise ValueError("Expected a measured stop flag or None")
    if not ((isinstance(receipt_id, str) and receipt_id.strip()) or (type(receipt_id) is int and receipt_id > 0)):
        raise ValueError("Invalid receipt ID")
    if reason is not None and not isinstance(reason, str):
        raise ValueError("Invalid navigation reason")

    target = list(_triple(target))
    measured = None if measured is None else list(_triple(measured))
    if not stopped:
        measured = None
    error = None
    if measured is not None:
        error = [a - b for a, b in zip(target, measured, strict=True)]
        if not all(map(isfinite, error)):
            raise ValueError("Non-finite navigation error")
        error[2] = remainder(error[2], tau)
    if status == "reached":
        if not stopped:
            status, reason = "failed", "stop_unconfirmed"
        elif error is None:
            status, reason = "failed", "pose_unavailable"
        elif hypot(*error[:2]) > XY_TOLERANCE or abs(error[2]) > YAW_TOLERANCE:
            status, reason = "failed", "outside_tolerance"
    return dict(
        receipt_id=receipt_id,
        frame="map",
        target=target,
        measured=measured,
        error=error,
        stopped=stopped,
        status=status,
        reason=reason,
    )
