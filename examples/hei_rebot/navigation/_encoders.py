"""HEI odometry from wheel velocity feedback."""

from math import cos, sin

import numpy as np

from ..robot import driver

# SDK least-squares inverse. Adapter signs cancel for x/y, yaw needs SI scaling.
_TO_SI = [
    1 / driver.chassis_linear_speed_scale,
    1 / driver.chassis_linear_speed_scale,
    driver.chassis_max_yaw_rad_s / driver.chassis_yaw_speed_scale,
]
_BODY = np.diag(_TO_SI) @ np.linalg.pinv(driver._WHEELS)


class WheelOdometry:
    """Hold measured pose and twist between host reads. A gap breaks the episode."""

    def __init__(self, tick, dt, wheel_speeds):
        self._tick = tick
        self._dt = dt
        self._wheel_speeds = wheel_speeds
        self._next_sample = 1
        self._pose = np.zeros(3)
        self._unresolved = []
        self.reference_pose = self._pose.copy()
        self.motion_tick = tick
        self.motion_origin = self._pose.copy()
        valid = tick == 0 and dt is not None and 0 < dt <= 1 / driver.max_loop_freq_hz
        self._body = self._measure() if valid else None
        self.last_tick = tick if self._body is not None else None
        # A rounded 30 Hz control interval can straddle two 30 Hz encoder samples.
        self.previous_sample = None

    def _measure(self):
        try:
            speeds = np.asarray(self._wheel_speeds())
        except (OSError, TypeError, ValueError):
            return None
        if speeds.shape != (4,) or speeds.dtype.kind not in "iuf" or not np.isfinite(speeds).all():
            return None
        return _BODY @ speeds

    def sample(self, state, dt):
        tick = state.get("ticks")
        if self._body is None or tick != self._tick + 1 or dt != self._dt:
            self._body = None
            return
        self._tick = tick
        if tick * dt * driver.max_loop_freq_hz + 1e-9 < self._next_sample:
            return
        previous = self._body
        self._body = self._measure()
        if self._body is None:
            return
        elapsed = (tick - self.last_tick) * dt
        self._pose += self._arc((previous + self._body) * (elapsed / 2))
        # Resolve every camera and motion timestamp since the last host sample.
        # Keep references alive for short relative fixes within the same interval.
        for stamp, origin in self._unresolved:
            tail = (tick - stamp) * dt
            at_stamp = self._body + (previous - self._body) * (tail / elapsed)
            origin[:] = self._pose + self._arc(-(at_stamp + self._body) * (tail / 2))
        self._unresolved.clear()
        self.previous_sample = (self.last_tick, previous)
        self.last_tick = tick
        self._next_sample += 1

    def begin_motion(self, tick):
        """Keep the start of this command separate from the last visual calibration."""
        raw = self.at_exposure(tick)
        if raw is None:
            raise ValueError("Wheel odometry unavailable")
        self.motion_tick = tick
        self.motion_origin = raw
        if tick > self.last_tick:
            self._unresolved.append((tick, raw))

    def mark_exposure(self, raw):
        """Pair a verified camera fix with the encoder pose at this tick."""
        self.reference_pose = raw.copy()
        if self._tick > self.last_tick:
            self._unresolved.append((self._tick, self.reference_pose))

    def _arc(self, twist_dt):
        # Integrate along the body arc, expressed in the axes at startup.
        dx, dy, angle = twist_dt
        half = angle / 2
        heading = self._pose[2] + half
        c, s = cos(heading), sin(heading)
        scale = sin(half) / half if half else 1.0
        return np.array([scale * (c * dx - s * dy), scale * (s * dx + c * dy), angle])

    def at_exposure(self, tick):
        """Align to a camera tick by holding the most recent twist for the partial interval.

        Never advance the encoder integrator here. The next sample integrates the
        whole interval once, replacing the short prediction with the measured arc.
        """
        if self.read(tick) is None:
            return None
        return self._pose + self._arc(self._body * ((tick - self.last_tick) * self._dt))

    def read(self, tick):
        return self._pose.tolist() if tick == self._tick and self._body is not None else None

    def body(self, tick):
        return self._body.copy() if tick == self._tick and self._body is not None else np.full(3, np.nan)
