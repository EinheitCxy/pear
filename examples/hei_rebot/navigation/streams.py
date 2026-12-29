"""Synchronize footprint and velocity feedback on the simulation clock, without ROS imports."""

import math
from collections import deque


class FootprintStream:
    """The first matching publication can race the end of a costmap update.

    Wait for one more update on both maps before submitting a new action.
    """

    def __init__(self):
        self.poses = deque(maxlen=96)
        self.expect(math.inf, {})

    def expect(self, since, outlines):
        self.since, self.outlines = since, outlines
        self.samples = dict.fromkeys(("global", "local"), (-math.inf, 0))

    def track(self, stamp, pose):
        self.poses.append((stamp, tuple(pose)))

    def _matches(self, name, stamp, points):
        # The published polygon is in map/odom. Use the transform from its
        # header time, never a newer base pose or just one diagonal length.
        pose = next((p for t, p in reversed(self.poses) if t == stamp), None)
        expected = self.outlines[name]
        if pose is None or len(points) != len(expected):
            return False
        x, y, yaw = pose
        c, s = math.cos(yaw), math.sin(yaw)
        return all(
            math.hypot(x + c * a - s * b - u, y + s * a + c * b - v) <= 1e-4
            for (a, b), (u, v) in zip(expected, points, strict=True)
        )

    def observe(self, name, stamp, points):
        last, matches = self.samples[name]
        if not math.isfinite(stamp) or stamp < self.since or stamp <= last:
            return
        if not self.poses or stamp > self.poses[-1][0]:
            # Invalidate confirmation without moving the watermark beyond our clock.
            self.samples[name] = last, 0
            return
        count = matches + 1 if self._matches(name, stamp, points) else 0
        self.samples[name] = stamp, count

    @property
    def ready(self):
        return all(count >= 2 for _, count in self.samples.values())


class TwistStream:
    """Match a private smoother reply to its actual input across asynchronous callbacks."""

    def __init__(self, controller_hz):
        self.period = 1 / controller_hz
        self.now = -math.inf
        self._inputs = deque(maxlen=8)
        self._serial = 0  # Never reuse an outstanding ID, even across goals.
        self.reset()

    def reset(self, accepted_at=None):
        self.accepted_at = accepted_at
        self._inputs.clear()
        self._last_output = -math.inf
        self._consumed = self._serial
        self.latest = None
        self.unmatched = False

    def _valid_stamp(self, stamp):
        if self.accepted_at is None:
            return False
        if not math.isfinite(stamp) or stamp > self.now:
            # A future stamp must neither renew a held velocity nor advance either stream's watermark.
            self._inputs.clear()
            self.latest = None
            self.unmatched = True
            return False
        return stamp >= self.accepted_at

    def raw(self, stamp, velocity):
        if not self._valid_stamp(stamp):
            return None
        if self._inputs and stamp < self._inputs[-1][0]:
            return None
        self._serial += 1
        token = f"hei_raw_{self._serial}"
        self._inputs.append((stamp, velocity, token, self._serial))
        return token

    def smooth(self, stamp, velocity, source):
        if not self._valid_stamp(stamp) or stamp <= self._last_output:
            return
        self._last_output = stamp
        self.latest = None
        self.unmatched = True
        for raw_stamp, raw_velocity, token, serial in reversed(self._inputs):
            if token == source and raw_stamp <= stamp and serial >= self._consumed:
                self.latest = dict(
                    stamp=stamp, velocity=velocity, raw_stamp=raw_stamp, raw_velocity=raw_velocity, raw_id=token
                )
                self.unmatched = False
                self._consumed = serial
                return

    def ready(self, stamp):
        if self.latest is None or self.latest["stamp"] != stamp:
            return False
        # At 30 Hz, consecutive 20 Hz updates can be 66 and 34 ms apart.
        # Allow both to arrive before advancing the clock past the pair.
        return all(
            round(stamp - self._inputs[-i][0], 9) < i * self.period for i in range(1, min(2, len(self._inputs)) + 1)
        )
