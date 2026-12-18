"""Passive HEI trace recording and a simulation-only arm tracking model."""

import json
from contextlib import AbstractContextManager
from math import isfinite
from pathlib import Path

import numpy as np
from hei_robot_mujoco_zmq_protocol import ARM_POSITION_NAMES, STATE_NAMES


class TrackingLog(AbstractContextManager):
    """Tap paired feedback and applied targets from the same control cycle, arms in radians."""

    def __init__(self, path):
        self.path = Path(path)
        self.previous = -np.inf

    def __enter__(self):
        self.stream = self.path.open("x")
        return self

    def __exit__(self, *exc):
        self.stream.close()

    def record(self, time_s, sent_action, observation):
        if not isfinite(time_s) or time_s <= self.previous:
            raise ValueError("Expected increasing time_s")
        try:
            row = dict(
                time_s=float(time_s),
                names=STATE_NAMES,
                target=[float(sent_action[name]) for name in STATE_NAMES],
                measured=[float(observation[name]) for name in STATE_NAMES],
            )
        except KeyError as exc:
            raise ValueError(f"Missing HEI channel {exc}") from exc
        self.stream.write(json.dumps(row, allow_nan=False) + "\n")
        self.previous = time_s


class ArmTracking:
    """Delayed first-order position response, updated once per physics step."""

    def __init__(self, path, initial, timestep):
        if not isfinite(timestep) or timestep <= 0:
            raise ValueError("Invalid timestep")
        fit = json.loads(Path(path).read_text())
        gains = []
        delays = []
        for name in ARM_POSITION_NAMES:
            try:
                row = fit[name]
                alpha, delay, dt, err, baseline = [
                    float(row[field]) for field in ("alpha", "delay_s", "dt_s", "holdout_rmse_rad", "direct_rmse_rad")
                ]
                if "skipped" in row or not (
                    0 < alpha <= 1 and 0 <= delay <= 5 and 0 < dt < np.inf and 0 <= err < baseline < np.inf
                ):
                    raise ValueError
            except (KeyError, ValueError, TypeError) as exc:
                raise ValueError(f"{name} missing, invalid or no improvement on holdout") from exc
            # Preserve the fitted response over one recorded interval under constant command.
            gains.append(1 - (1 - alpha) ** (timestep / dt))
            delays.append(round(delay / timestep))
        self.dt = timestep
        self.gain = np.array(gains)
        self.delay = np.array(delays)
        self.q = np.concatenate([initial["right"], initial["left"]]).astype(float)
        self.v = np.zeros_like(self.q)
        self.position = {"right": self.q[:6], "left": self.q[6:]}
        self.velocity = {"right": self.v[:6], "left": self.v[6:]}
        self.history = np.tile(self.q, (max(delays) + 1, 1))
        self.cursor = 0
        self.columns = np.arange(len(gains))

    def step(self, goals):
        self.history[self.cursor, :6] = goals["right"]
        self.history[self.cursor, 6:] = goals["left"]
        delayed = self.history[self.cursor - self.delay, self.columns]
        self.cursor = (self.cursor + 1) % len(self.history)
        delta = self.gain * (delayed - self.q)
        self.v[:] = delta / self.dt
        self.q += delta
