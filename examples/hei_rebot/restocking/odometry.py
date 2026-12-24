"""Episode-relative estimates from the HEI world velocity and lift channels."""

import math

from ..robot.channels import VELOCITIES
from ..robot.gripper import RADIUS, TRAVEL_RAD


def gripper_gap_mm(robot):
    """Nominal separation of the two opposing racks from each public motor angle."""

    def gap(angle):
        if -TRAVEL_RAD <= angle <= 0:
            return round(2 * RADIUS * abs(angle) * 1000, 2)
        return None

    return {arm: {key: gap(robot[key][i]) for key in ("measured", "target")} for arm, i in (("right", 6), ("left", 13))}


class Odometry:
    """Integrate post-step velocities. An unobserved interval breaks continuity."""

    def __init__(self, tick):
        self.tick = tick
        self.pose = [0.0] * 3

    def sample(self, state, dt):
        tick = state["ticks"]
        if self.pose is None or tick != self.tick + 1 or dt is None or not 0 < dt < math.inf:
            self.pose = None
            return
        channels = dict(zip(state["names"], state["measured"], strict=True))
        velocity = [channels[k] for k in VELOCITIES]
        if not all(map(math.isfinite, velocity)):
            self.pose = None
            return
        self.pose = [x + dt * v for x, v in zip(self.pose, velocity, strict=True)]
        self.tick = tick

    def read(self, tick):
        if self.pose is None or tick != self.tick:
            return None
        return [round(x, 7) for x in self.pose]


def tracking(source, requested, start, end):
    measured = error = None
    if start is not None and end is not None:
        measured = [round(b - a, 7) for a, b in zip(start, end, strict=True)]
        error = [round(r - m, 7) for r, m in zip(requested, measured, strict=True)]
    return dict(source=source, requested=requested, measured=measured, error=error)
