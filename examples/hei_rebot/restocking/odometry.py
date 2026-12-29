"""Episode-relative estimates from the HEI world velocity and lift channels."""

import math

from ..robot.channels import GRIPPER_INDEX, VELOCITIES
from ..robot.gripper import RADIUS, TRAVEL_RAD


def _gap_mm(angle):
    if -TRAVEL_RAD <= angle <= 0:
        return round(2 * RADIUS * abs(angle) * 1000, 2)
    return None


def gripper_gap_mm(robot):
    """Nominal separation of the two opposing racks from each public motor angle."""
    return {arm: {key: _gap_mm(robot[key][i]) for key in ("measured", "target")} for arm, i in GRIPPER_INDEX.items()}


def grip_endpoints_mm(command, tracking):
    """Recover the two encoder readings from the final motor channel of a grip command."""
    if not tracking or not tracking.get("requested") or not tracking.get("measured"):
        return None, None
    target = -TRAVEL_RAD if command < 0 else 0.0
    # Both motor deltas are recorded to seven decimals. Reconstruct at that
    # precision so cancellation at fully closed cannot look out of range.
    start = round(target - tracking["requested"][-1], 7)
    end = round(start + tracking["measured"][-1], 7)
    return _gap_mm(start), _gap_mm(end)


def possible_close_gaps_mm(tracking):
    """Display values consistent with two seven-decimal deltas and a zero close target."""
    end = tracking["measured"][-1] - tracking["requested"][-1]
    # Each rounded delta loses at most 0.5e-7 rad. The resulting interval
    # can cross one display boundary or a travel limit (reported as None).
    return {_gap_mm(round(end + error, 7)) for error in (-1e-7, 0, 1e-7)}


def opening_baseline_mm(tracking):
    """Largest display value consistent with a seven-decimal open-command delta."""
    # A stationary jaw at a half-hundredth of a millimetre can round either way
    # when its starting angle is reconstructed from the recorded command.
    travel = round(TRAVEL_RAD + tracking["requested"][-1], 7)
    return _gap_mm(-min(TRAVEL_RAD, travel + 0.5e-7))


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
