"""Only the low-level velocity reference may read the simulated base joints."""

import math
from functools import cache, partial
from xml.etree.ElementTree import parse

import numpy as np
from scipy.spatial.transform import Rotation

from ..evaluation.contacts import PadGaps
from ..restocking.motion import observed_step
from ..robot.arm_fk import _chains, _origin
from ..robot.channels import CHANNELS, world_velocity
from ..sim import URDF
from .control import ZERO, PredictedCollision, host_action
from .footprint import ARM_MARGIN, LocalFootprint
from .self_mask import link_mask

BASE_RADIUS = 0.43


@cache
def _camera_chain():
    names = (
        "base_footprint_joint",
        "lift_column_joint",
        "lift_joint",
        "front_camera_joint",
        "front_camera_optical_joint",
    )
    joints = {joint.get("name"): joint for joint in parse(URDF).findall("joint")}
    return [
        (joint.find("parent").get("link"), joint.find("child").get("link"), _origin(joint))
        for joint in (joints[name] for name in names)
    ]


@cache
def max_footprint_radius():
    """Bound the XY reach at any joint angle. The carriage only moves vertically."""
    camera = np.linalg.multi_dot([t for _, _, t in _camera_chain()])
    bound = BASE_RADIUS
    for mount, links, pad in _chains().values():
        base = camera @ mount
        shoulder = base @ links[0][0]
        length = sum(np.linalg.norm(origin[:3, 3]) for origin, _ in links[1:]) + np.linalg.norm(pad[:3, 3])
        reach = max(np.linalg.norm(base[:2, 3]), np.linalg.norm(shoulder[:2, 3]) + length)
        bound = max(bound, reach + ARM_MARGIN)
    return math.ceil(bound * 1000) / 1000


def front_calibration(measured):
    """Base to front optical frame from static mounts and the measured lift."""
    edges = _camera_chain().copy()
    parent, child, lift = edges[2]
    lift = lift.copy()
    lift[:3, 3] += lift[:3, 2] * (measured[-1] / 1000)
    edges[2] = parent, child, lift
    camera = np.linalg.multi_dot([t for _, _, t in edges])
    return camera, edges


def front_geometry(frame, measured, *, footprint=None, mask_stride=1):
    """Front extrinsics and arm occlusion from the same encoder sample."""
    camera, edges = front_calibration(measured)
    samples, poses = [], {}
    for side, first in (("right", 0), ("left", 7)):
        pose, links, pad = _chains()[side]
        poses[side, 0] = pose
        points = [pose[:3, 3]]
        joints = zip(links, measured[first : first + 6], strict=True)
        for i, ((origin, axis), angle) in enumerate(joints, 1):
            pose = pose @ origin
            pose[:3, :3] = pose[:3, :3] @ Rotation.from_rotvec(axis * angle).as_matrix()
            poses[side, i] = pose
            points.append(pose[:3, 3])
        points.append((pose @ pad)[:3, 3])
        samples.extend(np.linspace(points[:-1], points[1:], 16).reshape(-1, 3))
    samples = np.asarray(samples)
    reach = samples @ camera[:3, :3].T + camera[:3, 3]
    radius = max(BASE_RADIUS, float(np.linalg.norm(reach[:, :2], axis=1).max()) + ARM_MARGIN)
    if footprint is not None:
        radius = footprint.update(measured, reach[:, :2], radius)
    else:
        radius = math.ceil(1000 * radius) / 1000
    mask = link_mask(frame, poses, measured, stride=mask_stride) if frame is not None else None
    return camera, edges, mask, radius


class StationDrive:
    """Preserve arm, gripper and lift targets, score every physics tick and measure anew."""

    def __init__(self, sim, capture=None, *, sensors=None):
        self.sim = sim
        self.sensors = sensors
        self.motion_check = None
        if sensors is not None:
            if capture is not None:
                raise ValueError("Sensor navigation owns both state and camera capture")
            self._state = sensors.state
            self._capture = sensors.capture
        else:
            self._state = sim.state
            self._capture = sim.capture_frame if capture is None else capture
        self.dt = sim.dt
        self.radius_limit = max_footprint_radius()
        self._footprint = LocalFootprint()

    @property
    def tick(self):
        return self.sim.ticks

    def capture(self):
        return self._capture("front")

    def geometry(self, frame, robot, *, mask_stride=1):
        state = robot if robot is not None else self._state()
        if state["ticks"] != (frame.tick if frame is not None else self.tick):
            raise ValueError("Navigation geometry requires current encoder readings")
        return front_geometry(frame, state["measured"], footprint=self._footprint, mask_stride=mask_stride)

    @property
    def local_outline(self):
        return self._footprint.vertices

    def _delta(self, tick):
        odometry = getattr(self.sim.decisions, "odometry", None)
        return None if odometry is None else odometry.read(tick)

    def read(self):
        if self.sensors is not None:
            odom = self.sensors.odometry
            return self.sensors.relative(self.tick), odom.body(self.tick)
        state = self._state()
        delta = self._delta(state["ticks"])
        vx, vy, wz = state["measured"][-4:-1]
        if delta is None:
            return None, np.array([vx, vy, wz])
        c, s = math.cos(delta[2]), math.sin(delta[2])
        return np.array(delta), np.array([c * vx + s * vy, -s * vx + c * vy, wz])

    def idle_base(self):
        # Zero velocity alone still lets the position servo chase a stale goal.
        self.sim.base_velocity[:] = 0
        if self.sensors is None:
            self.sim.base_goal[:] = self.sim.measured_base

    def prepare(self, command):
        """Finish blocking feedback reads before the session checks the dispatch deadline."""
        if tuple(command) == ZERO:
            # Zeroing the three base channels needs no arm snapshot. Wheel samples still verify rest.
            return partial(self._advance, None)
        state = self._state()
        if tuple(state["names"]) != CHANNELS:
            raise ValueError("Unexpected HEI channel order")
        if self.motion_check is not None:
            if risk := self.motion_check.velocity(state["measured"], self.sim.motion_frame(), command):
                raise PredictedCollision(risk)
        action = host_action(dict(zip(CHANNELS, state["target"], strict=True)), command)
        return partial(self._advance, action)

    def advance(self, command, steps):
        self.prepare(command)(steps)

    def _advance(self, action, steps):
        sim = self.sim
        sim.phase = "move_base"
        try:
            for _ in range(steps):
                if self.sensors is not None:
                    sim.base_velocity[:] = 0 if action is None else world_velocity(action, yaw=0.0)
                else:
                    # Only offline position-servo replay uses the original actuator convention.
                    sim.base_goal[:] = sim.measured_base
                    delta = self._delta(sim.ticks) if action is not None else None
                    sim.base_velocity[:] = world_velocity(action, yaw=delta[2]) if delta is not None else 0
                observed_step(sim)
                if self.sensors is not None and action is not None and self.sensors.odometry.read(self.tick) is None:
                    # A wheel sample can expire before the end of a 30 Hz velocity batch.
                    break
        finally:
            self.idle_base()


class StationNavigation:
    """Keep navigation events in the same station timeline as manipulation."""

    def __init__(self, sim, config, out, *, capture=None, replay=None, sensors=None):
        from ..robot.clearance import Clearance
        from .session import NavigationSession
        from .structures import surveyed_clearance

        self.sim = sim
        self.sensors = sensors
        drive = StationDrive(sim, capture, sensors=sensors)
        self.session = NavigationSession(drive, config, out, replay=replay)
        if sensors is not None and sensors.survey is not None:
            screen = surveyed_clearance(sensors.survey)
        else:
            screen = Clearance(self.session.decks)
        if sensors is not None:
            sensors.motion_check = screen
            sim.motion_sample = sensors.encoders_at
        sim.motion_check = drive.motion_check = screen
        sim.motion_frame = self.motion_frame
        self.idle_base = self.session.drive.idle_base
        self.observe = self.session.observe
        self.candidates = self.session.candidates
        self.record = self.session.record
        self.check_released = self.session.check_released

    def motion_frame(self):
        return self.session._read()[0]

    def arm_mask(self, frame):
        """Reuse the encoder-based mask only for the current front exposure."""
        view = self.session.view
        if view is None or view[0] is not frame:
            return None
        return view[3]

    def navigate(self, *, x, y, yaw):
        sim = self.sim
        sim._guard()
        self.check_released()
        start = sim.ticks
        counts = sim.overlap_steps, sim.other_pad_steps
        sim.pad_gaps = PadGaps()
        sim.stage = "navigate"
        sim.timeline.append(dict(start=start, phase="navigate"))
        result = self.session.navigate(x=x, y=y, yaw=yaw)
        sim.events_log.append(
            dict(
                **result,
                stage="navigate",
                arm=None,
                reference="nav2",
                params=dict(x=x, y=y, yaw=yaw),
                start=start,
                end=sim.ticks,
                overlap_steps=sim.overlap_steps - counts[0],
                other_pad_steps=sim.other_pad_steps - counts[1],
                max_zero_pad_steps=sim.pad_gaps.longest["left"],
                max_zero_pad_steps_by_arm=sim.pad_gaps.longest.copy(),
                executed_steps=sim.ticks - start,
            )
        )
        return result
