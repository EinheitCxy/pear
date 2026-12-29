"""Privileged sensing for the mixed HEI supermarket aisle and supply carton."""

from collections import deque
from typing import NamedTuple

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from ..evaluation.contacts import ContactLog, PadGaps
from ..evaluation.order import window_steps
from ..evaluation.probe import CartonProbe, contact_settings
from .drive import BaseDrive, JointDrive


class MotorPacket(NamedTuple):
    base_goal: np.ndarray
    base_velocity: np.ndarray
    joints: np.ndarray  # left J1-6, right J1-6 (rad) and lift (m)
    opening: dict
    lift_speed_scale: float


class FixtureBounds:
    """Exact minimum signed AABB gap against the static fixture geometry."""

    def __init__(self, center, half):
        self.center = center
        self.half = half
        self.anchor = None

    def minimum(self, center, half):
        # Each robot box face may move by at most the margin between refreshes.
        # A pair more than two margins above the minimum cannot become the closest.
        margin = 0.025
        if self.anchor is None or (abs(center - self.anchor) + abs(half - self.radius)).max() > margin:
            self.anchor, self.radius = center.copy(), half.copy()
            low = (center - half).min(axis=0)
            high = (center + half).max(axis=0)
            lower = (np.maximum(low - self.center, self.center - high) - self.half).max(axis=1)
            nearest = lower.argmin()
            bound = (abs(center - self.center[nearest]) - half - self.half[nearest]).max(axis=1).min()
            subset = np.flatnonzero(lower <= bound + 2 * margin)
            gap = (abs(center[:, None] - self.center[subset]) - half[:, None] - self.half[subset]).max(axis=2)
            self.robot, local = np.nonzero(gap <= gap.min() + 2 * margin)
            self.static = subset[local]
            return float(gap.min())
        gap = abs(center[self.robot] - self.center[self.static]) - half[self.robot] - self.half[self.static]
        return float(gap.max(axis=1).min())


class DisplayBroadphase:
    """Cull distant, independently sleeping displays on an episode-owned store."""

    def __init__(self, model, displays):
        # Express the union of each body's solid geometry in its local frame.
        solid = (model.geom_contype | model.geom_conaffinity) != 0
        bodies = model.geom_bodyid[solid]
        boxes = model.geom_aabb[solid]
        axes = Rotation.from_quat(model.geom_quat[solid][:, [1, 2, 3, 0]]).as_matrix()
        center = model.geom_pos[solid] + np.einsum("ijk,ik->ij", axes, boxes[:, :3])
        half = np.einsum("ijk,ik->ij", abs(axes), boxes[:, 3:]) + np.maximum(0, model.geom_margin[solid, None])
        self.half = np.zeros((model.nbody, 3))
        np.maximum.at(self.half, bodies, abs(center) + half)
        self.dynamic = (model.body_treeid >= 0) & self.half.any(axis=1)
        self.displays = np.asarray(displays, dtype=np.int32)
        self.trees = model.body_treeid[self.displays]
        self.anchor = None

    def _distant(self, data):
        # A sleeping island can wake as a unit. Retain multi-tree islands.
        solo = data.tree_asleep[self.trees] == self.trees
        center = data.xpos
        half = np.einsum("ijk,ik->ij", abs(data.xmat.reshape(-1, 3, 3)), self.half)
        if self.anchor is not None and np.array_equal(solo, self.solo) and np.array_equal(data.body_awake, self.awake):
            if np.all(abs(center - self.anchor) + abs(half - self.extent) <= self.padding):
                return self.far

        # Sleeping doors and products rarely move. A smaller cache allowance
        # avoids expanding a closed door across whole rows of bottles.
        self.awake = data.body_awake.copy()
        self.padding = np.where(self.awake[:, None] == 0, 0.001, 0.025)

        sleeping = self.displays[solo]
        moving = self.dynamic.copy()
        moving[sleeping] = False
        # Cover both endpoints' motion until the next refresh. Wake-up can
        # trigger a second collision pass at this same pose, so include the
        # neighbours of every display that could be hit in the first pass.
        low, high = center - half - self.padding, center + half + self.padding
        keep = np.zeros(len(sleeping), dtype=bool)
        sources = np.flatnonzero(moving)
        for _ in range(2):
            # The aisle runs along Y. Reject distant rows before gathering X and Z.
            i, j = np.nonzero(
                (low[sources, 1, None] <= high[sleeping, 1]) & (high[sources, 1, None] >= low[sleeping, 1])
            )
            a, b = sources[i], sleeping[j]
            hit = (low[a, 0] <= high[b, 0]) & (high[a, 0] >= low[b, 0])
            hit &= (low[a, 2] <= high[b, 2]) & (high[a, 2] >= low[b, 2])
            keep[j[hit]] = True
            sources = sleeping[keep]
            if not sources.size:
                break
        self.far = sleeping[~keep]
        self.solo = solo
        self.anchor, self.extent = center.copy(), half
        return self.far

    def step1(self, model, data):
        # step2 integrated qpos, but xpos and wake flags still need updating.
        mj.mj_kinematics(model, data)
        far = self._distant(data)
        types, affinity = model.body_contype, model.body_conaffinity
        saved = types[far], affinity[far]
        try:
            types[far] = affinity[far] = 0
            mj.mj_step1(model, data)
        finally:
            types[far], affinity[far] = saved


class CartonPhysics(CartonProbe):
    """A physical step includes contact checks, metering and evidence collection."""

    bus = None

    def __init__(self, model, drive, slot):
        self.chassis = None
        self.display_broadphase = None
        self.wheel_trace = []
        super().__init__("left", model=model, drive=drive, _owned_model=True)
        self.chassis = BaseDrive(model)
        m, d = self.model, self.data
        contact_settings(m, m.opt.timestep, 10, False)
        self.dt = m.opt.timestep
        self.obj = next(i for i, name in self.objects.items() if name.startswith("hei_object_stock_"))
        self.initial = d.xpos[self.obj].copy()
        self.log = ContactLog(self.pads["left"], self.obj)
        self.slot = np.asarray(slot)
        self.neighbors = [i for i in self.objects if i != self.obj]
        self.origins = d.xpos[self.neighbors].copy()
        fixture = m.body("retail_fixture").id
        self.fixture_body = fixture
        self.fixture_contact_steps = 0
        self.robot = np.flatnonzero((m.geom_bodyid > 0) & (m.geom_bodyid < fixture))
        self.fixtures = np.flatnonzero((m.geom_bodyid == fixture) & (m.geom_contype != 0))
        self.fixture_half = np.einsum(
            "ijk,ik->ij", abs(d.geom_xmat[self.fixtures].reshape(-1, 3, 3)), m.geom_size[self.fixtures]
        )
        self.bounds = FixtureBounds(d.geom_xpos[self.fixtures], self.fixture_half)
        self.aabb = m.geom_aabb[self.robot]
        self.shelf = m.geom("shelf_top_1").id
        top = d.geom_xpos[self.shelf, 2] + m.geom_size[self.shelf, 2]
        self.shelf_top = float(top)
        self.floor = m.geom("stock_floor").id
        self.stock_top = float(d.geom_xpos[self.floor, 2] + m.geom_size[self.floor, 2])
        self.arm_act = [
            m.actuator("hei_physics_" + m.joint(j).name).id for j in [*self.arms["left"], m.joint("lift_joint").id]
        ]
        self.clearance = np.inf
        self.max_lift = self.peak_external_force = 0.0
        self.pad_gaps = PadGaps()
        self.pad_count = 0
        self.overlap_steps = self.other_pad_steps = 0
        self.other_pad_contact = False
        self.right_pad_count = 0
        self.right_controls = []
        self.right_act = [m.actuator("hei_physics_" + m.joint(j).name).id for j in self.arms["right"]]
        self.right_act += [m.actuator("hei_physics_" + name).id for name in self.fingers["right"]]
        self.axes = np.array([*self.arm_act[:-1], *self.right_act[:-2], self.arm_act[-1]])
        self.axis_qpos = m.jnt_qposadr[m.actuator_trnid[self.axes, 0]]
        self.joint_drive = JointDrive(d.ctrl[self.axes], self.dt)
        self.lift_speed_scale = 1.0
        self.last_delivery_s = d.time
        self.drive_trace, self.lift_motor_rad_s = [], []
        self.supported = self.in_carton = False
        self.phase = "start"
        self.samples = deque(maxlen=window_steps(self.dt))
        self.window_measurements = deque(maxlen=self.samples.maxlen)
        self.checks = {}
        self.base_controls = []
        self.base_forces = []
        self.controls = []
        self.grip_controls = []
        self.grip_act = [m.actuator("hei_physics_" + name).id for name in self.fingers["left"]]
        self.contact_counts = [0, 0, 0]
        self.traces = []

    def initialize_base(self):
        """Set the sampled initial pose before physics starts."""
        if self.ticks or self.data.time:
            raise ValueError("Cannot initialize an active chassis")
        self.data.qpos[self.chassis.positions] = self.base_goal
        mj.mj_forward(self.model, self.data)

    @property
    def measured_base(self):
        return self.data.qpos[self.chassis.positions]

    @property
    def measured_height_mm(self):
        return self.data.joint("lift_joint").qpos[0] * 1000

    def _apply_pose(self):
        if self.chassis is None:
            # Station.__init__ sets the starting arm configuration before simulation.
            super()._apply_pose()
            return
        self.chassis.command(self.data, self.base_goal, self.base_velocity)
        if self.bus is not None:
            self.data.ctrl[self.axes] = self.joint_drive.reference
            return
        self.data.ctrl[self.arm_act[:-1]] = self.goals["left"]
        self.data.ctrl[self.arm_act[-1]] = self.height_mm / 1000
        self.data.ctrl[self.right_act[:-2]] = self.goals["right"]

    def _packet(self):
        return MotorPacket(
            self.base_goal.copy(),
            self.base_velocity.copy(),
            np.concatenate((self.goals["left"], self.goals["right"], [self.height_mm / 1000])),
            self.opening.copy(),
            self.lift_speed_scale,
        )

    def _bus_step(self):
        now, previous = self.data.time, self.bus.sent_at
        host = self._packet()
        packet = self.bus.sample(now, host)
        elapsed = None
        if self.bus.sent_at != previous:
            elapsed = now - self.last_delivery_s
            self.last_delivery_s = now
            if self.chassis.wheels is not None:
                self.chassis.deliver_wheels(self.data, packet.base_goal, packet.base_velocity, elapsed)
        self.joint_drive.step(packet.joints, self.bus.hz, self.measured_height_mm, elapsed, packet.lift_speed_scale)
        requested = self.base_goal, self.base_velocity, self.opening
        try:
            self.base_goal, self.base_velocity, self.opening = packet.base_goal, packet.base_velocity, packet.opening
            super()._step()
        finally:
            self.base_goal, self.base_velocity, self.opening = requested
        self.drive_trace.append(
            np.stack([host.joints, packet.joints, self.data.ctrl[self.axes], self.data.qpos[self.axis_qpos]])
        )
        self.lift_motor_rad_s.append(self.joint_drive.lift_rad_s)

    def _integrate(self):
        motors = self.chassis.motors
        velocity = self.data.ctrl[motors]
        wheels = self.chassis.wheels
        if wheels is not None:
            self.chassis.apply_wheels(self.data)
            self.wheel_trace.append(
                np.stack([wheels.target, wheels.speed, wheels.slip, wheels.torque, wheels.traction])
            )
        # Only controls change between ticks. The previous step1 already built
        # the current contacts and velocity terms for our implicitfast model.
        if not self.ticks:
            mj.mj_step1(self.model, self.data)
        mj.mj_step2(self.model, self.data)
        self.log.sample(self.model, self.data)
        self.base_controls.append(velocity)
        self.base_forces.append(self.data.actuator_force[motors])
        if wheels is not None:
            self.data.ctrl[motors] = velocity

    def _gripper(self, side):
        super()._gripper(side)
        if side == "right":
            self.right_controls.append(self.data.ctrl[self.right_act].copy())
        else:
            self.controls.append(self.data.ctrl[self.arm_act].copy())
            self.grip_controls.append(self.data.ctrl[self.grip_act].copy())

    def clearance_at(self, data):
        axes = data.geom_xmat[self.robot].reshape(-1, 3, 3)
        center = data.geom_xpos[self.robot] + np.einsum("ijk,ik->ij", axes, self.aabb[:, :3])
        half = np.einsum("ijk,ik->ij", abs(axes), self.aabb[:, 3:])
        return self.bounds.minimum(center, half)

    def _contacts(self):
        contacts = self.data.contact
        pairs = contacts.geom[contacts.efc_address >= 0]
        bodies = self.model.geom_bodyid[pairs]
        # Select the opposite geom regardless of the contact pair ordering.
        opposite = pairs[:, ::-1][bodies == self.obj]
        self.supported = bool(np.any(opposite == self.shelf))
        self.in_carton = bool(np.any(opposite == self.floor))
        self.pad_count = sum(int(np.any(opposite == pad)) for pad in self.pads["left"])
        self.right_pad_count = sum(int(np.any(opposite == pad)) for pad in self.pads["right"])
        # Keep jaw closure in the solver but out of the unrelated-contact counter.
        other = bodies[:, ::-1] != self.obj
        self.other_pad_contact = any(
            np.any((pairs == pad) & other & (pairs[:, ::-1] != mate))
            for pads in self.pads.values()
            for pad, mate in (pads, pads[::-1])
        )
        touching = bodies[:, ::-1][bodies == self.fixture_body]
        self.fixture_contact_steps += int(np.any((touching > 0) & (touching < self.fixture_body)))
        self.other_pad_steps += int(self.other_pad_contact)

    def _step(self):
        self.log.phase = self.phase
        if self.bus is None:
            super()._step()
        else:
            self._bus_step()
        # Read solved forces above, then refresh geometry for the current score
        # and prepare the next integration without another collision pass.
        if self.display_broadphase is None or not (self.model.opt.enableflags & mj.mjtEnableBit.mjENBL_SLEEP):
            mj.mj_step1(self.model, self.data)
        else:
            self.display_broadphase.step1(self.model, self.data)
        self.ticks += 1
        d, obj = self.data, self.obj
        self.max_lift = max(self.max_lift, float(d.xpos[obj, 2] - self.initial[2]))
        self.peak_external_force = max(self.peak_external_force, float(np.linalg.norm(d.xfrc_applied[obj, :3])))
        gap = self.clearance_at(d)
        self.clearance = min(self.clearance, gap)
        self.overlap_steps += int(gap <= 0)
        self._contacts()
        if self.phase in ("test_lift", "clear", "clear_carton", "align", "insert", "lower"):
            self.contact_counts[self.pad_count] += 1
        self.pad_gaps.observe(self.pad_count, self.right_pad_count)
        velocity = d.joint(self.objects[obj] + "_free").qvel
        upright = d.xmat[obj, 8]
        distance = np.linalg.norm(d.xpos[obj, :2] - self.slot)
        self.window_measurements.append((upright, distance))
        self.samples.append(
            (
                self.supported,
                not (self.pad_count or self.right_pad_count),
                upright > 0.98,
                distance < 0.035,
                np.linalg.norm(velocity[:3]),
                np.linalg.norm(velocity[3:]),
            )
        )
        if self.ticks % 10 == 0:
            self.traces.append(
                [
                    d.time,
                    *self.measured_base,
                    self.measured_height_mm / 1000,
                    *d.qpos[self.model.jnt_qposadr[self.arms["left"]]],
                    self._measured_opening("left"),
                    *d.xpos[obj],
                    self.pad_count,
                    self.supported,
                    self.peak_external_force,
                ]
            )

    def score(self):
        if len(self.samples) != self.samples.maxlen:
            raise ValueError("incomplete_window")
        window = np.asarray(self.samples)
        self.tail_peak = window[:, 4:].max(axis=0).tolist()
        self.checks = dict(
            zip(("supported", "released", "upright", "in_slot"), window[:, :4].all(axis=0).tolist(), strict=True)
        )
        self.checks["stable"] = self.tail_peak[0] < 0.01 and self.tail_peak[1] < 0.10
        return all(self.checks.values())
