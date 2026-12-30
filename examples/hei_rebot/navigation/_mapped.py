"""One operating frame for front RGB-D, nominal arm geometry and wheel-driven HEI controls."""

import json
import math
from dataclasses import asdict, replace
from functools import partial

import cv2
import numpy as np

from ..perception.spatial import capture_station_sensor
from ..restocking.motion import base_path, observed_step
from ..restocking.odometry import tracking
from ..robot.arm_fk import solve_arm
from ..robot.channels import CHANNELS, motor_targets
from ..robot.gripper import RADIUS
from ._encoders import WheelOdometry
from ._rgbd import CYCLE_YAW_RAD, Exposure, Fix, relative_motion
from ._survey_start import bind_start
from .control import MotorFeedbackUnavailable
from .hei import StationNavigation, front_calibration, front_geometry
from .session import _camera, map_displacement


class SensorRig:
    """The simulator exposes only the signals available at the equipment boundary."""

    def __init__(self, sim, capture):
        if sim.chassis.wheels is None or sim.bus is None:
            raise ValueError("Sensor experiment requires wheels and bus")
        self.sim = sim
        self.raw = capture
        self.raw_sources = {}
        self.initial = None
        self.survey = None
        self.motion_check = None
        self._wheel_origin = np.zeros(3)
        self._pending_fixes = []
        self.fine_motion = None
        sim.chassis.body_commands = True
        self.odometry = WheelOdometry(sim.ticks, sim.dt, lambda: sim.chassis.wheels.speed)

    def state(self):
        """Read the 14 arm/gripper channels, body twist and lift. Never build a task state."""
        sim = self.sim
        measured, target = [], motor_targets(sim)
        for side in ("right", "left"):
            measured.extend(sim.data.qpos[sim.model.jnt_qposadr[sim.arms[side]]].tolist())
            measured.append(-sim._measured_opening(side) / RADIUS)
        measured.extend(self.odometry.body(sim.ticks).tolist())
        measured.append(float(sim.data.joint("lift_joint").qpos[0]) * 1000)
        if not all(map(math.isfinite, measured + target)):
            raise MotorFeedbackUnavailable("Motor feedback unavailable")
        return dict(ticks=sim.ticks, names=list(CHANNELS), measured=measured, target=target)

    def relative(self, tick):
        """One start-frame pose for MPPI, camera geometry and Cartesian arm commands."""
        return self._relative(self.odometry.at_exposure(tick))

    def _relative(self, raw):
        if raw is None or self._wheel_origin is None:
            return None
        origin = self._wheel_origin
        # A relative measurement depends on where the motion started. Its raw
        # start and reference may both be revised at the next wheel sample.
        for _, reference, begin, delta in self._pending_fixes:
            start = origin + map_displacement(origin[2] - reference[2], begin - reference)
            origin = start + map_displacement(start[2], delta)
        if self._pending_fixes and self.odometry.last_tick >= self._pending_fixes[-1][0]:
            self._wheel_origin = origin
            self._pending_fixes.clear()
        reference = self.odometry.reference_pose
        return origin + map_displacement(origin[2] - reference[2], raw - reference)

    def _motion_start(self):
        # Read after integration, once the first wheel sample of the move has resolved its start.
        delta = self._relative(self.odometry.motion_origin)
        return map_displacement(self.initial[2], delta) if delta is not None else None

    def displacement(self):
        if self.initial is None:
            raise ValueError("Map localization unavailable")
        if self._wheel_origin is None:
            return None
        delta = self.relative(self.sim.ticks)
        if delta is None:
            raise ValueError("Wheel odometry unavailable")
        return map_displacement(self.initial[2], delta)

    def pose(self):
        delta = self.displacement()
        if delta is None:
            raise ValueError("Map localization unavailable")
        pose = np.add(self.initial, delta)
        pose[2] = math.remainder(pose[2], math.tau)
        return pose.tolist()

    def extrinsics(self, measured):
        return _camera(self.pose(), front_calibration(measured)[0])

    def _raw(self, camera):
        frame = self.raw(camera)
        if frame.world_from_camera is not None or frame.tick != self.sim.ticks:
            raise ValueError("Expected a synchronized raw frame without a world pose")
        if camera == "front" and frame.source not in ("sim_rgbd", "rgbd"):
            raise ValueError("Front RGB-D unavailable")
        if camera != "front" and frame.source != "none":
            raise ValueError("Wrist cameras are RGB only")
        if self.raw_sources.setdefault(camera, frame.source) != frame.source:
            raise ValueError("Camera source changed during an episode")
        return frame

    def encoders_at(self, tick, robot=None):
        """Use one synchronized joint sample for geometry at this exposure or command."""
        reading = self.state() if robot is None else robot
        if reading["ticks"] != tick or tick != self.sim.ticks:
            raise MotorFeedbackUnavailable("Stale encoder readings")
        return reading["measured"]

    def _exposure(self):
        frame = self._raw("front")
        try:
            measured = self.encoders_at(frame.tick)
        except (OSError, ValueError) as exc:
            raise MotorFeedbackUnavailable(str(exc)) from exc
        base, _, mask, _ = front_geometry(frame, measured)
        return Exposure(frame.rgb, frame.depth_m, frame.K, base, mask)

    def capture(self, camera, *, robot=None):
        frame = self._raw(camera)
        if camera != "front":
            return frame
        measured = self.encoders_at(frame.tick, robot)
        pose = None if self._wheel_origin is None else self.extrinsics(measured)
        # Keep capture provenance in the audit log. The policy sees only the sensor modality.
        return replace(frame, source="rgbd", world_from_camera=pose)

    def close_sample(self, arm, state):
        """Record the encoder sample at closure, before later commands in this cell."""
        from ..restocking.odometry import gripper_gap_mm
        from ..robot.arm_fk import arm_fk

        hand = None
        if self.displacement() is not None:
            hand = arm_fk(state, self.extrinsics(state["measured"]))[arm]
        return dict(
            tick=state["ticks"],
            gap_mm=gripper_gap_mm(state)[arm]["measured"],
            pad_xyz=hand["pad_xyz"] if hand else None,
            approach_axis=hand["approach_axis"] if hand else None,
        )

    def move_arm(self, arm, *, robot=None, target=None, gripper="hold", **request):
        if target is not None:
            raise ValueError("Uncalibrated tabletop target")
        measured = self.encoders_at(self.sim.ticks, robot)
        angles = solve_arm(arm, measured, self.extrinsics(measured), **request)
        return self.sim._drive(arm, angles, gripper, 0)

    def _anchor(self, displacement, raw):
        """Align the raw encoder frame at one exposure without rewriting its path."""
        self.odometry.mark_exposure(raw)
        self._pending_fixes.clear()
        self._wheel_origin = np.asarray(map_displacement(-self.initial[2], displacement))

    def _relocalize(self, request, before, fix):
        raw = self.odometry.at_exposure(self.sim.ticks)
        if raw is None:
            raise ValueError("Wheel odometry unavailable")
        if fix is None:
            fix = Fix(None, "no_front_depth", 0, 0, 0, 0.0, None, None)
        source = "unavailable"
        if fix.pose is not None and fix.reason is None:
            delta = np.subtract(fix.pose, self.initial, dtype=float)
            delta[2] = math.remainder(delta[2], math.tau)
            self._anchor(delta, raw)
            source = "front_rgbd_relocalized"
        self.fine_motion = dict(tick=self.sim.ticks, source=source, visual_reason=fix.reason)
        # The new endpoint cannot supply the missing map pose at the start of the turn.
        receipt = tracking(source, request, None, None)
        receipt.update(
            wheel=None,
            visual=None,
            visual_reason=fix.reason,
            wheel_start_frame=np.round(raw - before, 7).tolist(),
            map_pose=self.pose() if self._wheel_origin is not None else None,
        )
        return receipt, dict(relocalization=asdict(fix))

    def _correct(self, start, heading, change, request):
        end = self.displacement()
        wheel = tracking("wheel_odometry_map", request, start, end)
        visual = map_displacement(heading, change.pose) if change.pose is not None else None
        reason = change.reason
        cycles = 0
        source = wheel["source"]
        if visual is not None:
            # At the half-turn boundary both winding numbers fit within the
            # alignment tolerance. Repeated aisle views can look identical.
            angle_delta = end[2] - start[2] - visual[2]
            if math.pi - abs(math.remainder(angle_delta, math.tau)) <= CYCLE_YAW_RAD:
                reason = "ambiguous_winding"
        if visual is not None and reason is None:
            cycles = round(angle_delta / math.tau)
            odom = self.odometry
            raw = odom.at_exposure(self.sim.ticks)
            if odom.motion_tick > odom.last_tick:
                delta = np.add(change.pose, [0, 0, cycles * math.tau])
                self._pending_fixes.append((self.sim.ticks, odom.reference_pose, odom.motion_origin, delta))
                odom.mark_exposure(raw)
            else:
                corrected = np.add(start, visual)
                corrected[2] += cycles * math.tau
                self._anchor(corrected, raw)
            source = "front_rgbd_map"
        elif reason in ("cycle_mismatch", "disputed_depth", "ambiguous_winding"):
            self._wheel_origin = None
            source = "unavailable"
        self.fine_motion = dict(tick=self.sim.ticks, source=source, visual_reason=reason)
        receipt = tracking(source, request, start, self.displacement())
        receipt.update(
            wheel=wheel["measured"],
            visual=None if visual is None else [round(x, 7) for x in visual],
            visual_reason=reason,
        )
        if cycles:
            receipt["yaw_cycles_from_wheels"] = self.fine_motion["yaw_cycles_from_wheels"] = cycles
        return receipt

    def _motion_receipt(self, request, start, receipt, evidence, *, failure=None):
        sim = self.sim
        result = dict(
            status="execution_failed" if failure else "moved",
            stage="move_base",
            receipt_id=len(sim.events_log) + 1,
            executed_steps=sim.ticks - start,
            tracking=receipt,
        )
        if failure:
            result["reason"] = failure
        sim.events_log.append(
            dict(
                **result,
                start=start,
                end=sim.ticks,
                params=dict(zip(("dx", "dy", "dyaw"), request, strict=True)),
                **evidence,
            )
        )
        return result

    def _interrupted_exposure(self, request, start, error):
        reason = "motor_feedback_unavailable" if isinstance(error, MotorFeedbackUnavailable) else "front_capture_failed"
        return self._interrupted_motion(request, start, reason, str(error))

    def _interrupted_motion(self, request, start, reason, detail):
        # Only the driver log retains the original exception. Never pass camera internals to the policy.
        tick = self.sim.ticks
        begin = self._motion_start()
        source = "unavailable"
        end = None
        if reason == "wheel_feedback_unavailable":
            self._wheel_origin = None
        elif begin is not None:
            end = self.displacement()
            source = "wheel_odometry_map"
        receipt = tracking(source, request, begin, end)
        receipt.update(wheel=receipt["measured"], visual=None, visual_reason=reason)
        if begin is None and (last := self.odometry.at_exposure(tick)) is not None:
            receipt.update(wheel_start_frame=np.round(last - self.odometry.motion_origin, 7).tolist(), map_pose=None)
        self.fine_motion = dict(tick=tick, source=source, visual_reason=reason)
        return self._motion_receipt(request, start, receipt, dict(detail=detail), failure=reason)

    def move_base(self, dx, dy, dyaw):
        """Send the HEI velocity profile in the body frame, without a world position servo."""
        sim = self.sim
        sim._guard()
        request = [dx, dy, dyaw]
        lost = self.displacement() is None
        if lost and (dx or dy or not dyaw or self.survey is None):
            raise ValueError("Map localization unavailable")
        start = sim.ticks
        self.odometry.begin_motion(start)
        try:
            before = self._exposure()
            if not lost and self.motion_check is not None:
                measured = self.encoders_at(start)
                if risk := self.motion_check.sweep(measured, measured, self.pose(), request):
                    return dict(status="execution_failed", reason=risk, executed_steps=0)
        except (OSError, ValueError) as exc:
            return self._interrupted_exposure(request, start, exc)
        sim.stage = sim.phase = "move_base"
        path = base_path(np.zeros(3), np.array([dx, dy, dyaw]), sim.dt)
        # A large turn while translating can leave too little overlap at the midpoint.
        # Take images without modifying the velocity profile or jumping poses mid-motion.
        intermediate_ticks = []
        if (dx or dy) and len(path) * sim.dt >= 0.4:
            parts = 3 if abs(dyaw) >= math.pi / 4 else 2
            intermediate_ticks = [start + i * len(path) // parts for i in range(1, parts)]
        intermediate = []
        sim.timeline.append(dict(start=start, phase=sim.phase))
        sim.checks = {}
        try:
            for vx, vy, wz in np.diff(path, axis=0, prepend=np.zeros((1, 3))) / sim.dt:
                if lost:
                    sim.base_velocity[:] = 0.0, 0.0, wz
                else:
                    yaw = self.pose()[2]
                    c, s = math.cos(yaw), math.sin(yaw)
                    sim.base_velocity[:] = c * vx + s * vy, -s * vx + c * vy, wz
                observed_step(sim)
                if self.odometry.read(sim.ticks) is None:
                    return self._interrupted_motion(request, start, "wheel_feedback_unavailable", "Lost wheel sample")
                if sim.ticks in intermediate_ticks:
                    try:
                        intermediate.append(self._exposure())
                    except (OSError, ValueError) as exc:
                        return self._interrupted_exposure(request, start, exc)
        finally:
            sim.base_velocity[:] = 0
        try:
            after = self._exposure()
        except (OSError, ValueError) as exc:
            return self._interrupted_exposure(request, start, exc)
        try:
            change = relative_motion(before, after, intermediate=tuple(intermediate))
            fix = self.survey.locate(after) if lost and after is not None else None
        except (ValueError, cv2.error) as exc:
            return self._interrupted_motion(request, start, "front_registration_failed", str(exc))
        if lost:
            receipt, evidence = self._relocalize(request, self.odometry.motion_origin, fix)
            # This local observation has no map origin. It can show wheel slip but cannot restore a fix.
            receipt["visual_start_body"] = (
                [round(v, 7) for v in change.pose] if change.pose is not None and change.reason is None else None
            )
            receipt["local_reason"] = change.reason
        else:
            begin = self._motion_start()
            heading = math.remainder(self.initial[2] + begin[2], math.tau)
            receipt = self._correct(begin, heading, change, request)
            evidence = {}
        evidence["rgbd"] = dict(asdict(change), intermediate_ticks=intermediate_ticks)
        return self._motion_receipt(request, start, receipt, evidence)


def sensor_navigation(sim, template, survey, out, *, capture=None, replay=None):
    """Derive the only permitted online start pose from the first independent exposure."""
    raw = capture or partial(capture_station_sensor, sim)
    sensors = SensorRig(sim, raw)
    config = out / "measured-map.json"
    fix, sensors.survey = bind_start(template, survey, config, sensors._raw("front"), sensors.state())
    (out / "localization.json").write_text(json.dumps(asdict(fix), allow_nan=False, indent=2) + "\n")
    if fix.pose is None:
        raise ValueError(f"Map localization unavailable: {fix.reason}")
    sensors.initial = fix.pose
    return StationNavigation(sim, config, out, replay=replay, sensors=sensors)
