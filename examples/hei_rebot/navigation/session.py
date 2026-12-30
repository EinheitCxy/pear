"""One controlled episode, one map revision and one writer for the HEI base."""

import base64
import hashlib
import json
import math
import time
from collections import deque
from dataclasses import asdict, replace
from pathlib import Path
from uuid import uuid4

import numpy as np
from scipy.spatial.transform import Rotation

from .control import MAX_AGE, ZERO, MotorFeedbackUnavailable, PredictedCollision, VelocityLease, receipt
from .maps import Shelf, ShelfMap, StaticMap, depth_clouds
from .params import padded, polygon

_STOP_COUNT = 5
_STOP_POLLS = 60
_CLOUD_STRIDE = 4
_NO_HANDLE = ("goal_rejected", "footprint_unconfirmed")
_LOCAL_FAILURES = {
    "transport_unavailable",
    "front_capture_failed",
    "motor_feedback_unavailable",
    "stale_or_missing_depth",
    "front_geometry_failed",
    "missing_camera_tf",
    "inconsistent_camera_tf",
    "front_projection_failed",
    "localization_lost",
}


def _wire(pose):
    return [*pose[:3, 3].tolist(), *Rotation.from_matrix(pose[:3, :3]).as_quat().tolist()]


def _confirmed(response):
    """Only a terminal action_msgs/GoalStatus or an explicit pre-acceptance failure ends a goal."""
    status = response.get("status")
    if status == "failed" and response.get("reason") in _NO_HANDLE:
        return "ros_status" not in response and response.get("action_id") is None
    expected = {4: "reached", 5: "canceled", 6: "failed"}.get(response.get("ros_status"))
    return expected is not None and status == expected and (status != "reached" or response.get("error_code") == 0)


def _waiting(response):
    return response.get("awaiting_footprint") or response.get("unmatched_velocity")


def _owned(response, action_id):
    """A pending or rejected send_goal has no ROS handle and cannot supply velocity."""
    if _waiting(response) and "velocity" in response:
        return False
    current = response.get("action_id")
    if current is None:
        return (
            action_id is None
            and "velocity" not in response
            and (response.get("status") == "active" or response.get("reason") in _NO_HANDLE)
        )
    return isinstance(current, str) and bool(current.strip()) and action_id in (None, current)


def _outcome(action, risk=None):
    status = action["status"]
    if action["cancel_at"] is not None:
        return ("canceled" if status == "canceled" else "failed"), risk or "timeout"
    return status, action.get("reason")


def _recorded_expiry(response):
    """Use the recorded wall age rather than the replay machine's clock."""
    age = response["raw_wall_age_ms"]
    parts = [response[k] for k in ("advance_cpu_ms", "other_wall_ms") if k in response]
    if parts and len(parts) != 2:
        raise ValueError("Incomplete command timing")
    if age is None:
        if any(value is not None for value in parts):
            raise ValueError("Unexpected command timing without a raw age")
        return True
    if any(type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in (age, *parts)):
        raise ValueError("Invalid raw command age")
    # Two separately rounded components can differ from the rounded total by one unit.
    if parts and abs(sum(parts) - age) > 0.010001:
        raise ValueError("Command timing does not add up")
    # The trace rounds age to 0.01 ms. Only at the boundary can either
    # side of the live comparison round to the recorded number.
    limit = MAX_AGE * 1000
    return age > limit or (age == limit and response["delivery"] == "expired_wall")


def map_displacement(yaw, relative):
    """Wheel odometry is expressed along the axes at startup. Rotate once into the survey."""
    c, s = math.cos(yaw), math.sin(yaw)
    # Return native scalars even when the encoder integrator uses an ndarray.
    x, y, angle = map(float, relative)
    return [c * x - s * y, s * x + c * y, angle]


def _camera(pose, base_from_camera):
    x, y, yaw = pose
    transform = np.eye(4)
    transform[:3, :3] = Rotation.from_euler("z", yaw).as_matrix()
    transform[:2, 3] = (x, y)
    return transform @ base_from_camera


def _static_clearance(observation, grid, local_outline):
    """Describe all measured shelf normals. No order, goal or controller state is used."""
    outline = polygon(observation["footprint_radius_m"]) + (local_outline or [])
    radius = max(math.hypot(*p) for p in padded(outline))
    observation["static_envelope_m"] = radius = math.ceil(radius * 1000) / 1000
    spans = {}
    for shelf in observation["shelf_map"]["shelves"]:
        ranges = {}
        for label, field in (
            ("left", "front_left_half_midpoint_xy"),
            ("whole", "front_midpoint_xy"),
            ("right", "front_right_half_midpoint_xy"),
        ):
            key = tuple(shelf[field]), tuple(shelf["inward_xy"])
            if key not in spans:
                spans[key] = grid.standoff_intervals(*key, radius)
            ranges[label] = spans[key]
        shelf["static_standoff_m"] = ranges


class NavigationSession:
    """Controlled initial fix in map axes. Integrate public velocities only after that fix."""

    def __init__(self, drive, config, out, *, transport=None, replay=None, timeout=60.0):
        self.drive, self.config, self.out = drive, Path(config), Path(out)
        spec = json.loads(self.config.read_text())
        self.initial = spec.get("initial")
        if self.initial is not None and (
            not isinstance(self.initial, list)
            or len(self.initial) != 3
            or not all(type(x) in (int, float) and math.isfinite(x) for x in self.initial)
        ):
            raise ValueError("Expected a surveyed [x,y,yaw] or null for unavailable localization")
        if not 0 < timeout < math.inf:
            raise ValueError("Invalid navigation timeout")
        self.timeout = timeout
        self.grid = StaticMap.load(self.config.parent / spec["map"], name=spec["name"], revision=spec["revision"])
        self.decks = shelves = [Shelf(**s) for s in spec["shelves"]]
        self.shelves = ShelfMap(self.grid.name, self.grid.revision, shelves)
        self.binding = dict(map=self.grid.summary(), initial=self.initial, dt=drive.dt)
        self.transport, self.lease = transport, VelocityLease()
        self.released = True
        self.view = None
        self._advance_cpu = 0.0
        self.receipts = []
        self.replay = Path(replay).open() if replay else None
        self._replay_error = None
        try:
            self._open_log(shelves)
        except BaseException:
            if self.replay:
                self.replay.close()
            raise

    def _open_log(self, shelves):
        """Check the actual Nav2 grid and measured anchors before even a fine motion can run."""
        header = dict(
            event="session",
            tick=self.drive.tick,
            binding=self.binding,
            grid_sha256=hashlib.sha256(self.grid.pixels()).hexdigest(),
            shelves=[dict(asdict(shelf), origin=list(shelf.origin)) for shelf in shelves],
            inference_base="zero_velocity",
            velocity_source="paired_smoother_input",
        )
        if getattr(self.drive, "sensors", None) is not None:
            header["fine_motion"] = "front_rgbd_bidirectional_wheels"
        if self.replay:
            line = self.replay.readline()
            if not line or json.loads(line) != header:
                raise ValueError("Navigation replay map, shelves, initial clock or inference control mismatch")
        self.log = (self.out / "navigation.jsonl").open("x", buffering=1)
        self._log(**header)

    @property
    def now(self):
        return round(self.drive.tick * self.drive.dt, 9)

    def _invalidate_view(self):
        self.view = None
        self.shelves.reset()

    def _read(self):
        relative, body = self.drive.read()
        if self.initial is None or relative is None or not np.isfinite(relative).all():
            self._invalidate_view()
            return None, body
        pose = np.add(self.initial, map_displacement(self.initial[2], relative))
        pose[2] = math.remainder(pose[2], math.tau)
        return pose.tolist(), body

    def observe(self, frame, robot, *, frame_id=None):
        pose, _ = self._read()
        self.view = None
        result = dict(
            map=self.grid.summary(),
            stamp=self.now,
            pose=pose,
            frame="map",
            localization="controlled_start_velocity_integral" if pose else "unavailable",
        )
        if pose is None:
            return result
        if getattr(self.drive, "sensors", None) is not None:
            result["localization"] = "front_rgbd_survey_wheel_odometry"
        result["static_samples"] = self.grid.neighborhood(*pose[:2])
        if frame.tick != self.drive.tick or robot["ticks"] != frame.tick or frame.source not in ("rgbd", "sim_rgbd"):
            return dict(result, depth="unavailable")
        base, _, mask, radius = self.drive.geometry(frame, robot)
        transform = _camera(pose, base)
        # A visible sliver can fall entirely between the rays sampled for ROS transport.
        nearest = self.shelves.observe(
            frame, transform, stamp=self.now, frame_id=frame_id, self_mask=mask, base_xy=pose[:2]
        )
        self.view = (frame, frame_id, transform, mask, self.now)
        result.update(
            depth=frame.source,
            footprint_radius_m=radius,
            nearest_visible_obstacle_from_base_m=None if nearest is None else round(float(nearest), 3),
            shelf_map=self.shelves.planner_view(stamp=self.now),
        )
        if getattr(self.drive, "sensors", None) is not None:
            _static_clearance(result, self.grid, self.drive.local_outline)
        return result

    def candidates(self, frame_id, sku, regions):
        """Refit the SAM outlines with measured map extrinsics, independent of the ARI world pose."""
        if self.view is None or self.view[1] != frame_id or not regions:
            return
        frame, _, transform, mask, stamp = self.view
        calibrated = replace(frame, world_from_camera=transform)
        if mask is not None:
            calibrated.depth_m[mask] = np.nan
        detections = []
        for region in regions:
            detection = calibrated.locate_bottle(region, sku) if sku is not None else dict(region)
            if region.get("classification"):
                detection["classification"] = region["classification"]
                detection["surface_xyz"] = calibrated.point(detection["pixel_xy"])["world_xyz"]
            detections.append(detection)
        self.shelves.record(detections, stamp=stamp, frame_id=frame_id)

    def record(self, feedback):
        # Cell errors normally become feedback. A broken archive is a runner error.
        if self._replay_error:
            raise self._replay_error
        moves = [item["result"] for item in feedback.get("call_results", ()) if item["tool"] == "move_base"]
        # A cell can lose and regain its map fix between two session reads.
        if any(
            (move.get("tracking") or {}).get("source") in ("unavailable", "front_rgbd_relocalized") for move in moves
        ):
            self._invalidate_view()
        if self.view is None and not moves:
            return
        data = self.shelves.summary(stamp=self.now)
        if self.replay:
            try:
                row = self._event("observation")
                if row.get("adjustments", []) != moves:
                    raise ValueError(f"Navigation replay move_base mismatch at tick {self.drive.tick}")
                # Compare the serialized shelf data, preserving JSON types but ignoring key order.
                if json.dumps(row.get("data"), sort_keys=True) != json.dumps(data, sort_keys=True):
                    raise ValueError(f"Navigation replay observation data mismatch at tick {self.drive.tick}")
            except ValueError as exc:
                self._replay_error = exc
                raise
        self._log("observation", data=data, adjustments=moves)
        self.view = None

    def _sense(self, pose, *, with_cloud=True):
        # Joint feedback runs at 30 Hz. Only the depth projection needs a new 10 Hz image.
        frame = None
        if with_cloud:
            try:
                frame = self.drive.capture()
            except MotorFeedbackUnavailable:
                raise
            except (OSError, ValueError) as exc:
                raise ValueError("front_capture_failed") from exc
            if frame.tick != self.drive.tick or frame.source not in ("rgbd", "sim_rgbd"):
                raise ValueError("stale_or_missing_depth")
        try:
            base, edges, mask, radius = self.drive.geometry(frame, None, mask_stride=_CLOUD_STRIDE)
            chain = np.eye(4)
            parent = "base_footprint"
            transforms = []
            linked = True
            for origin, child, matrix in edges:
                linked &= origin == parent
                chain = chain @ matrix
                transforms.append([origin, child, _wire(matrix)])
                parent = child
            aligned = np.allclose(chain, base)
            transform = _camera(pose, base)
        except MotorFeedbackUnavailable:
            raise
        except (OSError, TypeError, ValueError, IndexError) as exc:
            raise ValueError("front_geometry_failed") from exc
        if not linked:
            raise ValueError("missing_camera_tf")
        if parent != "front_camera_optical_frame" or not aligned:
            raise ValueError("inconsistent_camera_tf")
        packet = dict(
            edges=transforms,
            radius=radius,
            radius_limit=self.drive.radius_limit,
            local_outline=self.drive.local_outline if self.drive.local_outline is not None else polygon(radius),
        )
        if with_cloud:
            try:
                points = depth_clouds(frame, transform, self_mask=mask, stride=_CLOUD_STRIDE)
            except (OSError, ValueError, TypeError, IndexError) as exc:
                raise ValueError("front_projection_failed") from exc
            packet["clouds"] = [base64.b64encode(p.astype("<f4", copy=False)).decode() for p in points]
        return packet

    def _log(self, event, *, tick=None, **data):
        row = dict(event=event, tick=self.drive.tick if tick is None else tick, **data)
        self.log.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")

    def check_released(self):
        if not self.released:
            raise ValueError("Navigation has not confirmed terminal state and standstill")
        if self._replay_error:
            raise self._replay_error

    def _event(self, *kinds):
        tick = self.drive.tick
        line = next(self.replay, None)
        if line is None:
            raise ValueError(f"Truncated navigation replay at tick {tick}, expected {kinds}")
        row = json.loads(line)
        if row["event"] not in kinds or row["tick"] != tick:
            raise ValueError(f"Navigation replay event or clock mismatch at tick {tick}, expected {kinds}")
        return row

    def _play(self, goal_id):
        quiet, stop_polls, action_id = 0, 0, None
        raw_stamp = None
        canceling = False
        risk = None
        while True:
            event = self._event("control", "finish")
            if event["event"] == "finish":
                result = event["receipt"]
                stopped = quiet >= _STOP_COUNT if quiet is not None else None
                if event.get("stop_samples") != list(self._stop_samples):
                    raise ValueError("Stop measurements mismatch")
                terminal = event["terminal"]
                self._terminal = action = event["action"]
                self._retirement = event.get("retirement")
                self._submitted |= action is not None or self._retirement is not None
                if not stop_polls or type(terminal) is not bool:
                    raise ValueError("Invalid terminal or stop window")
                if terminal:
                    if not _confirmed(action) or action["goal_id"] != goal_id or not _owned(action, action_id):
                        raise ValueError("Inconsistent terminal action")
                    status, reason = _outcome(action, risk)
                else:
                    status, reason = "failed", result["reason"]
                return status, reason, terminal, stopped, result
            response = event["response"]
            if response is not None:
                self._submitted = True
                if (
                    response["goal_id"] != goal_id
                    or not _owned(response, action_id)
                    or not self.lease.match_input(goal_id, response)
                    or response["status"] != "active"
                    or "ros_status" in response
                    or (response.get("action_id") is None and any(event["velocity"]))
                ):
                    raise ValueError("Mismatched navigation action")
                action_id = response.get("action_id")
                if "delivery" not in response or "raw_wall_age_ms" not in response:
                    raise ValueError("Incomplete delivery record")
                updated, raw_stamp = self._offer(goal_id, response, raw_stamp)
                if "motion_risk" in response:
                    _, original = self._delivery(updated, raw_stamp, _recorded_expiry(response), canceling)
                    if not any(original):
                        raise ValueError("No valid velocity for collision prediction")
                    try:
                        self.drive.prepare(original)
                    except PredictedCollision as exc:
                        risk = str(exc)
                    else:
                        raise ValueError("Navigation collision prediction did not reproduce")
                    if risk != response["motion_risk"] or response["delivery"] != "canceling":
                        raise ValueError("Inconsistent navigation collision prediction")
                canceling |= response["delivery"] == "canceling"
                if canceling:
                    self.lease.revoke()
                mode, command = self._delivery(updated, raw_stamp, _recorded_expiry(response), canceling)
                if mode != response["delivery"] or list(command) != event["velocity"]:
                    raise ValueError("Navigation command and delivery mismatch")
                if any(command) and event["steps"] > self._valid_steps(raw_stamp):
                    raise ValueError("Navigation command extends past its deadline")
            stop_polls += int(response is None)
            if stop_polls and (response is not None or any(event["velocity"]) or stop_polls > _STOP_POLLS):
                raise ValueError("Invalid navigation replay stop")
            pose, body = self._read()
            if event["pose"] != pose or event["body"] != (body.tolist() if np.isfinite(body).all() else None):
                raise ValueError("Control pose or velocity mismatch")
            self._apply(event["velocity"], event["steps"], response, (pose, body))
            if self.drive.tick != event["tick"] + event["steps"]:
                raise ValueError("Control clock discontinuity")
            if stop_polls and quiet is not None:
                quiet = self._measure_stop(quiet, event["tick"])

    def _offer(self, goal_id, response, raw_stamp):
        """Keep the original deadline on hold. Feedback loss invalidates it in live and replay."""
        if _waiting(response):
            self.lease.discard(self.now)
            return False, None
        updated = "velocity" in response and self.lease.update(
            goal_id,
            stamp=response.get("stamp"),
            raw_stamp=response.get("raw_stamp"),
            velocity=response["velocity"],
            now=self.now,
        )
        return updated, response["raw_stamp"] if updated else raw_stamp

    def _valid_steps(self, raw_stamp):
        # Round endpoints exactly like now. At 240 Hz a single step is a fractional
        # number of nanoseconds, so summing rounded step lengths expires early.
        deadline = round(raw_stamp + MAX_AGE, 9)
        end = round(deadline / self.drive.dt)
        if round(end * self.drive.dt, 9) > deadline:
            end -= 1
        return max(0, end - self.drive.tick)

    def _delivery(self, updated, raw_stamp, wall_expired, canceling):
        if canceling:
            return "canceling", ZERO
        if raw_stamp is None:
            return "waiting", ZERO
        if not self._valid_steps(raw_stamp):
            return "expired_sim", ZERO
        if wall_expired:
            return "expired_wall", ZERO
        return ("updated" if updated else "held"), self.lease.sample(self.now)

    def _command_age(self, issued):
        """Profile completed simulation work without changing the wall-clock deadline."""
        if issued is None:
            return True, dict(raw_wall_age_ms=None, advance_cpu_ms=None, other_wall_ms=None)
        start, baseline = issued
        now = time.monotonic()
        age = now - start
        cpu = min(self._advance_cpu - baseline, age)
        return now >= start + MAX_AGE, dict(
            raw_wall_age_ms=round(age * 1000, 2),
            advance_cpu_ms=round(cpu * 1000, 2),
            other_wall_ms=round((age - cpu) * 1000, 2),
        )

    def _apply(self, velocity, steps, response, sample, *, prepared=None):
        if type(steps) is not int or not 0 < steps <= math.ceil(1 / (30 * self.drive.dt)):
            raise ValueError("Invalid navigation tick count")
        pose, measured = sample
        tick = self.drive.tick
        if prepared is None:
            prepared = self.drive.prepare(velocity)
        if self.replay or response is None:
            prepared(steps)
        else:
            start = time.monotonic()
            cpu = time.thread_time()
            prepared(steps)
            used = time.thread_time() - cpu
            if self.drive.tick == tick + steps:
                self._advance_cpu += min(used, time.monotonic() - start)
        self._log(
            "control",
            tick=tick,
            pose=pose,
            body=measured.tolist() if np.isfinite(measured).all() else None,
            velocity=velocity,
            steps=self.drive.tick - tick,
            response=response,
        )

    def _run(self, goal_id, target):
        if self.transport is None:
            from .transport import Nav2

            try:
                self.transport = Nav2(self.grid, self.out)
            except OSError:
                # The constructor cannot submit a goal. A failed exchange below can.
                return "failed", "transport_unavailable", False
        start, index, canceled = self.drive.tick, 0, None
        risk = None
        action_id = None
        sent = deque(maxlen=8)
        raw_stamp = issued = None
        while True:
            pose, body = self._read()
            if pose is None or not np.isfinite(body).all():
                return "failed", "localization_lost", False
            elapsed = (self.drive.tick - start) * self.drive.dt
            if elapsed >= self.timeout and canceled is None:
                canceled = self.now
                self.lease.revoke()
            if canceled is not None and self.now - canceled > 2:
                return "failed", "cancel_unconfirmed", False
            request = dict(goal_id=goal_id, t=self.now, pose=pose, body=body.tolist(), cancel=canceled is not None)
            if index == 0:
                request["target"] = target
            try:
                request.update(self._sense(pose, with_cloud=index % 3 == 0))
            except MotorFeedbackUnavailable:
                raise
            except ValueError as exc:
                return "failed", str(exc), False
            sent.append((self.now, (time.monotonic(), self._advance_cpu)))
            self._submitted = True  # A lost first reply still leaves a possible ROS goal.
            response = self.transport.exchange(request)
            # Sending the target may already have started a goal, even when
            # its very first acknowledgement is malformed or belongs to another action.
            self._active_goal = goal_id
            if response.get("goal_id") != goal_id:
                self._terminal = response
                return "failed", "wrong_goal", False
            terminal = _confirmed(response)
            if not terminal and (response.get("status") != "active" or "ros_status" in response):
                self._terminal = response
                return "failed", "invalid_action_status", False
            if not _owned(response, action_id):
                self._terminal = response
                return "failed", "wrong_action", False
            if not self.lease.match_input(goal_id, response):
                self._terminal = response
                return "failed", "invalid_velocity_source", False
            action_id = response.get("action_id")
            if terminal:
                self._active_goal = None
                self._terminal = dict(response, cancel_at=canceled)
                return *_outcome(self._terminal, risk), True
            updated, raw_stamp = self._offer(goal_id, response, raw_stamp)
            if raw_stamp is None:
                issued = None
            elif updated:
                # A new smoother stamp never renews the original command's wall deadline.
                issued = next((start for stamp, start in reversed(sent) if stamp <= raw_stamp), None)
            index += 1
            next_tick = start + round(index / (30 * self.drive.dt))
            steps = next_tick - self.drive.tick
            # A slow feedback read can consume the remaining lease after ROS responds.
            sample = self._read()
            if sample[0] is None or not np.isfinite(sample[1]).all():
                return "failed", "localization_lost", False
            expired, ages = self._command_age(issued)
            delivery, command = self._delivery(updated, raw_stamp, expired, canceled is not None)
            prepared = None
            if any(command):
                # The station needs one more whole-robot sample to preserve the other motor targets.
                try:
                    prepared = self.drive.prepare(command)
                except PredictedCollision as exc:
                    risk = str(exc)
                    canceled = self.now
                    self.lease.revoke()
                    delivery, command = "canceling", ZERO
                    ages["motion_risk"] = risk
                else:
                    expired, ages = self._command_age(issued)
                    if expired:
                        delivery, command, prepared = "expired_wall", ZERO, None
            valid = min(steps, self._valid_steps(raw_stamp)) if any(command) else steps
            self._apply(command, valid, dict(response, delivery=delivery, **ages), sample, prepared=prepared)
            if self.drive.tick != next_tick - steps + valid:
                return "failed", "localization_lost" if self._read()[0] is None else "clock_discontinuity", False
            if valid < steps:
                # Expiry is local to HEI. Keep the next ROS exchange on its original 30 Hz tick.
                sample = self._read()
                _, ages = self._command_age(issued)
                continuation = dict(
                    goal_id=goal_id,
                    action_id=action_id,
                    status="active",
                    continuation=True,
                    delivery="expired_sim",
                    **ages,
                )
                self._apply(ZERO, steps - valid, continuation, sample)
            if self.drive.tick != next_tick:
                return "failed", "clock_discontinuity", False

    def _measure_stop(self, count, before):
        # A control interval covers zero, one or two encoder samples. Never let
        # a quiet final reading hide motion at the earlier sampling instant.
        speed = self._read()[1]
        samples = [(self.drive.tick, speed)]
        sensors = getattr(self.drive, "sensors", None)
        if sensors is not None and np.isfinite(speed).all():
            odometry = sensors.odometry
            if odometry.last_tick is None or odometry.last_tick > self.drive.tick:
                samples = [(self.drive.tick, None)]
            elif odometry.last_tick <= before:
                return count
            elif odometry.previous_sample is not None and odometry.previous_sample[0] > before:
                samples.insert(0, odometry.previous_sample)
        for tick, reading in samples:
            body = reading.tolist() if reading is not None and np.isfinite(reading).all() else None
            self._stop_samples.append(dict(tick=tick, body=body))
            if body is None:
                return None
            count = count + 1 if math.hypot(*body[:2]) < 0.005 and abs(body[2]) < 0.01 else 0
        return count

    def _stop(self):
        stationary = 0
        pending = self._active_goal
        for _ in range(_STOP_POLLS):
            steps = round(1 / (30 * self.drive.dt))
            before = self.drive.tick
            self._apply(ZERO, steps, None, self._read())
            if self.drive.tick != before + steps:
                return None
            if pending:
                # A local sensor fault may leave ROS running. Advance its clock
                # while canceling, without publishing stale poses or accepting twists.
                try:
                    reply = self.transport.exchange(dict(goal_id=pending, t=self.now, cancel=True, retire=True))
                    self._retirement = reply
                    if reply.get("goal_id") != pending or reply.get("status") != "active":
                        pending = None
                except (OSError, TimeoutError) as exc:
                    self._retirement = dict(error=str(exc))
                    pending = None
            # A missing speed sample leaves parking unconfirmed. Keep advancing
            # the ROS cancellation clock on zero commands until the action retires.
            if stationary is not None:
                stationary = self._measure_stop(stationary, before)
            if not pending:
                if stationary is None:
                    return None
                if stationary >= _STOP_COUNT:
                    return True
        return None if stationary is None else stationary >= _STOP_COUNT

    def navigate(self, *, x, y, yaw):
        self.check_released()
        target = [x, y, yaw]
        if not self.replay:
            return self._navigate(target)
        try:
            return self._navigate(target)
        except (ValueError, KeyError, TypeError, IndexError, AttributeError) as exc:
            self._replay_error = ValueError(f"Navigation replay failed at tick {self.drive.tick}: {exc}")
            raise self._replay_error from exc

    def _navigate(self, target):
        pose, _ = self._read()
        available = pose is not None and self.grid.at(*pose[:2]) == "free"
        if self.replay:
            row = self._event("start" if available else "unavailable")
            if row["binding"] != self.binding or row["target"] != target or row["pose"] != pose:
                raise ValueError("Start, map, pose or target mismatch")
            goal_id = row["goal_id"] if available else row["receipt"]["receipt_id"]
        else:
            goal_id = uuid4().hex
        if not available:
            result = receipt(
                receipt_id=goal_id,
                target=target,
                status="unavailable",
                reason="localization_unavailable",
                measured=None,
                stopped=None,
            )
            if self.replay and row["receipt"] != result:
                raise ValueError("Unavailable receipt mismatch")
            self._log("unavailable", binding=self.binding, target=target, pose=pose, receipt=result)
            self.receipts.append(result)
            return result
        self._log("start", goal_id=goal_id, binding=self.binding, target=target, pose=pose)
        self.lease.start(goal_id, self.now)
        self.released = False
        self._submitted = False
        self._terminal = self._active_goal = self._retirement = None
        self._stop_samples = deque(maxlen=_STOP_COUNT)
        terminal = False
        stopped = None
        try:
            if self.replay:
                status, reason, terminal, stopped, expected = self._play(goal_id)
            else:
                try:
                    status, reason, terminal = self._run(goal_id, target)
                except MotorFeedbackUnavailable:
                    status, reason = "failed", "motor_feedback_unavailable"
                except (OSError, TimeoutError) as exc:
                    self._active_goal = None
                    self._terminal = dict(error=str(exc))
                    status, reason = "failed", "transport_lost"
        finally:
            self.lease.revoke()
            if not self.replay:
                stopped = self._stop()
        # A transient loss in the ROS exchange leaves no control row to invalidate the exposure on replay.
        if not terminal and reason == "localization_lost":
            self._invalidate_view()
        pose, _ = self._read()
        result = receipt(
            receipt_id=goal_id, target=target, status=status, reason=reason, stopped=stopped, measured=pose
        )
        if self.replay and result != expected:
            raise ValueError("Final navigation receipt mismatch")
        # A local failure before the first exchange has no ROS terminal to await.
        if stopped and (terminal or (not self._submitted and reason in _LOCAL_FAILURES)):
            self.lease.release()
            self.released = True
        self._log(
            "finish",
            receipt=result,
            terminal=terminal,
            action=self._terminal,
            retirement=self._retirement,
            stop_samples=list(self._stop_samples),
        )
        self.receipts.append(result)
        return result

    def report(self):
        if self._replay_error:
            raise self._replay_error
        if self.replay and next(self.replay, None) is not None:
            raise ValueError("Unused navigation replay commands")
        return dict(
            mode="controlled_replay" if self.replay else "controlled",
            **self.binding,
            map_verification="grid_and_shelves",
            receipts=self.receipts,
            trace="navigation.jsonl",
            sft_eligible=False,
        )

    def close(self):
        self.log.close()
        if self.replay:
            self.replay.close()
        if self.transport:
            self.transport.close()
