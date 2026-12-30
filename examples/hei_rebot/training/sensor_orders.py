"""Admit only whole sensor-map orders reproduced with the public HEI tools."""

import ast
import base64
import json
import math
from io import BytesIO
from typing import Annotated, Literal

import numpy as np
from PIL import Image
from pydantic import Field

from ..agents.protocol import compact_grasps, displayed_motors, observation_text, parse_code
from ..ari.schemas import GRASPS, MOBILE, MOTION, NAVIGATION, SPATIAL, XYZ, Args, Camera
from ..astra import Astra, sensor_layout
from ..cells import Cells, _validate
from ..navigation.control import receipt as navigation_receipt
from ..perception.camera import CAMERAS
from ..perception.in_hand import MAX_PREDICTION_TICKS
from ..restocking.context import EpisodeContext
from ..restocking.decision import student_prompt
from ..restocking.odometry import gripper_gap_mm, possible_close_gaps_mm
from ..restocking.online import _gap_delta
from ..restocking.samples import (
    _CameraInfo,
    _check_measurement,
    _check_tracking,
    _public_motors,
    _public_sensors,
    _Sensors,
    _verified_order,
)
from ..robot.arm_fk import IK_TOLERANCE_M
from ..robot.channels import GRIPPER_INDEX
from ..robot.stl import nominal_clearance_mm

_TOOLS = set(GRASPS | MOBILE | MOTION | NAVIGATION | SPATIAL) | {"get_planogram"}
_PUBLIC_DEPTH = dict(front="rgbd", left_wrist="none", right_wrist="none")
_PUBLIC_SENSORS = {
    "bottle_pose",
    "cameras",
    "base_from_start_m_rad",
    "gripper_gap_mm",
    "arm_fk",
    "operation_frame",
    "body_twist_source",
    "wheel_sample_tick",
    "front_pose_source",
    "last_fine_motion",
    "navigation",
}
_SENSOR_MAP = dict(
    operation_frame="map",
    initial="front_rgbd_survey",
    base_velocity="body_wheel_encoders",
    front_pose="wheel_odometry_lift_urdf",
    features=["bus", "wheels"],
)


def _read(path):
    return json.loads(path.read_text())


def verify_window(report, rows, *, replay=False):
    """Recompute the full final interval, including the strict speed boundaries."""
    controller = report.get("controller")
    valid_controller = controller == "astra_student_tools"
    if replay:
        valid_controller = (valid_controller and "model" not in report) or (
            controller == "saved_cells" and "model" in report and report["model"] is None
        )
    if (
        not valid_controller
        or report.get("privileged") is not False
        or report.get("grasp_assist") is not False
        or report.get("physical_success") is not True
        or report.get("success") is not True
        or report.get("reason") is not None
        or type(report.get("steps")) is not int
        or type(report.get("ledger_steps")) is not int
        or report["steps"] <= 0
        or report["steps"] != report["ledger_steps"]
        or report.get("sensor_experiment") != _SENSOR_MAP
        or not report.get("navigation")
        or report.get("depth_sources") != dict(front="sim_rgbd", left_wrist="none", right_wrist="none")
    ):
        raise ValueError("Expected a completed, unassisted sensor-map order")
    task, _ = _verified_order(report)
    score = report["order_score"]
    if len(rows) != score["samples"]:
        raise ValueError("Incomplete order window")
    for tick, row in enumerate(rows, report["steps"] - len(rows) + 1):
        if (
            type(row.get("tick")) is not int
            or row["tick"] != tick
            or any(type(row.get(k)) not in (int, float) for k in ("upright", "speed_m_s", "spin_rad_s"))
            or row.get("supported_objects") != score["supported_objects"]
            or not all(row.get(key) is True for key in ("released", "in_region", "vacant"))
            or not 0.98 < row.get("upright", 0) <= 1 + 1e-12
            or not 0 <= row.get("speed_m_s", -1) < 0.01
            or not 0 <= row.get("spin_rad_s", -1) < 0.1
        ):
            raise ValueError(f"Invalid final-order evidence at tick {tick}")
    for key in ("speed_m_s", "spin_rad_s"):
        peak = score.get("peak_" + key)
        if type(peak) not in (int, float) or max(row[key] for row in rows) != peak:
            raise ValueError(f"Invalid peak {key}")
    return task


def _check_finish_source(code):
    """Reject program tails that cannot run after a guaranteed terminal call."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        raise ValueError("Invalid finish program") from exc
    _validate(tree, _TOOLS)
    unknown = object()
    visited, tails = set(), set()
    found = False

    def merge(paths):
        # None denotes a path that already finished. Retain only unambiguous bindings.
        live = [p for p in paths if p is not None]
        if not live:
            return None
        return {k: v for k, v in live[0].items() if all(p.get(k, unknown) is v for p in live[1:])}

    def walk(block, env):
        nonlocal found
        for stmt in block:
            if env is None:
                tails.add(stmt)
                continue
            visited.add(stmt)
            if isinstance(stmt, ast.If):
                cond = Cells.constant_value(stmt.test, env, unknown)
                if cond is unknown:
                    env = merge([walk(stmt.body, env.copy()), walk(stmt.orelse, env)])
                else:
                    env = walk(stmt.body if cond else stmt.orelse, env)
            elif isinstance(stmt, ast.For):
                limit = stmt.iter.args[0]
                count = Cells.constant_value(limit, env, unknown)
                # Dynamic ranges can have zero to three passes. Literal bounds were checked by Cells.
                dynamic = not isinstance(limit, ast.Constant)
                if dynamic and (type(count) is not int or not 0 <= count <= 3):
                    count = unknown
                paths = [env]
                for i in range(3 if count is unknown else count):
                    env = walk(stmt.body, env | {stmt.target.id: i})
                    if env is None:
                        break
                    paths.append(env)
                if count is unknown:
                    env = merge(paths)
            elif any(isinstance(n, ast.Attribute) and n.attr == "finish" for n in ast.walk(stmt)):
                found = True
                env = None
            elif isinstance(stmt, ast.Assign):
                name = stmt.targets[0].id
                value = Cells.constant_value(stmt.value, env, unknown)
                if value is unknown:
                    env.pop(name, None)
                else:
                    env[name] = value
        return env

    walk(tree.body, {})
    # A loop may finish on a later iteration after its tail executed on earlier ones.
    if tails - visited:
        raise ValueError("Unexecuted statements after finish")
    if not found:
        raise ValueError("Missing finish in teacher program")


def teacher_labels(folder, turns, prefix):
    """Return one-based target indices only after all actors and the final claim check out."""
    if type(prefix) is not int or not 0 <= prefix < len(turns):
        raise ValueError("Invalid teacher boundary")
    labels = {}
    for i, turn in enumerate(turns, 1):
        actor = "qwen_prefix" if i <= prefix else "astra"
        if turn.get("actor") != actor:
            raise ValueError("Incorrect actor at the handoff")
        result = turn["feedback"]
        calls = result["call_results"]
        if any(call["tool"] not in _TOOLS for call in calls):
            raise ValueError("Nonstudent tool")
        # Check executed receipts, including prefix and failed cells. A rejected call may appear only in code.
        for index, call in enumerate(calls, 1):
            if call["tool"] == "finish" and call["result"].get("status") == "finished":
                if i != len(turns) or index != len(calls):
                    raise ValueError("Execution continued after finish")
        if i <= prefix:
            continue
        source = folder / "astra" / f"{i - prefix:04d}"
        meta = _read(source / "metadata.json")
        if (
            meta["model"] != Astra.model
            or meta["reasoning_effort"] != "medium"
            or meta["returncode"] != 0
            or "error" in meta
            or parse_code((source / "response.txt").read_text()) != turn["code"]
        ):
            raise ValueError("Unverified teacher response")
        if result["exception"] is None and calls and all(_usable(call) for call in calls):
            labels[i] = turn["code"]
    if (
        len(turns) not in labels
        or calls[-1]["tool"] != "finish"
        or calls[-1]["arguments"].get("status") != "success"
        or calls[-1]["result"].get("status") != "finished"
    ):
        raise ValueError("Missing final successful finish")
    _check_finish_source(labels[len(turns)])
    return labels


def _usable(call):
    result = call.get("result")
    if not isinstance(result, dict):
        return False
    receipt = result.get("receipt", result)
    failed = ("failed", "execution_failed", "unavailable", "canceled", "rejected", "error")
    if not isinstance(receipt, dict) or result.get("status") in failed or receipt.get("status") in failed:
        return False
    if "receipt" in result and "error" in result:
        return False
    if call["tool"] != "navigate":
        return "error" not in receipt
    # Recompute the measured pose error and stop tolerances against the requested goal.
    try:
        goal = NAVIGATION["navigate"].model_validate(call["arguments"])
        expected = navigation_receipt(
            receipt_id=receipt["receipt_id"],
            target=[goal.x, goal.y, goal.yaw],
            measured=receipt["measured"],
            stopped=receipt["stopped"],
            status="reached",
            reason=None,
        )
    except (KeyError, ValueError):
        return False
    return (
        expected["status"] == "reached"
        and receipt == expected
        and all(type(x) in (int, float) for x in receipt["target"] + receipt["error"])
    )


def _rgb(block):
    if set(block) != {"type", "image"}:
        raise ValueError("Unexpected image metadata")
    header, data = block["image"].split(",", 1)
    if header != "data:image/png;base64":
        raise ValueError("Expected PNG")
    with Image.open(BytesIO(base64.b64decode(data, validate=True)), formats=["PNG"]) as frame:
        return np.asarray(frame.convert("RGB"), dtype=np.int16)


def compare_observation(saved, replay):
    """Require exact student text. Only RGB rendering roundoff is tolerated."""
    if (
        set(saved) != {"messages", "max_tokens"}
        or saved.keys() != replay.keys()
        or saved["max_tokens"] != replay["max_tokens"]
        or len(saved["messages"]) != 2
        or len(replay["messages"]) != 2
        or saved["messages"][0] != replay["messages"][0]
    ):
        raise ValueError("Different student prompt")
    user, other = saved["messages"][1], replay["messages"][1]
    if (
        set(user) != {"role", "content"}
        or user.keys() != other.keys()
        or user["role"] != "user"
        or other["role"] != "user"
    ):
        raise ValueError("Invalid user blocks")
    for a, b in zip(user["content"], other["content"], strict=True):
        if a["type"] == b["type"] == "image":
            x, y = _rgb(a), _rgb(b)
            if x.shape != y.shape or np.max(np.abs(x - y)) > 2 or np.mean(np.abs(x - y)) >= 0.005:
                raise ValueError("Replay image differs")
        elif a != b:
            raise ValueError("Replay observation text differs")


_XY = Annotated[list[float], Field(min_length=2, max_length=2)]
_Rect = Annotated[list[float], Field(min_length=4, max_length=4)]
_Row = Annotated[str, Field(pattern=r"^[.#?]{11}$")]
_Rows = Annotated[list[_Row], Field(min_length=11, max_length=11)]


class _Map(Args):
    name: str
    revision: str
    origin: XYZ
    resolution: float
    width: int
    height: int


class _Neighborhood(Args):
    step_m: float
    rows: _Rows
    area_rows: _Rows | None = None


class _View(Args):
    stamp: float = Field(ge=0)
    tick: int = Field(ge=0)
    frame_id: int | None = Field(ge=1)
    camera: Literal["front"]
    source: Literal["rgbd"]


class _Product(Args):
    sku: str
    match: Literal["spec_match", "variant_only"] | None = None
    bottom_xyz: XYZ
    local_xyz: XYZ
    uncertainty_mm: float | None
    fit_residual_mm: float | None
    observations: int = Field(ge=1)


class _Patch(Args):
    free: list[_Rect]
    occupied: list[_Rect]
    products: list[_Product]


class _History(_Patch):
    view: _View


class _Shelf(_Patch):
    name: str
    level: int | str
    origin: XYZ
    yaw: float
    front_midpoint_xy: _XY
    front_left_half_midpoint_xy: _XY
    front_right_half_midpoint_xy: _XY
    right_xy: _XY
    inward_xy: _XY
    inward_yaw: float
    size_m: XYZ
    cell_m: _XY
    unknown_cells: int
    history: list[_History]
    static_standoff_m: dict[Literal["left", "whole", "right"], list[_XY]] | None = None


class _ShelfMap(Args):
    name: str
    revision: str
    view: _View | None
    shelves: list[_Shelf]


class _Navigation(Args):
    frame: Literal["map"]
    localization: Literal["unavailable", "front_rgbd_survey_wheel_odometry"]
    pose: XYZ | None
    map: _Map | None = None
    stamp: float | None = None
    static_samples: _Neighborhood | None = None
    depth: Literal["rgbd", "unavailable"] | None = None
    footprint_radius_m: float | None = None
    nearest_visible_obstacle_from_base_m: float | None = None
    shelf_map: _ShelfMap | None = None
    static_envelope_m: float | None = None


class _FineMotion(Args):
    tick: int
    source: Literal["front_rgbd_map", "wheel_odometry_map", "front_rgbd_relocalized", "unavailable"]
    visual_reason: str | None
    yaw_cycles_from_wheels: int | None = None


def _public_navigation(nav, tick, dt):
    """Bind map timestamps and all shelf exposures to the request's physics clock."""
    try:
        reading = _Navigation.model_validate(nav)
    except ValueError:
        return False
    if reading.stamp is not None and reading.stamp != round(tick * dt, 9):
        return False
    if reading.pose is None:
        return reading.localization == "unavailable" and nav.keys() <= {"map", "stamp", "pose", "frame", "localization"}
    grid = reading.shelf_map
    if grid is not None:
        views = [patch.view for shelf in grid.shelves for patch in shelf.history]
        if grid.view is not None and (grid.view.tick != tick or grid.view.stamp != round(tick * dt, 9)):
            return False
        if any(view.tick > tick or view.stamp != round(view.tick * dt, 9) for view in views):
            return False
    return reading.localization == "front_rgbd_survey_wheel_odometry"


class _BottlePose(Args):
    profile_sku: str | None
    source: Literal["front_rgbd", "rigid_prediction", "unavailable"]
    bottom_xyz: XYZ | None
    lowest_z_m: float | None
    axis_xyz: XYZ | None
    tilt_deg: float | None = Field(ge=0, le=180)
    reference_tick: int | None = Field(ge=0)
    wrist: Literal["baseline", "similar", "changed", "unavailable"]
    residual_mm: float | None = Field(default=None, ge=0, le=2.5)
    reason: (
        Literal[
            "no_map_pose",
            "inconsistent_gap",
            "no_profile",
            "outside_grasp",
            "no_unique_fit",
            "unconfirmed_grip",
            "stale_measurement",
        ]
        | None
    ) = None


def _public_bottle_poses(poses, tick):
    if not isinstance(poses, dict) or not poses or not poses.keys() <= {"left", "right"}:
        return False
    for value in poses.values():
        try:
            pose = _BottlePose.model_validate(value)
        except ValueError:
            return False
        fields = (pose.bottom_xyz, pose.lowest_z_m, pose.axis_xyz, pose.reference_tick, pose.tilt_deg)
        if pose.source == "unavailable":
            if any(f is not None for f in fields) or pose.reason is None or "residual_mm" in value:
                return False
            continue
        if any(f is None for f in fields) or "reason" in value or not pose.profile_sku:
            return False
        axis = pose.axis_xyz
        tilt = math.degrees(math.atan2(math.hypot(*axis[:2]), axis[2]))
        if (
            pose.lowest_z_m > pose.bottom_xyz[2]
            or abs(math.hypot(*axis) - 1) > 1e-4
            or abs(tilt - pose.tilt_deg) > 0.006
        ):
            return False
        if pose.source == "front_rgbd":
            if pose.reference_tick != tick or pose.residual_mm is None:
                return False
        elif (
            pose.wrist != "similar"
            or "residual_mm" in value
            or not 0 < tick - pose.reference_tick <= MAX_PREDICTION_TICKS
        ):
            return False
    return True


def _survey_observation(data, blocks, sample, dt):
    """Require synchronized public readings, including the missing-map case."""
    s = data["sensors"]
    tick = s.get("wheel_sample_tick")
    nav = s.get("navigation", {})
    if "last_fine_motion" in s:
        try:
            motion = _FineMotion.model_validate(s["last_fine_motion"])
        except ValueError:
            return False
        if not 0 <= motion.tick <= data["robot"]["ticks"]:
            return False
    if (
        not s.keys() <= _PUBLIC_SENSORS
        or ("bottle_pose" in s and not _public_bottle_poses(s["bottle_pose"], sample["ticks"]))
        or not _public_navigation(nav, sample["ticks"], dt)
        or s.get("operation_frame") != "map"
        or s.get("body_twist_source") != "wheel_encoders"
        or type(tick) is not int
        or not 0 <= tick <= data["robot"]["ticks"]
    ):
        return False
    if nav["pose"] is None:
        if (
            s.get("front_pose_source") != "unavailable"
            or s.get("arm_fk") is not None
            or s.get("base_from_start_m_rad") is not None
        ):
            return False
    elif (
        s.get("front_pose_source") != "rgbd_survey_wheels_lift_urdf"
        or s.get("arm_fk") is None
        or s.get("base_from_start_m_rad") is None
    ):
        return False
    core = {key: s[key] for key in _Sensors.model_fields if key in s}
    return _public_sensors(core, blocks, data["depth_sources"], sample)


class _CloseSample(Args):
    tick: int = Field(ge=0)
    gap_mm: float | None = Field(ge=0, le=72)
    pad_xyz: XYZ | None
    approach_axis: XYZ | None = None


def _check_close(call, tick):
    args, result = call.get("arguments", {}), call["result"]
    grip = args.get("gripper", "hold")
    closes = (
        call["tool"] in ("set_gripper", "move_pose", "move_delta")
        and result.get("status") == "moved"
        and type(grip) in (int, float)
        and grip > 0
    )
    if not closes:
        if "close_sample" in result:
            raise ValueError("Unexpected close sample")
        return
    try:
        sample = _CloseSample.model_validate(result.get("close_sample"))
        _check_tracking(call)
    except (KeyError, ValueError) as exc:
        raise ValueError("Invalid close sample or motor tracking") from exc
    if sample.gap_mm not in possible_close_gaps_mm(result["tracking"]):
        raise ValueError("Different close gap and measured motor travel")
    if sample.tick != tick or args.get("arm") not in ("left", "right"):
        raise ValueError("Invalid close time or hand")


def _compare_close(close, reading, sensors=None):
    if close is None or close[1]["tick"] != reading["ticks"]:
        return
    arm, sample = close
    if gripper_gap_mm(reading)[arm]["measured"] != sample["gap_mm"]:
        raise ValueError("Different close gap at the same tick")
    if sensors is not None:
        hand = (sensors.get("arm_fk") or {}).get(arm)
        if (hand["pad_xyz"] if hand else None) != sample["pad_xyz"]:
            raise ValueError("Different close position at the same tick")
        if sample.get("approach_axis") != (hand.get("approach_axis") if hand else None):
            raise ValueError("Different close orientation at the same tick")


def _compare_motor_samples(call, start, end):
    """Use only encoder samples known to coincide with the action boundaries."""
    args = call["arguments"]
    tracking = call["result"]["tracking"]
    if call["tool"] == "set_lift":
        # The driver may settle within tolerance of the request at a different setpoint.
        channels = slice(-1, None)
        target = [args["height_mm"]]
    else:
        last = GRIPPER_INDEX[args["arm"]] + 1
        channels = slice(last - len(tracking["error"]), last)
        target = end["target"][channels]
    if start is not None:
        initial = start["measured"][channels]
        requested = [round(t - s, 7) for t, s in zip(target, initial, strict=True)]
        if requested != tracking["requested"]:
            raise ValueError("Different motor tracking and requested travel")
        if end is not None:
            measured = [round(m - s, 7) for m, s in zip(end["measured"][channels], initial, strict=True)]
            if measured != tracking["measured"]:
                raise ValueError("Different motor tracking and measured travel")
    if end is None:
        return
    expected = [t - m for t, m in zip(target, end["measured"][channels], strict=True)]
    # Requested travel and measured travel were independently rounded to seven decimals.
    if any(abs(a - b) > 1.001e-7 for a, b in zip(tracking["error"], expected, strict=True)):
        raise ValueError("Different motor tracking and encoder reading at the same tick")


def _observations(requests, turns, *, navigation_steps=(), wait_gaps=None):
    """One exact encoder sample per tick, even across dense grasp queries."""
    navigation = iter(navigation_steps)
    previous = last_close = None
    pending = []
    for i, (line, turn) in enumerate(zip(requests, turns, strict=True), 1):
        body = json.loads(line)
        _, notes = sensor_layout(body)
        data = json.loads(body["messages"][1]["content"][0]["text"])
        sample = data.get("robot")
        if not _public_motors(sample):
            raise ValueError("Unexpected student information")
        prior = data.get("prior")
        if i == 1 and prior != []:
            raise ValueError("An order must start at the first observation")
        if not isinstance(prior, list) or any(
            not isinstance(c, dict) or (c.get("tool") == "propose_grasps" and not isinstance(c.get("result"), dict))
            for c in prior
        ):
            raise ValueError(f"Unexpected student history at turn {i}")
        if compact_grasps(prior):
            sample = turn.get("observation_motors")
            if not _public_motors(sample) or displayed_motors(sample) != data["robot"]:
                raise ValueError(f"Invalid encoder sample for compact display at turn {i}")
        elif "observation_motors" in turn:
            raise ValueError(f"Unexpected encoder sample at turn {i}")
        # _observation_ticks already checked each call's execution time. A state
        # query may share the exposure tick, an intermediate tick or the next one.
        calls = turn.get("feedback", {}).get("call_results", [])
        _compare_close(last_close, sample, data.get("sensors"))
        for motion, start in pending:
            _compare_motor_samples(motion, start, sample)
        pending.clear()
        current = None if turn.get("wait_steps") else sample
        readings = [sample]
        for call in calls:
            tool, result = call["tool"], call["result"]
            if tool == "state":
                _compare_close(last_close, result)
                for motion, start in pending:
                    _compare_motor_samples(motion, start, result)
                pending.clear()
                current = result
                readings.append(result)
            elif tool in (MOTION | MOBILE | NAVIGATION) and tool != "finish":
                receipt = result.get("receipt", result)
                steps = (
                    next(navigation, None)
                    if tool == "navigate"
                    else receipt.get("executed_steps", result.get("executed_steps"))
                )
                if _steps(steps):
                    pending.clear()
                if result.get("status") == "moved":
                    _check_tracking(call)
                    if tool == "set_lift" and current is not None:
                        _compare_motor_samples(call, current, None)
                    if tool != "move_base":
                        pending.append((call, current))
                    if "close_sample" in result:
                        last_close = call["arguments"]["arm"], result["close_sample"]
                if steps:
                    current = None
        for reading in readings:
            if wait_gaps and reading["ticks"] in wait_gaps:
                actual = {arm: v["measured"] for arm, v in gripper_gap_mm(reading).items()}
                if actual != wait_gaps[reading["ticks"]]:
                    raise ValueError(f"Different wait gap and encoder sample at turn {i}")
            if previous is not None and previous["ticks"] == reading["ticks"] and previous != reading:
                raise ValueError(f"Different encoder readings at the same tick at turn {i}")
            previous = reading
        yield body, data, notes, sample


def _steps(value):
    if type(value) is not int or value < 0:
        raise ValueError("Invalid execution clock increment")
    return value


class _Recapture(_CameraInfo):
    camera: Camera
    frame_id: int = Field(ge=1)
    pixel_xy: list[int] | None = Field(default=None, min_length=2, max_length=2)
    rgb: list[Annotated[int, Field(ge=0, le=255)]] | None = Field(default=None, min_length=3, max_length=3)


def _camera_call(call, frames, frame_id, tick):
    """Mirror Views' per-camera cache, including explicit captures after waiting or moving."""
    tool, result = call["tool"], call["result"]
    if not isinstance(result, dict):
        raise ValueError("Missing camera receipt")
    if tool not in ("image", "show"):
        _check_measurement(call, dict(steps=tick, depth_sources=_PUBLIC_DEPTH), frames, sensor_map=True)
        return frame_id

    args = SPATIAL[tool].model_validate(call["arguments"])
    camera = args.camera
    if result.get("camera") != camera:
        raise ValueError("Unexpected camera")
    if tool == "image":
        image = _Recapture.model_validate(result)
        frame_id += 1
        if (
            image.frame_id != frame_id
            or image.pixel_xy != args.pixel_xy
            or (image.rgb is None) != (args.pixel_xy is None)
        ):
            raise ValueError("Unexpected camera capture")
        if image.pixel_xy is not None:
            x, y = image.pixel_xy
            if not (0 <= x < image.width and 0 <= y < image.height):
                raise ValueError("Pixel outside camera")
        if camera != "front" and "floor_view" in result:
            raise ValueError("Unexpected wrist camera depth")
        frames[camera] = frame_id, tick
        return frame_id

    if camera not in frames:
        raise ValueError("Unknown or expired camera exposure")
    number, captured = frames[camera]
    if args.frame_id is not None and args.frame_id != number:
        raise ValueError("Unexpected requested camera frame")
    # A crop of the current exposure has no explicit timestamp in its receipt.
    expected = {} if captured == tick else dict(frame_id=number, capture_tick=captured)
    actual = {k: v for k, v in result.items() if k not in ("camera", "box_xyxy")}
    if actual != expected or any(type(actual[k]) is not int for k in expected):
        raise ValueError("Unexpected camera measurement")
    box = result.get("box_xyxy")
    if (
        not isinstance(box, list)
        or len(box) != 4
        or any(type(v) is not int for v in box)
        or not (0 <= box[0] < box[2] and 0 <= box[1] < box[3])
        or (box[:2] != [0, 0] if args.box_xyxy is None else box != args.box_xyxy)
    ):
        raise ValueError("Invalid camera focus box")
    return frame_id


def _wait_gaps(records, dt):
    """Combine available encoder readings from both executions at the same physical tick."""
    gaps = {}
    for row in records:
        summary = row["summary"]
        before, after = summary["before"], summary["after"]
        for sample in (before, after):
            if isinstance(sample.get("unavailable"), str) and "gap_mm" not in sample:
                continue
            pair = sample.get("gap_mm")
            if (
                "unavailable" in sample
                or not isinstance(pair, dict)
                or set(pair) != {"left", "right"}
                or any(x is not None and (type(x) not in (float, int) or not 0 <= x <= 72) for x in pair.values())
            ):
                raise ValueError("Invalid wait encoder reading")
            if gaps.setdefault(sample["tick"], pair) != pair:
                raise ValueError("Different wait readings at the same tick")
        duration, delta = summary.get("duration_s"), summary.get("gap_delta_mm")
        if (
            type(duration) not in (float, int)
            or duration != row["env_steps"] * dt
            or delta != _gap_delta(before, after)
            or any(type(x) is bool for x in delta.values())
        ):
            raise ValueError("Inconsistent wait duration or encoder change")
    return gaps


def _clock_rows(path, waits=None):
    """A failed tool with zero steps can have a ledger entry but no public receipt."""
    if not path.is_file():
        return
    rows = _read(path)
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise ValueError("Invalid execution clock ledger")
    for row in rows:
        if waits is not None and row.get("tool") == "inference_wait":
            waits.append(row)
        steps = row.get("env_steps")
        if row.get("tool") == "navigate" and row.get("ok") is False and _steps(steps) == 0 and not row.get("summary"):
            continue
        if row.get("tool") in ("inference_wait", "navigate") or (steps is not None and _steps(steps)):
            yield row


def _advance_clock(rows, tick, tool, steps, *, receipt_id=None):
    # Nav2 supplies elapsed steps only in the ledger, even for a zero-step arrival.
    if tool != "navigate" and not _steps(steps):
        return tick
    row = next(rows, None)
    if not row or row.get("tool") != tool or row.get("ok") is not True:
        raise ValueError("Execution clock disagrees with tool sequence")
    elapsed = _steps(row.get("env_steps"))
    if steps is not None and elapsed != _steps(steps):
        raise ValueError("Execution clock disagrees with receipt")
    summary = row.get("summary", {})
    if tool == "navigate" and (receipt_id is None or summary.get("receipt_id") != receipt_id):
        raise ValueError("Navigation clock disagrees with receipt")
    if tool == "inference_wait" and (
        _steps(row.get("kwargs", {}).get("steps")) != elapsed
        or _steps(summary.get("before", {}).get("tick")) != tick
        or _steps(summary.get("after", {}).get("tick")) != tick + elapsed
    ):
        raise ValueError("Wait clock disagrees with exposure")
    return tick + elapsed


def _observation_ticks(folder, turns, report, *, focus_by_turn=None, navigation_steps=None, waits=None):
    """The request precedes inference and all executed calls, even if the cell later raises."""
    clock = _clock_rows(folder / "ledger.json", waits)
    ticks = []
    tick = waited = frame_id = 0
    focus = None
    for turn in turns:
        ticks.append(tick)
        if focus is not None and focus_by_turn is not None:
            focus_by_turn[len(ticks)] = focus
        focus = None
        recaptures = {}
        frames = {camera: (frame_id + i, tick) for i, camera in enumerate(CAMERAS, 1)}
        frame_id += len(CAMERAS)
        delay = _steps(turn.get("wait_steps", 0))
        tick = _advance_clock(clock, tick, "inference_wait", delay)
        waited += delay
        for call in turn["feedback"]["call_results"]:
            tool = call["tool"]
            if tool == "state":
                state = call["result"]
                if call.get("arguments") != {} or not _public_motors(state) or state["ticks"] != tick:
                    raise ValueError("Unexpected state receipt or execution tick")
            elif tool == "get_planogram":
                if call.get("arguments") != {} or call["result"] != report["planogram"]:
                    raise ValueError("Unexpected public planogram")
            elif tool in ("image", "show", "pixel_to_world", "find_object", "propose_grasps"):
                frame_id = _camera_call(call, frames, frame_id, tick)
                if tool == "image":
                    recaptures[call["result"]["camera"]] = call["result"]
                elif tool == "show":
                    if focus is not None:
                        raise ValueError("Multiple show receipts for one focus image")
                    focus = call, recaptures.get(call["result"]["camera"])
            if tool == "finish" or tool not in (MOBILE | MOTION | NAVIGATION):
                continue
            result = call["result"]
            receipt = result.get("receipt", result)
            steps = receipt.get("executed_steps", result.get("executed_steps"))
            start = tick
            tick = _advance_clock(clock, tick, tool, steps, receipt_id=receipt.get("receipt_id"))
            if tool == "navigate" and navigation_steps is not None:
                navigation_steps.append(tick - start)
            _check_close(call, tick)
            if tick != start or (tool == "navigate" and receipt.get("status") == "reached"):
                frames.clear()
                recaptures.clear()
                focus = None
    if tick != report["steps"] or waited != _steps(report.get("wait_steps", waited)) or next(clock, None) is not None:
        raise ValueError("Execution clock disagrees with order")
    return ticks


def _check_focus(blocks, previous, focus):
    """A surviving show attaches its selected crop exactly once, after the next three views."""
    present = len(blocks) > 7 and blocks[7].get("text") == "focus"
    if present != (focus is not None):
        raise ValueError("Missing or unexpected focus image")
    if not present:
        return
    call, recapture = focus
    result = call["result"]
    if recapture is None:
        source = _rgb(previous[2 + 2 * CAMERAS.index(result["camera"])])
        height, width = source.shape[:2]
    else:
        # Explicit image() records camera dimensions but does not archive the full recaptured RGB.
        width, height = recapture.get("width"), recapture.get("height")
        if type(width) is not int or type(height) is not int:
            raise ValueError("Missing focus source dimensions")
    box = call["arguments"].get("box_xyxy") or [0, 0, width, height]
    x, y, right, bottom = box
    if result.get("box_xyxy") != box or not (0 <= x < right <= width and 0 <= y < bottom <= height):
        raise ValueError("Invalid focus crop bounds")
    crop = _rgb(blocks[8])
    if crop.shape[:2] != (bottom - y, right - x):
        raise ValueError("Invalid focus image dimensions")
    if recapture is None and not np.array_equal(crop, source[y:bottom, x:right]):
        raise ValueError("Wrong focus image for selected camera and crop")
    if recapture is not None and recapture.get("pixel_xy") is not None:
        u, v = recapture["pixel_xy"]
        # Both were read from one exposure. Cross-render tolerance does not apply within it.
        if x <= u < right and y <= v < bottom and not np.array_equal(crop[v - y, u - x], recapture["rgb"]):
            raise ValueError("Wrong focus image for recaptured pixel")


def _check_horizontal_order(turns):
    """Check the whole Coke375 trace, including any prefix, failed attempts and regrasp."""
    from scipy.spatial.transform import Rotation

    proposed = False
    nonempty = False
    for turn in turns:
        for call in turn["feedback"]["call_results"]:
            tool, args, result = call["tool"], call["arguments"], call["result"]
            if tool == "propose_grasps":
                for g in result["candidates"]:
                    axis = Rotation.from_quat(g["quaternion_xyzw"]).as_matrix()[:, 2]
                    if (
                        g["approach"] != "side"
                        or abs(axis[2]) > 1e-6
                        or not np.allclose(np.subtract(g["xyz"], g["pre_xyz"]), 0.070 * axis, atol=1e-6, rtol=0)
                        or abs(g["contact_xyz"][2] - g["xyz"][2]) > 1e-6
                    ):
                        raise ValueError("Expected horizontal Coke375 proposals")
                    proposed = True
            if tool not in ("set_gripper", "move_pose", "move_delta") or result.get("status") != "moved":
                continue
            grip = args.get("gripper")
            if type(grip) not in (int, float) or grip <= 0:
                continue
            sample = result.get("close_sample") or {}
            axis = sample.get("approach_axis")
            # At most one IK position tolerance of vertical drift per 70 mm of insertion.
            if (
                not proposed
                or axis is None
                or not math.isclose(math.hypot(*axis), 1, abs_tol=1e-5)
                or 0.070 * abs(axis[2]) > IK_TOLERANCE_M
            ):
                raise ValueError("Missing or non-horizontal Coke375 closure")
            nonempty |= bool(nominal_clearance_mm(sample.get("gap_mm")))
    if not nonempty:
        raise ValueError("Expected a measured horizontal Coke375 closure with positive clearance")


def verified_sensor_order(folder, replay):
    """Read a full, independent public-tool replay before returning any training pair."""
    if folder.samefile(replay):
        raise ValueError("A separate sensor replay is required")
    report = _read(folder / "report.json")
    rows = _read(folder / "order_window.json")
    task = verify_window(report, rows)
    second = _read(replay / "report.json")
    # The replay executes saved programs. It has no teacher boundary or live model responses.
    if "prefix_cells" in second or (replay / "astra").exists():
        raise ValueError("A separate sensor replay is required")
    window = _read(replay / "order_window.json")
    if (
        verify_window(second, window, replay=True) != task
        or rows != window
        or report["episode"] != second["episode"]
        or report["order_score"] != second["order_score"]
    ):
        raise ValueError("Replay did not reproduce the order")
    prefix = report["prefix_cells"]
    turns = _read(folder / "turns.json")
    reproduced = _read(replay / "turns.json")
    if len(turns) != report["cells"] or len(reproduced) != second["cells"]:
        raise ValueError("Incomplete trajectory")
    if prefix:
        fork = _read(folder / "fork.json")
        if (
            fork["prefix_cells"] != prefix
            or fork["prefix"] != report["source"]
            or fork["live_from"] != prefix + 1
            or not fork["verified_controls"]
            or not fork["identical_sensors"]
            or not fork["identical_receipt"]
        ):
            raise ValueError("Unverified Qwen prefix")
    elif report.get("source") is not None or (folder / "fork.json").exists():
        raise ValueError("A full teacher order cannot have a student prefix")
    labels = teacher_labels(folder, turns, prefix)
    ledger, other_ledger = folder / "ledger.json", replay / "ledger.json"
    if not ledger.is_file() or not other_ledger.is_file() or ledger.samefile(other_ledger):
        raise ValueError("Each execution clock requires an independent ledger")
    if _steps(report.get("wait_steps")) != _steps(second.get("wait_steps")):
        raise ValueError("Replay wait clock disagrees with source")
    focus_by_turn = {}
    navigation_steps, replay_navigation = [], []
    waits = []
    ticks = _observation_ticks(
        folder, turns, report, focus_by_turn=focus_by_turn, navigation_steps=navigation_steps, waits=waits
    )
    replay_ticks = _observation_ticks(replay, reproduced, second, navigation_steps=replay_navigation, waits=waits)
    if task["sku"] == "Coke375":
        _check_horizontal_order(turns)
    # Navigation receipts omit duration. Equal per-turn totals could mask different intermediate motion times.
    if ticks != replay_ticks or navigation_steps != replay_navigation:
        raise ValueError("Replay clock disagrees with source")
    dt = round(report["elapsed_s"] / report["steps"], 6)
    if prefix and "ticks" in fork and _steps(fork["ticks"]) != ticks[prefix]:
        raise ValueError("Handoff clock disagrees with prefix")
    system = dict(role="system", content=student_prompt(grasps=True, navigation=True, sensor_map=True, sku=task["sku"]))
    examples = []
    context = EpisodeContext()
    history = []
    previous = (None, None)
    with (folder / "requests.jsonl").open() as saved, (replay / "requests.jsonl").open() as fresh:
        observations = _observations(saved, turns, navigation_steps=navigation_steps, wait_gaps=_wait_gaps(waits, dt))
        records = zip(observations, fresh, turns, reproduced, ticks, strict=True)
        for i, ((body, data, notes, sample), new, turn, again, tick) in enumerate(records, 1):
            if turn.get("wait_steps", 0) != again.get("wait_steps", 0):
                raise ValueError(f"Replay wait clock disagrees with source at turn {i}")
            execution = dict(code=turn["code"], feedback=turn["feedback"])
            if "wait_steps" in again:
                execution["wait_steps"] = turn.get("wait_steps", 0)
            if "observation_motors" in turn:
                execution["observation_motors"] = sample
            if again != execution:
                raise ValueError(f"Different execution at turn {i}")
            reproduced_body = json.loads(new)
            compare_observation(body, reproduced_body)
            current = (body["messages"][1]["content"], reproduced_body["messages"][1]["content"])
            for blocks, last in zip(current, previous, strict=True):
                _check_focus(blocks, last, focus_by_turn.get(i))
            previous = current
            if body["messages"][0] != system or body["max_tokens"] != 512:
                raise ValueError("Expected current sensor prompt")
            if i == 1 and sample["ticks"] != 0:
                raise ValueError("An order must start at the first observation")
            if sample["ticks"] != tick:
                raise ValueError(f"Observation clock disagrees with execution at turn {i}")
            if (
                set(data) != {"task", "sensors", "robot", "episode_context", "prior", "depth_sources"}
                or data["task"] != task
                or data["depth_sources"] != _PUBLIC_DEPTH
                or not _survey_observation(data, body["messages"][1]["content"], sample, dt)
            ):
                raise ValueError("Unexpected student information")
            images = [block["image"] for block in body["messages"][1]["content"][2:7:2]]
            expected, expected_notes = context.student_observation(
                task, sample, data["sensors"], history, images, data["depth_sources"]
            )
            block = dict(type="text", text=observation_text(expected))
            if body["messages"][1]["content"][0] != block or notes != expected_notes:
                raise ValueError(f"Unexpected student history at turn {i}")
            context.record(again)
            history.append(again)
            if i in labels:
                examples.append(dict(turn=i, body=body, code=labels[i]))
    return examples


def verified_full_orders(pairs):
    """Keep independent, complete teacher trajectories grouped by the source episode."""
    orders = {}
    for source, replay in pairs:
        report = _read(source / "report.json")
        if report["prefix_cells"] != 0:
            raise ValueError("Only full teacher orders belong in the end-to-end batch")
        seed = report["episode"]["seed"]
        if seed in orders:
            raise ValueError(f"Duplicate source episode {seed}")
        orders[seed] = verified_sensor_order(source, replay)
    return orders
