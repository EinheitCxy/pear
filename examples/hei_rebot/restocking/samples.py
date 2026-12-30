"""Validate HEI order evidence and public observations, and extract teacher notes."""

import base64
import json
import math
import re
from io import BytesIO
from tempfile import TemporaryDirectory
from typing import Literal, get_args

from hei_robot_mujoco_zmq_protocol import STATE_NAMES
from PIL import Image
from pydantic import Field
from scipy.spatial.transform import Rotation

from ..agents.protocol import parse_code
from ..ari.schemas import (
    MOBILE,
    MOTION,
    RESTOCK,
    SPATIAL,
    XYZ,
    Args,
    Arm,
    Camera,
    ObservedGrasps,
    StudentGrasps,
)
from ..evaluation.neighbors import verified_neighbors
from ..evaluation.order import CHECKS, window_steps
from ..perception.camera import CAMERAS
from ..perception.spatial import Source, support_hint
from .context import measurement_note, split_cell_notes
from .decision import student_prompt
from .odometry import gripper_gap_mm
from .order import planogram, product_names, work_order


def _verified_order(report):
    if report.get("scoring") != "order" or report.get("claim") != "success":
        raise ValueError("Expected a successful order, not a designated-point run")
    episode = report["episode"]
    sku = episode["sku"]
    task = work_order(sku)
    plan = planogram(sku, episode["seed"])
    score = report["order_score"]
    elapsed = report.get("elapsed_s")
    if type(elapsed) not in (float, int) or not math.isfinite(elapsed) or elapsed <= 0:
        raise ValueError("Invalid elapsed time for order verification")
    # MuJoCo accumulates time in floating point. All supported steps are
    # integral microseconds and remain constant throughout an episode.
    dt = round(elapsed / report["steps"], 6)
    if not math.isclose(dt * report["steps"], elapsed, rel_tol=1e-7):
        raise ValueError("Inconsistent order timing")
    required = window_steps(dt)
    matched = score.get("matched_object")
    if (
        report["order"] != task
        or report["planogram"] != plan
        or report["steps"] < required
        or type(score["samples"]) is not int
        or score["samples"] != required
        or score["success"] is not True
        or score.get("placement_success") is not True
        or any(
            not isinstance(checks, dict) or set(checks) != set(CHECKS) or not all(v is True for v in checks.values())
            for checks in (score["checks"], report["checks"])
        )
        or not isinstance(matched, str)
        or not re.fullmatch(r"hei_object_stock_" + re.escape(sku) + r"_\d+", matched)
        or score["supported_objects"] != [matched]
        or type(score["max_quantity"]) is not int
        or score["max_quantity"] != 1
    ):
        raise ValueError("Invalid order placement evidence")
    if not verified_neighbors(score.get("neighbors"), matched, report["steps"], required):
        raise ValueError("Invalid order neighbor evidence")
    return task, plan


def _public_motors(robot):
    return (
        isinstance(robot, dict)
        and set(robot) == {"ticks", "names", "measured", "target"}
        and type(robot["ticks"]) is int
        and robot["ticks"] >= 0
        and robot["names"] == list(STATE_NAMES)
        and all(
            isinstance(values, list)
            and len(values) == len(STATE_NAMES)
            and all(type(v) in (int, float) and math.isfinite(v) for v in values)
            for values in (robot["measured"], robot["target"])
        )
    )


class _FloorView(Args):
    height_m: float
    forward_xy: list[float] | None = Field(min_length=2, max_length=2)
    bottom_ray_m: float | None = Field(ge=0)
    low_surface_m: float | None


class _CameraInfo(Args):
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    fov_deg: list[float] | None
    floor_view: _FloorView | None = None


class _ArmFK(Args):
    mount_xyz: XYZ
    pad_xyz: XYZ
    closing_axis: XYZ
    approach_axis: XYZ
    target_error_mm: XYZ


class _Sensors(Args):
    cameras: dict[Camera, _CameraInfo]
    base_from_start_m_rad: XYZ | None
    gripper_gap_mm: dict[str, dict[str, float | None]]
    arm_fk: dict[Literal["left", "right"], _ArmFK] | None


def _public_sensors(data, blocks, sources, robot):
    try:
        sensors = _Sensors.model_validate(data)
        if set(sensors.cameras) != set(CAMERAS) or sensors.gripper_gap_mm != gripper_gap_mm(robot):
            return False
        if (sensors.arm_fk is None) != (sensors.cameras["front"].floor_view is None):
            return False
        if sensors.arm_fk is not None and (
            set(sensors.arm_fk) != {"left", "right"}
            or any(
                abs(math.hypot(*a.approach_axis) - 1) > 1e-4
                or abs(math.hypot(*a.closing_axis) - 1) > 1e-4
                or abs(sum(x * z for x, z in zip(a.closing_axis, a.approach_axis, strict=True))) > 1e-4
                for a in sensors.arm_fk.values()
            )
        ):
            return False
        for camera, block in zip(CAMERAS, blocks[2:7:2], strict=True):
            info = sensors.cameras[camera]
            if info.floor_view is not None:
                if sources[camera] == "none" or info.fov_deg is None:
                    return False
                direction = info.floor_view.forward_xy
                if direction is not None and not math.isclose(math.hypot(*direction), 1, abs_tol=1e-4):
                    return False
            fov = info.fov_deg
            if fov is not None and (len(fov) != 2 or not all(0 < a < 180 for a in fov)):
                return False
            with Image.open(
                BytesIO(base64.b64decode(block["image"].split(",", 1)[1], validate=True)), formats=["PNG"]
            ) as im:
                if (info.width, info.height) != im.size:
                    return False
    except (ValueError, OSError):
        return False
    return True


class _Tracking(Args):
    source: Literal["lift_encoder_mm", "arm_encoder_rad", "gripper_encoder_rad"]
    requested: list[float]
    measured: list[float]
    error: list[float]


class _MapTracking(Args):
    source: Literal["front_rgbd_map", "wheel_odometry_map", "front_rgbd_relocalized", "unavailable"]
    requested: XYZ
    measured: XYZ | None
    error: XYZ | None
    wheel: XYZ | None
    visual: XYZ | None
    visual_reason: str | None
    yaw_cycles_from_wheels: int = 0
    wheel_start_frame: XYZ | None = None
    visual_start_body: XYZ | None = None
    local_reason: str | None = None
    map_pose: XYZ | None = None

    def check_source(self, cmd):
        if self.requested != [cmd.dx, cmd.dy, cmd.dyaw]:
            raise ValueError("Inconsistent base request")
        if self.source != "front_rgbd_map" and self.yaw_cycles_from_wheels:
            raise ValueError("Unexpected visual yaw cycles")
        if self.wheel is None:
            # A turn from an unknown origin may yield a new map pose, never a map delta.
            if (
                cmd.dx
                or cmd.dy
                or not cmd.dyaw
                or self.measured is not None
                or self.visual is not None
                or self.wheel_start_frame is None
            ):
                raise ValueError("Invalid unlocalized movement")
            fixed = self.map_pose is not None
            if self.source != ("front_rgbd_relocalized" if fixed else "unavailable") or fixed != (
                self.visual_reason is None
            ):
                raise ValueError("Inconsistent relocalization")
            return
        if any(
            x is not None for x in (self.wheel_start_frame, self.visual_start_body, self.local_reason, self.map_pose)
        ):
            raise ValueError("Mixed motion frames")
        if self.source == "front_rgbd_map":
            if self.visual is None or self.visual_reason is not None or self.measured is None:
                raise ValueError("Missing map motion")
            cycles = round((self.wheel[2] - self.visual[2]) / math.tau)
            # The mapped endpoint and the displacement are rounded independently.
            expected = [*self.visual[:2], self.visual[2] + cycles * math.tau]
            if cycles != self.yaw_cycles_from_wheels or any(
                abs(x - y) > 1.001e-7 for x, y in zip(self.measured, expected, strict=True)
            ):
                raise ValueError("Inconsistent visual displacement")
        elif self.source == "wheel_odometry_map":
            if self.visual is not None or not self.visual_reason or self.measured != self.wheel:
                raise ValueError("Inconsistent wheel displacement")
        elif self.source != "unavailable" or not self.visual_reason or self.measured is not None:
            raise ValueError("Unexpected map displacement")


def _check_tracking(call):
    raw = call["result"].get("tracking")
    if call["tool"] == "move_base":
        track = _MapTracking.model_validate(raw)
        track.check_source(RESTOCK["move_base"].model_validate(call.get("arguments")))
    else:
        schema = (MOTION | MOBILE).get(call["tool"])
        if schema is None or call["tool"] == "finish":
            raise ValueError("Unexpected motor tracking")
        schema.model_validate(call.get("arguments"))
        track = _Tracking.model_validate(raw)
        source, width = {
            "set_lift": ("lift_encoder_mm", 1),
            "set_gripper": ("gripper_encoder_rad", 1),
        }.get(call["tool"], ("arm_encoder_rad", 7))
        if track.source != source or len(track.requested) != width:
            raise ValueError("Inconsistent encoder request")
    error = (
        None
        if track.measured is None
        else [round(r - m, 7) for r, m in zip(track.requested, track.measured, strict=True)]
    )
    if track.error != error:
        raise ValueError("Inconsistent tracking error")


class _Exposure(Args):
    camera: Camera
    capture_tick: int = Field(ge=0)
    frame_id: int = Field(ge=1)
    depth_source: Source


class _Point(_Exposure):
    pixel_xy: list[int] = Field(min_length=2, max_length=2)
    camera_xyz: XYZ | None
    world_xyz: XYZ | None
    uncertainty_mm: None
    depth_mad_mm: float | None = Field(ge=0)
    surface_tilt_deg: float | None = Field(default=None, ge=0, le=90)
    status: Literal["completed", "unlocated"]
    reason: Literal["no_depth", "invalid_depth", "uncalibrated_view"] | None = None


class _Candidate(Args):
    sku: str
    match: Literal["spec_match", "variant_only"] | None = None
    box_xyxy: list[int] = Field(min_length=4, max_length=4)
    pixel_xy: list[int] = Field(min_length=2, max_length=2)
    center_xyz: XYZ | None
    bottom_xyz: XYZ | None
    uncertainty_mm: None
    fit_residual_mm: float | None = Field(ge=0)
    visible_z_m: list[float] | None = Field(min_length=2, max_length=2)
    cap_patch_xyz: XYZ | None = None
    support_hint: Literal["unknown", "possible_floor_carton", "likely_shelf", "elevated"]
    status: Literal["estimated", "unlocated"]
    reason: Literal["no_depth", "invalid_depth", "uncalibrated_view", "insufficient_geometry"] | None = None


class _Objects(_Exposure):
    query: str
    hint_only: bool
    count: int
    objects: list[_Candidate] = Field(max_length=3)


class _GraspPose(Args):
    approach: Literal["top", "side"]
    xyz: XYZ
    pre_xyz: XYZ
    contact_xyz: XYZ
    width_m: float = Field(gt=0)
    quaternion_xyzw: list[float] = Field(min_length=4, max_length=4)


class _CADPose(_GraspPose):
    passed: int = Field(ge=0)
    total: int = Field(gt=0)


class _CADGrasps(Args):
    status: Literal["completed"]
    count: int
    candidates: list[_CADPose] = Field(max_length=3)


class _SensorCADPose(_CADPose):
    nominal_ik_arms: list[Arm] = Field(max_length=2)
    closing_axis: XYZ
    tilt_rad: float | None = None
    tcp_offset_m: float | None = Field(default=None, gt=0)

    def check_geometry(self, args):
        if args.approach not in ("auto", self.approach):
            raise ValueError("Mismatched CAD approach")
        if len(self.nominal_ik_arms) != len(set(self.nominal_ik_arms)):
            raise ValueError("Duplicate nominal IK arm")
        top = self.approach == "top"
        if top:
            if self.model_fields_set & {"tilt_rad", "tcp_offset_m"}:
                raise ValueError("Unexpected side-grasp annotations")
            roll = math.pi
        else:
            if self.tilt_rad is None or self.tcp_offset_m is None or not 0 <= self.tilt_rad < math.pi / 2:
                raise ValueError("Missing or invalid side-grasp geometry")
            roll = math.pi / 2 + self.tilt_rad
        # Roll changes the insertion direction while leaving the closing axis fixed.
        yaw = args.yaw_rad
        if args.sku == "Coke375" and "yaw_rad" not in args.model_fields_set:
            # The measured mounts may supply a different heading per candidate.
            yaw = math.atan2(self.closing_axis[1], self.closing_axis[0])
        expected = Rotation.from_euler("ZX", [yaw, roll])
        if (
            not math.isclose(math.hypot(*self.quaternion_xyzw), 1, abs_tol=1e-5)
            or not expected.approx_equal(Rotation.from_quat(self.quaternion_xyzw), atol=1e-6)
            or math.dist(expected.apply([1, 0, 0]), self.closing_axis) > 1e-6
        ):
            raise ValueError("Inconsistent CAD orientation")
        direction = expected.apply([0, 0, 1])
        if (
            math.dist(self.contact_xyz[:2], args.bottom_xyz[:2]) > 1e-8
            or math.dist(self.pre_xyz, self.xyz - direction * (0.065 if top else 0.07)) > 1e-8
            or (top and math.dist(self.xyz[:2], self.contact_xyz[:2]) > 1e-8)
            or (not top and math.dist(self.xyz, self.contact_xyz - direction * self.tcp_offset_m) > 1e-8)
        ):
            raise ValueError("Inconsistent CAD contact or approach")


class _SensorCADGrasps(_CADGrasps):
    candidates: list[_SensorCADPose] = Field(max_length=3)


class _ObservedPose(_GraspPose):
    arm: Arm


class _DepthGrasps(_Exposure):
    camera: Literal["front"]
    status: Literal["completed"]
    count: int
    candidates: list[_ObservedPose] = Field(max_length=3)
    reason: (
        Literal["no_depth", "uncalibrated_view", "insufficient_geometry", "too_wide", "blocked", "unreachable"] | None
    ) = None
    axis_xyz: XYZ | None = None
    fit_residual_mm: float | None = Field(default=None, ge=0)


def _check_measurement(call, report, frames, *, sensor_map=False):
    point = call["tool"] == "pixel_to_world"
    if call["tool"] == "propose_grasps":
        args = StudentGrasps.model_validate(call["arguments"]).root
        if not isinstance(args, ObservedGrasps):
            cad = (_SensorCADGrasps if sensor_map else _CADGrasps).model_validate(call["result"])
            if sensor_map:
                for candidate in cad.candidates:
                    candidate.check_geometry(args)
            if (
                cad.count != len(cad.candidates)
                or cad.count > args.top_k
                or any(g.passed > g.total for g in cad.candidates)
            ):
                raise ValueError("Inconsistent CAD grasp measurement")
            return
        result = _DepthGrasps.model_validate(call["result"])
        fitted = result.reason not in ("no_depth", "uncalibrated_view", "insufficient_geometry")
        if (
            result.count != len(result.candidates)
            or result.count > args.top_k
            or bool(result.count) != (result.reason is None)
            or (result.depth_source == "none") != (result.reason == "no_depth")
            or fitted != (result.fit_residual_mm is not None)
            or fitted != (result.axis_xyz is not None)
            or (fitted and not math.isclose(math.hypot(*result.axis_xyz), 1, abs_tol=1e-5))
            or any(
                (args.arm and g.arm != args.arm) or not math.isclose(math.hypot(*g.quaternion_xyzw), 1, abs_tol=1e-5)
                for g in result.candidates
            )
        ):
            raise ValueError("Inconsistent depth grasp measurement")
        camera = "front"
    else:
        args = SPATIAL[call["tool"]].model_validate(call["arguments"])
        result = (_Point if point else _Objects).model_validate(call["result"])
        camera = args.camera
    if (
        result.camera != camera
        or (args.frame_id is not None and args.frame_id != result.frame_id)
        or frames.get(camera) != (result.frame_id, result.capture_tick)
        or result.capture_tick > report["steps"]
        or report["depth_sources"].get(camera) != result.depth_source
    ):
        raise ValueError("Unexpected camera measurement")
    if call["tool"] == "propose_grasps":
        return
    if point:
        located = result.status == "completed"
        if (
            args.pixel_xy != result.pixel_xy
            or located != (result.world_xyz is not None)
            or located != (result.reason is None)
            or (result.camera_xyz is not None) != (located or result.reason == "uncalibrated_view")
            or (result.camera_xyz is None and result.depth_mad_mm is not None)
            or ("surface_tilt_deg" in result.model_fields_set and (not located or result.surface_tilt_deg is None))
            or (result.depth_source == "none") != (result.reason == "no_depth")
        ):
            raise ValueError("Inconsistent pixel measurement")
    else:
        if (
            not result.hint_only
            or args.query not in product_names()
            or result.query != args.query
            or result.count != len(result.objects)
        ):
            raise ValueError("Unexpected object candidates")
        for obj in result.objects:
            located = obj.status == "estimated"
            if "match" in obj.model_fields_set and (not obj.match or result.count != 1):
                raise ValueError("Expected a single local SKU selection")
            if "cap_patch_xyz" in obj.model_fields_set and (
                obj.cap_patch_xyz is None
                or obj.reason != "insufficient_geometry"
                or obj.visible_z_m is None
                or result.depth_source == "none"
            ):
                raise ValueError("Expected a measured upper surface on an incomplete depth fit")
            if (
                obj.sku != args.query
                or obj.support_hint != support_hint(obj.bottom_xyz, obj.visible_z_m)
                or (
                    obj.visible_z_m is not None
                    and (result.depth_source == "none" or obj.visible_z_m[0] > obj.visible_z_m[1])
                )
                or located != (obj.reason is None)
                or any(located != (v is not None) for v in (obj.center_xyz, obj.bottom_xyz, obj.fit_residual_mm))
                or (result.depth_source == "none") != (obj.reason == "no_depth")
            ):
                raise ValueError("Inconsistent object measurement")


def _student_payload(body, task, history=()):
    messages = body["messages"]
    if (
        set(body) != {"messages", "max_tokens"}
        or len(messages) != 2
        or messages[0] != dict(role="system", content=student_prompt(grasps=True, sku=task["sku"]))
        or set(messages[1]) != {"role", "content"}
        or messages[1]["role"] != "user"
    ):
        raise ValueError("Expected the public student prompt")
    blocks = messages[1]["content"]
    payload = json.loads(blocks[0]["text"])
    sources = payload.get("depth_sources")
    try:
        note = measurement_note(payload, history)
    except (AttributeError, IndexError, KeyError, TypeError, ValueError) as exc:
        raise ValueError("Invalid public measurements") from exc
    if note:
        if blocks[-1] != note:
            raise ValueError("Expected the measurement feedback after the images")
        blocks = blocks[:-1]
    labels = [b.get("text") for b in blocks[1::2]]
    if (
        set(payload) != {"task", "robot", "prior", "reviewed_notes", "depth_sources", "episode_context", "sensors"}
        or not isinstance(sources, dict)
        or set(sources) != set(CAMERAS)
        or any(source not in get_args(Source) for source in sources.values())
        or payload["task"] != task
        or payload["reviewed_notes"] != ""
        or not _public_motors(payload["robot"])
        or labels not in (list(CAMERAS), [*CAMERAS, "focus"])
        or len(blocks) != 1 + 2 * len(labels)
        or any(set(b) != {"type", "text"} or b["type"] != "text" for b in [blocks[0], *blocks[1::2]])
        or any(
            set(b) != {"type", "image"} or b["type"] != "image" or not b["image"].startswith("data:image/png;base64,")
            for b in blocks[2::2]
        )
        or not _public_sensors(payload["sensors"], blocks, sources, payload["robot"])
    ):
        raise ValueError("Expected a public work order, motor measurements, depth sources and ordered RGB inputs")
    return payload


def _check_trajectory(hit):
    if hit is None:
        return
    keys = {
        "source",
        "run",
        "sku",
        "segment",
        "arm",
        "episode_success",
        "receipt_id",
        "start_step",
        "end_step",
        "sample_rows",
        "keyframes",
    }
    channels = {"row", "time_s", "base_delta_m_rad", "lift_m", "q_rad", "opening_m"}
    if (
        not isinstance(hit, dict)
        or set(hit) != keys
        or hit["source"] != "mujoco"
        or hit["arm"] != "left"
        or not isinstance(hit["keyframes"], list)
        or not 2 <= len(hit["keyframes"]) <= 5
        or any(not isinstance(frame, dict) or set(frame) != channels for frame in hit["keyframes"])
    ):
        raise ValueError("Expected a public measured trajectory or null")


def write_teacher_notes(folder, turns):
    """Index public Astra comments and receipts independently of order success."""
    target = folder / "teacher-notes.jsonl"
    with TemporaryDirectory(dir=folder) as tmp:
        with open(f"{tmp}/{target.name}", "x") as output:
            for index, turn in enumerate(turns, 1):
                source = folder / "astra" / f"{index:04d}" / "response.txt"
                meta = json.loads(source.with_name("metadata.json").read_text())
                code = parse_code(source.read_text())
                if code != turn["code"]:
                    raise ValueError("Teacher response differs from the executed cell")
                notes, _ = split_cell_notes(code)
                row = dict(
                    episode=folder.name,
                    turn=index,
                    teacher=meta["model"],
                    reasoning_effort=meta["reasoning_effort"],
                    reasoning_output_tokens=(meta.get("usage") or {}).get("reasoning_output_tokens"),
                    hypothesis=notes.get("hypothesis"),
                    pending=notes.get("pending"),
                    source=str(source.relative_to(folder)),
                    code=code,
                    execution=turn["feedback"],
                )
                output.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        target.hardlink_to(output.name)
