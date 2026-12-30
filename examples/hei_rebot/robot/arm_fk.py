"""Nominal HEI pad kinematics from front calibration and six arm encoders."""

from functools import cache
from xml.etree.ElementTree import parse

import numpy as np
from scipy.spatial.transform import Rotation

IK_TOLERANCE_M = 0.002
ROTATION_WEIGHT_M = 0.15

# With a vertical pad, J5's local X projects mostly along Z. The URDF test
# bounds its horizontal contribution including IK error and rounds up in mm.
VERTICAL_GRASP_SPAN_MM = 543
# With unrestricted wrist orientation the two URDF chains, including
# position tolerance, give a larger upper bound rounded up to whole mm.
PAD_SPAN_MM = 739


def _origin(joint):
    origin = joint.find("origin")
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_euler("xyz", np.fromstring(origin.attrib["rpy"], sep=" ")).as_matrix()
    pose[:3, 3] = np.fromstring(origin.attrib["xyz"], sep=" ")
    return pose


@cache
def _joints():
    from ..sim import URDF

    return {node.attrib["name"]: node for node in parse(URDF).findall("joint")}


@cache
def wrist_from_pad(side):
    """The wrist camera and the midpoint between both racks share the last arm link."""
    joints = _joints()
    camera = _origin(joints[f"{side}_wrist_camera_joint"]) @ _origin(joints[f"{side}_wrist_camera_optical_joint"])
    return np.linalg.inv(camera) @ _chains()[side][2]


@cache
def _chains():
    # Only read the static robot description. Both mounts and the front camera
    # are fixed to the carriage, so the transform needs no base or lift truth.
    from ..sim import PREFIX

    joints = _joints()
    camera = _origin(joints["front_camera_joint"]) @ _origin(joints["front_camera_optical_joint"])
    chains = {}
    for side, prefix in PREFIX.items():
        mount = np.linalg.inv(camera) @ _origin(joints[prefix + "_base_mount"])
        links = []
        for i in range(1, 7):
            joint = joints[f"{prefix}_joint{i}"]
            links.append((_origin(joint), np.fromstring(joint.find("axis").attrib["xyz"], sep=" ")))
        # Symmetric rack travel cancels at the midpoint. move_pose uses the
        # pad centre 12 mm along the finger axis, not the URDF fingertip.
        a, b = (_origin(joints[f"{prefix}_end_joint_{finger}_finger"]) for finger in "LR")
        pad = a.copy()
        pad[:3, 3] = (a[:3, 3] + b[:3, 3]) / 2 + 0.012 * a[:3, 2]
        chains[side] = mount, links, pad
    return chains


def _pose(mount, links, pad, angles):
    pose = mount
    for (origin, axis), angle in zip(links, angles, strict=True):
        pose = pose @ origin
        pose[:3, :3] = pose[:3, :3] @ Rotation.from_rotvec(axis * angle).as_matrix()
    return pose @ pad


def arm_fk(robot, world_from_camera):
    if world_from_camera is None:
        return None
    result = {}
    for side, first in (("right", 0), ("left", 7)):
        relative, links, pad = _chains()[side]
        mount = world_from_camera @ relative
        measured, target = (_pose(mount, links, pad, robot[key][first : first + 6]) for key in ("measured", "target"))
        result[side] = dict(
            mount_xyz=mount[:3, 3].round(4).tolist(),
            pad_xyz=measured[:3, 3].round(4).tolist(),
            closing_axis=measured[:3, 0].round(5).tolist(),
            approach_axis=measured[:3, 2].round(5).tolist(),
            target_error_mm=((target[:3, 3] - measured[:3, 3]) * 1000).round(2).tolist(),
        )
    return result


def _finite(value, shape, name):
    array = np.asarray(value, dtype=float)
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f"Expected finite {name} of shape {shape}")
    return array


def _arm(side, measured, world_from_camera):
    from . import driver

    bounds = driver.arm_bounds(side)
    relative, links, pad = _chains()[side]
    mount = world_from_camera @ relative
    first = 7 if side == "left" else 0
    angles = _finite(measured[first : first + 6] if measured is not None else None, (6,), "arm encoders")
    return (mount, links, pad), angles, bounds


def _solve(chain, angles, bounds, goals, rotation, *, requested_arm=None):
    """Probe candidates silently. Explain an explicit motion failure without changing the IK branch."""
    from scipy.optimize import least_squares

    mount, links, pad = chain
    q = np.clip(angles, *bounds)

    def error(angles, goal):
        pose = _pose(mount, links, pad, angles)
        delta = rotation * Rotation.from_matrix(pose[:3, :3]).inv()
        return np.concatenate((pose[:3, 3] - goal, ROTATION_WEIGHT_M * delta.as_rotvec()))

    # Strip off the fixed wrist-to-pad transform before bounding link travel.
    wrist = rotation.apply(pad[:3, :3].T @ pad[:3, 3])
    shoulder = (mount @ links[0][0])[:3, 3]
    span = sum(np.linalg.norm(origin[:3, 3]) for origin, _ in links[1:]) + IK_TOLERANCE_M
    for goal in goals:
        distance = np.linalg.norm(goal - wrist - shoulder)
        if distance > span:
            if requested_arm:
                raise ValueError(
                    f"{requested_arm} wrist target {1000 * distance:.1f} mm exceeds IK span {1000 * span:.1f} mm "
                    "at requested orientation. No motion sent."
                )
            return None
        sol = least_squares(error, q, bounds=bounds, args=(goal,), max_nfev=60)
        if np.linalg.norm(sol.fun) > IK_TOLERANCE_M:
            if requested_arm:
                pos_mm = 1000 * np.linalg.norm(sol.fun[:3])
                deg = np.degrees(np.linalg.norm(sol.fun[3:]) / ROTATION_WEIGHT_M)
                limits = [f"J{i} {'min' if v < 0 else 'max'}" for i, v in enumerate(sol.active_mask, 1) if v]
                raise ValueError(
                    f"{requested_arm} local IK failed. Trial residual {pos_mm:.1f} mm, {deg:.2f} deg. "
                    f"Trial limits {', '.join(limits) or 'none'}. No motion sent."
                )
            return None
        q = sol.x
    return q


def straight_path(side, target, world_from_camera, delta, rotation, progress):
    """Follow a fixed-orientation pad translation from the last commanded angles."""
    from scipy.interpolate import CubicSpline

    chain, q, bounds = _arm(side, target, world_from_camera)
    start = _pose(*chain, q)[:3, 3]
    delta = _finite(delta, (3,), "pad displacement")
    # Solve along the same IK branch at most 8 mm apart. A joint-space
    # spline avoids the velocity jumps of piecewise linear interpolation.
    knots = np.linspace(0, 1, max(2, int(np.ceil(np.linalg.norm(delta) / 0.008)) + 1))
    angles = []
    for t in knots:
        q = _solve(chain, q, bounds, (start + t * delta,), rotation)
        if q is None:
            raise ValueError("Unreachable grip center on path")
        angles.append(q)
    return CubicSpline(knots, angles)(progress)


def reachable(side, measured, world_from_camera, pre, xyz, rotation):
    """Check pre-grasp then grip centre, seeding the second solve with the first."""
    return _solve(*_arm(side, measured, world_from_camera), (pre, xyz), rotation) is not None


def solve_arm(
    side, measured, world_from_camera, *, xyz=None, quaternion_xyzw=None, dxyz=None, rotation_vector_world=None
) -> np.ndarray:
    """Return six SDK joint angles for an absolute or incremental pad pose in the operating frame."""
    absolute = xyz is not None or quaternion_xyzw is not None
    relative = dxyz is not None or rotation_vector_world is not None
    if absolute == relative:
        raise ValueError("Specify either an absolute pose or a pose delta")

    camera = _finite(world_from_camera, (4, 4), "world_from_camera")
    axes = camera[:3, :3]
    if (
        not np.allclose(camera[3], [0, 0, 0, 1])
        or not np.allclose(axes.T @ axes, np.eye(3), atol=1e-6)
        or np.linalg.det(axes) <= 0
    ):
        raise ValueError("Expected a rigid world_from_camera transform")
    chain, angles, bounds = _arm(side, measured, camera)
    pose = _pose(*chain, angles)
    goal = pose[:3, 3] if xyz is None else _finite(xyz, (3,), "xyz")
    if dxyz is not None:
        goal = goal + _finite(dxyz, (3,), "dxyz")
    rotation = Rotation.from_matrix(pose[:3, :3])
    if quaternion_xyzw is not None:
        quaternion = _finite(quaternion_xyzw, (4,), "quaternion_xyzw")
        if abs(np.linalg.norm(quaternion) - 1) > 0.01:
            raise ValueError("Expected unit quaternion")
        rotation = Rotation.from_quat(quaternion)
    elif rotation_vector_world is not None:
        delta = _finite(rotation_vector_world, (3,), "rotation_vector_world")
        rotation = Rotation.from_rotvec(delta) * rotation

    return _solve(chain, angles, bounds, (goal,), rotation, requested_arm=side)
