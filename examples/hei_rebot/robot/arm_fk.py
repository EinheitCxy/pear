"""Nominal HEI pad centres from front calibration and six arm encoders."""

from functools import cache
from xml.etree.ElementTree import parse

import numpy as np
from scipy.spatial.transform import Rotation


def _origin(joint):
    origin = joint.find("origin")
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_euler("xyz", np.fromstring(origin.attrib["rpy"], sep=" ")).as_matrix()
    pose[:3, 3] = np.fromstring(origin.attrib["xyz"], sep=" ")
    return pose


@cache
def _chains():
    # Only read the static robot description. Both mounts and the front camera
    # are fixed to the carriage, so the transform needs no base or lift truth.
    from ..sim import PREFIX, URDF

    joints = {node.attrib["name"]: node for node in parse(URDF).findall("joint")}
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
            approach_axis=measured[:3, 2].round(5).tolist(),
            target_error_mm=((target[:3, 3] - measured[:3, 3]) * 1000).round(2).tolist(),
        )
    return result


def reachable(side, measured, world_from_camera, pre, xyz, rotation):
    """Two nominal joint-limited IK solves. Never read or advance the simulated world."""
    from scipy.optimize import least_squares

    from . import driver

    relative, links, pad = _chains()[side]
    mount = world_from_camera @ relative
    if side == "left":
        bounds = driver.left_arm_min_rad[:6], driver.left_arm_max_rad[:6]
        first = 7
    else:
        bounds = driver.right_arm_min_rad[:6], driver.right_arm_max_rad[:6]
        first = 0
    q = np.clip(measured[first : first + 6], *bounds)

    def error(angles, goal):
        pose = _pose(mount, links, pad, angles)
        delta = rotation * Rotation.from_matrix(pose[:3, :3]).inv()
        return np.concatenate((pose[:3, 3] - goal, 0.15 * delta.as_rotvec()))

    # Strip off the fixed wrist-to-pad transform before bounding link travel.
    wrist = rotation.apply(pad[:3, :3].T @ pad[:3, 3])
    shoulder = (mount @ links[0][0])[:3, 3]
    span = sum(np.linalg.norm(origin[:3, 3]) for origin, _ in links[1:]) + 0.002
    for goal in (pre, xyz):
        if np.linalg.norm(goal - wrist - shoulder) > span:
            return False
        sol = least_squares(error, q, bounds=bounds, args=(goal,), max_nfev=60)
        if np.linalg.norm(sol.fun) > 0.002:
            return False
        q = sol.x
    return True
