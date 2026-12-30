"""Empty-hand HEI support planes from the robot description and joint encoders."""

from functools import cache
from xml.etree.ElementTree import parse

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from ..robot.arm_fk import _origin
from ..robot.stl import triangles

# Intersect adjacent supporting lines. Connecting samples on the robot itself
# would inscribe the outline and cut through the wheels and the arm capsules.
_ANGLES = np.arange(16) * np.pi / 8
_NORMALS = np.column_stack((np.cos(_ANGLES), np.sin(_ANGLES)))
_INVERSE = np.linalg.inv(np.stack((_NORMALS, np.roll(_NORMALS, -1, axis=0)), axis=1))
ARM_MARGIN = 0.08
_RESERVE = 0.001


def _outline(support):
    rhs = np.column_stack((support, np.roll(support, -1)))
    return np.einsum("ijk,ik->ij", _INVERSE, rhs)


def _triangles(urdf, item):
    mesh = item.find("geometry/mesh")
    if mesh is None or mesh.get("scale") is not None:
        raise ValueError("Expected the HEI link STL in metres")
    path = urdf.parent / mesh.attrib["filename"]
    return triangles(path, incomplete=f"Incomplete HEI link mesh {path}").astype(float)


def _collision(urdf, item, joint):
    points = _triangles(urdf, item).reshape(-1, 3)
    transform = _origin(item)
    # Rigid transforms preserve convex hulls. Keep only potential support vertices.
    points = points[ConvexHull(points).vertices] @ transform[:3, :3].T + transform[:3, 3]
    if joint.get("type") == "continuous":
        # Wheel encoders are not arm channels. Enclose the entire swept cylinder.
        if not joint.get("name").endswith("_wheel_joint") or not np.array_equal(_axis(joint), [0, 0, 1]):
            raise ValueError("Unexpected HEI wheel rotation axis")
        radial = np.linalg.norm(points[:, :2], axis=1).max()
        rim = _outline(np.full(16, radial))
        return np.vstack([np.column_stack((rim, np.full(16, z))) for z in (points[:, 2].min(), points[:, 2].max())])
    if joint.get("name").endswith("_finger"):
        # Include both end stops and every intermediate gripper opening.
        limits = joint.find("limit")
        return np.vstack([points + _axis(joint) * float(limits.attrib[end]) for end in ("lower", "upper")])
    return points


def _axis(joint):
    return np.fromstring(joint.find("axis").attrib["xyz"], sep=" ")


@cache
def _model():
    from ..sim import URDF

    xml = parse(URDF)
    links = {node.get("name"): node for node in xml.findall("link")}
    channels = {f"{side}_joint{i + 1}": start + i for side, start in (("a_right", 0), ("b_left", 7)) for i in range(6)}
    parts = []
    for joint in xml.findall("joint"):
        name = joint.attrib["name"]
        child = joint.find("child").attrib["link"]
        parent = joint.find("parent").attrib["link"]
        axis, index = None, None
        if joint.get("type") == "revolute":
            axis, index = _axis(joint), channels[name]
        elif name == "lift_joint":
            axis, index = _axis(joint), -1
        elif joint.get("type") not in ("fixed", "continuous") and not name.endswith("_finger"):
            raise ValueError(f"Unsupported HEI joint {name}")
        meshes = [_collision(URDF, item, joint) for item in links[child].findall("collision")]
        parts.append((parent, child, _origin(joint), axis, index, meshes))
    return parts


@cache
def carriage_at_zero():
    """HEI carriage hull in the chassis frame at zero lift, from the static URDF."""
    poses = {"base_footprint": np.eye(4)}
    for parent, child, origin, _, _, meshes in _model():
        transform = poses[child] = poses[parent] @ origin
        if child == "lift_carriage_link":
            return np.vstack(meshes) @ transform[:3, :3].T + transform[:3, 3]
    raise ValueError("Missing HEI lift carriage")


def _vertices(measured):
    poses = {"base_footprint": np.eye(4)}
    points = []
    for parent, child, origin, axis, index, meshes in _model():
        transform = poses[parent] @ origin
        if index == -1:
            transform[:3, 3] += transform[:3, :3] @ axis * (measured[-1] / 1000)
        elif index is not None:
            transform[:3, :3] = transform[:3, :3] @ Rotation.from_rotvec(axis * measured[index]).as_matrix()
        poses[child] = transform
        points.extend(v @ transform[:2, :3].T + transform[:2, 3] for v in meshes)
    return np.vstack(points)


class LocalFootprint:
    """Keep a stable polygon only while it covers the latest measured outline."""

    def __init__(self):
        self.vertices = None
        self._limits = None
        self._radius = None

    def update(self, measured, arm_points, radius):
        cloud = _vertices(measured)
        arms = (arm_points @ _NORMALS.T).max(axis=0) + ARM_MARGIN
        mesh = (cloud @ _NORMALS.T).max(axis=0)
        # 340 mm covers the base and the rotating wheels. Retain all larger projections.
        support = np.maximum(np.maximum(arms, mesh), 0.340)
        if not np.isfinite(support).all():
            raise ValueError("Invalid HEI footprint")
        if self._limits is None or (self._limits < support).any() or (self._limits > support + 2 * _RESERVE).any():
            self._limits = support + _RESERVE
            self.vertices = _outline(self._limits).tolist()
        required = max(radius, float(np.linalg.norm(cloud, axis=1).max()))
        # Expand immediately, shrink only after clearing the rounding boundary.
        if self._radius is None or not required <= self._radius <= required + 2 * _RESERVE:
            self._radius = float(np.ceil(1000 * required) / 1000)
        return self._radius
