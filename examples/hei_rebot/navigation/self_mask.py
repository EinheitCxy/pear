"""Check near-field depth returns against HEI arm surfaces at the exposure's joint angles."""

from functools import cache
from xml.etree.ElementTree import parse

import numpy as np
from scipy.ndimage import binary_dilation

from ..robot.arm_fk import _origin
from ..robot.gripper import RADIUS
from .footprint import _triangles

# Only a narrow band around visible metal, not the interior of a convex hull.
_PITCH = 0.0015
_SAMPLE_M = 0.003
_NEIGHBOURS = np.sum(np.mgrid[-2:3, -2:3, -2:3] ** 2, axis=0) <= 5


def _sample(triangles):
    """Bisect long edges. STL vertices alone miss the middle of broad, flat faces."""
    points = [triangles.reshape(-1, 3)]
    while len(triangles):
        edges = np.roll(triangles, -1, axis=1) - triangles
        length2 = np.einsum("ijk,ijk->ij", edges, edges)
        rows = np.flatnonzero(length2.max(axis=1) > _SAMPLE_M**2)
        if not len(rows):
            break
        longest = length2[rows].argmax(axis=1)
        a, b, c = (triangles[rows, (longest + i) % 3] for i in range(3))
        mid = (a + b) / 2
        points.append(mid)
        triangles = np.concatenate([np.stack([a, mid, c], axis=1), np.stack([b, mid, c], axis=1)])
    return np.vstack(points)


def _grid(points):
    # An occupied query is within (sqrt(5) + sqrt(3)) voxels of a sampled
    # triangle, including rounding of both points. This is under 6 mm.
    cells = np.rint(points / _PITCH).astype(np.int32)
    start = cells.min(axis=0) - 2
    cells -= start
    band = np.zeros(cells.max(axis=0) + 3, dtype=bool)
    band[tuple(cells.T)] = True
    return start, binary_dilation(band, structure=_NEIGHBOURS)


@cache
def _surfaces():
    from ..sim import PREFIX, URDF

    xml = parse(URDF)
    links = {link.get("name"): link for link in xml.findall("link")}
    joints = {j.find("child").get("link"): j for j in xml.findall("joint")}
    parts = []
    for side, first in (("right", 0), ("left", 7)):
        prefix = PREFIX[side]
        rigid = [f"{prefix}_base_link", *(f"{prefix}_link{i}" for i in range(1, 7))]
        ends = [f"{side}_wrist_camera_link", *(f"{prefix}_end_link_{f}_finger" for f in "LR")]
        for i, name in enumerate(rigid + ends):
            points = []
            for item in links[name].findall("visual"):
                transform = _origin(item)
                cloud = _sample(_triangles(URDF, item))
                points.append(cloud @ transform[:3, :3].T + transform[:3, 3])
            mount = _origin(joints[name]) if name in ends else None
            motion = None
            if name in ends[1:]:
                axis = np.fromstring(joints[name].find("axis").get("xyz"), sep=" ")
                # The encoder reads one rack. The two fingers move in opposite directions.
                motion = first + 6, axis * (-RADIUS if name == ends[1] else RADIUS)
            parts.append(((side, min(i, 6)), mount, motion, *_grid(np.vstack(points))))
    return parts


def link_mask(frame, poses, measured, *, stride=1):
    """Test sampled camera rays against each link, retaining the full pixel indexing."""
    depth = frame.depth_m
    own = np.zeros(depth.shape, dtype=bool)
    parts = []
    for key, mount, motion, start, grid in _surfaces():
        pose = poses[key]
        if mount is not None:
            pose = pose @ mount
        if motion is not None:
            index, axis = motion
            pose[:3, 3] += pose[:3, :3] @ axis * measured[index]
        half = np.asarray(grid.shape) * _PITCH / 2
        center = pose[:3, :3] @ (start * _PITCH + half - _PITCH / 2) + pose[:3, 3]
        extent = abs(pose[:3, :3]) @ half
        if center[2] + extent[2] > 0:
            parts.append((pose, start, grid, center - extent, center + extent))
    if not parts:
        return own
    far = max(bounds[2] for *_, bounds in parts)
    sampled = depth[::stride, ::stride]
    v, u = np.nonzero((sampled > 0) & (sampled <= far))
    v *= stride
    u *= stride
    points = frame._camera(u, v, depth[v, u])
    x, y, z = points.T
    for pose, start, grid, lo, hi in parts:
        candidate = (x >= lo[0]) & (x <= hi[0]) & (y >= lo[1]) & (y <= hi[1]) & (z >= lo[2]) & (z <= hi[2])
        if not candidate.any():
            continue
        local = (points[candidate] - pose[:3, 3]) @ pose[:3, :3]
        indices = np.rint(local / _PITCH).astype(np.int32) - start
        valid = ((indices >= 0) & (indices < grid.shape)).all(axis=1)
        selected = np.flatnonzero(candidate)[valid][grid[tuple(indices[valid].T)]]
        own[v[selected], u[selected]] = True
    return own
