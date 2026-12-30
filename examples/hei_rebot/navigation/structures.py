"""Measured, continuous strips of structure in the independent RGB-D survey."""

import math

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from ._rgbd import _transform

_CELL = 0.015


def _clouds(witnesses):
    for pose, image in witnesses:
        camera = _transform(pose) @ image.base
        yield image.xyz @ camera[:3, :3].T + camera[:3, 3]


def structural_boxes(clouds):
    """Keep repeated long runs, never the enclosing box of a whole rack or the free bays."""
    views = []
    for points in clouds:
        # Floor returns are not shelf structure. Count a cell at most once per exposure.
        points = points[points[:, 2] > _CELL]
        cells = np.rint(points / _CELL).astype(np.int32)
        _, first = np.unique(cells, axis=0, return_index=True)
        views.append(points[first])
    if len(views) < 2:
        return
    points = np.vstack(views)
    cells, index, counts = np.unique(
        np.rint(points / _CELL).astype(np.int32), axis=0, return_inverse=True, return_counts=True
    )
    # A voxel is for association only. Filling the complete voxel makes a
    # measured deck overlap the wheels or carriage of an already parked HEI.
    centers = np.zeros_like(cells, dtype=float)
    np.add.at(centers, index.ravel(), points)
    centers /= counts[:, None]
    cells, centers = cells[counts >= 2], centers[counts >= 2]
    # Vertical posts must be taller than a typical SKU. Horizontal runs recover
    # front edges and deck surfaces. Explicit survey rectangles have no such cutoffs.
    for axis, minimum in ((0, 10), (1, 10), (2, 24)):
        if len(cells) < minimum:
            break
        direction = np.eye(3, dtype=int)[axis]
        order = np.lexsort(np.roll(cells.T, -axis, axis=0))
        cells, centers = cells[order], centers[order]
        breaks = np.flatnonzero(np.any(np.diff(cells, axis=0) != direction, axis=1)) + 1
        bounds = np.r_[0, breaks, len(cells)]
        used = np.zeros(len(cells), dtype=bool)
        for i in np.flatnonzero(np.diff(bounds) >= minimum):
            lo, hi = bounds[i : i + 2]
            run = centers[lo:hi]
            center = np.median(run, axis=0)
            center[axis] = (run[0, axis] + run[-1, axis]) / 2
            half = direction * (run[-1, axis] - run[0, axis]) / 2 + 0.001
            yield tuple(center), tuple(half), 0.0
            used[lo:hi] = True
        cells, centers = cells[~used], centers[~used]
    yield from _oblique_beams(cells, centers)


def _oblique_beams(cells, centers):
    """Fit a measured direction to connected, thin strips at one elevation."""
    if len(cells) < 10:
        return
    # Double the Z coordinate so diagonally adjacent XY samples connect only within one level.
    edges = cKDTree(cells * [1, 1, 2]).query_pairs(1, p=np.inf, output_type="ndarray")
    graph = coo_matrix((np.ones(len(edges), bool), edges.T), shape=(len(cells), len(cells)))
    _, labels = connected_components(graph, directed=False)
    order = labels.argsort()
    ends = np.r_[0, np.bincount(labels).cumsum()]
    for i in np.flatnonzero(np.diff(ends) >= 10):
        run = centers[order[ends[i] : ends[i + 1]]]
        centroid = run.mean(axis=0)
        xy = run[:, :2] - centroid[:2]
        _, axes = np.linalg.eigh(xy.T @ xy)
        across, along = (xy @ axes).T
        if np.ptp(across) > _CELL or np.ptp(along) < 0.14:
            continue
        direction = axes[:, 1]
        centroid[:2] += direction * (along.min() + along.max()) / 2
        yield tuple(centroid), (np.ptp(along) / 2, 0.001, 0.001), math.atan2(direction[1], direction[0])


def surveyed_clearance(survey):
    from ..robot.clearance import Clearance

    return Clearance(survey.shelves, structural_boxes(_clouds(survey.witnesses)))
