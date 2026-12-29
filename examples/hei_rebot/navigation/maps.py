"""Nav2 trinary maps, optical point clouds and independently surveyed shelf observations."""

import math
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image

from ..perception.sku import FIT_CANDIDATES, package_binding
from ..perception.spatial import Frame


def _identity(name, revision):
    if not all(isinstance(value, str) and value.strip() for value in (name, revision)):
        raise ValueError("Map name and revision are required")


@dataclass(frozen=True)
class StaticMap:
    """A frozen, axis-aligned Nav2 Map Server grid. Rows increase with map Y."""

    name: str
    revision: str
    origin: tuple[float, float, float]
    resolution: float
    _grid: np.ndarray
    _ros_resolution: float | None = None

    @classmethod
    def load(cls, path, *, name, revision):
        _identity(name, revision)
        path = Path(path)
        meta = yaml.safe_load(path.read_text())
        required = {"image", "resolution", "origin", "negate", "free_thresh", "occupied_thresh"}
        if not isinstance(meta, dict) or not required.issubset(meta):
            raise ValueError("Incomplete Nav2 map metadata")
        if meta.get("mode", "trinary") != "trinary" or meta["negate"] not in (0, 1):
            raise ValueError("Expected a trinary Nav2 map and negate=0 or 1")
        origin = meta["origin"]
        if not isinstance(origin, list) or len(origin) != 3 or origin[2] != 0:
            # StaticLayer uses origin X/Y without applying Map Server's origin rotation.
            raise ValueError("StaticLayer requires [x, y, 0] as map origin")
        resolution, free, occupied = meta["resolution"], meta["free_thresh"], meta["occupied_thresh"]
        if not all(type(x) in (int, float) and math.isfinite(x) for x in (*origin, resolution, free, occupied)):
            raise ValueError("Map coordinates, resolution and thresholds must be finite numbers")
        # OccupancyGrid carries float32 spacing. Keep the original YAML numbers for replay bindings.
        with np.errstate(over="ignore", under="ignore"):
            ros_resolution = float(np.float32(resolution))
        if not 0 < ros_resolution < math.inf or not (0 <= free < occupied <= 1):
            raise ValueError("Invalid map resolution or occupancy thresholds")
        if not isinstance(meta["image"], str) or not meta["image"].strip():
            raise ValueError("Expected a PGM image path")
        with Image.open(path.parent / meta["image"]) as image:
            if image.format != "PPM" or image.mode != "L":
                raise ValueError("Expected an 8-bit grayscale PGM")
            # Lyrical map_io.cpp uses float32, inclusive thresholds and a vertical flip.
            probability = np.asarray(image, dtype=np.float32)[::-1] / np.float32(255)
        if not meta["negate"]:
            probability = 1 - probability
        grid = np.full(probability.shape, -1, np.int8)
        grid[probability >= np.float32(occupied)] = 100
        grid[probability <= np.float32(free)] = 0
        grid.setflags(write=False)
        return cls(name, revision, tuple(origin), resolution, grid, ros_resolution)

    @property
    def width(self):
        return self._grid.shape[1]

    @property
    def height(self):
        return self._grid.shape[0]

    def _indices(self, x, y):
        def index(value, origin):
            if self._ros_resolution is not None:
                # Costmap2D::worldToMap does not snap a point just below an edge onto it.
                return math.floor((float(value) - origin) / self._ros_resolution)
            offset = (value - origin) / self.resolution
            # The subtraction and division can put a grid line just below its integer index.
            error = (math.ulp(value) + math.ulp(origin)) / self.resolution + math.ulp(offset)
            edge = round(offset)
            return edge if value >= origin and abs(offset - edge) <= error else math.floor(offset)

        return index(x, self.origin[0]), index(y, self.origin[1])

    def _at_cell(self, col, row):
        if not (0 <= col < self.width and 0 <= row < self.height):
            return "outside"
        return {-1: "unknown", 0: "free", 100: "occupied"}[self._grid[row, col]]

    def at(self, x, y):
        return self._at_cell(*self._indices(x, y))

    def standoff_intervals(self, point, inward, radius):
        """Known-free intervals along the outward normal for a disk, in metres."""
        step = self._ros_resolution or self.resolution
        start = np.subtract(point, self.origin[:2])
        direction = -np.asarray(inward) / math.hypot(*inward)
        size = np.array([self.width, self.height]) * step
        if (size <= 2 * radius).any():
            return []
        # Intersect the normal with map bounds eroded by the rotation envelope.
        left, right = -math.inf, math.inf
        for a, b, v in zip(radius - start, size - radius - start, direction, strict=True):
            if v == 0:
                if not a < 0 < b:
                    return []
            else:
                left = max(left, min(a / v, b / v))
                right = min(right, max(a / v, b / v))
        if right <= max(left, 0):
            return []

        # Circumscribe every occupied or unknown cell, including its corners.
        extent = radius + step / math.sqrt(2)
        xy = (np.argwhere(self._grid != 0)[:, ::-1] + 0.5) * step - start
        across = xy @ [-direction[1], direction[0]]
        near = np.abs(across) <= extent
        along = xy[near] @ direction
        half = np.sqrt(np.maximum(0, extent**2 - across[near] ** 2))
        low, high = along - half, along + half
        keep = (high >= left) & (low <= right)
        index = low[keep].argsort()
        # Gaps in the union, rounded strictly inwards to whole centimetres.
        ends = np.maximum.accumulate(np.r_[left, high[keep][index]])
        lows = np.r_[low[keep][index], right]
        lo = np.maximum(0, np.floor(ends * 100) + 1)
        hi = np.ceil(lows * 100) - 1
        return (np.column_stack((lo, hi))[lo <= hi] / 100).tolist()

    def pixels(self):
        """Top-down 8-bit trinary PGM, with unknown inside the 0.25–0.65 interval."""
        grid = self._grid[::-1]
        return np.where(grid < 0, 128, np.where(grid == 0, 254, 0)).astype("u1").tobytes()

    def _tile(self, col, row, step):
        # Partition the native grid once. At an even stride, ties go to the higher sample.
        x, y = col - step // 2, row - step // 2
        cells = self._grid[max(0, y) : max(0, y + step), max(0, x) : max(0, x + step)]
        if (cells > 0).any():
            return "#"
        return "?" if cells.size != step * step or (cells < 0).any() else "."

    def neighborhood(self, x, y):
        """Small north-up crop for the policy. Unknown and off-map samples stay explicit."""
        col, row = self._indices(x, y)
        spacing = self._ros_resolution if self._ros_resolution is not None else self.resolution
        step = max(1, round(0.20 / spacing))
        symbols = {"occupied": "#", "unknown": "?", "free": ".", "outside": "?"}
        rows = [
            "".join(symbols[self._at_cell(col + i * step, row + j * step)] for i in range(-5, 6))
            for j in range(5, -6, -1)
        ]
        view = dict(step_m=step * spacing, rows=rows)
        if step > 1:
            tiles = [
                "".join(self._tile(col + i * step, row + j * step, step) for i in range(-5, 6))
                for j in range(5, -6, -1)
            ]
            if tiles != rows:
                view["area_rows"] = tiles
        return view

    def summary(self):
        return dict(
            name=self.name,
            revision=self.revision,
            origin=list(self.origin),
            resolution=self.resolution,
            width=self.width,
            height=self.height,
        )


def _pose(map_from_camera):
    pose = np.asarray(map_from_camera, dtype=float)
    if (
        pose.shape != (4, 4)
        or not np.isfinite(pose).all()
        or not np.allclose(pose[3], [0, 0, 0, 1])
        or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-5)
        or np.linalg.det(pose[:3, :3]) < 0
    ):
        raise ValueError("Expected an exposure-time rigid map_from_camera transform")
    return pose


def _points(frame, self_mask, stride, near, far):
    if frame.source not in ("rgbd", "sim_rgbd"):
        raise ValueError("Navigation requires measured axial depth")
    if not (0 <= near < far and math.isfinite(far)) or type(stride) is not int or stride <= 0:
        raise ValueError("Invalid depth range or stride")
    depth = frame.depth_m[::stride, ::stride]
    valid = np.isfinite(depth) & (depth > 0) & (depth >= near) & (depth <= far)
    if self_mask is not None:
        mask = np.asarray(self_mask)
        if mask.shape != frame.depth_m.shape or mask.dtype != bool:
            raise ValueError("Expected an aligned boolean self mask")
        valid &= ~mask[::stride, ::stride]
    v, u = np.nonzero(valid)
    return frame._camera(u * stride, v * stride, depth[v, u]), valid


_MIN_DEPTH_M, _MAX_DEPTH_M = 0.1, 4.0
_MIN_HEIGHT_M, _MAX_HEIGHT_M = 0.02, 1.6


def depth_clouds(
    frame: Frame,
    map_from_camera,
    *,
    self_mask=None,
    stride=1,
    min_depth_m=_MIN_DEPTH_M,
    max_depth_m=_MAX_DEPTH_M,
    min_height_m=_MIN_HEIGHT_M,
    max_height_m=_MAX_HEIGHT_M,
):
    """Return marking and clearing endpoints in the optical frame, in metres.

    Only the height filter uses the supplied transform. Keep ground returns for
    ray tracing and never extend an invalid, masked or out-of-range depth ray.
    """
    pose = _pose(map_from_camera)
    if not (0 <= min_height_m < max_height_m and math.isfinite(max_height_m)):
        raise ValueError("Invalid obstacle height range")
    points, _ = _points(frame, self_mask, stride, min_depth_m, max_depth_m)
    height = np.einsum("ij,j->i", points, pose[2, :3]) + pose[2, 3]
    points = points.astype(np.float32)  # PointCloud2 wire format, after projection and height tests.
    marking = points[(height >= min_height_m) & (height < max_height_m)]
    return marking, points


_SURROUND = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.uint8)


def _nearest_obstacle(points, base_xy, depth, valid):
    """Horizontal range from the base centre to a visible obstacle, before shelf smoothing."""
    x, y, z = points.T
    within = (z >= _MIN_HEIGHT_M) & (z < _MAX_HEIGHT_M)
    # A single foreground spike can dominate the minimum. Require all eight
    # neighbours to contradict it by more than the 30 mm depth-edge threshold.
    # Zeros at holes, self pixels and image edges leave thin surfaces intact.
    measured = np.where(valid, depth, 0).astype(np.float32, copy=False)
    nearest_neighbor = cv2.erode(measured, _SURROUND, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    # Exactly 30 mm must compare alike at every range after input rounding.
    epsilon = max(np.finfo(depth.dtype).eps, np.finfo(measured.dtype).eps)
    isolated = valid & (nearest_neighbor - measured > 0.03 + epsilon * nearest_neighbor)
    if isolated.any():
        within &= ~isolated[valid]
    if not within.any():
        return None
    distance2 = (x - base_xy[0]) ** 2 + (y - base_xy[1]) ** 2
    return math.sqrt(distance2.min(where=within, initial=math.inf))


@dataclass(frozen=True)
class Shelf:
    """Measured deck in map coordinates. From the front left, +X right, +Y in, +Z up."""

    name: str
    level: str | int
    origin: tuple[float, float, float]
    yaw: float
    width: float
    depth: float
    height: float
    resolution: float = 0.05

    def __post_init__(self):
        if not self.name or self.level in (None, "") or len(self.origin) != 3:
            raise ValueError("A shelf needs a name, level and a measured XYZ anchor")
        dims = (self.width, self.depth, self.height, self.resolution)
        if not np.isfinite((*self.origin, self.yaw, *dims)).all() or min(dims) <= 0:
            raise ValueError("Invalid shelf dimensions or pose")
        object.__setattr__(self, "origin", tuple(self.origin))


_UNKNOWN, _FREE, _OCCUPIED = range(3)
_DECK_TOLERANCE_M = 0.005


def _surface_heights(image, valid):
    """Denoise small residuals in map Z. Never fill a hole or smooth over a depth jump."""
    # OpenCV requires float32. Keep unfiltered map returns at their projected precision.
    height = np.where(valid, image[:, :, 2], -1).astype(np.float32)
    # A single protrusion on a quiet surface is evidence. Require variation
    # across the neighbourhood before treating a small residual as speckle.
    variation = np.abs(height - cv2.medianBlur(height, 5)) > 0.0003
    noisy = cv2.blur((variation & valid).astype(np.float32), (5, 5)) > 0.25
    # Weight nearby returns by height as well as distance so a product edge
    # does not lift a neighbouring patch of deck.
    local = cv2.bilateralFilter(height, 7, sigmaColor=0.008, sigmaSpace=3)
    return np.where(noisy & (np.abs(height - local) <= 0.015), local, image[:, :, 2])[valid]


def _rectangles(mask, bounds):
    """Join horizontal runs with identical ends on consecutive rows."""
    rectangles = []
    active = {}
    for y, row in enumerate(mask):
        previous, active = active, {}
        edges = np.flatnonzero(np.diff(np.r_[False, row, False]))
        for x0, x1 in edges.reshape(-1, 2):
            rect = previous.get((x0, x1))
            if rect is None:
                rect = [x0, y, x1, y + 1]
                rectangles.append(rect)
            rect[3] = y + 1
            active[x0, x1] = rect
    if not rectangles:
        return []
    x, y = bounds
    return [[float(x[i]), float(y[j]), float(x[k]), float(y[m])] for i, j, k, m in rectangles]


@dataclass
class _Patch:
    view: dict
    cells: np.ndarray
    products: list

    def summary(self, bounds):
        return dict(
            free=_rectangles(self.cells == _FREE, bounds),
            occupied=_rectangles(self.cells == _OCCUPIED, bounds),
            products=[deepcopy(product) for _, product in self.products],
        )


class _Level:
    """Each visible cell supersedes the same region of previous views, including occlusions."""

    def __init__(self, shelf):
        self.shelf = shelf
        self.reset()
        c, s = math.cos(shelf.yaw), math.sin(shelf.yaw)
        self.axes = np.array([[c, -s], [s, c]])
        nx, ny = math.ceil(shelf.width / shelf.resolution), math.ceil(shelf.depth / shelf.resolution)
        self.shape = ny, nx
        self.cell = np.array([shelf.width / nx, shelf.depth / ny])
        # Share the published micrometre boundaries. Round the grid, never the measured points.
        self.bounds = tuple(np.round(np.arange(n + 1) * step, 6) for n, step in zip((nx, ny), self.cell, strict=True))
        # Probe nine distinct parts of each footprint. Sparse or masked depth is unknown.
        y, x = np.indices((ny * 3, nx * 3))
        offsets = (np.column_stack((x.ravel(), y.ravel())) + 0.5) * self.cell / 3
        self.probes = np.tile(np.asarray(shelf.origin, float), (len(offsets), 1))
        self.probes[:, :2] += offsets @ self.axes.T

    def reset(self):
        self.patches = []
        self._fits = {}
        self._prior = []

    def _inside_cells(self, xy):
        # Interior edges belong to the cell on the right, even for 0.3 / 0.1.
        x, y = self.bounds
        return np.stack((x[1:-1].searchsorted(xy[..., 0], "right"), y[1:-1].searchsorted(xy[..., 1], "right")), axis=-1)

    def _check_footprints(self, cells, frame, pose, image):
        """Require full projected footprints and reject gaps between the nine probes."""
        row, col = np.nonzero(cells == _FREE)
        if not len(row):
            return
        # Homography from local deck metres to pixels at this exposure.
        plane = np.zeros((3, 3))
        plane[:2, :2] = self.axes
        plane[:, 2] = self.shelf.origin - pose[:3, 3]
        projection = frame.K @ pose[:3, :3].T @ plane
        x, y = self.bounds
        corners = np.stack((x[col[:, None] + [0, 1, 1, 0]], y[row[:, None] + [0, 0, 1, 1]]), axis=-1)
        rays = corners @ projection[:, :2].T + projection[:, 2]
        u, v, z = rays.transpose(2, 0, 1)
        h, w = image.shape[:2]
        inside = (z > 0) & (u >= -1e-9) & (u <= w * z + 1e-9) & (v >= -1e-9) & (v <= h * z + 1e-9)
        full = inside.all(axis=1)
        cells[row[~full], col[~full]] = _UNKNOWN
        if not full.any():
            return

        # Project only the missing or non-deck pixels in the candidate bounds back to the deck.
        uv = rays[full, :, :2] / z[full, :, None]
        left, top = np.maximum(0, uv.min(axis=(0, 1))).astype(int)
        right, bottom = np.ceil(uv.max(axis=(0, 1))).astype(int)
        height = image[top:bottom, left:right, 2]
        v, u = np.nonzero(~(np.abs(height - self.shelf.origin[2]) <= _DECK_TOLERANCE_M))
        if not len(v):
            return
        # Form rays just like measured depth points. Inverting the homography
        # can move a principal-axis pixel one cell left on a shared boundary.
        dz = self.shelf.origin[2] - pose[2, 3]
        rays = frame._camera(u + left, v + top, np.ones_like(u)) @ pose[:3, :3].T
        rays = rays[rays[:, 2] * dz > 0]
        deck = pose[:2, 3] + rays[:, :2] * (dz / rays[:, 2:])
        xy = (deck - self.shelf.origin[:2]) @ self.axes
        inside = ((xy >= 0) & (xy < [self.shelf.width, self.shelf.depth])).all(axis=1)
        col, row = self._inside_cells(xy[inside]).T
        cells[row, col] = _UNKNOWN

    def observe(self, view, frame, pose, image, points):
        h, w = image.shape[:2]
        rays = (self.probes - pose[:3, 3]) @ pose[:3, :3] @ frame.K.T
        # Check the pixel we actually index. The perspective divide can round up to w or h.
        uv = np.full_like(rays[:, :2], -1.0)
        np.divide(rays[:, :2], rays[:, 2:], out=uv, where=rays[:, 2:] > 0)
        visible = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
        pixels = uv[visible].astype(int)
        hits = image[pixels[:, 1], pixels[:, 0]]
        error = hits - self.probes[visible]
        support = np.zeros(len(rays), bool)
        deck_z = self.shelf.origin[2]
        if pose[2, 3] > deck_z + _DECK_TOLERANCE_M:
            support[visible] = (np.abs(error[:, 2]) <= _DECK_TOLERANCE_M) & (
                np.abs(error[:, :2] @ self.axes) <= self.cell / 6
            ).all(axis=1)
        block_shape = (self.shape[0], 3, self.shape[1], 3)
        cells = np.zeros(self.shape, np.int8)
        cells[support.reshape(block_shape).all(axis=(1, 3))] = _FREE
        self._check_footprints(cells, frame, pose, image)

        # Both bounding decks have the same measurement tolerance. A return
        # on the floor of the next level cannot fill this level's volume.
        z = points[:, 2]
        obstacles = points[(z > deck_z + _DECK_TOLERANCE_M) & (z < deck_z + self.shelf.height - _DECK_TOLERANCE_M), :2]
        xy = (obstacles - self.shelf.origin[:2]) @ self.axes
        inside = ((xy >= 0) & (xy < [self.shelf.width, self.shelf.depth])).all(axis=1)
        col, row = self._inside_cells(xy[inside]).T
        cells[row, col] = _OCCUPIED

        covered = visible.reshape(block_shape).any(axis=(1, 3)) | (cells == _OCCUPIED)
        for patch in self.patches:
            patch.cells[covered] = _UNKNOWN
            patch.products = [(ij, p) for ij, p in patch.products if not covered[ij] or cells[ij] == _OCCUPIED]
        self.patches = [patch for patch in self.patches if patch.cells.any() or patch.products]
        self._prior = [(patch, patch.products) for patch in self.patches if patch.products]
        self._fits.clear()
        self.patches.append(_Patch(view, cells, []))

    def record(self, detection, bottom):
        offset = bottom - self.shelf.origin
        xy = offset[:2] @ self.axes
        if abs(offset[2]) > 0.02 or np.any(xy < 0) or np.any(xy >= [self.shelf.width, self.shelf.depth]):
            return
        ij = tuple(self._inside_cells(xy)[::-1])
        current = self.patches[-1]
        if current.cells[ij] != _OCCUPIED:
            return
        product = dict(
            sku=detection["sku"],
            bottom_xyz=bottom.tolist(),
            local_xyz=[*xy.tolist(), float(offset[2])],
            uncertainty_mm=detection.get("uncertainty_mm"),
            fit_residual_mm=detection.get("fit_residual_mm"),
            observations=1,
        )
        if "classification" in detection:
            product["classification"] = detection["classification"].copy()
            product["binding"] = detection["binding"].copy()
        self._fits[(_product_key(product), *product["bottom_xyz"])] = ij, product
        return True

    def contains_surface(self, point):
        delta = np.asarray(point) - self.shelf.origin
        x, y = delta[:2] @ self.axes
        return 0 <= x < self.shelf.width and 0 <= y < self.shelf.depth and 0 <= delta[2] < self.shelf.height

    def fuse(self):
        # Queries at one exposure can arrive together or separately. Reassociate the
        # whole exposure against the same prior so a second fit cannot move a track twice.
        if not self._fits:
            return
        current = self.patches[-1]
        matches = []
        for key in self._fits:
            for p, (_, products) in enumerate(self._prior):
                for i, (_, previous) in enumerate(products):
                    if key[0] == _product_key(previous) and (gap := math.dist(key[1:], previous["bottom_xyz"])) < 0.01:
                        matches.append((gap, key, p, i))
        selected = {}
        consumed = set()
        # Resolve the closest old site first. Break equal distances by the actual XYZ,
        # then retain distinct new sites with the very same 10 mm association radius.
        for _, key, p, i in sorted(matches) + [(None, key, None, None) for key in sorted(self._fits)]:
            if (p, i) in consumed or any(key[0] == k[0] and math.dist(key[1:], k[1:]) < 0.01 for k in selected):
                continue
            ij, product = self._fits[key]
            if p is not None:
                patch, products = self._prior[p]
                observations = products[i][1]["observations"] + int(patch.view != current.view)
                product = dict(product, observations=observations)
                consumed.add((p, i))
            selected[key] = ij, product
        for p, (patch, products) in enumerate(self._prior):
            patch.products = [entry for i, entry in enumerate(products) if (p, i) not in consumed]
        current.products = [selected[key] for key in self._fits if key in selected]

    def summary(self, fresh):
        current = self.patches[-1] if fresh else _Patch({}, np.zeros(self.shape, np.int8), [])
        older = self.patches[:-1] if fresh else self.patches
        shelf = self.shelf
        # These are fixed survey landmarks. A Cell can use them without
        # imports or trigonometry and still choose its own point and heading.
        right, inward = self.axes.T
        midpoint = shelf.origin[:2] + (shelf.width / 2) * right
        return dict(
            name=shelf.name,
            level=shelf.level,
            origin=list(shelf.origin),
            yaw=shelf.yaw,
            front_midpoint_xy=midpoint.round(7).tolist(),
            front_left_half_midpoint_xy=(midpoint - (shelf.width / 4) * right).round(6).tolist(),
            front_right_half_midpoint_xy=(midpoint + (shelf.width / 4) * right).round(6).tolist(),
            right_xy=right.round(7).tolist(),
            inward_xy=inward.round(7).tolist(),
            inward_yaw=round(math.atan2(inward[1], inward[0]), 7),
            size_m=[shelf.width, shelf.depth, shelf.height],
            cell_m=self.cell.tolist(),
            unknown_cells=int(np.count_nonzero(current.cells == _UNKNOWN)),
            history=[
                dict(view=dict(patch.view), **patch.summary(self.bounds))
                for patch in older
                if patch.cells.any() or patch.products
            ],
            **current.summary(self.bounds),
        )


def _product_key(product):
    # Separate company IDs can share a CAD profile without sharing an observation history.
    return product["sku"], product.get("classification", {}).get("sku_id", "")


class ShelfMap:
    """Per-map, per-episode measured evidence. Reset after a localization discontinuity."""

    def __init__(self, name, revision, shelves):
        _identity(name, revision)
        self.name, self.revision = name, revision
        self._levels = [_Level(shelf) for shelf in shelves]
        if len({(level.shelf.name, level.shelf.level) for level in self._levels}) != len(self._levels):
            raise ValueError("Duplicate shelf/level")
        self._view = None
        self._frames_at_stamp = {}
        self._needs_frame_id = False
        self._sightings = {}

    def reset(self):
        self._view = None
        self._frames_at_stamp.clear()
        self._needs_frame_id = False
        self._sightings.clear()
        for level in self._levels:
            level.reset()

    def observe(
        self,
        frame: Frame,
        map_from_camera,
        *,
        stamp,
        camera="front",
        frame_id=None,
        detections=(),
        self_mask=None,
        base_xy=None,
    ):
        """Update shelves and, given a base centre, return the nearest observed obstacle distance."""
        previous = self._view
        frames = self._frames_at_stamp if previous and previous["stamp"] == stamp else {}
        last_id = frames.get(camera)
        if previous and frame.tick == previous["tick"] and camera == previous["camera"]:
            last_id = previous["frame_id"]
        if (
            not math.isfinite(stamp)
            or stamp < 0
            or (previous and (stamp < previous["stamp"] or frame.tick < previous["tick"]))
            or (last_id is not None and (frame_id is None or frame_id < last_id))
        ):
            raise ValueError("Invalid or stale shelf exposure")
        pose = _pose(map_from_camera)
        view = dict(stamp=stamp, tick=frame.tick, frame_id=frame_id, camera=camera, source=frame.source)
        nearest = None
        if self._levels or base_xy is not None:
            points, valid = _points(frame, self_mask, 1, _MIN_DEPTH_M, _MAX_DEPTH_M)
            points = np.einsum("ij,kj->ik", points, pose[:3, :3])
            points += pose[:3, 3]
            if base_xy is not None:
                nearest = _nearest_obstacle(points, base_xy, frame.depth_m, valid)
        if self._levels:
            image = np.full((*valid.shape, 3), np.nan, points.dtype)
            image[valid] = points
            points[:, 2] = image[valid, 2] = _surface_heights(image, valid)
            for level in self._levels:
                level.observe(view, frame, pose, image, points)
        # Multiple exposures can share a paused simulation clock. The stamp
        # alone then cannot bind a later detection to the right image.
        self._needs_frame_id = camera in frames
        frames[camera] = frame_id
        self._frames_at_stamp = frames
        self._view = view
        self._record_current(detections)
        return nearest

    def record(self, detections, *, stamp, camera="front", frame_id=None):
        """Add public find_object candidates with bottom_xyz already calibrated in this map."""
        if (
            not self._view
            or self._view["stamp"] != stamp
            or self._view["camera"] != camera
            or (self._needs_frame_id and frame_id is None)
            or (frame_id is not None and self._view["frame_id"] != frame_id)
        ):
            raise ValueError("Detection does not match the current shelf exposure")
        self._record_current(detections)

    def _record_current(self, detections):
        for detection in detections:
            bottom = np.asarray(detection.get("bottom_xyz"), float)
            fitted = False
            eligible = bottom.shape == (3,) and np.isfinite(bottom).all() and bool(detection.get("sku"))
            if eligible and "classification" in detection:
                binding = package_binding(detection["classification"], detection["sku"])
                eligible = binding["status"] in FIT_CANDIDATES and detection.get("fit_residual_mm") is not None
                detection = dict(detection, binding=binding)
            if eligible:
                for level in self._levels:
                    if level.record(detection, bottom):
                        fitted = True
            if detection.get("classification") and "box_xyxy" in detection:
                self._remember_sighting(detection, fitted)
        for level in self._levels:
            level.fuse()

    def _remember_sighting(self, detection, fitted):
        # Keep the last exposure of each company SKU, with every distinct box.
        # A later query of the same pixels cannot downgrade a measured shelf fit.
        label = detection["classification"]
        key = label["domain"], label["sku_id"]
        if key not in self._sightings or self._sightings[key][0] != self._view:
            self._sightings[key] = self._view, {}
        _, boxes = self._sightings[key]
        box = tuple(detection["box_xyxy"])
        if fitted:
            boxes[box] = None
        elif box not in boxes:
            point = detection.get("surface_xyz")
            levels = [level.shelf for level in self._levels if point is not None and level.contains_surface(point)]
            shelf = levels[0] if len(levels) == 1 else None
            boxes[box] = dict(
                view=self._view,
                classification=label.copy(),
                box_xyxy=list(box),
                surface_xyz=point,
                shelf=shelf.name if shelf else None,
                level=shelf.level if shelf else None,
            )

    def planner_view(self, *, stamp):
        """Expose geometry and the local match level, without the classifier inventory."""
        snapshot = self.summary(stamp=stamp)
        snapshot.pop("sightings", None)
        for shelf in snapshot["shelves"]:
            for patch in [shelf, *shelf["history"]]:
                for item in patch["products"]:
                    if "classification" in item:
                        del item["classification"]
                        item["match"] = item.pop("binding")["status"]
        return snapshot

    def summary(self, *, stamp=None):
        """Free and occupied rectangles are local [x0,y0,x1,y1] metres. History is never current."""
        fresh = self._view is not None and (stamp is None or stamp == self._view["stamp"])
        result = dict(
            name=self.name,
            revision=self.revision,
            view=dict(self._view) if fresh else None,
            shelves=[level.summary(fresh) for level in self._levels],
        )
        sightings = [row for _, boxes in self._sightings.values() for row in boxes.values() if row]
        if sightings:
            result["sightings"] = deepcopy(sightings)
        return result
