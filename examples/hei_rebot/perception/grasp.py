"""Fit the curved wall under a front-image selection, using optical depth in metres."""

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import least_squares


@dataclass(frozen=True)
class Band:
    center: np.ndarray
    axis: np.ndarray
    radius: float
    residual_mm: float
    nearby: np.ndarray
    end: tuple[float, float] | None


def _component(depth):
    """Flood from the central visible pixel. Only measured pixels enter the fit."""
    valid = np.isfinite(depth) & (depth > 0)
    y, x = np.nonzero(valid)
    if len(x) < 64:
        return None
    h, w = depth.shape
    distance = ((x + 0.5) / w - 0.5) ** 2 + ((y + 0.5) / h - 0.5) ** 2
    seed = distance.argmin()
    if distance[seed] > 0.15**2:
        return None
    # Bridge isolated depth holes during connectivity only, never in the point cloud.
    z = np.where(valid, depth, 0).astype(np.float32)
    count = cv2.boxFilter(valid.astype(np.float32), -1, (3, 3), normalize=False)
    total = cv2.boxFilter(z, -1, (3, 3), normalize=False)
    np.divide(total, count, out=z, where=(~valid) & (count >= 3))
    mask = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(z, mask, (int(x[seed]), int(y[seed])), 0, 0.012, 0.012, cv2.FLOODFILL_MASK_ONLY | 8)
    return valid & (mask[1:-1, 1:-1] > 0)


def _end_disk(points, axis):
    """A resolved planar end can anchor the axis when the shoulder tapers."""
    for _ in range(3):
        heights = points @ axis
        patch = points[heights >= np.quantile(heights, 0.998) - 0.0025]
        if len(patch) < 32:
            return None
        var, axes = np.linalg.eigh(np.cov(patch.T))
        normal = axes[:, 0]
        if var[0] > 0.0008**2 or var[1] < 0.003**2 or abs(normal @ axis) < 0.9:
            return None
        axis = normal if normal @ axis > 0 else -normal
    if var[1] < 0.55 * var[2]:
        return None
    # Discard isolated edge pixels when estimating the disk centre.
    center = np.quantile(patch @ axes, [0.01, 0.99], axis=0).mean(axis=0) @ axes.T
    return center, axis


def _cylinder(points):
    # The centroid is biased towards the camera. Fit distance to a 3D line,
    # including two transverse translations, two tilts and the unknown radius.
    origin = np.median(points, axis=0)
    values, basis = np.linalg.eigh(np.cov(points.T))
    if values[2] < 1.5 * values[1] or values[1] < 0.005**2 or values[0] < 0.001**2:
        return None
    p = (points - origin) @ basis
    sample = p[:: max(1, len(p) // 2000)]
    # Trim by physical length. A large visible end disk can dominate pixel quantiles.
    low, high = np.quantile(sample[:, 2], [0.01, 0.99])
    low, high = low + 0.18 * (high - low), high - 0.18 * (high - low)
    core = sample[(sample[:, 2] >= low) & (sample[:, 2] <= high)]
    if len(core) < 40:
        return None

    def line(params):
        x, y, dx, dy, _ = params
        return np.array([x, y, 0.0]), np.array([dx, dy, 1]) / np.sqrt(1 + dx * dx + dy * dy)

    def error(params):
        center, axis = line(params)
        rel = core - center
        return np.linalg.norm(rel - (rel @ axis)[:, None] * axis, axis=1) - params[-1]

    # Start with a circle through the observed arc, independent of the axis sign.
    xy = core[:, :2]
    x, y, c = np.linalg.lstsq(np.column_stack([2 * xy, np.ones(len(xy))]), (xy * xy).sum(1), rcond=None)[0]
    radius = np.sqrt(max(c + x * x + y * y, 0))
    sol = least_squares(error, [x, y, 0, 0, radius], loss="soft_l1", f_scale=0.0015, max_nfev=35)
    center, axis = line(sol.x)
    radius = sol.x[-1]
    if not sol.success or not 0.009 <= radius <= 0.09 or abs(axis[2]) < 0.85:
        return None
    z = (p - center) @ axis
    wall = p - center - z[:, None] * axis
    radii = np.linalg.norm(wall, axis=1)
    inlier = abs(radii - radius) < 0.0035
    if inlier.mean() < 0.5 or np.ptp(np.quantile(z[inlier], [0.05, 0.95])) < 0.045:
        return None
    # Reject a small arc (including near-planar faces) even if its residual is low.
    spread = np.linalg.eigvalsh(np.cov(wall[inlier].T))
    if spread[1] < (0.09 * radius) ** 2 or spread[2] < (0.35 * radius) ** 2:
        return None
    # Seek a broad, nearly parallel patch near the visible middle. Keep a
    # margin either side of the pad, so a neck/shoulder transition is penalised.
    middle = np.mean(np.quantile(z, [0.01, 0.99]))
    choices = []
    for offset in (0, -0.012, 0.012, -0.024, 0.024, -0.036, 0.036):
        dz = z - middle - offset
        patch = abs(dz) <= 0.012
        if patch.sum() < 24 or min(np.sum(dz[patch] < -0.006), np.sum(dz[patch] > 0.006)) < 4:
            continue
        r = np.median(radii[patch])
        residual = np.quantile(abs(radii[patch] - r), 0.8)
        if abs(r - radius) < 0.0035 and residual < 0.003:
            choices.append((residual + 0.035 * abs(offset), offset, r, residual))
    if not choices:
        return None
    _, offset, r, residual = min(choices)
    contact = origin + basis @ (center + (middle + offset) * axis)
    axis = basis @ axis
    axis = axis if axis[2] >= 0 else -axis
    disk = _end_disk(points, axis)
    if disk is not None:
        top, normal = disk
        # The cap and the central band are two independent centre estimates.
        # Prefer their baseline to extending a biased wall fit across the shoulder.
        delta = top - contact
        if np.linalg.norm(delta) > 0.04 and delta @ normal > 0.99 * np.linalg.norm(delta):
            axis = delta / np.linalg.norm(delta)
    return contact, axis, float(r), float(1000 * residual)


def _end_band(along, radii):
    """Fit the last 24 mm of wall and check the full insertion, including the lip."""
    height = np.quantile(along, 0.998)
    below = height - along
    wall = (below > 0.003) & (below < 0.024)
    if wall.sum() < 24 or np.ptp(below[wall]) < 0.016:
        return None
    lo, hi = np.quantile(radii[wall], [0.1, 0.95])
    if hi - lo >= 0.004 or hi < 0.009:
        return None
    # The end face is excluded from the width fit, but an overhanging rim
    # there can deflect the fingers. Require support beyond isolated noise.
    if np.count_nonzero((below < 0.024) & (radii > hi + 0.002)) >= 3:
        return None
    return float(height - 0.012), float(hi)


def fit_band(frame, box_xyxy):
    x, y, right, bottom = box_xyxy
    h, w = frame.rgb.shape[:2]
    depth = frame.depth_m
    part = _component(depth[y:bottom, x:right])
    if part is None or part.sum() < 64:
        return None
    v, u = np.nonzero(part)
    pts = frame._world(frame._camera(u + x, v + y, depth[v + y, u + x]))
    fit = _cylinder(pts)
    if fit is None:
        return None
    center, axis, radius, residual = fit
    # Crop depth first, then obtain all visible points around the grasp,
    # including neighbours inside the caller's rectangle and the support.
    depth0 = (center - frame.world_from_camera[:3, 3]) @ frame.world_from_camera[:3, 2]
    v, u = np.nonzero((depth > 0) & (abs(depth - depth0) < 0.4))
    scene = frame._world(frame._camera(u, v, depth[v, u]))
    rel = scene - center
    axial = rel @ axis
    radial = np.linalg.norm(rel - axial[:, None] * axis, axis=1)
    component = np.zeros(depth.shape, bool)
    component[y:bottom, x:right] = part
    target = component[v, u] & (radial <= radius + 0.004)
    # A lone depth spike embedded in the selected wall is not a separate
    # obstacle. Retain every point outside that component, including edges.
    mask = np.zeros(depth.shape, np.uint8)
    mask[v, u] = target
    interior = cv2.boxFilter(mask, -1, (3, 3), normalize=False, borderType=cv2.BORDER_CONSTANT)
    target |= component[v, u] & (radial <= radius + 0.007) & (interior[v, u] >= 7)
    # An axial insertion is useful when a horizontal wrist cannot reach.
    # Require a resolved parallel wall through the last 24 mm of insertion.
    end = None
    if axis[2] > 0.8 and min(x, y, w - right, h - bottom) > 0:
        surface = pts - center
        along = surface @ axis
        end = _end_band(along, np.linalg.norm(surface - along[:, None] * axis, axis=1))
    nearby = rel[(~target) & (radial < 0.19)]
    return Band(center, axis, radius, residual, nearby, end)
