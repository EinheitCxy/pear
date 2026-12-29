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
    return contact, axis, float(r), float(1000 * residual), disk is not None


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


def _visible_rim(frame, points, axis):
    """When the end face is unresolved, look just beyond the wall in the full depth image."""
    along = points @ axis
    rim = points[along >= np.quantile(along, 0.998) - 0.003]
    # Extend the observed rim by 6 mm along the fitted axis, beyond the 3 mm lip band.
    camera = frame.world_from_camera
    projected = (rim + 0.006 * axis - camera[:3, 3]) @ camera[:3, :3] @ frame.K.T
    if np.any(projected[:, 2] <= 0):
        return False
    u, v = np.floor(projected[:, :2] / projected[:, 2:]).astype(int).T
    h, w = frame.depth_m.shape
    if np.any((u < 0) | (u >= w) | (v < 0) | (v >= h)):
        return False
    depth = frame.depth_m[v, u]
    # Same 12 mm continuity threshold as the depth component. Missing data is not a visible end.
    beyond = np.isfinite(depth) & (depth > projected[:, 2] + 0.012)
    return np.count_nonzero(beyond) >= 3 and beyond.mean() >= 0.8


def _wall_border(depth, box, v, u, target, radial, radius):
    """Recognize a one-pixel continuation of the fitted wall across a crop edge."""
    x, y, right, bottom = box
    outside = (u < x) | (u >= right) | (v < y) | (v >= bottom)
    border = outside & (u >= x - 1) & (u <= right) & (v >= y - 1) & (v <= bottom)
    candidates = np.flatnonzero(border & (abs(radial - radius) < 0.0035))
    if not len(candidates):
        return candidates
    # Require a measured inlier immediately inside this box. Never chain through new points.
    a, b = v[candidates], u[candidates]
    i, j = np.clip(a, y, bottom - 1), np.clip(b, x, right - 1)
    wall = np.zeros(depth.shape, bool)
    wall[v, u] = target & (abs(radial - radius) < 0.0035)
    return candidates[wall[i, j] & (abs(depth[a, b] - depth[i, j]) <= 0.012)]


def _wall_inliers(shape, pixels, excess, residual):
    """Classify the selected depth component in crop coordinates. All lengths are in metres."""
    wall = excess <= 0.004
    mask = np.zeros(shape, np.uint8)
    mask[pixels] = wall
    # With a noisier wall, use a wider neighbourhood to establish that a spike is isolated.
    limit = max(0.007, 4 * residual)
    width, required = (5, 21) if limit > 0.007 else (3, 7)
    interior = cv2.boxFilter(mask, -1, (width, width), normalize=False, borderType=cv2.BORDER_CONSTANT)
    wall |= (excess <= limit) & (interior[pixels] >= required)

    # Depth connectivity can bridge a surface outside the 2 mm insertion margin.
    # Preserve both narrow raw ridges and consistently raised but noisy patches.
    delta = np.zeros(shape, np.float32)
    delta[pixels] = np.clip(excess, -0.007, 0.007)
    mean = cv2.GaussianBlur(delta, (3, 3), 0, borderType=cv2.BORDER_CONSTANT)
    mask[pixels] = (excess > max(0.002, 2 * residual)) | (mean[pixels] > 0.002)
    if mask.any():
        _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        patch = stats[:, cv2.CC_STAT_AREA] >= 9
        patch[0] = False
        wall &= ~patch[labels[pixels]]
    return wall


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
    center, axis, radius, residual, resolved_disk = fit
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
    own = component[v, u]
    pixels = v[own] - y, u[own] - x
    target = np.zeros_like(own)
    target[own] = _wall_inliers(part.shape, pixels, radial[own] - radius, residual / 1000)
    target[_wall_border(depth, box_xyxy, v, u, target, radial, radius)] = True
    # An axial insertion is useful when a horizontal wrist cannot reach.
    # Require a resolved parallel wall through the last 24 mm of insertion.
    end = None
    if axis[2] > 0.8 and min(x, y, w - right, h - bottom) > 0:
        surface = pts - center
        along = surface @ axis
        end = _end_band(along, np.linalg.norm(surface - along[:, None] * axis, axis=1))
        if end is not None and not resolved_disk and not _visible_rim(frame, pts, axis):
            end = None
    if end is not None:
        # A resolved cap may overhang the body. Restrict its inliers to the selected
        # component and the 24 mm insertion band plus the 2 mm swept-box margin.
        height, cap_radius = end
        target |= component[v, u] & (abs(axial - height) <= 0.014) & (radial <= cap_radius + 0.002)
    nearby = rel[(~target) & (radial < 0.19)]
    return Band(center, axis, radius, residual, nearby, end)
