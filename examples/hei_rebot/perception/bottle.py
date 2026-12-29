"""Estimate a vertical bottle axis from a visible cap and matching side wall."""

import numpy as np

from ..robot.retail_cad import envelope

WALL_TOLERANCE_M = 0.005


def fit_upright(points, sku, *, include_patch=False):
    """Fit one RGB candidate's world points in metres. Residual measures shape agreement only."""
    if len(points) < 32:
        return None
    package = envelope(sku)
    levels, radii = np.asarray(package.profile).T
    radii *= package.radius
    cap_radius = np.interp(0.97, levels, radii)

    # Trim the top 1% or at least one pixel. On a sparse mask the 99th
    # percentile alone would still interpolate towards the lone highest point.
    z = points[:, 2]
    cap_level = np.quantile(z, min(0.99, 1 - 1 / (len(z) - 1)))
    cap = points[np.abs(z - cap_level) <= 0.0015]
    if len(cap) < 12:
        return None
    # A filled disk has standard deviation radius / 2 along both principal axes.
    # Reject narrow slivers, merged disks and broad horizontal surfaces.
    variance = np.linalg.eigvalsh(np.cov(cap[:, :2], rowvar=False))
    if variance[0] < (0.25 * cap_radius) ** 2 or variance[1] > (0.75 * cap_radius) ** 2:
        return None
    xy = np.quantile(cap[:, :2], [0.02, 0.98], axis=0).mean(axis=0)
    top = np.median(cap[:, 2])
    fit = _fit_wall(points, xy, top, package, levels, radii)
    if fit is None and include_patch:
        return dict(cap_patch_xyz=np.round([*xy, top], 5).tolist())
    return fit


def _fit_wall(points, xy, top, package, levels, radii):
    height = package.height

    # The cap alone cannot identify a bottle. Require a substantial section of
    # wall below the neck and check its radius against the public SKU profile.
    wall = points[points[:, 2] < top - 0.1 * height]
    if len(wall) < 20:
        return None
    bottom = top - height
    relative = (wall[:, 2] - bottom) / height
    offsets = wall[:, :2] - xy
    radial = np.linalg.norm(offsets, axis=1) - np.interp(relative, levels, radii)
    error = np.hypot(radial, np.minimum(relative, 0) * height)
    # Allow edge contamination but require 80% of wall points within 5 mm.
    residual = np.quantile(error, 0.8)
    if residual > WALL_TOLERANCE_M:
        return None
    # Only the same on-profile points can establish both wall height and curvature.
    inliers = error <= WALL_TOLERANCE_M
    if np.ptp(np.quantile(relative[inliers], [0.1, 0.9])) < 0.15:
        return None
    if np.linalg.eigvalsh(np.cov(offsets[inliers], rowvar=False))[0] < (0.1 * package.radius) ** 2:
        return None
    return dict(
        bottom_xyz=[*xy.tolist(), float(bottom)],
        center_xyz=[*xy.tolist(), float(bottom + height / 2)],
        fit_residual_mm=float(residual * 1000),
    )
