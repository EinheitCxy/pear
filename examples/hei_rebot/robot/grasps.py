"""Read-only geometric proposals for upright surfaces of revolution. SI units."""

from dataclasses import dataclass
from functools import lru_cache
from math import pi

import numpy as np
from scipy.spatial.transform import Rotation

from ..scenes import retail_mjcf
from ..scenes.cola import PRODUCTS
from .gripper import DEFAULT_DRIVE, OPEN_M

# Distal STL end and TCP relative to the finger joint. Reserve clearance
# for the 0.055 mm closed overlap and symmetric centering error.
TIP = 0.070909 - 0.012
OPEN = 2 * OPEN_M - 0.000055
NOMINAL_FORCE = DEFAULT_DRIVE.pad_force(DEFAULT_DRIVE.current_limit)
ERRORS = (-0.002, 0.0, 0.002)
FRICTION = (0.2, 0.4, 0.6)


@dataclass(frozen=True)
class Candidate:
    approach: str
    height: float
    width: float
    tcp_offset: float
    passed: int
    total: int
    margin: float


@lru_cache(maxsize=128)
def candidates(product, approach, pad_limit_n=NOMINAL_FORCE):
    """Test the outermost contacts across the pad, including edges of profile segments."""
    z, r = np.asarray(product.profile).T * np.array([[product.height], [product.radius]])
    options = []
    # Only parallel bands provide opposing horizontal normals across a finite patch.
    for a, b, ra, rb in zip(z[:-1], z[1:], r[:-1], r[1:], strict=True):
        if ra != rb:
            continue
        for mode in ("top", "side") if approach == "auto" else (approach,):
            if mode == "top":
                # Seat the narrow end below the candidate. Check the entire
                # insertion corridor up to the cap, including wider rings.
                tip = max(a - 0.003, product.height + 0.004 - TIP)
                if tip > b - 0.001:
                    continue
                height = (max(a, tip) + b) / 2
                offset = tip + TIP
                radius = rb
            else:
                height = (a + b) / 2
                # Keep the palm outside the package. At the axis the tapered
                # face spans about +/-8 mm. Use the full base half-width
                # for the approach opening and support-plane checks.
                offset = product.radius + 0.003
                if offset >= TIP - 0.002 or height < 0.022:
                    continue
                radius = ra
            passed = 0
            nominal = False
            for dz in ERRORS:
                if mode == "top":
                    lo, hi = tip + dz, product.height
                    if lo >= b or lo + TIP < product.height + 0.001:
                        continue
                else:
                    lo, hi = height + dz - 0.009, height + dz + 0.009
                    if lo < a or hi > b:
                        continue
                knots = np.r_[lo, z[(z > lo) & (z < hi)], hi]
                widest = float(np.interp(knots, z, r).max())
                if mode == "top" and widest > radius + 1e-9:
                    continue
                if mode == "side":
                    # A wider shoulder or flange can block the open fingers on entry.
                    low, high = height + dz - 0.020, height + dz + 0.020
                    sweep = np.r_[low, z[(z > low) & (z < high)], high]
                    widest = float(np.interp(sweep, z, r).max())
                for dx in ERRORS:
                    if 2 * (widest + abs(dx)) >= OPEN:
                        continue
                    for mu in FRICTION:
                        # Quasi-static Coulomb bound for two symmetric horizontal contacts.
                        if product.mass * 9.81 <= 2 * pad_limit_n * mu:
                            passed += 1
                            nominal |= dz == 0 and dx == 0 and mu == 0.4
            if nominal:
                margin = (b - a) if mode == "top" else min(height - a, b - height)
                options.append(
                    Candidate(
                        mode,
                        float(height),
                        float(2 * radius),
                        float(offset),
                        passed,
                        len(ERRORS) ** 2 * len(FRICTION),
                        float(margin),
                    )
                )

    def rank(g):
        # Favour lower top contacts to avoid pinching only the cap. For
        # lateral grasps prefer broad parallel bands near the body midpoint.
        return (
            g.passed,
            g.approach == "side",
            -g.height if g.approach == "top" else g.margin,
            -abs(g.height - product.height / 2),
        )

    return tuple(sorted(options, key=rank, reverse=True))


def blocked(xyz, pre, rotation, boxes):
    # Conservative world AABB for the moving open jaws, including closure.
    # Local x spans both racks, y covers the broad base, z points to the tip.
    centre = rotation.apply([0.0, 0.0, (TIP - 0.006) / 2])
    half = abs(rotation.as_matrix()) @ np.array([0.066, 0.020, (TIP + 0.006) / 2]) + 0.002
    low = np.minimum(xyz, pre) + centre - half
    high = np.maximum(xyz, pre) + centre + half
    return any(np.all(low <= box[3:]) and np.all(high >= box[:3]) for box in boxes)


def propose_grasps(sku, bottom_xyz, approach="auto", yaw_rad=0.0, top_k=3, obstacles=(), *, pad_limit_n=NOMINAL_FORCE):
    if sku in PRODUCTS:
        product = PRODUCTS[sku]
    elif retail_mjcf.contains(sku):
        product = retail_mjcf.envelope(sku)
    else:
        raise ValueError("Unknown package CAD")
    boxes = np.asarray(obstacles, dtype=float)
    if len(boxes) and np.any(boxes[:, :3] >= boxes[:, 3:]):
        raise ValueError("Obstacle minima must precede maxima")
    base = np.asarray(bottom_xyz, dtype=float)
    yaw = Rotation.from_rotvec([0.0, 0.0, yaw_rad])
    result = []
    for g in candidates(product, approach, pad_limit_n):
        top = g.approach == "top"
        rot = yaw * Rotation.from_euler("x", pi if top else pi / 2)
        contact = base + [0, 0, g.height]
        xyz = base + [0, 0, g.tcp_offset] if top else contact + yaw.apply([0, g.tcp_offset, 0])
        pre = xyz - rot.apply([0, 0, 0.065 if top else 0.07])
        if blocked(xyz, pre, rot, boxes):
            continue
        result.append(
            dict(
                approach=g.approach,
                contact_xyz=contact.tolist(),
                width_m=g.width,
                xyz=xyz.tolist(),
                pre_xyz=pre.tolist(),
                quaternion_xyzw=rot.as_quat().tolist(),
                passed=g.passed,
                total=g.total,
            )
        )
        if len(result) == top_k:
            break
    return dict(status="completed", count=len(result), candidates=result)
