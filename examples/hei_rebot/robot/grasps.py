"""Read-only grasp proposals from upright CAD or a selected RGB-D surface. SI units."""

from dataclasses import dataclass, replace
from functools import lru_cache
from math import atan2, cos, pi, sin, sqrt

import numpy as np
from scipy.spatial.transform import Rotation

from ..scenes.cola import PRODUCTS
from . import retail_cad
from .gripper import DEFAULT_DRIVE, OPEN_M
from .stl import JAW_ZERO_OVERLAP_MM

# Distal STL end and TCP relative to the finger joint. Reserve clearance
# for the 0.055 mm closed overlap and symmetric centering error.
TIP = 0.070909 - 0.012
OPEN = 2 * OPEN_M - JAW_ZERO_OVERLAP_MM / 1000
NOMINAL_FORCE = DEFAULT_DRIVE.pad_force(DEFAULT_DRIVE.current_limit)
ERRORS = (-0.002, 0.0, 0.002)
_SIDE_TILTS = (25 * pi / 180, 30 * pi / 180)


@dataclass(frozen=True)
class Candidate:
    approach: str
    height: float
    width: float
    tcp_offset: float
    passed: int
    total: int
    margin: float


def _tilted_side(product, radius, angle):
    """Axial bounds relative to the intended contact on an upright circular profile."""
    s, c = sin(angle), cos(angle)
    # Keep about 16 mm of tip past the axis. The 40 mm wide root starts
    # 5.9 mm behind the TCP and must clear the package by at least 2 mm.
    offset = max(0.043, (product.radius + 0.002 + 0.020 * s) / c - 0.0059)
    # Both HEI jaw meshes fit |y| <= 19.7 mm - 0.315*z in TCP coordinates.
    # A wider shoulder can touch the closing planes within this horizontal
    # chord. Project its two extremes through the tilted trapezoid.
    chord = sqrt(max(0.0, product.radius**2 - radius**2))
    half = 0.0197 - 0.315 * offset
    above = (half + chord * (s + 0.315 * c)) / (c - 0.315 * s)
    below = (half + chord * abs(s - 0.315 * c)) / (c + 0.315 * s)
    # Conservative open-jaw sweep from the raised pre-grasp to closure.
    bottom = (TIP - offset) * s + 0.020 * c
    top = (offset + 0.070 + 0.006) * s + 0.020 * c
    return offset, below, above, bottom, top


@lru_cache(maxsize=128)
def candidates(product, approach, pad_limit_n=NOMINAL_FORCE, *, tilt_rad=0.0, cap_side=False):
    """Test the outermost contacts across the pad, including edges of profile segments."""
    z, r = np.asarray(product.profile).T * np.array([[product.height], [product.radius]])
    # Deterministic stress tests for ranking only. The contact solver uses a single value.
    nominal_mu = product.pad_friction if product.pad_friction is not None else 0.4
    friction = (0.2, nominal_mu, 0.6)
    options = []
    # Only parallel bands provide opposing horizontal normals across a finite patch.
    for a, b, ra, rb in zip(z[:-1], z[1:], r[:-1], r[1:], strict=True):
        if ra != rb:
            continue
        for mode in ("top", "side") if approach == "auto" else (approach,):
            cap = False
            if mode == "top":
                # A cap and its narrow tamper ring can share a closing diameter. The
                # lower accepted seat already clears the whole cap. Keep that reach
                # and put the intended contacts on the broadest parallel band.
                match = next((i for i, g in enumerate(options) if g.approach == "top" and g.width == 2 * ra), None)
                if match is not None:
                    g = options[match]
                    if b - a > g.margin:
                        options[match] = replace(g, height=float((a + b) / 2), margin=float(b - a))
                    continue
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
                # The finger root is wider than the contact area. Check its
                # entire sweep for opening and support-plane clearance.
                if tilt_rad:
                    offset, below, above, bottom, top = _tilted_side(product, ra, tilt_rad)
                else:
                    offset, below, above, bottom, top = product.radius + 0.003, 0.009, 0.009, 0.020, 0.020
                if offset >= TIP - 0.002 or height < bottom + 0.002:
                    continue
                radius = ra
                # A short cap wall can support centred side contacts even if the
                # pad overhangs it. Check the whole pad against wider rings below.
                cap = cap_side and a > product.height - 0.020 and b - a >= 0.006
                if cap:
                    below = above = 0.0197 - 0.315 * offset
            passed = 0
            nominal = False
            for dz in ERRORS:
                if mode == "top":
                    lo, hi = tip + dz, product.height
                    if lo >= b or lo + TIP < product.height + 0.001:
                        continue
                else:
                    lo, hi = height + dz - below, height + dz + above
                    if cap:
                        if not a < height + dz < b:
                            continue
                    elif lo < a or hi > b or (tilt_rad and height + dz < bottom):
                        continue
                knots = np.r_[lo, z[(z > lo) & (z < hi)], hi]
                widest = float(np.interp(knots, z, r).max())
                if (mode == "top" or cap) and widest > radius + 1e-9:
                    continue
                if mode == "side":
                    # A wider shoulder or flange can block the open fingers on entry.
                    low, high = height + dz - bottom, height + dz + top
                    sweep = np.r_[low, z[(z > low) & (z < high)], high]
                    widest = float(np.interp(sweep, z, r).max())
                for dx in ERRORS:
                    if 2 * (widest + abs(dx)) >= OPEN:
                        continue
                    for mu in friction:
                        # Quasi-static Coulomb bound for two symmetric horizontal contacts.
                        if product.mass * 9.81 <= 2 * pad_limit_n * mu:
                            passed += 1
                            nominal |= dz == 0 and dx == 0 and mu == nominal_mu
            if nominal:
                margin = (b - a) if mode == "top" else min(height - a, b - height)
                options.append(
                    Candidate(
                        mode,
                        float(height),
                        float(2 * radius),
                        float(offset),
                        passed,
                        len(ERRORS) ** 2 * len(friction),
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


def _product(sku):
    if sku in PRODUCTS:
        return PRODUCTS[sku]
    return retail_cad.envelope(sku)


def _cad_pose(g, base, yaw, boxes, tilt=0.0):
    top = g.approach == "top"
    rot = yaw * Rotation.from_euler("x", pi if top else pi / 2 + tilt)
    contact = base + [0, 0, g.height]
    if top:
        xyz = base + [0, 0, g.tcp_offset]
    elif tilt:
        xyz = contact - rot.apply([0, 0, g.tcp_offset])
    else:
        xyz = contact + yaw.apply([0, g.tcp_offset, 0])
    pre = xyz - rot.apply([0, 0, 0.065 if top else 0.07])
    if blocked(xyz, pre, rot, boxes):
        return None
    return dict(
        approach=g.approach,
        contact_xyz=contact.tolist(),
        width_m=g.width,
        xyz=xyz.tolist(),
        pre_xyz=pre.tolist(),
        quaternion_xyzw=rot.as_quat().tolist(),
        passed=g.passed,
        total=g.total,
    )


def _headings(base, measured, world_from_camera):
    """Aim from the measured mounts and sample around the camera line."""
    from .arm_fk import arm_fk

    hands = arm_fk(dict(measured=measured, target=measured), world_from_camera)
    origins = [world_from_camera[:3, 3], *(h["mount_xyz"] for h in hands.values())]
    headings = [atan2(base[0] - p[0], p[1] - base[1]) for p in origins]
    headings.extend(headings[0] + step * pi / 6 for step in (-1, 1, -2, 2, -3, 3))
    return headings


def propose_grasps(
    sku,
    bottom_xyz,
    approach="auto",
    yaw_rad=None,
    top_k=3,
    obstacles=(),
    *,
    pad_limit_n=NOMINAL_FORCE,
    catalog=_product,
    measured=None,
    world_from_camera=None,
):
    """Return complete TCP poses and intended contact centres for an upright package."""
    product = catalog(sku)
    boxes = np.asarray(obstacles, dtype=float)
    if len(boxes) and np.any(boxes[:, :3] >= boxes[:, 3:]):
        raise ValueError("Obstacle minima must precede maxima")
    base = np.asarray(bottom_xyz, dtype=float)
    horizontal = sku == "Coke375"
    if horizontal and approach == "top":
        raise ValueError("Coke375 uses horizontal grasps. Request approach='side' or omit approach.")
    headings = [yaw_rad if yaw_rad is not None else 0.0]
    if horizontal and yaw_rad is None and measured is not None:
        headings = _headings(base, measured, world_from_camera)
    bands = candidates(product, "side" if horizontal else approach, pad_limit_n, cap_side=horizontal)
    options = []
    for angle in headings:
        yaw = Rotation.from_rotvec([0.0, 0.0, angle])
        for g in bands:
            pose = _cad_pose(g, base, yaw, boxes)
            if pose is not None:
                options.append(pose)
    if measured is None:
        selected = options[:top_k]
    elif horizontal:
        # Prefer a reachable entry, then show different heights before repeating a band.
        options = [_annotate(g, measured, world_from_camera) for g in options]
        selected = []
        while options and len(selected) < top_k:
            seen = [g["contact_xyz"] for g in selected]
            choice = min(options, key=lambda g: (not g.get("nominal_ik_arms"), g["contact_xyz"] in seen))
            selected.append(choice)
            options.remove(choice)
    else:
        request = dict(
            sku=sku, bottom_xyz=bottom_xyz, approach=approach, yaw_rad=headings[0], top_k=top_k, obstacles=obstacles
        )
        original = dict(status="completed", count=min(len(options), top_k), candidates=options[:top_k])
        return augment_cad_grasps(
            original,
            request=request,
            measured=measured,
            world_from_camera=world_from_camera,
            pad_limit_n=pad_limit_n,
            product=product,
        )
    return dict(status="completed", count=len(selected), candidates=selected)


def _annotate(g, measured, world_from_camera, tilt=0.0):
    from .arm_fk import reachable

    rot = Rotation.from_quat(g["quaternion_xyzw"])
    arms = [
        side for side in ("left", "right") if reachable(side, measured, world_from_camera, g["pre_xyz"], g["xyz"], rot)
    ]
    item = dict(g, nominal_ik_arms=arms, closing_axis=rot.apply([1, 0, 0]).tolist())
    if g["approach"] == "side":
        offset = np.linalg.norm(np.subtract(g["contact_xyz"], g["xyz"]))
        item.update(tilt_rad=tilt, tcp_offset_m=round(float(offset), 9))
    return item


def augment_cad_grasps(result, *, request, measured, world_from_camera, pad_limit_n=NOMINAL_FORCE, product=None):
    """Annotate live CAD results with nominal two-stage IK. Never issue an action."""
    options = [_annotate(g, measured, world_from_camera) for g in result["candidates"]]
    limit = request.get("top_k", 3)
    if (
        request["sku"] != "Coke375"
        and request.get("approach") == "side"
        and len(options) < limit
        and (options or len(request.get("obstacles", ())))
    ):
        if product is None:
            product = _product(request["sku"])
        base = np.asarray(request["bottom_xyz"], dtype=float)
        yaw = Rotation.from_rotvec([0, 0, request.get("yaw_rad", 0.0)])
        boxes = np.asarray(request.get("obstacles", ()), dtype=float)
        # A low obstacle can block horizontal entry but leave the same band
        # clear from above. Test the swept jaws separately for every tilt.
        if options:
            contact = options[0]["contact_xyz"]
        else:
            bands = candidates(product, "side", pad_limit_n)
            if not bands:
                return result
            contact = (base + [0, 0, bands[0].height]).tolist()
        for tilt in _SIDE_TILTS:
            for g in candidates(product, "side", pad_limit_n, tilt_rad=tilt):
                pose = _cad_pose(g, base, yaw, boxes, tilt)
                if pose is None or pose["contact_xyz"] != contact:
                    continue
                item = _annotate(pose, measured, world_from_camera, tilt)
                if item["nominal_ik_arms"]:
                    options.append(item)
                    break
            if len(options) == limit:
                break
    return dict(result, candidates=options, count=len(options))


def _approaches(axis, camera_to_center):
    # Along the side of the fitted cylinder, sample radially. Prefer a
    # horizontal closing axis, then an approach from above and the visible side.
    inward = camera_to_center - (camera_to_center @ axis) * axis
    if np.linalg.norm(inward) < 1e-6:
        return
    inward /= np.linalg.norm(inward)
    down = axis * axis[2] - np.array([0, 0, 1])
    base = down / np.linalg.norm(down) if np.linalg.norm(down) > 0.1 else inward
    directions = Rotation.from_rotvec(np.arange(12)[:, None] * (pi / 6) * axis).apply(base)
    options = []
    for z in directions:
        if z[2] > 0.1 or z @ inward < -0.2:
            continue
        x = np.cross(axis, z)
        cost = abs(x[2]) + 0.45 * z[2] - 0.3 * (z @ inward)
        options.append((cost, np.column_stack((x, axis, z))))
    for _, mat in sorted(options, key=lambda row: row[0]):
        yield mat


def _horizontal_approaches(axis, camera_to_center):
    # The approach must be horizontal AND perpendicular to the fitted bottle.
    # A near-vertical fit has an unstable azimuth. Sample around gravity there.
    radial = np.cross(axis, [0, 0, 1])
    length = np.linalg.norm(radial)
    if length < 0.02:
        angle = atan2(camera_to_center[1], camera_to_center[0])
        angles = angle + np.array([0, 1, -1, 2, -2, 3, -3]) * (pi / 6)
        directions = [[cos(t), sin(t), 0.0] for t in angles]
    else:
        radial /= length
        directions = sorted([radial, -radial], key=lambda z: -z @ camera_to_center)
    for z in directions:
        if z @ camera_to_center < -1e-6:
            continue
        x = np.cross(axis, z)
        x /= np.linalg.norm(x)
        yield np.column_stack((x, np.cross(z, x), z))


def _insertions(band, camera, *, horizontal_only=False):
    if band.end is not None and not horizontal_only:
        along, r = band.end
        z = -band.axis
        x = np.cross(z, [0, 0, 1])
        if np.linalg.norm(x) < 1e-4:
            x = np.array([1.0, 0.0, 0.0])
        x /= np.linalg.norm(x)
        for angle in (0, pi / 2, pi / 4, -pi / 4):
            direction = Rotation.from_rotvec(z * angle).apply(x)
            mat = np.column_stack((direction, np.cross(z, direction), z))
            yield "top", mat, along * band.axis, r, TIP - 0.012
    offset = max(band.radius + 0.005, TIP - band.radius + 0.005)
    directions = _horizontal_approaches if horizontal_only else _approaches
    for mat in directions(band.axis, band.center - camera[:3, 3]):
        yield "side", mat, np.zeros(3), band.radius, offset


def observed_grasps(frame, box_xyxy, measured, arm=None, top_k=3, *, horizontal_only=False):
    """Read-only RGB-D proposals. No assumption about the SKU, mass or friction."""
    from ..perception.grasp import fit_band
    from .arm_fk import reachable

    out = dict(status="completed", count=0, candidates=[])
    x, y, right, bottom = box_xyxy
    h, w = frame.rgb.shape[:2]
    if not (0 <= x < right <= w and 0 <= y < bottom <= h):
        raise ValueError("Expected a box inside the front image")
    if frame.depth_m is None:
        return dict(out, reason="no_depth")
    if frame.world_from_camera is None:
        return dict(out, reason="uncalibrated_view")
    band = fit_band(frame, box_xyxy)
    if band is None:
        return dict(out, reason="insufficient_geometry")
    out.update(axis_xyz=band.axis.tolist(), fit_residual_mm=band.residual_mm)
    camera = frame.world_from_camera
    fits = False
    clear = False
    for approach, mat, shift, radius, offset in _insertions(band, camera, horizontal_only=horizontal_only):
        if 2 * radius + 0.004 >= OPEN:
            continue
        fits = True
        # Conservative swept box from open pre-grasp to closure, in the
        # oriented gripper frame. Nearby points are relative to the contact.
        local = (band.nearby - shift) @ mat
        if np.any(
            (abs(local[:, 0]) <= 0.068)
            & (abs(local[:, 1]) <= 0.022)
            & (local[:, 2] >= -offset - 0.078)
            & (local[:, 2] <= TIP - offset + 0.002)
        ):
            continue
        clear = True
        contact = band.center + shift
        xyz = contact - offset * mat[:, 2]
        pre = xyz - 0.070 * mat[:, 2]
        # A half turn about local Z swaps symmetric fingers without moving the TCP.
        for sign in (1, -1):
            rotation = Rotation.from_matrix(mat * [sign, sign, 1])
            for side in [arm] if arm else ["left", "right"]:
                if reachable(side, measured, camera, pre, xyz, rotation):
                    out["candidates"].append(
                        dict(
                            approach=approach,
                            arm=side,
                            contact_xyz=contact.tolist(),
                            width_m=2 * radius,
                            xyz=xyz.tolist(),
                            pre_xyz=pre.tolist(),
                            quaternion_xyzw=rotation.as_quat().tolist(),
                        )
                    )
                    out["count"] += 1
                    if out["count"] == top_k:
                        return out
    if not fits:
        return dict(out, reason="too_wide")
    if not out["count"]:
        out["reason"] = "unreachable" if clear else "blocked"
    return out
