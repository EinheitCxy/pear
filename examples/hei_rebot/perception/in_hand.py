"""Estimate a bottle around the measured finger pads, independent of the order scorer."""

from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from ..robot.arm_fk import wrist_from_pad
from ..robot.retail_cad import catalog, envelope
from ..robot.stl import nominal_clearance_mm
from ..scenes.cola import PRODUCTS
from .camera import CAMERAS, _open_png

MAX_PREDICTION_TICKS = 1000


def _without_deck(points, radius):
    """A level shelf can contribute more depth pixels than a bottle near touchdown."""
    if not len(points):
        return points
    levels, counts = np.unique(np.rint(points[:, 2] / 0.002), return_counts=True)
    peak = counts.argmax()
    if counts[peak] < 0.15 * len(points):
        return points
    flat = abs(points[:, 2] - levels[peak] * 0.002) <= 0.003
    # A cap cannot produce a horizontal patch wider than the package.
    if np.ptp(points[flat, :2], axis=0).max() > 2.5 * radius:
        return points[~flat]
    return points


def _radius(delta, along, axis):
    # Three contiguous component rows avoid a short norm reduction per point on every solver evaluation.
    x, y, z = delta.T - axis[:, None] * along
    return np.sqrt(x * x + y * y + z * z)


def fit_profile(points, contact, axis, package, axial):
    """Refit the axial profile in metres. A local cylindrical band alone has no identifiable ends."""
    height, radius = package.height, package.radius
    delta = points - contact
    along = delta @ axis
    radial = _radius(delta, along, axis)
    # Ignore the fingers around the grasp band. Allow the wall to lean away from the pad.
    distance = abs(along)
    keep = (distance > 0.030) & (distance < height + 0.01) & (radial < radius + 0.014 + 0.32 * distance)
    delta = _without_deck(delta[keep], radius)
    if len(delta) < 80:
        return None
    delta = np.ascontiguousarray(delta[:: max(1, len(delta) // 1100)])
    z, r = np.asarray(package.profile).T * np.array([[height], [radius]])
    basis = np.linalg.svd(axis[None, :])[2][1:]
    # The bottle may pivot inside the jaws. Initialise a second direction from
    # the visible wall so that a tilted bottle need not converge from upright.
    principal = np.linalg.eigh(np.cov(delta.T))[1][:, -1]
    width = min(radius * 0.75, 0.022)
    best = []
    for sign in (1, -1) if axial is None else (1,):
        direction = sign * axis
        distances = delta @ direction
        lower, upper = np.quantile(distances, [0.01, 0.99])
        if upper - lower < 0.45 * height:
            continue
        seeds = [(np.zeros(2), -lower), (np.zeros(2), height - upper)]
        if axial is not None:
            seeds.insert(0, (np.zeros(2), axial))
        alignment = principal @ direction
        if 0.70 < abs(alignment) < 0.998:
            slope = np.clip(basis @ principal / alignment, -0.51, 0.51)
            seeds.append((slope, -np.quantile(delta @ principal * np.sign(alignment), 0.01)))

        def pose(x, direction=direction):
            a = direction + x[:2] @ basis
            a /= np.sqrt(a @ a)
            return a, x[2:4] @ basis - x[4] * a

        def error(x):
            a, base = pose(x)
            diff = delta - base
            h = diff @ a
            ring = _radius(diff, h, a)
            return np.hypot(ring - np.interp(h, z, r), h - h.clip(0, height))

        starts = []
        for slope, seed in seeds:
            start = np.clip(seed, 0, height)
            if not slope.any() and any(abs(start - old) < 0.002 for old in starts):
                continue
            starts.append(start)
            sol = least_squares(
                error,
                [*slope, 0, 0, start],
                loss="cauchy",
                f_scale=0.00175,
                x_scale="jac",
                max_nfev=50,
                bounds=([-0.52, -0.52, -width, -width, 0], [0.52, 0.52, width, width, height]),
            )
            a, base = pose(sol.x)
            good = sol.fun < 0.0025
            count = np.count_nonzero(good)
            if count < 60 or count / len(good) < 0.55:
                continue
            diff = delta[good] - base
            h = diff @ a
            # A shelf edge may have the right length, but not a curved cross-section.
            wall = diff - h[:, None] * a
            if np.linalg.eigvalsh(np.cov(wall.T))[1] < (0.09 * radius) ** 2:
                continue
            if np.ptp(np.quantile(h, [0.03, 0.97])) < 0.45 * height:
                continue
            # Require axial information. A good radius on an unbroken middle
            # section could slide along the axis without any change in error.
            if not all(np.mean(error(sol.x + [0, 0, 0, 0, dz])[good] > 0.003) > 0.04 for dz in (-0.012, 0.012)):
                continue
            best.append((sol.cost, a, base, np.median(sol.fun)))
    if not best:
        return None
    cost, a, base, residual = min(best, key=lambda item: item[0])
    if any(c <= 1.1 * cost and np.linalg.norm(b - base) > 0.012 for c, _, b, _ in best):
        return None
    return dict(
        bottom_xyz=(base + contact).round(5).tolist(),
        axis_xyz=a.round(5).tolist(),
        residual_mm=round(float(residual * 1000), 2),
    )


def _wrist_patch(arm, contact, width, cameras, images):
    """Project the proposed contact into the centred HEI wrist RGB stream. No wrist depth."""
    name = arm + "_wrist"
    fov = cameras[name]["fov_deg"]
    if images is None or fov is None:
        return None
    x, y, z, _ = wrist_from_pad(arm) @ np.r_[contact, 1]
    if z <= 0:
        return None
    with _open_png(images[CAMERAS.index(name)]) as im:
        size = np.array(im.size)
        focal = size / (2 * np.tan(np.deg2rad(fov) / 2))
        center = size / 2 + focal * [x, y] / z
        half = min(48, width * 0.20 * focal[0] / z)
        low = np.maximum(0, center - half).astype(int)
        high = np.minimum(size, center + half).astype(int)
        if min(high - low) < 16:
            return None
        patch = np.asarray(im.crop((*low, *high)).convert("RGB").resize((32, 32)), float)
    # An untextured patch cannot confirm persistence in the hand.
    if np.max(patch.std(axis=(0, 1))) < 8:
        return None
    return patch


def _cloud(front, contact, length, self_mask):
    t, depth = front.world_from_camera, front.depth_m
    center_z = (contact - t[:3, 3]) @ t[:3, 2]
    valid = (depth > 0) & (abs(depth - center_z) < length)
    if self_mask is not None:
        valid &= ~self_mask
    v, u = np.nonzero(valid)
    return front._world(front._camera(u, v, depth[v, u]))


@dataclass
class _Measurement:
    tick: int
    gap: float
    bottom: np.ndarray
    axis: np.ndarray
    patch: np.ndarray | None
    predicted: bool = False


class BottleTrack:
    """One matched close. Store the last depth fit in measured pad coordinates, never in the map."""

    def __init__(self, query, grasp):
        rotate = Rotation.from_quat(grasp["quaternion_xyzw"]).inv()
        self.contact = rotate.apply(np.subtract(grasp["contact_xyz"], grasp["xyz"]))
        self.width = grasp["width_m"]
        args = query["arguments"]
        self.sku = args.get("sku")
        self.axial = None
        if args.get("bottom_xyz") is not None:
            self.axis = rotate.apply([0, 0, 1])
            self.axial = grasp["contact_xyz"][2] - args["bottom_xyz"][2]
        else:
            # RGB-D cylinder fits have two possible signs until the shape distinguishes the neck.
            self.axis = rotate.apply(query["result"]["axis_xyz"])
        self.previous = self.pending = None

    def commit(self):
        # A second inspection of one request must not count as a new camera observation.
        self.previous, self.pending = self.pending, None

    def observe(self, arm, sku, tick, sensors, images, front, self_mask):
        self.pending = None
        sku = self.sku or sku
        out = dict(
            source="unavailable",
            profile_sku=sku,
            bottom_xyz=None,
            lowest_z_m=None,
            axis_xyz=None,
            tilt_deg=None,
            reference_tick=None,
            wrist="unavailable",
        )
        hand = (sensors.get("arm_fk") or {}).get(arm)
        if not hand or sensors["navigation"]["pose"] is None:
            return dict(out, reason="no_map_pose")
        gap = nominal_clearance_mm(sensors["gripper_gap_mm"][arm]["measured"])
        if not gap or abs(gap - 1000 * self.width) > 10:
            return dict(out, reason="inconsistent_gap")
        if sku not in PRODUCTS and sku not in catalog():
            return dict(out, reason="no_profile")
        package = PRODUCTS.get(sku) or envelope(sku)
        pad = np.array(hand["pad_xyz"])
        x, z = hand["closing_axis"], hand["approach_axis"]
        rot = Rotation.from_matrix(np.column_stack((x, np.cross(z, x), z)))
        contact = pad + rot.apply(self.contact)
        last = self.previous
        patch = _wrist_patch(arm, self.contact, self.width, sensors["cameras"], images)
        if patch is not None:
            out["wrist"] = "baseline"
            if last is not None and last.patch is not None:
                out["wrist"] = "similar" if np.mean(abs(patch - last.patch)) < 18 else "changed"
        axis = rot.apply(self.axis if last is None else last.axis)
        axial = self.axial if last is None else (self.contact - last.bottom) @ last.axis
        fit = None
        if front is None:
            # SFT replay has RGB, encoders and the original compact RGB-D measurement only.
            # The independent second run must reproduce that measurement from its own exposure.
            logged = sensors.get("bottle_pose", {}).get(arm)
            if logged and logged["source"] == "front_rgbd":
                fit = {k: logged[k] for k in ("bottom_xyz", "axis_xyz", "residual_mm")}
            elif logged and logged.get("reason") == "outside_grasp":
                return dict(out, reason="outside_grasp")
        elif front.tick == tick and front.source == "rgbd" and front.world_from_camera is not None:
            # Reproject the last observed offset, including any slip across
            # the pad. Still validate the result against the commanded grasp.
            center = contact if last is None else pad + rot.apply(last.bottom) + axial * axis
            cloud = _cloud(front, center, package.height + package.radius, self_mask)
            fit = fit_profile(cloud, center, axis, package, axial)
        if fit is not None:
            bottom, direction = np.array(fit["bottom_xyz"]), np.array(fit["axis_xyz"])
            along = (contact - bottom) @ direction
            # Reject an unrelated wall even on replay. The cylinder axis must cross the finger gap.
            if (
                not -0.001 <= along <= package.height + 0.001
                or np.linalg.norm(contact - bottom - along * direction) > min(package.radius * 0.75, 0.022)
                or (axis @ direction if axial is not None else abs(axis @ direction)) < 0.80
            ):
                return dict(out, reason="outside_grasp")
            local = rot.inv()
            self.pending = _Measurement(tick, gap, local.apply(bottom - pad), local.apply(direction), patch)
            out.update(source="front_rgbd", reference_tick=tick, **fit)
        elif last is None:
            return dict(out, reason="no_unique_fit")
        elif out["wrist"] != "similar" or abs(gap - last.gap) > 2:
            return dict(out, reason="unconfirmed_grip")
        elif last.predicted or not 0 < tick - last.tick <= MAX_PREDICTION_TICKS:
            return dict(out, reason="stale_measurement")
        else:
            # Never chain predictions. Require a fresh fit after one blind interval.
            self.pending = replace(last, predicted=True)
            out.update(
                source="rigid_prediction",
                reference_tick=last.tick,
                bottom_xyz=(pad + rot.apply(last.bottom)).round(5).tolist(),
                axis_xyz=axis.round(5).tolist(),
            )
        # At a tilt the lowest point may be on a rim, the wall or even the cap.
        sin, cos = np.linalg.norm(out["axis_xyz"][:2]), out["axis_xyz"][2]
        out["tilt_deg"] = round(float(np.degrees(np.arctan2(sin, cos))), 2)
        low = min(h * package.height * cos - r * package.radius * sin for h, r in package.profile)
        out["lowest_z_m"] = round(float(out["bottom_xyz"][2] + low), 5)
        return out
