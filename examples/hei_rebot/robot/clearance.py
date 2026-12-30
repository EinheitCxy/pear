"""Predict motion from HEI encoders and surveyed geometry, isolated from the station."""

import math
from functools import cache, lru_cache

import mujoco as mj
import numpy as np

from . import driver
from .channels import GRIPPER_INDEX
from .collision import split_assemblies
from .gripper import RADIUS, TRAVEL_RAD, cad_fingers


def _deck(shelf):
    # origin is on the supporting surface. The surveyed height is headroom, not thickness.
    c, s = math.cos(shelf.yaw), math.sin(shelf.yaw)
    u, v = shelf.width / 2, shelf.depth / 2
    x, y, z = shelf.origin
    return (x + c * u - s * v, y + s * u + c * v, z - 0.001), (u, v, 0.001), shelf.yaw


@cache
def _robot():
    from ..sim import PREFIX, URDF

    spec = mj.MjSpec.from_file(str(URDF))
    base = spec.body("base_footprint")
    for name, axis, kind in (
        ("x", [1, 0, 0], mj.mjtJoint.mjJNT_SLIDE),
        ("y", [0, 1, 0], mj.mjtJoint.mjJNT_SLIDE),
        ("yaw", [0, 0, 1], mj.mjtJoint.mjJNT_HINGE),
    ):
        base.add_joint(name=name, type=kind, axis=axis)
    for prefix in PREFIX.values():
        for side in "LR":
            link = f"{prefix}_end_link_{side}_finger"
            body = spec.body(link)
            for geom in body.geoms:
                geom.contype = geom.conaffinity = 0
            body.add_geom(name=link + "_contact_pad", type=mj.mjtGeom.mjGEOM_MESH)
    meshes = URDF.parents[1] / "meshes"
    cad_fingers(spec, meshes, PREFIX.values())
    split_assemblies(spec, meshes, PREFIX.values())
    for geom in spec.geoms:
        if geom.contype:
            geom.margin = 0.001
    return spec


@lru_cache(maxsize=6)
def _geometry(surfaces, stroke):
    spec = _robot().copy()
    if stroke:
        from ..sim import PREFIX

        arm, low, high = stroke
        for side, sign in (("L", 1), ("R", -1)):
            body = spec.body(f"{PREFIX[arm]}_end_link_{side}_finger")
            axis = np.asarray(body.joints[0].axis) * sign
            for geom in body.geoms:
                if geom.contype:
                    # The convex hull of both end poses contains every position
                    # of this CAD shell along the prismatic finger joint.
                    mesh = spec.mesh(geom.meshname)
                    vertices = np.asarray(mesh.uservert).reshape(-1, 3)
                    mesh.uservert = np.vstack([vertices + axis * p for p in (low, high)]).ravel().tolist()
    for i, (center, half, yaw) in enumerate(surfaces):
        spec.worldbody.add_geom(
            name=f"surface_{i}",
            type=mj.mjtGeom.mjGEOM_BOX,
            pos=center,
            size=half,
            quat=[math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)],
            margin=0.001,
        )
    return spec.compile()


def _vertices(points):
    """Keep bends and reversals. A straight cubic ramp needs only its endpoints."""
    if len(points) <= 2:
        return points
    steps = np.diff(points, axis=0)
    lengths = np.linalg.norm(steps, axis=1)
    moving = np.flatnonzero(lengths > 1e-12)
    direction = steps[moving] / lengths[moving, None]
    changes = np.flatnonzero(np.any(abs(np.diff(direction, axis=0)) > 1e-6, axis=1))
    return points[np.r_[0, moving[changes] + 1, len(points) - 1]]


class Clearance:
    """A separate FK workspace. Only immutable CAD and measured surfaces are shared."""

    def __init__(self, shelves=(), extra=(), *, stroke=None):
        self.surfaces = tuple(_deck(s) for s in shelves) + tuple(extra)
        m = self.model = _geometry(self.surfaces, stroke)
        self.data = mj.MjData(m)
        self.solids = np.flatnonzero((m.geom_bodyid != 0) & (m.geom_contype != 0))
        self.links = [m.body(int(body)).name if body else m.geom(i).name for i, body in enumerate(m.geom_bodyid)]
        self.pads = {i for i in range(m.ngeom) if m.geom(i).name.endswith("_contact_pad")}
        names = ["x", "y", "yaw", "lift_joint"]
        for prefix in ("a_right", "b_left"):
            names.extend(f"{prefix}_joint{i}" for i in range(1, 7))
            names.extend(f"{prefix}_end_joint_{k}_finger" for k in "LR")
        self.indices = np.array([m.joint(n).qposadr[0] for n in names])
        self.fixed_grip = GRIPPER_INDEX[stroke[0]] if stroke else None

    def _configuration(self, measured, pose):
        q = np.asarray(measured, dtype=float)
        if q.shape != (18,) or not np.isfinite(q).all():
            raise ValueError("invalid_encoder_sample")
        right = 0 if self.fixed_grip == 6 else -q[6] * RADIUS
        left = 0 if self.fixed_grip == 13 else -q[13] * RADIUS
        return np.array([*pose, q[-1] / 1000, *q[:6], right, -right, *q[7:13], left, -left])

    def _pairs(self, q, localized):
        d, m = self.data, self.model
        d.qpos[self.indices] = q
        mj.mj_fwdPosition(m, d)
        pairs = {}
        for (a, b), gap in zip(d.contact.geom, d.contact.dist, strict=True):
            if a in self.pads and b in self.pads and self.links[a].split("_")[0] == self.links[b].split("_")[0]:
                continue
            fixture = not (m.geom_bodyid[a] and m.geom_bodyid[b])
            if fixture and not localized:
                continue
            key = (fixture, min(a, b), max(a, b))
            pairs[key] = min(gap, pairs.get(key, math.inf))
        return pairs

    def sweep(self, start, end, pose=None, delta=(0, 0, 0)):
        """Return the first self risk, otherwise the first fixture risk, along a joint ramp."""
        localized = pose is not None
        base = np.zeros(3) if not localized else np.asarray(pose, dtype=float)
        q = self._configuration(start, base)
        travel = self._configuration(end, base + delta) - q
        rigid = not travel[3:].any()
        if not travel.any() or (rigid and (not localized or not self.surfaces)):
            return None
        previous = self._pairs(q, localized)
        yaw_radius = 1.6
        if rigid and travel[2]:
            # The body is rigid during the turn. Bound its actual rotating reach,
            # including every CAD shell, instead of assuming two fully extended arms.
            xy = self.data.geom_xpos[self.solids, :2] - base[:2]
            yaw_radius = (np.linalg.norm(xy, axis=1) + self.model.geom_rbound[self.solids]).max()
        # Upper bounds on link travel per radian of yaw and joint rotation. One
        # sample per 2 mm, with a 1 mm margin on each of the two contact shapes.
        radii = (1.1, 1.0, 0.72, 0.46, 0.36, 0.28, 1.0, 1.0)
        distance = np.linalg.norm(travel[:2]) + yaw_radius * abs(travel[2]) + abs(travel[3])
        distance += abs(travel[4:12]) @ radii + abs(travel[12:]) @ radii
        count = max(1, math.ceil(distance / 0.002))
        shelf_risk = None
        for i in range(1, count + 1):
            current = self._pairs(q + travel * (i / count), localized)
            for key, gap in current.items():
                if key in previous and gap >= previous[key] - 1e-7:
                    continue
                fixture, a, b = key
                if not fixture:
                    if rigid:
                        continue
                    return f"self_collision_predicted ({self.links[a]} / {self.links[b]})"
                if shelf_risk is None:
                    link = b if self.model.geom_bodyid[b] else a
                    shelf_risk = f"shelf_collision_predicted ({self.links[link]})"
                    if rigid:
                        return shelf_risk
            previous = current
        return shelf_risk

    def motions(self, measured, pose, motions, openings, base_goal):
        """Check every piece of a compound action before dispatching the first piece."""
        position = np.array(measured, dtype=float)
        openings = openings.copy()
        shelf_risk = None
        for motion in motions:
            grip = GRIPPER_INDEX[motion.arm]
            # A held bottle can keep the jaws wider than the previous close target.
            change = motion.opening != openings[motion.arm]
            openings[motion.arm] = motion.opening
            checker = self
            if change and motion.channel != "hold":
                low, high = sorted((-position[grip] * RADIUS, TRAVEL_RAD * motion.opening * RADIUS))
                if high - low > 1e-6:
                    checker = Clearance(extra=self.surfaces, stroke=(motion.arm, low, high))
            points = _vertices(motion.points) if motion.channel != "hold" else [None]
            if motion.channel == "lift" and motion.lift_target_mm is not None:
                # A scalar lift target supersedes the previous goal, even after a stall.
                points = [[motion.lift_target_mm / 1000]]
            for point in points:
                target, delta = position.copy(), np.zeros(3)
                if motion.channel == "lift":
                    target[-1] = point[0] * 1000
                elif motion.channel == "arm":
                    target[grip - 6 : grip] = point
                elif motion.channel == "base":
                    delta, base_goal = point - base_goal, point
                if change:
                    target[grip] = -TRAVEL_RAD * motion.opening
                    change = False
                risk = self.sweep(position, target, pose, delta) if checker is not self else None
                if not risk or not risk.startswith("self_collision"):
                    risk = checker.sweep(position, target, pose, delta) or risk
                if risk and risk.startswith("self_collision"):
                    return risk
                shelf_risk = shelf_risk or risk
                position = target
                if pose is not None:
                    pose = pose + delta
        return shelf_risk

    def velocity(self, measured, pose, command):
        """Check one body twist through the command interval and nominal braking arc."""
        if pose is None or not self.surfaces:
            return None
        actual = np.asarray(measured[14:17])
        if driver.peak_wheel_speed(actual) > 0.01 and not np.allclose(actual, command, atol=1e-5):
            if risk := self._braking_arc(measured, pose, actual):
                return risk
        return self._braking_arc(measured, pose, command)

    def _braking_arc(self, measured, pose, command):
        peak = driver.peak_wheel_speed(command)
        horizon = 2 / driver.max_loop_freq_hz + peak / (2 * driver.chassis_max_wheel_accel_rad_s2)
        vx, vy, wz = command
        # Bound the chord error while turning. Interpolate yaw without wrapping.
        n = max(1, math.ceil(horizon * abs(wz) / 0.04))
        dt = horizon / n
        for _ in range(n):
            angle = pose[2] + wz * dt / 2
            c, s = math.cos(angle), math.sin(angle)
            scale = dt * np.sinc(wz * dt / (2 * np.pi))
            delta = np.array([(vx * c - vy * s) * scale, (vx * s + vy * c) * scale, wz * dt])
            if risk := self.sweep(measured, measured, pose, delta):
                return risk
            pose = pose + delta
        return None
