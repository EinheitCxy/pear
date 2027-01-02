"""Empty HEI checkout observation in simulation using measured surveys and one ARI goal."""

import json
import math
from dataclasses import asdict
from functools import partial
from unittest.mock import patch

import mujoco as mj
import numpy as np

from examples.hei_rebot.navigation import _rgbd as rgbd
from examples.hei_rebot.navigation._mapped import SensorRig, capture_station_sensor
from examples.hei_rebot.navigation._survey_start import bind_start
from examples.hei_rebot.navigation.footprint import _vertices
from examples.hei_rebot.restocking.motion import base_path, observed_step
from examples.hei_rebot.robot import driver
from examples.hei_rebot.robot.clearance import Clearance

from .hei import StationDrive, StationNavigation, front_geometry
from .session import map_displacement


def save(path, value):
    with path.open("x") as f:
        json.dump(value, f, ensure_ascii=False, allow_nan=False, indent=2)


class Interrupted(Exception):
    """Stop this attempt with the public driver or measurement reason."""


def settle(sim, seconds):
    for _ in range(math.ceil(seconds / sim.dt)):
        observed_step(sim)


def surrounding_free(grid, positions):
    """Distance to nearest non-free cell rectangle or map edge at every match."""
    step = grid._ros_resolution or grid.resolution
    centers = (np.argwhere(grid._grid != 0)[:, ::-1] + 0.5) * step
    size = np.array([grid.width, grid.height]) * step
    margins = []
    for point in positions:
        xy = np.subtract(point, grid.origin[:2])
        edge = float(np.minimum(xy, size - xy).min())
        distance = np.linalg.norm(np.maximum(abs(centers - xy) - 0.5 * step, 0.0), axis=1)
        margins.append(float(distance.min(initial=edge)))
    return margins


def measured_radius(screen, q):
    # Empty hands keep their measured opening during the pure chassis turn.
    # Use collision shells in the isolated Clearance FK workspace only.
    screen._pairs(screen._configuration(q, [0.0, 0.0, 0.0]), True)
    m, d = screen.model, screen.data
    radius = 0.34  # HEI chassis plus full wheel rotation envelope
    for i in screen.solids:
        j = m.geom_dataid[i]
        if j < 0 or m.geom_type[i] != mj.mjtGeom.mjGEOM_MESH:
            raise Interrupted("unbounded_robot_geometry")
        first = m.mesh_vertadr[j]
        verts = m.mesh_vert[first : first + m.mesh_vertnum[j]]
        xy = verts @ d.geom_xmat[i].reshape(3, 3)[:2].T + d.geom_xpos[i, :2]
        radius = max(radius, float(np.linalg.norm(xy, axis=1).max()))
    return radius


def conflict_region(exposure, survey):
    """Project the current depth against the nearest witnesses of a feature hypothesis.
    This diagnostic only chooses which side to look away from, never a map fix.
    """
    image = exposure.image()
    query = image.features(exposure.rgb, survey._detector)
    matches = (rgbd._survey_match(query, ref, survey._matcher) for ref in survey.references)
    matches = [m for m in matches if m is not None]
    match = max(matches, key=lambda m: m.distinct, default=None)
    if match is None:
        return dict(conflicts=0, witnesses=[])
    pose = rgbd._transform(match.pose)
    v, u = np.mgrid[: image.z.shape[0] : 8, : image.z.shape[1] : 8]
    pixels = np.c_[u[np.isfinite(image.z[v, u])], v[np.isfinite(image.z[v, u])]]
    votes = np.zeros(len(pixels), int)
    counts = []
    for p, ref in rgbd._nearest(image, match.pose, survey.witnesses):
        target = rgbd._transform(p)
        transform = np.linalg.solve(target @ ref.base, pose @ image.base)
        q = image.xyz @ transform[:3, :3].T + transform[:3, 3]
        valid = (image.xyz @ image.base[2, :3] + image.base[2, 3] > 0.05) & (q[:, 2] > 0.12) & (q[:, 2] < 3.9)
        indices = np.flatnonzero(valid)
        x, y = np.floor(q[indices, :2] / q[indices, 2:] * ref.k.diagonal()[:2] + ref.k[:2, 2]).astype(int).T
        inside = (x >= 0) & (x < ref.z.shape[1]) & (y >= 0) & (y < ref.z.shape[0])
        indices = indices[inside]
        residual = q[indices, 2] - ref.z[y[inside], x[inside]]
        votes[indices[residual < -0.035]] += 1
        counts.append(
            [
                int(np.sum(abs(residual) <= 0.035)),
                int(np.sum(residual < -0.035)),
                *rgbd._project(ref, image, target, pose),
            ]
        )
    cluster = pixels[votes >= 3]
    positions = [m.pose[:2] for m in matches]
    margins = surrounding_free(survey.grid, positions)
    result = dict(
        conflicts=len(cluster),
        witnesses=counts,
        hypotheses=len(positions),
        free_m=margins,
        worst_index=int(np.argmin(margins)),
        minimum_free_m=min(margins),
    )
    if len(cluster):
        result.update(region_uv=np.percentile(cluster, [5, 50, 95], axis=0).tolist())
    return result


def local_screen(exposure, measured, yaw):
    """Conservative wall ahead of the nearest measured surface, in the body frame."""
    image = exposure.image()
    points = image.xyz @ image.base[:3, :3].T + image.base[:3, 3]
    near = points[points[:, 2] > 0.05]
    if len(near) < 300:
        raise Interrupted("no_turn_clearance")
    radius = float(np.linalg.norm(_vertices(measured), axis=1).max())
    distance = float(near[:, 0].min())
    if distance < radius + 0.04:
        raise Interrupted("turn_clearance_unknown")
    screen = Clearance(extra=[((distance - 0.01, 0.0, 1.0), (0.005, 1.5, 1.0), 0.0)])
    if risk := screen.sweep(measured, measured, [0.0, 0.0, 0.0], [0.0, 0.0, yaw]):
        raise Interrupted(risk)
    return screen, dict(radius_m=radius, front_m=distance)


def look_aside(sim, rig, exposure, yaw, region, log):
    """Yaw only in a body-relative frame. Never seed the navigation session here."""
    before = rig.state()
    screen, clearance = local_screen(exposure, before["measured"], yaw)
    radius = measured_radius(screen, before["measured"])
    if region["hypotheses"] < 2:
        raise Interrupted("no_independent_turn_clearance")
    margins = np.asarray(region["free_m"]) - radius
    rejected = np.flatnonzero(margins < 0.015).tolist()
    clearance.update(
        measured_radius_m=radius,
        reserve_m=0.015,
        min_gap_m=float(margins.min()),
        rejected=rejected,
    )
    if rejected:
        print(json.dumps(dict(action="veto", precheck=clearance)), file=log, flush=True)
        raise Interrupted("unconfirmed_swept_disk")
    drive = StationDrive(sim, sensors=rig)
    drive.motion_check = screen
    odom = rig.odometry
    origin = odom.at_exposure(before["ticks"])
    if origin is None:
        raise Interrupted("wheel_feedback_unavailable")

    def relative():
        now = odom.at_exposure(sim.ticks)
        if now is None:
            raise Interrupted("wheel_feedback_unavailable")
        return np.asarray(map_displacement(-origin[2], now - origin))

    path = base_path(np.zeros(3), np.array([0.0, 0.0, yaw]), sim.dt)
    entry = dict(action="relative_yaw", rad=yaw, before=before, precheck=clearance)
    try:
        sim.motion_frame = relative
        sim._guard()
        step = math.ceil(1 / (driver.max_loop_freq_hz * sim.dt))
        last = 0.0
        entry["commands"] = []
        for i in range(0, len(path), step):
            section = path[i : i + step, 2]
            rate = (section[-1] - last) / (len(section) * sim.dt)
            command = (0.0, 0.0, float(rate))
            advance = drive.prepare(command)
            entry["commands"].append(
                dict(
                    tick=sim.ticks,
                    steps=len(section),
                    rate=float(rate),
                    wheel=relative().tolist(),
                )
            )
            advance(len(section))
            if np.linalg.norm(relative()[:2]) > 0.006:
                raise Interrupted("exploration_slip")
            last = section[-1]
        entry["brake_tick"] = sim.ticks
        drive.idle_base()
        settle(sim, 0.6)
        delta = relative()
        entry.update(wheel_delta=delta.tolist(), after=rig.state())
        if abs(delta[2] - yaw) > 0.05 or np.linalg.norm(delta[:2]) > 0.006:
            raise Interrupted("relative_turn_tracking")
        return delta
    except (ValueError, Interrupted) as exc:
        entry.update(failure=str(exc), stop_tick=sim.ticks)
        raise
    finally:
        drive.idle_base()
        sim.motion_frame = None
        print(json.dumps(entry, allow_nan=False), file=log, flush=True)


def entry_decision(entry_fix, shifted_fix, region, index):
    """Preserve the calibrated shelf check and require a simultaneous shifted fix."""
    if not shifted_fix.pose or shifted_fix.reason is not None:
        return "stop_shifted"
    if entry_fix.pose and entry_fix.reason is None:
        x, y, yaw = np.subtract(entry_fix.pose, shifted_fix.pose)
        if not (math.hypot(x, y) <= 0.005 and abs(math.remainder(yaw, math.tau)) <= 0.005):
            return "stop_disagreement"
        return "accept_map"
    if index == 2 or entry_fix.reason != "insufficient_views" or region["conflicts"] < 15:
        return "stop_entry"
    return "look_away_from_conflicts"


def localize(sim, out, *, template, reference, entry_template, entry_reference):
    import cv2

    cv2.setNumThreads(1)
    rig = SensorRig(sim, partial(capture_station_sensor, sim))
    sim.decisions.odometry = rig.odometry
    config = out / "initial-map.json"
    parallax = previous = None
    with (out / "explore.jsonl").open("x") as log:
        for i in range(3):
            frame = rig._raw("front")
            state = rig.state()
            q = rig.encoders_at(frame.tick, state)
            if max(map(abs, q[-4:-1])) >= 0.01 or math.hypot(*q[-4:-2]) >= 0.005:
                raise Interrupted("unsettled_exposure")
            camera, _, mask, _ = front_geometry(frame, q)
            if parallax is not None:
                shifted = rgbd._transform(parallax["wheel_delta"]) @ camera
                parallax["camera_shift_m"] = float(np.linalg.norm(shifted[:3, 3] - parallax.pop("prior_position")))
            exposure = rgbd.Exposure(frame.rgb, frame.depth_m, frame.K, camera, mask)
            np.savez_compressed(
                out / f"explore-{i}.npz",
                tick=frame.tick,
                rgb=frame.rgb,
                depth=frame.depth_m,
                K=frame.K,
                camera=camera,
                mask=mask,
                measured=q,
            )
            if i == 0:
                fix, rig.survey = bind_start(template, reference, config, frame, state)
                shelf, entry_survey = bind_start(
                    entry_template,
                    entry_reference,
                    out / "entry-map.json",
                    frame,
                    state,
                )
            else:
                fix = rig.survey.locate(exposure)
                shelf = entry_survey.locate(exposure)
            region = conflict_region(exposure, entry_survey)
            shifted_region = conflict_region(exposure, rig.survey)
            if previous is not None:
                prior, prior_depth, prior_fix = previous
                parallax.update(
                    visual=asdict(rgbd.relative_motion(prior, exposure)),
                    conflict_pixel_delta=region["conflicts"] - prior_depth["conflicts"],
                    support_delta=fix.supported - prior_fix.supported,
                )
            entry = dict(
                view=i,
                tick=frame.tick,
                fix=asdict(fix),
                entry_fix=asdict(shelf),
                entry_depth=region,
                depth=shifted_region,
                parallax=parallax,
            )
            if parallax is not None and parallax["camera_shift_m"] < 0.01:
                entry["decision"] = "stop_no_parallax"
                print(json.dumps(entry), file=log, flush=True)
                raise Interrupted("no_measured_parallax")
            entry["decision"] = decision = entry_decision(shelf, fix, region, i)
            if decision == "accept_map":
                print(json.dumps(entry), file=log, flush=True)
                save(out / "localization.json", asdict(fix))
                cfg = json.loads(config.read_text())
                cfg["initial"] = fix.pose
                save(out / "measured-map.json", cfg)
                rig.initial = fix.pose
                anchor = rig.odometry.at_exposure(frame.tick)
                if anchor is None:
                    raise Interrupted("no_anchor_odometry")
                rig.odometry.mark_exposure(anchor)
                save(
                    out / "anchor.json",
                    dict(tick=frame.tick, pose=fix.pose, wheel=anchor.tolist()),
                )
                return StationNavigation(sim, out / "measured-map.json", out, sensors=rig)
            if decision != "look_away_from_conflicts":
                print(json.dumps(entry), file=log, flush=True)
                raise Interrupted(f"{decision}: {shelf.reason}/{fix.reason}")
            u = region["region_uv"][1][0] - frame.K[0, 2]
            yaw = math.copysign(0.36 if i == 0 else 0.18, u)
            entry.update(decision="look_away_from_conflicts", relative_yaw=yaw)
            print(json.dumps(entry), file=log, flush=True)
            previous = exposure, region, fix
            if shifted_region.get("hypotheses", 0) < 2:
                raise Interrupted("missing_shifted_turn_clearance")
            both = dict(region, free_m=region["free_m"] + shifted_region["free_m"])
            delta = look_aside(sim, rig, exposure, yaw, both, log)
            parallax = dict(
                prior_position=camera[:3, 3].copy(),
                wheel_delta=delta.tolist(),
                yaw_rad=float(delta[2]),
            )


def expose(nav, out, name):
    rig = nav.sensors
    state = rig.state()
    frame = rig._raw("front")
    q = rig.encoders_at(frame.tick, state)
    extrinsics, _, mask, _ = front_geometry(frame, q)
    np.savez_compressed(
        out / f"{name}.npz",
        tick=frame.tick,
        rgb=frame.rgb,
        depth=frame.depth_m,
        K=frame.K,
        camera=extrinsics,
        mask=mask,
        measured=q,
    )
    return dict(tick=frame.tick, pose=list(rig.pose()), measured=q, frame=name)


def _nav_steel(cloud, pose, expected=None):
    from scipy.spatial import cKDTree

    # Select the near horizontal sheet by height, then independently require both edges.
    x, y, z = cloud.T
    valid = (x > pose[0] + 0.30) & (x < pose[0] + 1.95) & (abs(y - pose[1]) < 0.50) & (abs(z - 0.900) < 0.004)
    p = cloud[valid]
    if len(p) < 500:
        raise Interrupted("steel_plane_sparse")
    west, south = np.quantile(p[:, :2], 0.005, axis=0)
    # Ignore the vertical edge only when computing the plane height.
    for i in range(2):
        interior = p[
            (p[:, 0] > west + 0.014) & (p[:, 0] < west + 0.29) & (p[:, 1] > south + 0.015) & (p[:, 1] < south + 0.34)
        ]
        if len(interior) < 450:
            raise Interrupted("steel_patch_sparse")
        top = float(np.median(interior[:, 2]))
        plane = p[abs(p[:, 2] - top) < 0.0018]
        near_w = plane[(plane[:, 1] > south + 0.04) & (plane[:, 1] < south + 0.27)]
        near_s = plane[(plane[:, 0] > west + 0.035) & (plane[:, 0] < west + 0.27)]
        if min(len(near_w), len(near_s)) < 150:
            raise Interrupted("steel_missing_edges")
        west = float(np.quantile(near_w[:, 0], 0.003))
        south = float(np.quantile(near_s[:, 1], 0.003))
    # Positive witnesses outside each edge distinguish the table from image cropping.
    west_side = (x < west + 0.004) & (x > west - 0.06) & (y > south + 0.03) & (y < south + 0.28) & (z < top - 0.006)
    south_side = (x > west + 0.02) & (x < west + 0.75) & (y < south - 0.003) & (y > south - 0.48) & (z < top - 0.008)
    if west_side.sum() < 12 or south_side.sum() < 12:
        raise Interrupted("steel_edge_unconfirmed")
    target = np.array([west + 0.11, south + 0.21, top])
    if expected is not None and np.linalg.norm(target - expected["target"]) > 0.045:
        raise Interrupted("steel_inconsistent")
    local = np.linalg.norm(cloud[:, :2] - target[:2], axis=1) < 0.077
    deck = local & (abs(z - top) < 0.002)
    if deck.sum() < 300 or (local & (z > top + 0.004) & (z < top + 0.36)).any():
        raise Interrupted("steel_not_vacant")
    xy = np.arange(-0.065, 0.066, 0.005)
    sample = np.stack(np.meshgrid(xy, xy), axis=-1).reshape(-1, 2)
    sample = sample[np.linalg.norm(sample, axis=1) < 0.065] + target[:2]
    hole = float(cKDTree(cloud[deck, :2]).query(sample)[0].max())
    if hole > 0.009:
        raise Interrupted("steel_unknown_patch")
    return dict(
        west=west,
        south=south,
        target=target.tolist(),
        surface="steel",
        deck_pixels=int(deck.sum()),
        hole_m=hole,
        edge_points=[int(west_side.sum()), int(south_side.sum())],
    )


def _dock_edges(cloud, pose):
    fit = _nav_steel(cloud, pose)
    x, y, z = cloud.T
    x, y = x - fit["west"], y - fit["south"]
    angles = []
    for sign, cross, along in ((-1, x, y), (1, y, x)):
        near = (abs(z - fit["target"][2]) < 0.0018) & (abs(cross) < 0.05)
        samples = []
        for start in np.arange(0.04, 0.26, 0.01):
            strip = cross[near & (along >= start) & (along < start + 0.01)]
            if len(strip) >= 4:
                samples.append((start + 0.005, np.quantile(strip, 0.04)))
        if len(samples) < 16 or samples[-1][0] - samples[0][0] < 0.18:
            raise Interrupted("dock_short_edge")
        u, v = np.array(samples).T
        slope, bias = np.polyfit(u, v, 1)
        if not np.std(v - (slope * u + bias)) <= 0.0015:
            raise Interrupted("dock_irregular_edge")
        angles.append(math.atan(sign * slope))
    if abs(angles[0] - angles[1]) > 0.010:
        raise Interrupted("dock_nonorthogonal_edges")
    fit["yaw_rad"] = angles
    return fit


def _dock_cloud(frame, pose):
    transform = rgbd._transform(pose) @ frame.base_from_camera
    z = frame.depth_m
    v, u = np.nonzero(~frame.mask & np.isfinite(z) & (z > 0.12) & (z < 3.90))
    return rgbd._rays(np.c_[u, v], frame.K, z[v, u]) @ transform[:3, :3].T + transform[:3, 3]


def _cabinet(frame):
    z = frame.depth_m
    v, u = np.nonzero(~frame.mask & np.isfinite(z) & (z > 0.12) & (z < 3.9))
    t = frame.base_from_camera
    pts = rgbd._rays(np.c_[u, v], frame.K, z[v, u]) @ t[:3, :3].T + t[:3, 3]
    x, y, h = pts.T
    box = (h > 0.18) & (h < 0.80) & (x > 0.60) & (x < 1.38)

    def fit(lo, hi):
        use = box & (y > lo) & (y < hi)
        if use.sum() < 500:
            raise Interrupted("cabinet_sparse")
        mode = np.argmax(np.bincount(np.floor(x[use] * 100).astype(int)))
        use &= abs(x - (mode + 0.5) * 0.01) < 0.018
        for tol in [0.004, 0.002, 0.0015]:
            if use.sum() < 500 or np.ptp(y[use]) < 0.20:
                raise Interrupted("cabinet_short")
            a, b = np.polyfit(y[use], x[use], 1)
            use &= abs(x - a * y - b) < tol
        return np.array(
            [
                math.atan(a),
                b / math.hypot(1, a),
                np.std(x[use] - a * y[use]),
                use.sum(),
                np.ptp(y[use]),
            ]
        )

    full, near, far = [fit(*bounds) for bounds in [(-0.20, 0.40), (-0.20, 0.10), (0.10, 0.40)]]
    yaw, dist = full[:2]
    X, Y, _ = (pts @ rgbd._transform([0, 0, yaw])[:3, :3].T).T
    body = box & (abs(X - dist) < 0.002)
    surface = np.zeros_like(frame.mask)
    surface[v[body], u[body]] = True
    clean = (u >= 2) & (u < z.shape[1] - 3) & (v >= 2) & (v < z.shape[0] - 2)
    k = np.flatnonzero(body & clean)
    a, b = v[k], u[k]
    use = surface[a, b - 1] & ~surface[a, b + 1]
    for step in (1, 2):
        outside = z[a, b + step]
        use &= ~frame.mask[a, b + step] & np.isfinite(outside) & (outside < 3.9) & (outside > z[a, b] + 0.02)
    edge = k[use]
    fits = np.array([full, near, far])
    if not np.isfinite(fits).all() or np.max(fits[:, 2]) > 0.001 or np.min(fits[:, 3]) < 500:
        raise Interrupted("cabinet_plane")
    if np.ptp(fits[:, 0]) > 0.005 or np.ptp(fits[:, 1]) > 0.005:
        raise Interrupted("cabinet_split")
    bands = []
    for low in (0.46, 0.57, 0.68):
        region = edge[(h[edge] >= low) & (h[edge] < low + 0.110)]
        if len(np.unique(v[region])) < 16 or np.ptp(h[region]) < 0.10:
            raise Interrupted("cabinet_hidden_end")
        if np.ptp(Y[region]) > 0.005:
            raise Interrupted("cabinet_ambiguous_end")
        bands.append(
            dict(
                rows=len(np.unique(v[region])),
                south=float(np.median(Y[region])),
                span=float(np.ptp(h[region])),
                border=int(np.min(z.shape[1] - 1 - u[region])),
            )
        )
    south = [b["south"] for b in bands]
    if np.ptp(south) > 0.005:
        raise Interrupted("cabinet_end_split")
    return dict(
        yaw=float(yaw),
        west=float(dist),
        south=float(np.median(south)),
        bands=bands,
        planes=fits.tolist(),
    )


def _cabinet_identity(wall, pose, steel):
    angle = pose[2] - wall["yaw"]
    corner = np.add(pose[:2], rgbd._rotation(angle) @ [wall["west"], wall["south"]])
    offset = corner - [steel["west"], steel["south"]]
    wall["steel_offset"] = offset.tolist()
    wall["map_yaw"] = float(angle)
    # The solid body sits just inside the west lip and starts north of the south lip.
    if not (
        0.010 < offset[0] < 0.030
        and 0.010 < offset[1] < 0.025
        and np.max(np.abs(np.subtract(steel["yaw_rad"], angle))) < 0.010
    ):
        raise Interrupted("cabinet_identity")


def survey_observation(nav, out, record, steel_target):
    fresh = expose(nav, out, "after")
    record["after"] = fresh
    with np.load(out / "after.npz") as data:
        exposure = rgbd.Exposure(data["rgb"], data["depth"], data["K"], data["camera"], data["mask"])
    # Keep the receipt untouched. A post-stop camera estimate is a separate observation.
    fix = nav.sensors.survey.locate(exposure)
    record["optical_after"] = asdict(fix)
    if fix.pose is None or fix.reason is not None:
        raise Interrupted(f"arrival_localization:{fix.reason}")
    pose = fix.pose
    record["optical_minus_wheels"] = np.subtract(pose, fresh["pose"]).tolist()
    record["optical_minus_goal"] = np.subtract(pose, record["target"]).tolist()
    cloud = _dock_cloud(exposure, pose)
    fit = _nav_steel(cloud, pose, {"target": np.array(steel_target)})
    record["surface"] = fit
    edges = _dock_edges(cloud, pose)
    record["edges"] = edges
    wall = _cabinet(exposure)
    record["cabinet"] = wall
    _cabinet_identity(wall, pose, edges)
    # Report, but never convert an optical check into a docking registration.
    record["observed_table"] = True


class SenseArchive:
    """Copy only packets used by StationDrive and serialize after the action."""

    def __init__(self, drive):
        self.capture = drive.capture
        self.state = drive._state
        self.frames = []
        self.pending = None
        self.clock_faults = []
        self.last = None

    def observe(self):
        frame = self.capture()
        if self.pending is not None:
            self.clock_faults.append(self.pending.tick)
        self.pending = frame
        return frame

    def read(self):
        sample = self.state()
        self.last = dict(tick=sample["ticks"], measured=list(sample["measured"]))
        if self.pending is not None:
            f = self.pending
            if sample["ticks"] != f.tick:
                self.clock_faults.append(f.tick)
            self.frames.append(
                (
                    f.tick,
                    f.rgb.copy(),
                    f.depth_m.copy(),
                    f.K.copy(),
                    list(sample["measured"]),
                )
            )
            self.pending = None
        return sample

    def finish(self, out, calls):
        if self.pending is not None:
            self.clock_faults.append(self.pending.tick)
        rows = []
        for start in range(0, len(self.frames), 16):
            chunk = self.frames[start : start + 16]
            name = f"cloud-source-{start:04d}.npz"
            np.savez_compressed(
                out / name,
                **dict(
                    zip(
                        ("tick", "rgb", "depth", "K", "measured"),
                        zip(*chunk, strict=True),
                        strict=True,
                    )
                ),
            )
            rows.append(dict(file=name, ticks=[row[0] for row in chunk]))
        capture_ticks = [f[0] for f in self.frames]
        sent_ticks = [r["tick"] for r in calls if "clouds" in r]
        valid = not self.clock_faults and bool(sent_ticks) and sent_ticks == capture_ticks
        save(
            out / "sources.json",
            dict(blocks=rows, faults=self.clock_faults, sent=sent_ticks, aligned=valid),
        )
        self.frames.clear()
        return valid


def check_receipt(result, calls, target):
    """Keep the ARI receipt, Nav2 goal and ROS action on the same attempt."""
    receipt = result.get("receipt_id")
    if not receipt or not calls or calls[0]["target"] != target or result["target"] != target:
        raise Interrupted("ari_receipt_mismatch")
    for row in calls:
        if row["goal_id"] != receipt or row["reply"].get("goal_id") != receipt:
            raise Interrupted("ari_receipt_mismatch")
        if row.get("target") is not None and row["target"] != target:
            raise Interrupted("ari_receipt_mismatch")
    end = calls[-1]["reply"]
    action = end.get("action_id")
    if not action or any(row["reply"].get("action_id") not in (None, action) for row in calls):
        raise Interrupted("missing_ros_action")
    if (end.get("status"), end.get("ros_status"), end.get("error_code")) != ("reached", 4, 0):
        raise Interrupted("native_arrival_unconfirmed")


def crossing(sim, nav, out, emit, *, goal, steel_target):
    from examples.hei_rebot.ari.dispatch import execute_cell
    from examples.hei_rebot.backend import Bridge
    from examples.hei_rebot.cells import Cells
    from examples.hei_rebot.navigation.transport import Nav2

    # Bind the non-privileged ARI interface without changing the store score.
    bridge = Bridge(sim, privileged=False, navigation=nav)
    if bridge.student is None or bridge.student.sensors is not nav.sensors or "navigate" not in bridge.tools:
        raise Interrupted("ari_navigation_unavailable")
    before = expose(nav, out, "before")
    # The only goal is the observation point derived from the measured steel patch.
    x, y, yaw = before["pose"]
    grid = nav.session.grid
    target = [*goal["xy"], goal["yaw"]]
    if (
        np.shape(target) != (3,)
        or np.shape(steel_target) != (3,)
        or not all(type(v) in (int, float) and math.isfinite(v) for v in [*target, *steel_target])
    ):
        raise ValueError("Expected finite map and steel coordinates")
    archive = SenseArchive(nav.session.drive)
    if grid.at(x, y) != "free" or grid.at(*target[:2]) != "free":
        raise Interrupted("probe_not_mapped")
    source = f"robo.navigate(x={target[0]!r}, y={target[1]!r}, yaw={target[2]!r})"
    calls = []
    exchange = Nav2.exchange

    def trace(transport, request):
        if transport is not nav.session.transport:
            return exchange(transport, request)
        # Only record data already crossing the original ROS transport.
        row = dict(
            tick=int(sim.ticks),
            goal_id=request.get("goal_id"),
            target=request.get("target"),
            stamp=request.get("t"),
        )
        for key in (
            "pose",
            "body",
            "cancel",
            "retire",
            "radius",
            "radius_limit",
            "local_outline",
            "edges",
            "clouds",
        ):
            if key in request:
                row[key] = request[key]
        calls.append(row)
        if "edges" in request:
            row["encoder"] = archive.last
        response = exchange(transport, request)
        row["reply"] = {
            key: response[key]
            for key in ("goal_id", "action_id", "status", "ros_status", "error_code")
            if key in response
        }
        return response

    start = len(sim.events_log)
    record = dict(
        code=source,
        target=target,
        before=before,
        exchanges=calls,
        source="measured checkout view relative to steel patch",
        kind="programmed empty ARI checkout observation",
        goal_cells=[grid.at(x, y), grid.at(*target[:2])],
    )
    try:
        with (
            patch.object(Nav2, "exchange", trace),
            patch.object(nav.session.drive, "capture", archive.observe),
            patch.object(nav.session.drive, "_state", archive.read),
        ):
            feedback = execute_cell(
                Cells(bridge.tools),
                source,
                bridge.call,
                stop_on_finish=True,
                archive_calls=True,
            )
        record["feedback"] = feedback
        nav.record(feedback)
        if feedback.get("exception") or len(feedback["call_results"]) != 1:
            raise Interrupted("ari_call_error")
        call = feedback["call_results"][0]
        result = call["result"]
        if call["tool"] != "navigate" or not result or result["target"] != target:
            raise Interrupted("ari_receipt_mismatch")
        if result["status"] != "reached" or not result["stopped"]:
            raise Interrupted(result.get("reason") or result["status"])
        check_receipt(result, calls, target)
        record["ari_reached_and_stopped"] = True
        if not any(
            np.linalg.norm(r["velocity"]) > 0
            for r in map(json.loads, (out / "navigation.jsonl").read_text().splitlines())
            if r["event"] == "control"
        ):
            raise Interrupted("no_native_motion")
        survey_observation(nav, out, record, steel_target)
    finally:
        record["events"] = [row for row in sim.events_log[start:] if row.get("stage") == "navigate"]
        record["end"] = int(sim.ticks)
        record["report"] = nav.session.report()
        record["source_aligned"] = archive.finish(out, calls)
        save(out / "ari.json", record)
        emit(
            dict(
                label="ari_checkout",
                before=before,
                target=target,
                events=record["events"],
                end=record["end"],
            )
        )

    if not record["source_aligned"]:
        raise Interrupted("unaligned_native_clouds")
