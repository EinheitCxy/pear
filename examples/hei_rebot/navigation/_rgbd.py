"""Front RGB-D localization against survey references or a previous exposure."""

import json
import math
from dataclasses import asdict, dataclass, replace
from functools import cached_property
from hashlib import blake2b
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np

from ..perception.spatial import Frame
from .maps import Shelf, StaticMap, _pose

Pose = tuple[float, float, float]
FEATURE_BUDGET = 1536
CYCLE_XY_M = 0.012
CYCLE_YAW_RAD = 0.012


def _rotation(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s], [s, c]])


def _transform(pose):
    t = np.eye(4)
    t[:2, :2] = _rotation(pose[2])
    t[:2, 3] = pose[:2]
    return t


def _angle(a, b):
    return abs(math.remainder(a[2] - b[2], math.tau))


def _same_location(a, b):
    return math.dist(a[:2], b[:2]) < 0.02 and _angle(a, b) < 0.025


def _baseline(positions):
    return max((math.dist(a[:2], b[:2]) for a, b in combinations(positions, 2)), default=0.0)


def _has_baseline(distance):
    # Map translation changes the last bits of a coordinate difference (e.g. 0.3 - 0.2).
    # Keep the measured length and tolerate only sub-picometre roundoff at the cutoff.
    return distance >= 0.1 or math.isclose(distance, 0.1, rel_tol=0, abs_tol=1e-12)


def _rays(uv, k, z):
    xy = (uv + 0.5 - k[:2, 2]) / k.diagonal()[:2]
    return np.column_stack((xy, np.ones(len(uv)))) * z[:, None]


@dataclass(frozen=True, slots=True)
class Exposure:
    """One synchronized front measurement. No world transform, prior pose or action."""

    rgb: np.ndarray
    depth_m: np.ndarray
    K: np.ndarray
    base_from_camera: np.ndarray
    mask: np.ndarray

    def image(self):
        frame = Frame(self.rgb, 0, self.depth_m, self.K, source="rgbd")
        if self.mask.shape != frame.depth_m.shape or self.mask.dtype != bool:
            raise ValueError("Expected an aligned boolean self mask")
        z = frame.depth_m
        z[self.mask | ~np.isfinite(z) | (z <= 0.12) | (z >= 3.90)] = np.nan
        return _Image(frame.K, _pose(self.base_from_camera).copy(), z)


@dataclass(frozen=True)
class _Image:
    k: np.ndarray
    base: np.ndarray
    z: np.ndarray

    @cached_property
    def xyz(self):
        v, u = np.mgrid[: self.z.shape[0] : 8, : self.z.shape[1] : 8]
        z = self.z[v, u]
        good = np.isfinite(z)
        return _rays(np.column_stack((u[good], v[good])), self.k, z[good])

    def features(self, rgb, detector):
        z = np.nan_to_num(self.z.astype(np.float32), nan=0.0)
        kernel = np.ones((5, 5), np.uint8)
        # Reject depth edges, including foreground silhouettes and mask boundaries.
        valid = (z > 0) & (cv2.dilate(z, kernel) - cv2.erode(z, kernel) < 0.026)
        points, des = detector.detectAndCompute(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), valid.astype(np.uint8) * 255)
        if not points:
            return np.empty((0, 3)), np.empty((0, 128), np.float32)
        uv = np.array([p.pt for p in points])
        u, v = np.rint(uv).astype(int).T
        camera = _rays(uv, self.k, z[v, u])
        return camera @ self.base[:3, :3].T + self.base[:3, 3], des


@dataclass(frozen=True)
class _Reference:
    origin: tuple[float, float]
    xyz: np.ndarray
    descriptors: np.ndarray


@dataclass(frozen=True)
class _Match:
    pose: Pose
    origin: tuple[float, float]
    distinct: int
    residual_mm: float


def _align(query, ref, matcher):
    xyz, desc = query
    pairs = [
        (m.queryIdx, m.trainIdx)
        for m, n in matcher.knnMatch(desc, ref.descriptors, k=2)
        if m.distance < 0.75 * n.distance
    ]
    if len(pairs) < 20:
        return None
    qi, ri = np.asarray(sorted(pairs)).T
    keep = np.abs(xyz[qi, 2] - ref.xyz[ri, 2]) < 0.017
    if keep.sum() < 20:
        return None
    ri = ri[keep]
    a, b = xyz[qi[keep], :2], ref.xyz[ri, :2]
    affine, good = cv2.estimateAffinePartial2D(a, b, ransacReprojThreshold=0.013)
    if affine is None or abs(np.linalg.norm(affine[0, :2]) - 1) >= 0.025:
        return None
    # The similarity fit seeds inliers only. The robot has no scale degree of freedom.
    inliers = good.ravel().astype(bool)
    for _ in range(3):
        if inliers.sum() < 3:
            return None
        ac, bc = a[inliers].mean(0), b[inliers].mean(0)
        h = (a[inliers] - ac).T @ (b[inliers] - bc)
        angle = math.atan2(h[0, 1] - h[1, 0], np.trace(h))
        rot = _rotation(angle)
        shift = bc - rot @ ac
        residual = np.linalg.norm(a @ rot.T + shift - b, axis=1)
        inliers = residual < 0.012
    count = len(np.unique(ri[inliers]))
    if count < 20 or np.linalg.norm(np.ptp(a[inliers], axis=0)) < 0.43:
        return None
    fit = float(np.median(residual[inliers]) * 1000)
    if fit > 5.0:
        return None
    return _Match((float(shift[0]), float(shift[1]), angle), ref.origin, count, fit)


def _survey_match(query, ref, matcher):
    """Require both feature directions to place the same chassis origin on the map."""
    direct = _align(query, ref, matcher)
    if direct is None:
        return None
    reverse = _align((ref.xyz, ref.descriptors), _Reference((0.0, 0.0), *query), matcher)
    if reverse is None:
        return None
    # Invert in SE(2) before comparison. The map origin may be far from either camera.
    yaw = -reverse.pose[2]
    inverse_xy = -_rotation(yaw) @ reverse.pose[:2]
    delta = math.remainder(yaw - direct.pose[2], math.tau)
    if math.dist(direct.pose[:2], inverse_xy) > CYCLE_XY_M or abs(delta) > CYCLE_YAW_RAD:
        return None
    x, y = (inverse_xy + direct.pose[:2]) / 2
    pose = float(x), float(y), math.remainder(direct.pose[2] + delta / 2, math.tau)
    return _Match(pose, direct.origin, direct.distinct, direct.residual_mm)


def _surface_step(image, points, pose):
    """Point-to-plane SE(2) update from the feature pass and the current depth image only."""
    camera = _transform(pose) @ image.base
    local = (points - camera[:3, 3]) @ camera[:3, :3]
    visible = (local[:, 2] > 0.12) & (local[:, 2] < 3.90) & (points[:, 2] > 0.05)
    local, points = local[visible], points[visible]
    fx, fy = image.k.diagonal()[:2]
    cx, cy = image.k[:2, 2]
    height, width = image.z.shape
    x, y = np.floor(local[:, :2] / local[:, 2:] * (fx, fy) + (cx, cy)).astype(int).T
    inside = (x >= 2) & (x < width - 2) & (y >= 2) & (y < height - 2)
    x, y = x[inside], y[inside]
    z = image.z
    # Ignore occlusions, silhouettes, NaNs and the masked robot. Use a centred depth derivative.
    patch = np.column_stack([z[y, x - 2], z[y, x + 2], z[y - 2, x], z[y + 2, x], z[y, x]])
    valid = (abs(patch[:, 4] - local[inside, 2]) < 0.04) & (np.ptp(patch, axis=1) < 0.025)
    if valid.sum() < 50:
        return None
    left, right, up, down, depth = patch[valid].T
    u, v = x[valid] + 0.5 - cx, y[valid] + 0.5 - cy
    du, dv = (right - left) / 4, (down - up) / 4
    normal = np.column_stack([-fx * du, -fy * dv, depth + u * du + v * dv]) @ camera[:3, :3].T
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    observed = np.column_stack([u * depth / fx, v * depth / fy, depth]) @ camera[:3, :3].T + camera[:3, 3]
    # Yaw rotates about the chassis origin. A flat wall alone cannot constrain all three axes.
    arm = observed[:, :2] - pose[:2]
    jacobian = np.column_stack([normal[:, :2], normal[:, 1] * arm[:, 0] - normal[:, 0] * arm[:, 1]])
    error = np.einsum("ij,ij->i", normal, points[inside][valid] - observed)
    weighted = jacobian.T * (1 / (1 + (error / 0.005) ** 2))
    hessian = weighted @ jacobian
    eigen = np.linalg.eigvalsh(hessian)
    if eigen[0] < max(1.0, 0.002 * eigen[-1]):
        return None
    return np.linalg.solve(hessian, weighted @ error)


def _surface_pose(image, points, initial):
    """Refine each hypothesis locally. A weak surface cannot discard a competing location."""
    pose = np.asarray(initial)
    for _ in range(5):
        step = _surface_step(image, points, pose)
        if step is None:
            break
        # A full step may overshoot a nearby surface. Shorten it without
        # recentering the trust region or removing a competing observation.
        for _ in range(4):
            if _same_location(pose + step, initial):
                break
            step *= 0.5
        else:
            break
        pose = pose + step
        if abs(step).max() < 0.00005:
            break
    return float(pose[0]), float(pose[1]), math.remainder(pose[2], math.tau)


def _project(a, b, pose_a, pose_b):
    transform = np.linalg.solve(pose_b @ b.base, pose_a @ a.base)
    points = a.xyz @ transform[:3, :3].T + transform[:3, 3]
    height = a.xyz @ a.base[2, :3] + a.base[2, 3]
    # Ground agreement cannot disambiguate aisles. A nearer observed surface can occlude the prediction.
    q = points[(height > 0.05) & (points[:, 2] > 0.12) & (points[:, 2] < 3.90)]
    u, v = np.floor(q[:, :2] / q[:, 2:] * b.k.diagonal()[:2] + b.k[:2, 2]).astype(int).T
    inside = (u >= 0) & (u < b.z.shape[1]) & (v >= 0) & (v < b.z.shape[0])
    dz = q[inside, 2] - b.z[v[inside], u[inside]]
    return int(np.sum(abs(dz) <= 0.035)), int(np.sum(dz < -0.035))


@dataclass(frozen=True)
class RelativeMotion:
    """Planar displacement in the earlier chassis frame, without a commanded or wheel prior."""

    pose: Pose | None
    reason: str | None
    distinct: int = 0
    residual_mm: float | None = None
    coherent: int = 0
    conflicts: int = 0
    segments: int = 1


def _depth_consistent(seen, conflicts):
    return conflicts <= 0.05 * (seen + conflicts)


def _verify_displacement(a, b, links):
    # Compose in the earlier body frame. Reverse matches are estimated independently.
    pose, inverse = np.eye(4), np.eye(4)
    for forward, reverse in links:
        pose = pose @ _transform(forward.pose)
        inverse = _transform(reverse.pose) @ inverse
    # A yaw mismatch can close at one camera yet displace the other.
    start, end = pose @ inverse, inverse @ pose
    if (
        np.linalg.norm(start[:2, 3]) > CYCLE_XY_M
        or np.linalg.norm(end[:2, 3]) > CYCLE_XY_M
        or abs(math.atan2(start[1, 0], start[0, 0])) > CYCLE_YAW_RAD
    ):
        return RelativeMotion(None, "cycle_mismatch", segments=len(links))
    seen_a, bad_a = _project(a, b, np.eye(4), pose)
    seen_b, bad_b = _project(b, a, pose, np.eye(4))
    good, bad = seen_a + seen_b, bad_a + bad_b
    reason = None
    # Strong contradictions are evidence even when too few surfaces agree.
    # Sparse or occluded views alone are inconclusive.
    if min(seen_a + bad_a, seen_b + bad_b) >= 150 and not (
        _depth_consistent(seen_a, bad_a) and _depth_consistent(seen_b, bad_b)
    ):
        reason = "disputed_depth"
    elif min(seen_a, seen_b) < 150:
        reason = "insufficient_coverage"
    delta = (float(pose[0, 3]), float(pose[1, 3]), math.atan2(pose[1, 0], pose[0, 0]))
    return RelativeMotion(
        delta if reason is None else None,
        reason,
        min(m.distinct for link in links for m in link),
        max(m.residual_mm for link in links for m in link),
        good,
        bad,
        len(links),
    )


def relative_motion(
    before: Exposure | None,
    after: Exposure | None,
    *,
    intermediate: tuple[Exposure | None, ...] = (),
) -> RelativeMotion:
    """Only bridge missing feature matches. Never override a failed depth or cycle check."""
    if before is None or after is None:
        return RelativeMotion(None, "missing_rgbd")
    a, b = before.image(), after.image()
    if a.z.shape != b.z.shape or not np.array_equal(a.k, b.k):
        return RelativeMotion(None, "camera_change")
    detector = cv2.SIFT_create(nfeatures=FEATURE_BUDGET)
    matcher = cv2.BFMatcher(cv2.NORM_L2)

    def match(src, dst):
        forward = _align(dst, _Reference((0.0, 0.0), *src), matcher)
        reverse = _align(src, _Reference((0.0, 0.0), *dst), matcher)
        return (forward, reverse) if forward and reverse else None

    start, end = a.features(before.rgb, detector), b.features(after.rgb, detector)
    if min(len(start[0]), len(end[0])) < 20:
        return RelativeMotion(None, "too_few_features")
    if direct := match(start, end):
        return _verify_displacement(a, b, [direct])
    if not intermediate:
        return RelativeMotion(None, "no_bidirectional_match")
    links = []
    first, src = a, start
    for sample in (*intermediate, after):
        if sample is None:
            return RelativeMotion(None, "missing_rgbd")
        if sample is after:
            last, dst = b, end
        else:
            last = sample.image()
            if last.z.shape != a.z.shape or not np.array_equal(last.k, a.k):
                return RelativeMotion(None, "camera_change")
            dst = last.features(sample.rgb, detector)
            if len(dst[0]) < 20:
                return RelativeMotion(None, "too_few_features")
        link = match(src, dst)
        if link is None:
            return RelativeMotion(None, "no_bidirectional_match")
        verified = _verify_displacement(first, last, [link])
        if verified.pose is None:
            return verified
        links.append(link)
        first, src = last, dst
    return _verify_displacement(a, b, links)


def _nearest(query, pose, witnesses):
    def proximity(view):
        p, ref = view
        return _angle(pose, p) + 0.4 * math.dist(pose[:2], p[:2]) + 0.65 * abs(query.base[2, 3] - ref.base[2, 3])

    return sorted(witnesses, key=proximity)[:8]


def _depth_check(query, pose, witnesses):
    source = _transform(pose)
    counts = []
    for p, ref in _nearest(query, pose, witnesses):
        target = _transform(p)
        a, b = _project(query, ref, source, target)
        c, d = _project(ref, query, target, source)
        counts.append((p, a, b, c, d))
    return _classify(counts)


def _classify(counts):
    agreeing, disputed, contradicting = [], [], []
    for p, a, b, c, d in counts:
        n = a + b + c + d
        if n >= 300:
            if _depth_consistent(a + c, b + d):
                # A well-covered forward view cannot supply missing reverse evidence.
                if min(a, c) >= 150 and _depth_consistent(a, b) and _depth_consistent(c, d):
                    agreeing.append(p)
            else:
                # One-sided conflicts can be new occluders. They withhold support but cannot
                # eliminate a competing location just because the occluder is out of view there.
                disputed.append(p)
                if min(b, d) > 0.05 * n:
                    contradicting.append(p)
    if _has_baseline(_baseline(contradicting)):
        return "contradicted"
    if _has_baseline(_baseline(disputed)):
        return "insufficient"
    return "supported" if _has_baseline(_baseline(agreeing)) else "insufficient"


@dataclass(frozen=True)
class Fix:
    pose: Pose | None
    reason: str | None
    features: int
    candidates: int
    supported: int
    baseline_m: float
    distinct: int | None
    residual_mm: float | None


class Survey:
    """Independent feature and depth passes in the same StaticMap coordinates."""

    def __init__(self, grid: StaticMap, *, shelves=()):
        self.grid = grid
        self.shelves = tuple(shelves)
        self.references = []
        self.witnesses = []
        self.feature_runs = set()
        self.depth_runs = set()
        self._detector = cv2.SIFT_create(nfeatures=FEATURE_BUDGET)
        self._matcher = cv2.BFMatcher(cv2.NORM_L2)

    def _check(self, image):
        if self.witnesses:
            reference = self.witnesses[0][1]
            if image.z.shape != reference.z.shape or not np.array_equal(image.k, reference.k):
                raise ValueError("Camera and survey calibration differ")
            # HEI's front camera moves vertically with the lift. The optical mount is fixed.
            if not np.allclose(image.base[:2], reference.base[:2], rtol=0, atol=1e-5):
                raise ValueError("Unexpected HEI camera mount")

    def _check_runs(self):
        if (
            not self.feature_runs
            or not self.depth_runs
            or self.feature_runs & self.depth_runs
            or any(not isinstance(s, str) or not s.strip() for s in self.feature_runs | self.depth_runs)
        ):
            raise ValueError("Expected independent feature and depth passes")

    @classmethod
    def build(cls, grid, feature_views, depth_views, *, shelves=()):
        """Bind measured decks and two independent RGB-D passes to the same surveyed grid."""
        survey = cls(grid, shelves=shelves)
        depth_frames = set()
        for views, feature in ((depth_views, False), (feature_views, True)):
            runs = survey.feature_runs if feature else survey.depth_runs
            for run, pose, exposure in views:
                runs.add(run)
                if len(pose) != 3 or not all(map(math.isfinite, pose)):
                    raise ValueError("Invalid survey pose")
                image = exposure.image()
                survey._check(image)
                # Detect resubmitted packets even when a copied file has another run name.
                frame = blake2b(np.ascontiguousarray(exposure.rgb), digest_size=16)
                frame.update(np.ascontiguousarray(exposure.depth_m))
                if feature:
                    if frame.digest() in depth_frames:
                        raise ValueError("Expected independent exposures for feature and depth passes")
                    xyz, desc = image.features(exposure.rgb, survey._detector)
                    if len(xyz) >= 20:
                        xyz[:, :2] = xyz[:, :2] @ _rotation(pose[2]).T + pose[:2]
                        survey.references.append(_Reference(tuple(pose[:2]), xyz, desc))
                else:
                    depth_frames.add(frame.digest())
                    survey.witnesses.append((tuple(pose), image))
        if not survey.references or not survey.witnesses:
            raise ValueError("Missing feature or independent depth survey")
        survey._check_runs()
        return survey

    def _map_info(self):
        return self.grid.summary() | {"ros_indices": self.grid._ros_resolution is not None}

    def save(self, path):
        """Write the measured survey with the exact grid that defines its coordinates."""
        with Path(path).open("xb") as stream:
            np.savez_compressed(
                stream,
                map_info=json.dumps(self._map_info()),
                shelves=json.dumps([asdict(s) for s in self.shelves], allow_nan=False),
                feature_runs=sorted(self.feature_runs),
                depth_runs=sorted(self.depth_runs),
                floor=np.frombuffer(self.grid.pixels(), np.uint8),
                origins=[r.origin for r in self.references],
                lengths=[len(r.xyz) for r in self.references],
                points=np.vstack([r.xyz for r in self.references]),
                descriptors=np.vstack([r.descriptors for r in self.references]).astype(np.uint8),
                K=self.witnesses[0][1].k,
                bases=np.stack([v.base for _, v in self.witnesses]),
                depths=np.stack([v.z for _, v in self.witnesses]),
                poses=[p for p, _ in self.witnesses],
            )

    @classmethod
    def load(cls, path, grid):
        with np.load(path, allow_pickle=False) as file:
            required = {
                "map_info",
                "shelves",
                "feature_runs",
                "depth_runs",
                "floor",
                "origins",
                "lengths",
                "points",
                "descriptors",
                "K",
                "bases",
                "depths",
                "poses",
            }
            if set(file.files) != required:
                raise ValueError("Incomplete RGB-D survey")
            decks = json.loads(str(file["shelves"]))
            if not isinstance(decks, list) or not all(isinstance(d, dict) for d in decks):
                raise ValueError("Malformed survey shelves")
            survey = cls(grid, shelves=[Shelf(**d) for d in decks])
            feature_runs, depth_runs = file["feature_runs"], file["depth_runs"]
            if any(runs.ndim != 1 or runs.dtype.kind != "U" for runs in (feature_runs, depth_runs)):
                raise ValueError("Malformed survey passes")
            survey.feature_runs = set(feature_runs.tolist())
            survey.depth_runs = set(depth_runs.tolist())
            survey._check_runs()
            if json.loads(str(file["map_info"])) != survey._map_info() or not np.array_equal(
                file["floor"], np.frombuffer(grid.pixels(), np.uint8)
            ):
                raise ValueError("Survey map differs from the supplied map")
            origins, lengths, xyz, desc = (file[k] for k in ("origins", "lengths", "points", "descriptors"))
            k, bases, depths, poses = (file[k] for k in ("K", "bases", "depths", "poses"))
        if (
            lengths.ndim != 1
            or lengths.dtype.kind not in "iu"
            or not lengths.size
            or np.any(lengths < 20)
            or origins.shape != (lengths.size, 2)
            or xyz.shape != (sum(map(int, lengths)), 3)
            or desc.shape != (len(xyz), 128)
            or desc.dtype != np.uint8
            or not np.isfinite(xyz).all()
            or not np.isfinite(origins).all()
        ):
            raise ValueError("Invalid feature references")
        if (
            depths.ndim != 3
            or not depths.size
            or depths.dtype.kind != "f"
            or poses.shape != (len(depths), 3)
            or not np.isfinite(poses).all()
            or bases.shape != (len(depths), 4, 4)
        ):
            raise ValueError("Invalid depth references")
        # Reuse the sensor's rectified intrinsics checks, without any world extrinsics.
        Frame(np.empty((*depths.shape[1:], 3), np.uint8), 0, depths[0], k, source="rgbd")
        for pose, base, z in zip(poses, bases, depths, strict=True):
            if np.any((z <= 0.12) | (z >= 3.90)):
                raise ValueError("Invalid depth range in survey")
            image = _Image(k, _pose(base), z)
            survey._check(image)
            survey.witnesses.append((tuple(pose), image))
        start = 0
        for origin, count in zip(origins, lengths, strict=True):
            end = start + int(count)
            survey.references.append(_Reference(tuple(origin), xyz[start:end], desc[start:end].astype(np.float32)))
            start = end
        return survey

    def locate(self, exposure: Exposure) -> Fix:
        image = exposure.image()
        self._check(image)
        query = image.features(exposure.rgb, self._detector)
        candidates = []
        surfaces = []
        if len(query[0]) >= 20:
            for ref in self.references:
                match = _survey_match(query, ref, self._matcher)
                if match:
                    candidates.append(match)
                    surfaces.append(ref.xyz)
        if surfaces:
            # A single view may see just one plane. Share measured geometry from
            # matching views, retaining each pose and the independent depth pass.
            xyz = np.concatenate(surfaces)
            cells = np.floor(xyz / 0.02).astype(np.int32)
            _, keep = np.unique(cells, axis=0, return_index=True)
            surface = xyz[keep]
            candidates = [replace(m, pose=_surface_pose(image, surface, m.pose)) for m in candidates]
        evidence = (_depth_check(image, m.pose, self.witnesses) for m in candidates)
        return self._resolve(len(query[0]), candidates, evidence)

    def _resolve(self, features, candidates, evidence):
        ranked = sorted(zip(candidates, evidence, strict=True), key=lambda pair: -pair[0].distinct)
        views = [(m, check, self.grid.at(*m.pose[:2])) for m, check in ranked]
        views = [v for v in views if v[2] != "occupied"]
        support = [m for m, check, cell in views if cell == "free" and check == "supported"]
        baseline = _baseline([m.origin for m in support])
        reason = None
        if len(support) < 2:
            reason = "insufficient_views"
        elif not _has_baseline(baseline):
            reason = "reference_baseline"
        else:
            # Changed foregrounds can disagree in both depth directions. They must not
            # erase a rival with stronger features or its own spatially separated pair.
            eligible = [
                (m.pose, cell)
                for m, check, cell in views
                if check != "contradicted"
                or m.distinct >= support[0].distinct
                or any(
                    _has_baseline(math.dist(m.origin, n.origin)) and _same_location(m.pose, n.pose) for n, _, _ in views
                )
            ]
            if any(not _same_location(a, b) for (a, _), (b, _) in combinations(eligible, 2)):
                reason = "conflicting_views"
            elif eligible[0][1] != "free":
                reason = "unobserved_centre"
        best = None if reason else support[0]
        return Fix(
            best.pose if best else None,
            reason,
            features,
            len(candidates),
            len(support),
            baseline,
            best.distinct if best else None,
            best.residual_mm if best else None,
        )
