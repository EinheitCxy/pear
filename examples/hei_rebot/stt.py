"""Segment-wise transfer of HEI left finger-pad center trajectories in world coordinates."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

_FORMAT = dict(format="hei-stt-v1", frame="hei_left_pad_center_world", units="s,m,xyzw,opening_0_to_1")
_CHANNELS = ("times", "poses", "anchor", "gripper")


def _array(values, shape):
    a = np.asarray(values)
    if a.shape != shape or a.dtype.kind not in "fiu" or not np.isfinite(a).all():
        raise ValueError(f"Expected finite numeric data of shape {shape}")
    return a.astype(float)


def _poses(values, shape=(7,)):
    poses = _array(values, shape)
    if np.any(abs(np.linalg.norm(poses[..., 3:], axis=-1) - 1) > 1e-6):
        raise ValueError("Expected xyz and unit quaternion xyzw")
    return poses


@dataclass(frozen=True)
class Segment:
    """Relative seconds, xyz in metres + xyzw, reference frame, held gripper command."""

    times: np.ndarray
    poses: np.ndarray
    anchor: np.ndarray
    gripper: np.ndarray

    def __post_init__(self):
        n = np.size(self.times)
        times = _array(self.times, (n,))
        gripper = _array(self.gripper, (n,))
        if n < 2 or times[0] != 0 or np.any(np.diff(times) <= 0):
            raise ValueError("Expected increasing times starting at zero")
        if np.any((gripper < 0) | (gripper > 1)):
            raise ValueError("Expected gripper opening in [0, 1]")
        arrays = times, _poses(self.poses, (n, 7)), _poses(self.anchor), gripper
        for name, a in zip(_CHANNELS, arrays, strict=True):
            a.flags.writeable = False
            object.__setattr__(self, name, a)

    def adapt(self, *, live_anchor, start, offset_xyz, speed_scale, dt):
        """Join from the measured pose, then replay on a uniform physical clock including both endpoints."""
        live, start = _poses(live_anchor), _poses(start)
        offset = _array(offset_xyz, (3,))
        speed, step = _array(speed_scale, ()).item(), _array(dt, ()).item()
        if not 0.5 <= speed <= 1.2 or np.any(abs(offset) > 0.03) or step <= 0:
            raise ValueError("Segment adaptation outside speed, offset or time bounds")

        # Apply the correction in the live frame, before returning to world coordinates.
        frame = Rotation.from_quat(live[3:])
        delta = frame * Rotation.from_quat(self.anchor[3:]).inv()
        xyz = live[:3] + frame.apply(offset) + delta.apply(self.poses[:, :3] - self.anchor[:3])
        rot = delta * Rotation.from_quat(self.poses[:, 3:])
        distance = np.linalg.norm(xyz[0] - start[:3])
        angle = (rot[0] * Rotation.from_quat(start[3:]).inv()).magnitude()
        join_s = max(distance / 0.18, angle / 0.9) / min(1, speed)
        rate = step * speed
        if not np.isfinite(rate) or rate <= 0 or join_s / step + float(self.times[-1]) / rate > 24000 + 1e-9:
            raise ValueError("Invalid sampling period or segment exceeds resampling limit")
        join = int(np.ceil(join_s / step)) if max(distance, angle) > 1e-12 else 0

        # Quantize edges to the first eligible tick. Avoid an extra tick for roundoff at exact multiples.
        ticks = np.ceil(self.times / rate - 1e-10).astype(int)
        ticks[1:] = np.maximum(1, ticks[1:])
        edges = np.r_[0, np.flatnonzero(np.diff(self.gripper)) + 1]
        if np.any(np.diff(ticks[edges]) == 0):
            raise ValueError("Sampling would merge gripper events")
        if join + ticks[-1] > 24000:
            raise ValueError("Segment exceeds resampling limit")
        clock = np.arange(-join, ticks[-1] + 1)
        held = np.searchsorted(ticks[edges], clock, side="right") - 1
        grip = self.gripper[edges[held.clip(min=0)]]

        source = self.times
        if join:
            source = np.r_[-join * rate, source]
            xyz = np.vstack((start[:3], xyz))
            rot = Rotation.concatenate([Rotation.from_quat(start[3:]), rot])
        query = np.minimum(clock * rate, source[-1])
        query[-1] = source[-1]
        positions = np.column_stack([np.interp(query, source, axis) for axis in xyz.T])
        quats = Slerp(source, rot)(query).as_quat()
        quats[0] = start[3:]
        # Equivalent antipodal quaternions must not look like a discontinuity to downstream consumers.
        flips = np.sum(quats[1:] * quats[:-1], axis=1) < 0
        quats[1:] *= np.cumprod(np.where(flips, -1, 1))[:, None]
        positions[0] = start[:3]
        return Segment((clock + join) * step, np.column_stack((positions, quats)), live, grip)


def save_segments(path: Path, segments: dict[str, Segment]) -> None:
    """Export only robot reference channels. Never replace an existing recording."""
    rows = {}
    for name, segment in segments.items():
        if not isinstance(name, str) or not name.strip() or not isinstance(segment, Segment):
            raise ValueError("Expected named HEI segments")
        rows[name] = {key: getattr(segment, key).tolist() for key in _CHANNELS}
    if not rows:
        raise ValueError("Expected at least one segment")
    with Path(path).open("x", encoding="utf-8") as f:
        json.dump(dict(_FORMAT, segments=rows), f, allow_nan=False)


def load_segments(path: Path) -> dict[str, Segment]:
    record = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = record.pop("segments", None) if isinstance(record, dict) else None
    if record != _FORMAT or not isinstance(rows, dict) or not rows:
        raise ValueError("Expected HEI left pad trajectory in seconds, metres and xyzw")
    result = {}
    for name, row in rows.items():
        if not name.strip() or not isinstance(row, dict) or row.keys() != set(_CHANNELS):
            raise ValueError("Expected named robot reference channels")
        result[name] = Segment(**row)
    return result
