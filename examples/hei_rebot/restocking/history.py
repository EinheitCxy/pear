"""Read measured robot motion from one archived HEI run."""

import json
import math
import re
from pathlib import Path

import numpy as np

_CHANNELS = "seconds,x,y,yaw,lift,q1,q2,q3,q4,q5,q6,opening".split(",")
_STRIDE = 10  # CartonPhysics._step records after every tenth integration.
_MOTION_CHANNELS = {
    "move_base": slice(1, 4),
    "set_lift": slice(4, 5),
    "move_arm": slice(5, 11),
    "set_gripper": slice(11, 12),
}


def _read_sku(report, episode_path):
    sources = [report, report.get("episode", {})]
    if episode_path.exists():
        sources.append(json.loads(episode_path.read_text()))
    if not all(isinstance(record, dict) for record in sources):
        raise ValueError("Invalid episode metadata")
    objects = {record["object"] for record in sources if "object" in record}
    skus = {record["sku"] for record in sources if "sku" in record}
    if len(objects) > 1:
        raise ValueError("Conflicting source bottles")
    if objects:
        # Earlier runs only identify the chosen bottle by its MuJoCo body name.
        match = re.fullmatch(r"hei_object_stock_(.+)_\d+", objects.pop())
        if not match:
            raise ValueError("Invalid stock body name")
        skus.add(match[1])
    if len(skus) != 1:
        raise ValueError("Missing or conflicting SKU")
    return skus.pop()


def _read_trace(path, steps, elapsed):
    with path.open() as stream:
        header = stream.readline().removeprefix("# ").strip().split(",")
        if header[: len(_CHANNELS)] != _CHANNELS:
            raise ValueError(f"Invalid robot channels in {path}")
        rows = [line.split(",", len(_CHANNELS))[: len(_CHANNELS)] for line in stream]
    trace = np.asarray(rows, dtype=float)
    if len(rows) != steps // _STRIDE or not np.isfinite(trace).all():
        raise ValueError(f"Incomplete or invalid samples in {path}")
    if rows:
        times = np.arange(1, len(rows) + 1) * _STRIDE * (elapsed / steps)
        if trace.shape[1] != len(_CHANNELS) or not np.allclose(trace[:, 0], times, rtol=0, atol=1e-6):
            raise ValueError(f"Invalid samples or timing in {path}")
    return trace


def _read_receipts(path, steps):
    events = json.loads(path.read_text())
    if not isinstance(events, list):
        raise ValueError("Expected a list of motion receipts")
    receipts = []
    seen = set()
    previous_end = 0
    for event in events:
        start, end = event["start"], event["end"]
        receipt, stage, arm = event["receipt_id"], event["stage"], event["arm"]
        if (
            not all(type(n) is int for n in (start, end, receipt, event["executed_steps"]))
            or receipt <= 0
            or receipt in seen
            or not previous_end <= start <= end <= steps
            or end - start != event["executed_steps"]
            or not isinstance(stage, str)
            or arm not in (None, "left", "right")
            or (arm is None and stage in ("move_arm", "set_gripper"))
        ):
            raise ValueError(f"Invalid motion receipt in {path}")
        previous_end = end
        seen.add(receipt)
        if end > start:
            receipts.append((stage, arm, receipt, start, end))
    return receipts


class TrajectoryHistory:
    def __init__(self, folder: Path):
        folder = folder.resolve()
        self.run = "/".join(folder.parts[-2:])
        report = json.loads((folder / "report.json").read_text())
        try:
            steps, elapsed = report["steps"], report["elapsed_s"]
            self.success = report["success"]
            self.sku = _read_sku(report, folder / "episode.json")
            if not isinstance(self.sku, str) or not self.sku or not isinstance(self.success, bool):
                raise ValueError("Invalid SKU or episode result")
            if (
                type(steps) is not int
                or steps < 0
                or not math.isfinite(elapsed)
                or (elapsed <= 0 if steps else elapsed != 0)
            ):
                raise ValueError("Invalid run duration")
            self._receipts = _read_receipts(folder / "events.json", steps)
        except (KeyError, TypeError, AttributeError) as exc:
            raise ValueError(f"Invalid report or motion receipts in {folder}") from exc
        self.trace = _read_trace(folder / "trace.csv", steps, elapsed)

    def recall(self, sku: str, segment: str, arm: str | None = None) -> dict | None:
        """Select post-step samples in (start, end] from the latest executed receipt."""
        if sku != self.sku or arm not in (None, "left"):
            return None
        for stage, side, receipt, start, end in reversed(self._receipts):
            if stage != segment or (arm and side and arm != side):
                continue
            if side == "right":
                return None
            first, stop = start // _STRIDE, end // _STRIDE
            rows = self.trace[first:stop]
            if len(rows) < 2:
                return None
            # Named phases may span multiple joints. A single-device receipt
            # needs evidence from that device, even when the chassis drifts.
            motion = rows[:, _MOTION_CHANNELS.get(stage, slice(1, None))]
            change = np.max(np.abs(motion - motion[0]), axis=1)
            indices = np.linspace(0, len(rows) - 1, min(5, len(rows)), dtype=int)
            if change.max() <= 1e-8:
                return None
            if change[indices].max() <= 1e-8:
                # An excursion and return can fall between uniform samples.
                peak = change.argmax()
                indices[1 + np.abs(indices[1:-1] - peak).argmin()] = peak
            frames = []
            for i in indices + first:
                row = self.trace[i]
                frames.append(
                    dict(
                        row=int(i),
                        time_s=float(row[0]),
                        base_delta_m_rad=(row[1:4] - rows[0, 1:4]).tolist(),
                        lift_m=float(row[4]),
                        q_rad=row[5:11].tolist(),
                        opening_m=float(row[11]),
                    )
                )
            return dict(
                source="mujoco",
                run=self.run,
                sku=sku,
                segment=segment,
                arm="left",
                episode_success=self.success,
                receipt_id=receipt,
                start_step=start,
                end_step=end,
                sample_rows=[first, stop - 1],
                keyframes=frames,
            )
        return None
