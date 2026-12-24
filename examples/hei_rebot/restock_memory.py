"""Episode-local snapshot of bounded, independently retested HEI corrections."""

import fcntl
import json
from collections import defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile


def _parameters(speed, offset):
    if (
        type(speed) not in (float, int)
        or not 0.5 <= speed <= 1.2
        or not isinstance(offset, list)
        or len(offset) != 3
        or not all(type(x) in (float, int) and abs(x) <= 0.03 for x in offset)
    ):
        raise ValueError("Invalid restock speed or local offset")
    return dict(speed_scale=float(speed), offset_xyz=list(offset))


def _read(path):
    return path.read_bytes() if path is not None and path.exists() else None


def _publish(path, original, versions):
    path.parent.mkdir(parents=True, exist_ok=True)
    # A replace changes the file inode. Lock a stable sibling while checking the snapshot.
    with path.with_name(path.name + ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if _read(path) != original:
            raise RuntimeError("Restock memory changed during this episode")
        temp = NamedTemporaryFile(mode="w", dir=path.parent, delete=False)
        name = Path(temp.name)
        try:
            with temp:
                json.dump(versions, temp, allow_nan=False, indent=2)
                temp.write("\n")
            name.replace(path)
        finally:
            name.unlink(missing_ok=True)


def _verified(row):
    return row["status"] == "completed" and row["verified"] and row["executed_steps"] > 0


def _correction(before, after):
    return (
        before["status"] == "needs_recovery"
        and before["reason"]
        and not before["verified"]
        and before["executed_steps"] > 0
        and _verified(after)
        and not after["applied"]
        and before["receipt_id"] != after["receipt_id"]
        and (before["speed_scale"] != after["speed_scale"] or before["offset_xyz"] != after["offset_xyz"])
    )


class RestockMemory:
    """One instance per episode. Only the host records attempts and scores the outcome."""

    def __init__(self, path: Path | None, *, context: dict, initial: str, develop: bool = False):
        if develop and path is None:
            raise ValueError("Development requires a restock memory file")
        if not isinstance(context, dict) or not context or not isinstance(initial, str) or not initial:
            raise ValueError("Expected a task context and initial state identifier")
        self.path = path
        self.develop = develop
        self.initial = initial
        self._original = _read(path)
        self._versions = json.loads(self._original) if self._original is not None else []
        self._context = json.dumps(context, sort_keys=True, allow_nan=False)
        self._existing = defaultdict(dict)
        self._selected = {}
        self._attempts = []
        self._finished = False
        if not isinstance(self._versions, list):
            raise ValueError("Expected a list of restock versions")
        for row in self._versions:
            if json.dumps(row["context"], sort_keys=True, allow_nan=False) != self._context:
                continue
            self._existing[row["segment"]][row["state"]] = row
            if row["state"] == "active" or (develop and row["state"] == "trial" and row["initial"] != initial):
                params = _parameters(row["speed_scale"], row["offset_xyz"])
                self._selected[row["segment"]] = dict(source=row["state"], version=row["version"], **params)

    def parameters(self, segment: str) -> dict | None:
        """Numeric corrections for the explicit script experiment only."""
        hint = self._selected.get(segment)
        if hint is None:
            return None
        return dict(hint, offset_xyz=list(hint["offset_xyz"]))

    def record(self, segment: str, *, speed_scale: float, offset_xyz: list[float], receipt: dict):
        if self._finished:
            raise RuntimeError("Episode ended")
        params = _parameters(speed_scale, offset_xyz)
        hint = self.parameters(segment)
        steps = receipt["executed_steps"]
        if type(steps) is not int or steps < 0 or type(receipt["verified"]) is not bool:
            raise ValueError("Invalid executed steps or verification result")
        applied = (
            steps > 0
            and hint is not None
            and receipt.get("version", hint["version"]) == hint["version"]
            and all(hint[k] == v for k, v in params.items())
        )
        self._attempts.append(
            dict(
                segment=segment,
                source=hint["source"] if hint else None,
                version=hint["version"] if hint else None,
                applied=applied,
                **params,
                **{k: receipt[k] for k in ("receipt_id", "status", "reason", "verified", "executed_steps")},
            )
        )

    def finish(self, success: bool, *, publish=True) -> dict:
        if self._finished:
            raise RuntimeError("Episode ended")
        self._finished = True
        changes = []
        result = dict(initial=self.initial, attempts=self._attempts, changes=changes)
        if not self.develop or not publish:
            return result

        def transition(entry, state):
            entry["state"] = state
            changes.append(dict(version=entry["version"], state=state, segment=entry["segment"]))

        grouped = defaultdict(list)
        for row in self._attempts:
            grouped[row["segment"]].append(row)
        for segment, attempts in grouped.items():
            existing = self._existing[segment]
            used = [row for row in attempts if row["applied"]]
            if used:
                entry = existing[used[0]["source"]]
                if not success or not all(_verified(row) for row in used):
                    entry["failure"] = dict(initial=self.initial, attempts=used, success=success)
                    transition(entry, "disabled")
                elif entry["state"] == "trial":
                    if "active" in existing:
                        transition(existing["active"], "superseded")
                    entry["confirmation"] = dict(initial=self.initial, attempts=used)
                    transition(entry, "active")
            if success and len(attempts) >= 2 and _correction(*attempts[-2:]):
                if "trial" in existing and existing["trial"]["state"] == "trial":
                    transition(existing["trial"], "superseded")
                corrected = attempts[-1]
                entry = dict(
                    version=f"v{len(self._versions) + 1}",
                    context=json.loads(self._context),
                    initial=self.initial,
                    segment=segment,
                    speed_scale=corrected["speed_scale"],
                    offset_xyz=corrected["offset_xyz"],
                    correction=attempts[-2:],
                )
                self._versions.append(entry)
                transition(entry, "trial")
        if changes:
            _publish(self.path, self._original, self._versions)
        return result
