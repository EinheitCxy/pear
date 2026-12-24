"""In-memory HEI target stream. No device or transport access."""

from math import isfinite
from time import monotonic

from .channels import complete_action
from .driver import max_loop_freq_hz


class DryRun:
    """Single consumer. Times share one monotonic clock. Targets are not feedback."""

    def __init__(self, measured, *, session):
        if not isinstance(session, str) or not session:
            raise ValueError("Missing device session")
        self.session = session
        self.target = complete_action(measured, {})
        self.sequence = -1
        self.last_time = -float("inf")

    def tick(self, now, *, session=None, sequence=None, observed_at=None, expires_at=None, patch=None):
        if not isfinite(now) or now <= self.last_time:
            raise ValueError("Expected increasing control time")
        if patch is not None:
            if session != self.session:
                raise ValueError("Wrong session")
            if type(sequence) is not int or sequence <= self.sequence:
                raise ValueError("Duplicate or unordered sequence")
            if (
                not all(
                    isinstance(t, float | int) and not isinstance(t, bool) and isfinite(t)
                    for t in (observed_at, expires_at)
                )
                or not observed_at <= now < expires_at
            ):
                raise ValueError("Invalid or expired observation")
        elif any(v is not None for v in (session, sequence, observed_at, expires_at)):
            raise ValueError("Missing command patch")
        self.target = complete_action(self.target, {} if patch is None else patch)
        self.last_time = now
        if patch is not None:
            self.sequence = sequence
        return dict(
            time_s=now,
            session=self.session,
            sequence=sequence,
            requested=None if patch is None else dict(patch),
            target=self.target.copy(),
        )

    def run(self, pending, stopped, record):
        """Run in a dedicated thread. Accept one queued absolute update per tick."""
        from queue import Empty

        while not stopped.is_set():
            try:
                command = pending.get_nowait()
            except Empty:
                command = None
            now = monotonic()
            try:
                if command is None:
                    row = self.tick(now)
                elif not isinstance(command, dict) or set(command) != {
                    "session",
                    "sequence",
                    "observed_at",
                    "expires_at",
                    "patch",
                }:
                    raise ValueError("Malformed control update")
                else:
                    row = self.tick(now, **command)
            except ValueError as exc:
                row = self.tick(now)
                row.update(
                    rejected=str(exc), rejected_sequence=command.get("sequence") if isinstance(command, dict) else None
                )
            record(row)
            stopped.wait(max(0, now + 1 / max_loop_freq_hz - monotonic()))
