"""Fit offline arm tracking from regularly sampled, synchronized HEI joint logs."""

import argparse
import json
from pathlib import Path

import numpy as np


def resample(rows, dt):
    """Explicit jitter correction. Hold applied commands, interpolate measured positions."""
    t = np.array([row["time_s"] for row in rows], float)
    if not np.isfinite(dt) or dt <= 0 or len(t) < 2 or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError("Expected positive dt and increasing time_s")
    if np.max(np.diff(t)) > 2 * dt:
        raise ValueError("Trace gap exceeds two sample periods")
    if any(row["names"] != rows[0]["names"] for row in rows):
        raise ValueError("Inconsistent channel order")
    signals = np.array([[row["target"], row["measured"]] for row in rows], float)
    if signals.shape != (len(rows), 2, len(rows[0]["names"])) or not np.isfinite(signals).all():
        raise ValueError("Invalid trace")
    times = t[0] + np.arange(int((t[-1] - t[0]) / dt) + 1) * dt
    previous = np.searchsorted(t, times, side="right") - 1
    measured = np.column_stack([np.interp(times, t, y) for y in signals[:, 1, :].T])
    return [
        dict(names=rows[0]["names"], time_s=float(time), target=rows[i]["target"], measured=q.tolist())
        for time, i, q in zip(times, previous, measured, strict=True)
    ]


def fit_joint(command, measured, dt, max_lag):
    """Fit q[k+1] = q[k] + alpha * (command[k-lag] - q[k])."""
    n = len(command)
    split = int(0.7 * n)
    if max_lag < 0 or split <= max_lag + 2 or n - split < 3:
        raise ValueError("Insufficient samples for lag search and holdout")
    if np.ptp(command[:split]) < 1e-6 or np.ptp(command[split:]) < 1e-6 or np.ptp(measured[:split]) < 1e-6:
        raise ValueError("Require movement during fitting and validation")
    delta = np.diff(measured[max_lag:split])
    best = None
    for lag in range(max_lag + 1):
        gap = command[max_lag - lag : split - 1 - lag] - measured[max_lag : split - 1]
        if gap @ gap < 1e-12:
            continue
        alpha = float(np.clip((gap @ delta) / (gap @ gap), 0, 1))
        score = np.mean((delta - alpha * gap) ** 2)
        if alpha > 0 and (best is None or score < best[0]):
            best = score, lag, alpha
    if best is None:
        raise ValueError("No positive tracking response found")
    _, lag, alpha = best
    predicted = measured[split - 1]
    errors = []
    for k in range(split, n):
        predicted += alpha * (command[k - 1 - lag] - predicted)
        errors.append(predicted - measured[k])
    baseline = np.sqrt(np.mean((command[split:] - measured[split:]) ** 2))
    return dict(
        delay_s=lag * dt,
        alpha=alpha,
        dt_s=dt,
        holdout_rmse_rad=float(np.sqrt(np.mean(np.square(errors)))),
        direct_rmse_rad=float(baseline),
    )


def fit(rows, max_lag):
    from hei_robot_mujoco_zmq_protocol import STATE_NAMES

    names = rows[0]["names"]
    if tuple(names) != tuple(STATE_NAMES) or any(row["names"] != names for row in rows):
        raise ValueError("Expected stable HEI 18-channel order")
    t = np.array([row["time_s"] for row in rows], float)
    dt = np.diff(t)
    if not dt.size or not np.isfinite(t).all() or min(dt) <= 0 or not np.allclose(dt, dt[0], rtol=0.01, atol=0):
        raise ValueError("Require uniform increasing time_s within 1%")
    signals = np.array([[row["target"], row["measured"]] for row in rows], float)
    if signals.shape != (len(rows), 2, 18) or not np.isfinite(signals).all():
        raise ValueError("Invalid 18-channel trace")
    # Gripper command and feedback have different units. Exclude those and the mobile base/lift.
    result = {}
    for i in (*range(6), *range(7, 13)):
        try:
            result[names[i]] = fit_joint(*signals[:, :, i].T, float(dt[0]), max_lag)
        except ValueError as exc:
            result[names[i]] = dict(skipped=str(exc))
    if all("skipped" in value for value in result.values()):
        raise ValueError("No identifiable joint")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--max-lag", type=int, default=10)
    parser.add_argument("--resample-dt", type=float, help="Nominal recording period in seconds for jittered logs")
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.trace.read_text().splitlines()]
    if not rows:
        parser.error("empty trace")
    if args.resample_dt is not None:
        rows = resample(rows, args.resample_dt)
    print(json.dumps(fit(rows, args.max_lag), indent=2))
