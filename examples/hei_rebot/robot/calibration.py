"""Fit zeroed DM4310 bench readings to a symmetric, piecewise linear transfer."""

import argparse
import json
from pathlib import Path

import numpy as np


def knots(rows, imax_a, radius_m):
    """Average repeated currents and reject ambiguous or nonphysical transfers."""
    readings = np.asarray(rows)
    if (
        readings.ndim != 2
        or readings.shape[1] != 3
        or readings.dtype.kind not in "iuf"
        or not np.isfinite(readings).all()
        or np.any(readings <= 0)
    ):
        raise ValueError("Expected positive finite [phase A, output Nm, one pad N] readings")
    amps, torque, pad = readings.astype(float).T
    current, index, counts = np.unique(amps, return_inverse=True, return_counts=True)
    if len(current) < 3 or current[-1] > imax_a:
        raise ValueError("Need three distinct positive currents within driver Imax")
    if np.any(2 * radius_m * pad > torque * (1 + 1e-12)):
        raise ValueError("Pad force exceeds available torque for two racks")
    torque = np.bincount(index, weights=torque) / counts
    pad = np.bincount(index, weights=pad) / counts
    if np.any(np.diff(torque) <= 0) or np.any(np.diff(pad) < 0):
        raise ValueError("Expected increasing torque and nondecreasing pad force with current")
    return tuple(zip(current.tolist(), torque.tolist(), pad.tolist(), strict=True))


def fit(imax_a, rows, **settings):
    from .gripper import Drive

    if {"kt_output_nm_a", "rack_efficiency"} & settings.keys():
        raise ValueError("Measured rows replace linear Kt and rack efficiency")
    drive = Drive(imax_a=imax_a, rows=rows, **settings)
    amps, torque, pad = np.asarray(rows, dtype=float).T
    return drive, dict(
        rows=len(amps),
        distinct_currents=len(drive.rows),
        torque_rmse_nm=float(np.sqrt(np.mean((torque - drive.torque(amps)) ** 2))),
        pad_rmse_n=float(np.sqrt(np.mean((pad - drive.pad_force(amps)) ** 2))),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("readings", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    drive, residual = fit(**json.loads(args.readings.read_text()))
    args.out.write_text(json.dumps(drive.config(), indent=2) + "\n")
    print(json.dumps(dict(drive=drive.describe(), in_sample=residual)))
