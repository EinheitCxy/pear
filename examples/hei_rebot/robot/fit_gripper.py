"""Estimate the quasi-static closing transfer from independent, zeroed bench sensors."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .gripper import RADIUS, Drive


def fit(imax_a, rows):
    measured = np.asarray(rows, dtype=float)
    if (
        measured.ndim != 2
        or measured.shape[1] != 3
        or len(measured) < 3
        or not np.isfinite(measured).all()
        or np.any(measured <= 0)
    ):
        raise ValueError("Need at least three positive [phase A, output Nm, one pad N] measurements")
    amps, torque, pad = measured.T
    if np.any(amps > imax_a) or np.unique(amps).size < 3:
        raise ValueError("Need three different phase currents within the driver limit")
    kt = float(amps @ torque / (amps @ amps))
    eta = float(2 * RADIUS * (torque @ pad) / (torque @ torque))
    drive = Drive(imax_a=imax_a, kt_output_nm_a=kt, rack_efficiency=eta)
    return drive, dict(
        rows=len(amps),
        torque_rmse_nm=float(np.sqrt(np.mean((torque - amps * kt) ** 2))),
        pad_rmse_n=float(np.sqrt(np.mean((pad - drive.pad_force(amps)) ** 2))),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("readings", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    drive, residual = fit(**json.loads(args.readings.read_text()))
    args.out.write_text(json.dumps(asdict(drive), indent=2) + "\n")
    print(json.dumps(dict(drive=drive.describe(), in_sample=residual)))
