"""Isolated horizontal grasp sweep, initialized with open jaws around a standing bottle."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from ..robot import driver
from ..scenes.retail import build
from .contacts import ContactLog
from .probe import CartonProbe, contact_settings

HEIGHTS = {"neck": 0.196, "shoulder": 0.176, "middle": 0.122, "lower": 0.045}


def run(name, out):
    m = build("sparse", bench=True)
    contact_settings(m, 0.002, 10, False)
    s = CartonProbe("left", model=m)
    m, d = s.model, s.data
    (obj,) = [i for i, key in s.objects.items() if key.startswith("hei_object_stock_")]
    target = d.xpos[obj].copy()
    root = m.body("base_footprint")
    root.pos[:2] = target[:2] + [-0.23, 0.74]
    root.quat[:] = [2**-0.5, 0, 0, -(2**-0.5)]
    s.height_mm = -480
    s.goals["left"] = np.array([0.0, -2.5, -1.5, 0.53, 0.0, 0.0])
    s._apply_pose()
    rot = Rotation.from_euler("x", 90, degrees=True)
    q = s.ik("left", [*target[:1], target[1] + 0.034, 0.4 + HEIGHTS[name]], rot)
    if np.any(q < driver.left_arm_min_rad[:6]) or np.any(q > driver.left_arm_max_rad[:6]):
        raise ValueError("Outside HEI limits")
    s.goals["left"] = q
    s.previous_q["left"] = q.copy()
    s.opening["left"] = 1.0
    for joint, sign in zip(s.fingers["left"], [1, -1], strict=True):
        d.joint(joint).qpos[0] = sign * 0.036
    s._apply_pose()
    s.dynamic = True
    s.log = ContactLog(s.pads["left"], obj)
    peak = 0.0

    def step(phase):
        nonlocal peak
        s.log.phase = phase
        s._step()
        peak = max(peak, d.xpos[obj, 2] - target[2])
        for c in d.contact:
            if any(g in s.pads["left"] for g in c.geom):
                if obj not in m.geom_bodyid[c.geom] or phase == "settle":
                    raise ValueError("Invalid bench clearance")

    for _ in range(150):
        step("settle")
    s.opening["left"] = 0
    for _ in range(475):
        step("close")
    for height, _ in driver.lift_path(-480, -250, m.opt.timestep):
        s.height_mm = height
        step("lift")
    for _ in range(250):
        step("hold")
    lift = float(d.xpos[obj, 2] - target[2])
    pads = {g for c in d.contact if obj in m.geom_bodyid[c.geom] for g in c.geom if g in s.pads["left"]}
    report = dict(
        **s.log.summary(),
        height=HEIGHTS[name],
        max_lift_m=peak,
        lift_m=lift,
        success=lift >= 0.20 and len(pads) == 2,
        contacts=len(pads),
    )
    out.mkdir(parents=True, exist_ok=True)
    s.log.save(out)
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print(name, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    for name in HEIGHTS:
        run(name, args.out / name)
