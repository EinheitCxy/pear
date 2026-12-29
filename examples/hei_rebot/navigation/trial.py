"""Independent planar bench for the native Nav2 graph. No shop, robot or policy required."""

import argparse
import json
from functools import partial
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from ..perception.spatial import Frame
from ..robot.channels import CHANNELS, world_velocity
from .control import host_action


def controlled_map(out, *, initial=(0, 0, 0), layout="open"):
    """A surveyed 6 x 5 m test pen, 5 cm/cell. Its plan is independent of the sensor."""
    grid = np.full((100, 120), 254, np.uint8)
    grid[[0, -1]] = grid[:, [0, -1]] = 0
    if layout == "detour":
        grid[42:58, 78:82] = 0
    elif layout in ("blocked", "unknown"):
        grid[:, 78:82] = 0 if layout == "blocked" else 128
    Image.fromarray(grid).save(out / "pen.pgm")
    cell = float(np.float32(0.05))
    (out / "pen.yaml").write_text(
        f"image: pen.pgm\nresolution: {cell}\norigin: [{-60 * cell}, {-50 * cell}, 0.0]\nnegate: 0\n"
        "occupied_thresh: 0.65\nfree_thresh: 0.25\nmode: trinary\n"
    )
    config = out / "pen.json"
    config.write_text(
        json.dumps(
            dict(
                name="test-pen",
                revision=layout + "-2",
                map="pen.yaml",
                initial=initial,
                shelves=[
                    dict(
                        name="east",
                        level="middle",
                        origin=[2.60, 0.5, 0.65],
                        yaw=-np.pi / 2,
                        width=1.0,
                        depth=0.30,
                        height=0.35,
                    )
                ],
            )
        )
    )
    return config


class Rig:
    """Nominal body command conversion plus a velocity-integrating test plant."""

    dt = 0.002
    radius_limit = 0.43
    local_outline = None  # The planar test rig has a circular body and no arms.

    def __init__(self):
        self.tick = 0
        self.pose = np.zeros(3)
        self.velocity = np.zeros(3)
        self.previous = dict.fromkeys(CHANNELS, 0.0)
        self.height = 1.0
        self.surface = "floor"

    def read(self):
        return self.pose.copy(), self.velocity.copy()

    def prepare(self, command):
        return partial(self.advance, command)

    def advance(self, command, steps):
        self.previous = host_action(self.previous, command)
        self.velocity[:] = command
        for _ in range(steps):
            self.pose += np.array(world_velocity(self.previous, yaw=self.pose[2])) * self.dt
        self.tick += steps

    def geometry(self, frame, robot, *, mask_stride=1):
        pose = np.eye(4)
        pose[:3, :3] = Rotation.from_euler("xyz", [-2.1, 0, -np.pi / 2]).as_matrix()
        pose[2, 3] = self.height
        return pose, [("base_footprint", "front_camera_optical_frame", pose)], None, self.radius_limit

    def capture(self):
        # Raycast the horizontal floor only. The obstacle in the detour case is L1.
        v, u = np.indices((240, 320))
        camera = self.geometry(None, None)[0]
        rays = np.stack([(u - 159.5) / 320, (v - 119.5) / 320, np.ones_like(v)])
        forward, left, up = (camera[:3, :3] @ rays.reshape(3, -1)).reshape(rays.shape)
        down = -up
        z = self.height / np.where(down > 0, down, np.nan)
        if self.surface == "box":
            face = 1.23 / forward
            hit = (np.abs(face * left) < 0.21) & (self.height + face * up < 0.34)
            z[hit] = np.minimum(face[hit], z[hit])
        elif self.surface == "occluded":
            z[:] = np.nan
        return Frame(
            np.zeros((*v.shape, 3), np.uint8), self.tick, z, [[320, 0, 160], [0, 320, 120], [0, 0, 1]], source="rgbd"
        )


def _probe(session, rig):
    """Hold still. Count actual lethal cells on the ROS local costmap at each height."""
    from .transport import Nav2

    session.transport = Nav2(session.grid, session.out)
    passed = True
    for rig.height in (0.62, 1.30):
        readings = []
        for rig.surface in ("floor", "box", "occluded", "floor"):
            for _ in range(18):
                msg = dict(
                    probe=True,
                    goal_id="depth",
                    pose=[0, 0, 0],
                    body=[0.0, 0.0, 0.0],
                    t=session.now,
                    **session._sense([0, 0, 0]),
                )
                result = session.transport.exchange(msg)
                session._log("probe", height=rig.height, surface=rig.surface, **result)
                rig.tick += 50
            readings.append(result["lethal_cells"])
        empty, marked, masked, cleared = readings
        print(json.dumps(dict(height=rig.height, cells=readings)))
        passed &= marked > empty and masked == marked and cleared == empty
    return 0 if passed else 1


CASES = {
    "open": [(0.4, 0, 0), (0, 0, 0), (0, 0.4, 0), (0, 0, 0), (0.35, 0.35, 0), (0.35, 0.35, 0.6)],
    "detour": [(2.0, 0, 0)],
    "blocked": [(2.0, 0, 0)],
    "unknown": [(2.0, 0, 0)],
    "cancel": [(2.0, 0, 0)],
}


def main():
    from .session import NavigationSession

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--case", choices=[*CASES, "depth"], default="open")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    case = args.case
    config = controlled_map(args.out, layout=case)
    rig = Rig()
    session = NavigationSession(rig, config, args.out, timeout=2.0 if case == "cancel" else 45)
    expected = {"blocked": "failed", "unknown": "failed", "cancel": "canceled"}.get(case, "reached")
    try:
        if case == "depth":
            return _probe(session, rig)
        for x, y, yaw in CASES[case]:
            session.observe(rig.capture(), dict(ticks=rig.tick))
            answer = session.navigate(x=x, y=y, yaw=yaw)
            print(json.dumps(answer), flush=True)
            if answer["status"] != expected or not answer["stopped"]:
                return 1
            if expected == "failed" and (
                answer["reason"] != "no_valid_path" or not session.released or np.linalg.norm(rig.pose) > 0.001
            ):
                return 1
        return 0
    finally:
        session.close()


if __name__ == "__main__":
    raise SystemExit(main())
