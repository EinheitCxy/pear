"""Simulation-only floor-carton grasp probe. Privileged targeting with contact verification."""

import json
import tempfile
from pathlib import Path

import numpy as np

from ..resources import FIXTURES
from ..scenes.retail import build
from ..sim import Station


class CartonProbe(Station):
    vertical_speed = 0.0
    translation = None

    def _apply_pose(self):
        if self.translation is not None:
            self.base_goal[:2] = self.translation[:2]
            self.base_velocity[:2] = self.velocity
        super()._apply_pose()
        # Contact friction needs the velocity of the kinematically driven carriage.
        if self.vertical_speed:
            self.data.joint("lift_joint").qvel[0] = self.vertical_speed

    def _assist(self, side, anchor):
        # Optional upstream contact spring for a matched unassisted control.
        if self.assist:
            super()._assist(side, anchor)
            if self.track and self.anchors[side] is not None:
                # The held-object spring is damped relative to its moving reference.
                tcp = self.data.body("b_left_tcp")
                center = tcp.xpos + tcp.xmat.reshape(3, 3) @ anchor[1]
                if self.prev_center is not None:
                    force = self.data.xfrc_applied[self.data.body(anchor[0]).id, :3]
                    force += 12 * (center - self.prev_center) / self.model.opt.timestep
                    force /= max(1, np.linalg.norm(force) / 12)
                self.prev_center = center
        else:
            self.anchors[side] = None

    def _gripper(self, side, contacts):
        super()._gripper(side, contacts)
        if self.hold[side]:
            # Preload after bilateral contact, clipped at the closed stop.
            for name, sign in zip(self.fingers[side], (1, -1), strict=True):
                self.data.actuator("hei_physics_" + name).ctrl[0] = sign * max(0, self.command[side] - self.preload)


def probe_model(open_bay, straight):
    open_bay = open_bay or straight
    if open_bay:
        cfg = json.loads(FIXTURES.read_text())
        cfg["pegboard"]["levels"][2] = 1.31
        cfg["pegboard"]["trays"] = [pair for pair in cfg["pegboard"]["trays"] if pair[1] > 1.4]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "open.json"
            path.write_text(json.dumps(cfg))
            model = build("sparse", fixtures=path, mobile=straight)
    else:
        model = build("sparse")
    return model
