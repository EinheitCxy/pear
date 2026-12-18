"""Simulation-only floor-carton grasp probe. Privileged targeting with contact verification."""

import json
import tempfile
from pathlib import Path

import mujoco as mj

from ..resources import FIXTURES
from ..scenes import retail_mjcf
from ..scenes.retail import build
from ..sim import BASE, Station


class CartonProbe(Station):
    vertical_speed = 0.0
    translation = None

    dynamic = False
    log = None

    def _integrate(self):
        super()._integrate()
        if self.log is not None:
            self.log.sample(self.model, self.data)

    def _apply_pose(self):
        if self.dynamic:
            if self.tracking is not None:
                raise ValueError("Dynamic contact probe requires native actuators")
            if self.mobile:
                for i, name in enumerate(BASE):
                    self.data.joint(name).qpos[0] = self.base_goal[i]
                    self.data.joint(name).qvel[0] = self.base_velocity[i]
            self.data.actuator("hei_physics_lift_joint").ctrl[0] = self.height_mm / 1000
            for side, ids in self.arms.items():
                for j, q in zip(ids, self.goals[side], strict=True):
                    self.data.actuator("hei_physics_" + self.model.joint(j).name).ctrl[0] = q
            mj.mj_forward(self.model, self.data)
            return
        if self.translation is not None:
            self.base_goal[:2] = self.translation[:2]
            self.base_velocity[:2] = self.velocity
        super()._apply_pose()
        # Contact friction needs the velocity of the kinematically driven carriage.
        if self.vertical_speed:
            self.data.joint("lift_joint").qvel[0] = self.vertical_speed


def probe_model(open_bay, straight, products, sku):
    open_bay = open_bay or straight
    cfg = json.loads(FIXTURES.read_text())
    if retail_mjcf.contains(sku):
        # Keep 1.5 L bottles clear of the carton walls and other stock.
        cfg["supply"]["contents"] = ["cola sprite tea lager", "spring juice cola beer", "juice tea beer green"]
    contents = cfg["supply"]["contents"]
    contents[0] = " ".join([sku, *contents[0].split()[1:]])
    if open_bay:
        cfg["pegboard"]["levels"][2] = 1.31
        cfg["pegboard"]["trays"] = [pair for pair in cfg["pegboard"]["trays"] if pair[1] > 1.4]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "fixture.json"
        path.write_text(json.dumps(cfg))
        return build("sparse", fixtures=path, mobile=straight, products=products, cad=products is not None)


def contact_settings(model, dt, ratio, firm):
    if dt not in (0.002, 0.001, 0.0005) or not 1 <= ratio <= 100:
        raise ValueError("Invalid contact settings")
    model.opt.timestep = dt
    model.opt.impratio = ratio
    if firm:
        for g in range(model.ngeom):
            if model.geom(g).name.endswith("_contact_pad"):
                model.geom_priority[g] = 1
                model.geom_solref[g] = [0.004, 1]
                model.geom_solimp[g, :2] = [0.99, 0.999]
        for i in range(model.npair):
            if any(model.geom(g).name.endswith("_contact_pad") for g in (model.pair_geom1[i], model.pair_geom2[i])):
                model.pair_solref[i] = [0.004, 1]
                model.pair_solimp[i, :2] = [0.99, 0.999]
