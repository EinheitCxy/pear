"""Isolated vertical vacuum fixture. No HEI hardware, station or robot control.

Product size and mass follow the retail proxies. Pressure, force limits and
seal thresholds are illustrative. The ideal flat surfaces omit pull tabs,
cap grooves, deformation and leakage. Results do not predict hardware success.
"""

import json
from math import pi

import mujoco as mj
import numpy as np

# Body radius, total height, filled mass and usable top radius in SI units.
_PRODUCTS = {"can": (0.031, 0.144, 0.34, 0.031 * 0.94), "bottle": (0.031, 0.224, 0.52, 0.016)}


def trial(product, *, radius_m=0.018, pressure_pa=16000, offset_m=0.0, vent=False):
    """Touch, evacuate, raise 100 mm and hold. A broken seal cannot reconnect."""
    cycle = _cycle(product, radius_m, pressure_pa, offset_m)
    next(cycle)
    return cycle.send(vent)


def _cycle(product, radius_m, pressure_pa, offset_m):
    if radius_m <= 0 or pressure_pa < 0 or not np.isfinite([radius_m, pressure_pa, offset_m]).all():
        raise ValueError("Invalid vacuum parameters")
    radius, height, mass, top_radius = _PRODUCTS[product]
    # Give the cap its own collision surface, independent of the body contact.
    top_height = 0.017 if product == "bottle" else 0.003
    body_height = height - top_height
    model = mj.MjModel.from_xml_string(f"""
    <mujoco>
      <option timestep="0.001" integrator="implicitfast" />
      <default><geom solref=".004 1" friction="1 .01 .001"/></default>
      <worldbody>
        <geom type="plane" size="1 1 .02"/>
        <body name="load" pos="0 0 .0005">
          <freejoint/>
          <geom type="cylinder" size="{radius} {body_height / 2}" pos="0 0 {body_height / 2}" mass="{mass * 0.96}"/>
          <geom name="surface" type="cylinder" size="{top_radius} {top_height / 2}"
                pos="0 0 {height - top_height / 2}" mass="{mass * 0.04}"/>
          <site name="top" pos="0 0 {height}"/>
        </body>
        <body mocap="true" pos="{offset_m} 0 {height + 0.024}">
          <geom name="pad" type="cylinder" size="{radius_m} .004"/>
          <site name="lip" pos="0 0 -.004"/>
        </body>
      </worldbody>
    </mujoco>""")
    d = mj.MjData(model)
    body = model.body("load").id
    contact_pair = {model.geom("surface").id, model.geom("pad").id}
    force_limit = min(9.0, pressure_pa * pi * radius_m**2)
    touched = sealed = detached = False
    peak_force = peak_lift = 0.0
    vent = False

    def reading():
        final = float(d.qpos[2])
        return dict(
            product=product,
            radius_m=radius_m,
            pressure_pa=pressure_pa,
            offset_m=offset_m,
            vent=vent,
            contact=touched,
            sealed=sealed,
            detached=detached,
            held=sealed and not detached and final > 0.095,
            peak_force_n=peak_force,
            peak_lift_m=peak_lift,
            final_lift_m=final,
        )

    for step in range(1800):
        if step == 1250:
            # Pause at the raised position. The next command acts on this same free body.
            vent = yield reading()
        # Ramp the prescribed test stand, leaving the product entirely free.
        approach = min(1, step / 300)
        lift = np.clip((step - 400) / 800, 0, 1)
        d.mocap_pos[0, 2] = height + 0.024 - 0.0202 * approach + 0.1 * lift**2 * (3 - 2 * lift)
        d.qfrc_applied[:] = 0
        mj.mj_forward(model, d)
        contact = any(set(c.geom) == contact_pair for c in d.contact)
        touched |= contact
        normal = d.site("top").xmat.reshape(3, 3)[:, 2]
        delta = d.site("lip").xpos - d.site("top").xpos
        gap = delta @ normal
        lateral = np.linalg.norm(delta - gap * normal)
        covered = lateral + radius_m <= top_radius and normal[2] > 0.995
        if contact and covered and not detached and force_limit > 0:
            sealed = True
        if sealed and not detached:
            if not covered or abs(gap) > 0.002 or (vent and step >= 1250):
                detached = True
            else:
                # The vacuum acts at the pad centre projected onto the surface.
                point = d.site("lip").xpos - gap * normal
                mj.mj_applyFT(model, d, force_limit * normal, np.zeros(3), point, body, d.qfrc_applied)
                peak_force = force_limit
        mj.mj_step(model, d)
        if step >= 400:
            peak_lift = max(peak_lift, float(d.qpos[2]))
    yield reading()


class VacuumFixture:
    """One separate simulated cup cycle, never installed on an HEI station."""

    def __init__(self, product, *, radius_m=0.018, pressure_pa=16000, offset_m=0.0):
        from pyrualean._robot import RobotBase

        from .ari import Args
        from .ari.dispatch import CellToolkit
        from .cells import Cells

        class Vacuum(Args):
            enabled: bool

        self.cycle = _cycle(product, radius_m, pressure_pa, offset_m)
        self.enabled = False
        self.finished = False
        self.cells = Cells(("set_suction",))
        self.robot = RobotBase(CellToolkit(self, {"set_suction": Vacuum}))

    def set_suction(self, enabled):
        if self.finished or enabled == self.enabled:
            raise ValueError("Expected one suction activation followed by vent")
        self.enabled = enabled
        self.finished = not enabled
        result = next(self.cycle) if enabled else self.cycle.send(True)
        if enabled and not result["held"]:
            return dict(status="execution_failed", reason="vacuum_not_holding", **result)
        return dict(status="completed", **result)

    def execute(self, code):
        from .ari.dispatch import execute_cell

        return execute_cell(
            self.cells, code, lambda name, args: self.robot._stateful(name, args, dict), stop_on_finish=False
        )


if __name__ == "__main__":
    print(
        json.dumps(
            [
                trial("can"),
                trial("bottle"),
                trial("bottle", radius_m=0.012),
                trial("bottle", radius_m=0.012, offset_m=0.006),
                trial("bottle", radius_m=0.012, pressure_pa=5000),
                trial("can", vent=True),
                trial("can", offset_m=0.06),
            ],
            indent=2,
        )
    )
