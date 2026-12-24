"""Optional lumped-parameter PET dynamics for RetailMJCF carton stock only."""

import csv
import math
import random

import mujoco as mj

from ..scenes import retail_mjcf


def configure_bottles(spec, placements, seed):
    """Split stock into a rigid portion and a passive transverse liquid mode before compilation.

    These are uncalibrated simulation ranges. The full CAD mass less 1 kg/L of
    nominal contents estimates tare. An equivalent cylinder matches nominal
    volume and full liquid centroid, with the empty shell centered at mid-height.
    Visual meshes stay unchanged.
    """
    with (retail_mjcf.ROOT / "catalog.csv").open(encoding="utf-8-sig", newline="") as source:
        products = {row["SKU"]: row for row in csv.DictReader(source)}
    samples = {}
    for sku, name, *_ in placements:
        if not name.startswith("hei_object_stock_"):
            continue
        rng = random.Random(f"pet:{seed}:{name}")
        fill = rng.uniform(0.45, 0.90)
        density = rng.uniform(0.99, 1.01)
        friction = rng.uniform(0.45, 0.85)
        body = spec.body(name)
        product = products[sku]
        liters = float(product["nominal_L"])
        height = float(product["height_mm"]) / 1000
        tare = body.mass - liters
        full_height = height + 2 * body.ipos[2] * body.mass / liters
        radius = math.sqrt(liters * 0.001 / (math.pi * full_height))
        depth = fill * full_height
        liquid_z = (depth - height) / 2
        liquid = liters * density * fill
        moving = 0.15 * liquid
        fixed = liquid - moving

        # Thin cylindrical shell and fixed liquid about their combined centroid.
        body.mass = tare + fixed
        center = fixed * liquid_z / body.mass
        body.ipos = [0, 0, center]
        transverse = tare * (radius**2 / 2 + height**2 / 12 + center**2)
        transverse += fixed * (radius**2 / 4 + depth**2 / 12 + (liquid_z - center) ** 2)
        body.fullinertia = [transverse, transverse, (tare + fixed / 2) * radius**2, 0, 0, 0]
        for geom in body.geoms:
            if geom.group == 3:
                # Soft normal compliance approximates local indentation, not permanent buckling.
                geom.solref = [0.012, 1]
                geom.solimp = [0.65, 0.95, 0.003, 0.5, 2]
                geom.friction[0] = friction

        # First lateral gravity-wave mode in a cylindrical tank. Both slides
        # transmit forces through the body tree, including when freely falling.
        wave_number = 1.841 / radius
        omega = math.sqrt(9.81 * wave_number * math.tanh(wave_number * depth))
        mode = body.add_body(
            name="slosh_" + name.removeprefix("hei_object_stock_"),
            pos=[0, 0, liquid_z],
            mass=moving,
            ipos=[0, 0, 0],
            inertia=[moving * (radius**2 / 4 + depth**2 / 12)] * 2 + [moving * radius**2 / 2],
        )
        mode.explicitinertial = True
        for axis, direction in (("x", [1, 0, 0]), ("y", [0, 1, 0])):
            mode.add_joint(
                name=f"{mode.name}_{axis}",
                type=mj.mjtJoint.mjJNT_SLIDE,
                axis=direction,
                limited=True,
                range=[-0.45 * radius, 0.45 * radius],
                stiffness=moving * omega**2,
                damping=2 * 0.15 * moving * omega,
            )
        samples[name] = dict(
            fill_fraction=fill,
            mass_kg=tare + liquid,
            slosh_mass_kg=moving,
            friction=friction,
            slosh_hz=omega / math.tau,
        )
    return samples
