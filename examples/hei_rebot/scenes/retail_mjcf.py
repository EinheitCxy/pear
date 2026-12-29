"""Import RetailMJCF PET bottles and configure dry sliding contacts."""

import csv
from copy import deepcopy
from itertools import islice
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from ..resources import ASSETS
from .cola import PAD_PET_MU, PET_PET_MU

ROOT = ASSETS / "RetailMJCF 2"


def catalog():
    with (ROOT / "catalog.csv").open(encoding="utf-8-sig", newline="") as f:
        return {r["SKU"]: float(r["height_mm"]) / 1000 for r in csv.DictReader(f)}


def contains(sku):
    return ROOT.is_dir() and sku in catalog()


def carton():
    stock = [*catalog(), "Coke375"]
    return [" ".join(stock[i : i + 4]) for i in range(0, len(stock), 4)]


def attach(spec, placements, *, displays=(), bottle_seed=None):
    """Share assets across instances and recenter each free body at mid-height."""
    # Equal-priority MuJoCo 3.5 contacts take the larger coefficient. Setting
    # both surfaces avoids explicit pairs for every pad and every convex hull.
    for geom in spec.geoms:
        if geom.name.endswith("_finger_contact_pad"):
            geom.friction[0] = PAD_PET_MU
    root = ET.Element("mujoco")
    assets = ET.SubElement(root, "asset")
    world = ET.SubElement(root, "worldbody")
    heights = catalog()
    templates = {}
    files = {}
    for sku, name, x, y, z in placements:
        half = heights[sku] / 2
        if sku not in templates:
            source = ET.parse(ROOT / sku / "bottle.xml")
            for asset in source.find("asset"):
                if "file" in asset.attrib:
                    path = ROOT / sku / asset.get("file")
                    filename = sku + "_" + path.name
                    files[filename] = path.read_bytes()
                    asset.set("file", filename)
                assets.append(asset)
            template = source.find("worldbody/body")
            for geom in template.findall("geom[@group='3']"):
                _, twist, roll = geom.get("friction").split()
                geom.set("friction", f"{PET_PET_MU} {twist} {roll}")
            templates[sku] = template
        body = deepcopy(templates[sku])
        body.set("name", name)
        body.set("sleep", "never")
        if not name.startswith("hei_object_stock_"):
            # Match the package gallery (-Y view) to the HEI aisle (-X).
            body.set("quat", "0.707106781 0 0 -0.707106781")
        body.set("pos", f"{x} {y} {z + half + 0.001}")
        body.find("freejoint").set("name", name + "_free")
        for geom in body.findall("geom"):
            geom.set("name", name + "_" + geom.get("name"))
        for part in [body.find("inertial"), *body.findall("geom")]:
            px, py, pz = part.get("pos", "0 0 0").split()
            part.set("pos", f"{px} {py} {float(pz) - half}")
        world.append(body)
    child = mj.MjSpec.from_string(ET.tostring(root, encoding="unicode"), assets=files)
    spec.attach(child, prefix="", frame=spec.worldbody.add_frame())
    if bottle_seed is not None:
        from ..restocking.bottles import configure_bottles

        configure_bottles(spec, placements, bottle_seed)
    # Adding every convex piece directly to the full store makes spec assembly
    # quadratic. Small subtrees share the parent's mesh and material names.
    remaining = iter(displays)
    while batch := tuple(islice(remaining, 16)):
        group = mj.MjSpec()
        _add_displays(group, batch, templates, heights)
        spec.attach(group, prefix="", frame=spec.worldbody.add_frame())


def _add_displays(spec, displays, templates, heights):
    for sku, display, x, y, z, yaw in displays:
        name = "hei_object_" + display
        template = templates[sku]
        half = heights[sku] / 2
        inertia = template.find("inertial")
        a = (yaw - np.pi / 2) / 2
        body = spec.worldbody.add_body(
            name=name,
            pos=[x, y, z + half + 0.001],
            quat=[np.cos(a), 0, 0, np.sin(a)],
            mass=float(inertia.get("mass")),
            ipos=np.fromstring(inertia.get("pos"), sep=" ") - [0, 0, half],
            fullinertia=np.fromstring(inertia.get("fullinertia"), sep=" "),
        )
        body.explicitinertial = True
        body.sleep = mj.mjtSleepPolicy.mjSLEEP_INIT
        body.add_freejoint(name=name + "_free")
        for g in template.findall("geom"):
            mesh = g.get("mesh")
            if g.get("group") == "2":
                params = dict(
                    name=display if mesh.endswith("_label") else "",
                    material=g.get("material"),
                    contype=0,
                    conaffinity=0,
                    mass=0,
                    group=2,
                )
            else:
                params = {k: np.fromstring(g.get(k), sep=" ") for k in ("rgba", "friction", "solref", "solimp")}
                params.update(condim=int(g.get("condim")), group=3)
            body.add_geom(type=mj.mjtGeom.mjGEOM_MESH, meshname=mesh, pos=[0, 0, -half], **params)
