"""Import RetailMJCF PET bottles without changing the HEI robot or solver."""

import csv
from copy import deepcopy
from functools import lru_cache
from itertools import islice
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from ..resources import ASSETS
from .cola import Package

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
            templates[sku] = source.find("worldbody/body")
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


@lru_cache(maxsize=16)
def envelope(sku):
    """Approximate axial envelope of the collision hulls for proposal scoring only."""
    height = catalog().get(sku)
    if height is None:
        raise ValueError("Unknown package CAD")
    source = ET.parse(ROOT / sku / "bottle.xml")
    meshes = {mesh.get("name"): mesh.get("file") for mesh in source.findall("asset/mesh")}
    z = np.linspace(0, height, int(np.ceil(height * 1000)) + 1)
    radii = np.zeros_like(z)
    # Each 1 mm slab attains its maximum radius at a vertex or a clipped edge.
    for geom in source.findall("worldbody/body/geom[@group='3']"):
        vertices, faces = [], []
        with (ROOT / sku / meshes[geom.get("mesh")]).open() as f:
            for line in f:
                if line.startswith("v "):
                    vertices.append(list(map(float, line.split()[1:])))
                elif line.startswith("f "):
                    faces.append([int(v.split("/")[0]) - 1 for v in line.split()[1:]])
        points = np.array(vertices)
        triangles = points[faces]
        a = triangles.reshape(-1, 3)
        b = np.roll(triangles, 1, axis=1).reshape(-1, 3)
        ascending = a[:, 2] < b[:, 2]
        a, b = a[ascending], b[ascending]
        index = np.clip(np.rint(points[:, 2] / height * (len(z) - 1)).astype(int), 0, len(z) - 1)
        np.maximum.at(radii, index, np.linalg.norm(points[:, :2], axis=1))
        for i in range(index.min(), index.max()):
            cut = (z[i] + z[i + 1]) / 2
            hit = (a[:, 2] <= cut) & (b[:, 2] >= cut)
            if hit.any():
                p = a[hit]
                delta = b[hit] - p
                xy = p[:, :2] + delta[:, :2] * ((cut - p[:, 2]) / delta[:, 2])[:, None]
                radii[i : i + 2] = np.maximum(radii[i : i + 2], np.linalg.norm(xy, axis=1).max())
    # Round outward to half a millimetre and preserve endpoints of constant runs.
    r = np.ceil(radii * 2000) / 2000
    changes = np.diff(r) != 0
    keep = np.r_[True, changes] | np.r_[changes, True]
    profile = tuple(zip((z[keep] / height).tolist(), (r[keep] / r.max()).tolist(), strict=True))
    mass = float(source.find("worldbody/body/inertial").get("mass"))
    return Package(height, float(r.max()), mass, profile)
