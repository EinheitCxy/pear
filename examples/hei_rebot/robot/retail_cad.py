"""Quantize the outside of supplier CAD into axial bands, with no physics meshes."""

import csv
import re
from functools import lru_cache
from io import BytesIO

import numpy as np

from ..resources import ASSETS
from ..scenes.cola import PAD_PET_MU, Package

ROOT = ASSETS / "RetailMJCF 2"


@lru_cache(maxsize=1)
def catalog():
    """Read only the supplier ID, name, height and estimated full mass."""
    with (ROOT / "catalog.csv").open(encoding="utf-8-sig", newline="") as stream:
        return {
            row["SKU"]: (row["name"], float(row["height_mm"]) / 1000, float(row["estimated_kg"]))
            for row in csv.DictReader(stream)
        }


def _shell(path, height, radii):
    vertices, triangles = [], []
    with path.open("rb") as stream:
        for line in stream:
            if line[:2] == b"v ":
                vertices.append(line[2:])
            elif line[:2] == b"f ":
                triangles.append(line[2:])
    points = np.fromstring(b" ".join(vertices), sep=" ").reshape(-1, 3)
    # Drop OBJ texture/normal suffixes in bulk. Keep rows so a quad cannot become two triangles.
    indices = b"".join(triangles)
    if b"/" in indices:
        indices = re.sub(rb"(?<=\d)/\S*", b"", indices)
    if not len(points) or not triangles or indices.translate(None, b"0123456789+- \t\r\n"):
        raise ValueError(f"Expected a triangular CAD shell in {path}")
    faces = np.loadtxt(BytesIO(indices), comments=None, dtype=np.int64, ndmin=2) - 1
    if faces.shape != (len(triangles), 3) or np.any(faces < 0):
        raise ValueError(f"Expected a triangular CAD shell in {path}")
    # Each slab's outermost radius occurs at a vertex or an intersected triangle edge.
    scale = (len(radii) - 1) / height
    index = np.clip(np.rint(points[:, 2] * scale).astype(int), 0, len(radii) - 1)
    np.maximum.at(radii, index, np.linalg.norm(points[:, :2], axis=1))
    a, b = faces.ravel(), np.roll(faces, 1, axis=1).ravel()
    # Open label and cap meshes may have no opposite face for a boundary edge.
    # Visit each edge from its lower endpoint, independent of triangle winding.
    cuts_band = index[a] != index[b]
    a, b = a[cuts_band], b[cuts_band]
    up = index[a] < index[b]
    # One integer per edge avoids a structured sort of vertex pairs.
    edges = np.where(up, a, b) * len(points) + np.where(up, b, a)
    a, b = np.divmod(np.unique(edges), len(points))
    cuts = index[b] - index[a]
    # Group the cuts by edge. Each height boundary contributes to both adjacent slabs.
    origin = np.repeat(np.arange(len(a)), cuts)
    offset = np.arange(len(origin)) - np.repeat(np.cumsum(cuts) - cuts, cuts)
    lower = index[a[origin]] + offset
    start = points[a[origin]]
    edge = points[b[origin]] - start
    t = ((lower + 0.5) / scale - start[:, 2]) / edge[:, 2]
    xy = start[:, :2] + t[:, None] * edge[:, :2]
    distance = np.linalg.norm(xy, axis=1)
    np.maximum.at(radii, lower, distance)
    np.maximum.at(radii, lower + 1, distance)


@lru_cache(maxsize=16)
def envelope(sku):
    """Axial bounds in the CAD frame, rounded outward to 0.5 mm."""
    if sku not in catalog():
        raise ValueError("Unknown package CAD")
    _, height, mass = catalog()[sku]
    z = np.linspace(0, height, int(np.ceil(height * 1000)) + 1)
    radii = np.zeros_like(z)
    for part in ["pet", "label", "cap", "lid", "ring", "ringlogo"]:
        path = ROOT / sku / (part + ".obj")
        if part in ("ring", "ringlogo") and not path.exists():
            continue
        _shell(path, height, radii)
    if not np.all(np.isfinite(radii) & (radii > 0)):
        raise ValueError(f"Incomplete supplier CAD for {sku}")
    r = np.ceil(radii * 2000) / 2000
    changes = np.diff(r) != 0
    keep = np.r_[True, changes] | np.r_[changes, True]
    profile = tuple(zip((z[keep] / height).tolist(), (r[keep] / r.max()).tolist(), strict=True))
    return Package(height, float(r.max()), mass, profile, pad_friction=PAD_PET_MU)
