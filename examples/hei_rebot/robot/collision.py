"""Contact geometry for the HEI supermarket. The URDF supplies SI mass and inertia."""

import mujoco as mj
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull

from .stl import JAW_START_M, triangles


def _shells(path):
    """Split a binary HEI STL at disconnected surfaces before convexification."""
    points = triangles(path, incomplete=f"Incomplete HEI mesh: {path}")
    vertices, indices = np.unique(points.reshape(-1, 3), axis=0, return_inverse=True)
    faces = indices.reshape(-1, 3)
    edges = (faces.ravel(), np.roll(faces, 1, axis=1).ravel())
    graph = coo_matrix((np.ones(faces.size, bool), edges), shape=(len(vertices), len(vertices)))
    n, labels = connected_components(graph, directed=False)
    for index in range(n):
        points = vertices[labels == index]
        yield points[ConvexHull(points).vertices]


def split_assemblies(spec, directory, prefixes):
    """Avoid filling the space above the shoulder beam and between wrist parts."""
    links = ["lift_carriage_link"]
    for prefix in prefixes:
        links.extend(f"{prefix}_link{i}" for i in (2, 3, 4, 6))
        links.extend(f"{prefix}_end_link_{side}_finger" for side in "LR")
    for name in links:
        body = spec.body(name)
        finger = name.endswith("_finger")
        if not finger:
            (solid,) = [g for g in body.geoms if g.contype]
            spec.delete(solid)
        for i, points in enumerate(_shells(directory / f"{name}.STL")):
            if finger and points[:, 2].min() >= JAW_START_M:
                # cad_fingers already built the named distal contact pad.
                continue
            key = f"hei_collision_{name}_{i}"
            spec.add_mesh(name=key, uservert=points.ravel().tolist(), maxhullvert=-1)
            body.add_geom(name=key, type=mj.mjtGeom.mjGEOM_MESH, meshname=key, mass=0, rgba=[0, 0, 0, 0], group=5)


def enable_robot_contacts(model, original):
    """Restore only physical shapes. MuJoCo filters welded and direct parent pairs."""
    fixture = model.body("retail_fixture").id
    robot = original & (model.geom_bodyid > 0) & (model.geom_bodyid < fixture)
    for i in np.flatnonzero(robot):
        if not model.geom(i).name.endswith("_contact_pad"):
            model.geom_contype[i] = 8
            # Four 2 ms ticks for rigid housings. Keep the jaw material independent.
            model.geom_solref[i] = (0.008, 1)
            model.geom_solimp[i, :2] = (0.95, 0.99)
        model.geom_conaffinity[i] = 1 | 2 | 4 | 8 | 16  # fixtures, jaws, goods, links, doors
    for body, geom in [(model.body_contype, model.geom_contype), (model.body_conaffinity, model.geom_conaffinity)]:
        body[:] = 0
        np.bitwise_or.at(body, model.geom_bodyid, geom)
