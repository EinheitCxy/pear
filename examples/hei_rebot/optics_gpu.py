"""Material batches for Mitsuba CUDA. Keep MuJoCo collision and visual assets intact."""

from collections import defaultdict

import mitsuba as mi
import mujoco as mj
import numpy as np

from .optics import _load, _pose, _sensor, _surfaces


def _indexed(m, mesh, copies):
    section = slice(m.mesh_faceadr[mesh], m.mesh_faceadr[mesh] + m.mesh_facenum[mesh])
    pos = m.mesh_face[section].ravel()
    normal = m.mesh_facenormal[section].ravel()
    textured = m.mesh_texcoordnum[mesh] > 0
    uv = m.mesh_facetexcoord[section].ravel() if textured else np.zeros_like(pos)
    # Preserve UV seams when two corners refer to the same position.
    # Sort compact integers instead of millions of structured (p, n, uv) triples.
    corner = (pos.astype(np.int64) * (int(normal.max()) + 1) + normal) * (int(uv.max()) + 1) + uv
    _, first, indices = np.unique(corner, return_index=True, return_inverse=True)
    unique = np.column_stack((pos[first], normal[first], uv[first]))
    indices = indices.ravel().astype(np.uint32)
    vertices = m.mesh_vert[m.mesh_vertadr[mesh] + unique[:, 0]]
    if copies >= 100 and len(indices) > 12000:
        import meshoptimizer as opt

        out = np.empty_like(indices)
        count = opt.simplify(out, indices, vertices, target_index_count=12000, target_error=0.003)
        used, indices = np.unique(out[:count], return_inverse=True)
        unique, vertices = unique[used], vertices[used]
    normals = m.mesh_normal[m.mesh_normaladr[mesh] + unique[:, 1]]
    coords = m.mesh_texcoord[m.mesh_texcoordadr[mesh] + unique[:, 2]] if textured else None
    return vertices, normals, coords, indices.astype(np.uint32)


class _Batch:
    def __init__(self, m, d, ids, name, surface, template):
        self.ids = np.asarray(ids)
        self.name = name
        self.vertices, self.normals, uv, indices = template
        self.scale = (
            m.geom_size[self.ids, None, :].astype(np.float32) if m.geom_type[ids[0]] == mj.mjtGeom.mjGEOM_BOX else 1
        )
        n = len(ids)
        props = mi.Properties()
        props["bsdf"] = surface[0]
        if surface[1] is not None:
            props["interior"] = surface[1]
        self.mesh = mi.Mesh(
            name,
            n * len(self.vertices),
            n * (len(indices) // 3),
            props,
            has_vertex_normals=True,
            has_vertex_texcoords=uv is not None,
        )
        params = mi.traverse(self.mesh)
        params["faces"] = (indices + np.arange(n, dtype=np.uint32)[:, None] * len(self.vertices)).ravel()
        if uv is not None:
            params["vertex_texcoords"] = np.tile(uv.ravel(), n)
        self.transform(d, params, "")
        params.update()

    def transform(self, d, params, prefix):
        self.pos = d.geom_xpos[self.ids]
        self.rot = d.geom_xmat[self.ids]
        rotation = self.rot.astype(np.float32).reshape(-1, 3, 3).transpose(0, 2, 1)
        points = (self.vertices * self.scale) @ rotation + self.pos[:, None, :].astype(np.float32)
        params[prefix + "vertex_positions"] = points.ravel()
        params[prefix + "vertex_normals"] = (self.normals @ rotation).ravel()


def _cube():
    params = mi.traverse(mi.load_dict(dict(type="cube")))
    return tuple(
        np.array(params[k]).reshape(-1, n)
        for k, n in (("vertex_positions", 3), ("vertex_normals", 3), ("vertex_texcoords", 2))
    ) + (np.array(params["faces"]),)


def batched_geometry(m, d, *, opaque=False, clear_water=False):
    """Use one mesh per material and shape instead of tracing thousands of instance calls."""
    desc = {"type": "scene"}
    groups = defaultdict(list)
    surfaces = {}
    cube = _cube()
    for i, key, surface in _surfaces(m, opaque, clear_water):
        kind = m.geom_type[i]
        if kind == mj.mjtGeom.mjGEOM_PLANE:
            desc[f"floor_{i}"] = dict(
                type="rectangle", bsdf=surface[0], to_world=_pose(d.geom_xmat[i], d.geom_xpos[i]).scale([10, 10, 1])
            )
            continue
        if kind not in (mj.mjtGeom.mjGEOM_BOX, mj.mjtGeom.mjGEOM_MESH):
            raise ValueError(f"Unsupported visible geom {i} of type {kind}")
        # Separate stock from shelf replicas so picking one bottle only updates a small mesh.
        stock = m.body(m.geom_bodyid[i]).name.startswith("hei_object_stock_")
        group = (int(m.geom_dataid[i]), key, stock)
        groups[group].append(i)
        surfaces[group] = surface
    batches = []
    for j, (group, ids) in enumerate(groups.items()):
        mesh = group[0]
        template = cube if mesh < 0 else _indexed(m, mesh, len(ids))
        b = _Batch(m, d, ids, f"batch_{j}", surfaces[group], template)
        desc[b.name] = b.mesh
        batches.append(b)
    return desc, batches


class GpuScene:
    """One compiled scene per station, with independent perspective sensors."""

    def __init__(self, sim, camera):
        m, d = sim.model, sim.data
        desc, self.batches = batched_geometry(m, d)
        self.scene = _load(desc, m, d, camera, 640, sim.optical_spp, 12, 0.144, sim.light_gain)
        self.params = mi.traverse(self.scene)
        self.tick = sim.ticks
        self.denoiser = mi.OptixDenoiser([640, 480]) if "denoise" in sim.features else None

    def image(self, sim, camera):
        d = sim.data
        if self.tick != sim.ticks:
            changed = False
            for b in self.batches:
                if not np.array_equal(d.geom_xpos[b.ids], b.pos) or not np.array_equal(d.geom_xmat[b.ids], b.rot):
                    b.transform(d, self.params, b.name + ".")
                    changed = True
            if changed:
                self.params.update()
            self.tick = sim.ticks
        sensor = mi.load_dict(_sensor(sim.model, d, camera, 640))
        image = self.scene.integrator().render(self.scene, sensor=sensor, spp=sim.optical_spp, seed=42)
        return self.denoiser(image) if self.denoiser is not None else image
