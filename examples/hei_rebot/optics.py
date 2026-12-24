"""Mitsuba 3 snapshots and optional synchronous policy RGB for the HEI supermarket."""

import argparse
from pathlib import Path
from time import perf_counter

import mitsuba as mi
import mujoco as mj
import numpy as np
from PIL import Image


def _pose(rotation, position):
    matrix = np.eye(4)
    matrix[:3, :3] = rotation.reshape(3, 3)
    matrix[:3, 3] = position
    return mi.ScalarTransform4f(matrix)


def _sensor(model, data, name, width):
    i = model.camera(name).id
    # Mitsuba looks along +Z with +X left. MuJoCo looks down -Z with +X right.
    rotation = data.cam_xmat[i].reshape(3, 3) @ np.diag([-1, 1, -1])
    pose = _pose(rotation, data.cam_xpos[i])
    fov = float(model.cam_fovy[i])
    return dict(
        type="perspective",
        fov=fov,
        fov_axis="y",
        to_world=pose,
        near_clip=float(model.stat.extent * model.vis.map.znear),
        film=dict(type="hdrfilm", width=width, height=width * 3 // 4, filter=dict(type="box")),
    )


def _texture(m, i):
    h, w, c = int(m.tex_height[i]), int(m.tex_width[i]), int(m.tex_nchannel[i])
    start = m.tex_adr[i]
    img = Image.fromarray(m.tex_data[start : start + h * w * c].reshape(h, w, c)[:, :, :3])
    img.thumbnail((1024, 1024))
    return mi.load_dict(dict(type="bitmap", bitmap=mi.Bitmap(np.array(img))))


# Visual priors in inverse metres, not measured concentrations. See rules.md.
_SCATTERING = {
    "Coke375": 0.0,
    "REN2303_00395": 0.0,
    "REN2304_00368": 8.0,
    "REN2304_00381": 6.0,
    "REN2304_00382": 6.0,
    "REN2304_00383": 6.0,
    "REN2304_00385": 10.0,
    "REN2304_00386": 2.0,
    "REN2304_00422": 8.0,
    "REN2305_00064": 7.0,
    "REN2305_00065": 10.0,
}


def _liquid(name, rgb):
    # Use the artwork for relative hue only. Give even the brightest channel
    # finite extinction. Physical calibration will replace these priors.
    scatter = _SCATTERING[name.removesuffix("_drink")]
    absorption = 1.0 - np.log(np.clip(np.asarray(rgb, dtype=float), 0.001, 1.0)) / 0.065
    extinction = absorption + scatter
    scale = float(extinction.max())
    return mi.load_dict(
        dict(
            type="homogeneous",
            scale=scale,
            sigma_t=dict(type="rgb", value=(extinction / scale).tolist()),
            albedo=dict(type="rgb", value=(scatter / extinction).tolist()),
        )
    )


def _mesh(m, i, bsdf, interior):
    start = m.mesh_faceadr[i]
    faces = slice(start, start + m.mesh_facenum[i])
    # OBJ uses independent position, normal and texture indices at UV seams.
    vertices = m.mesh_vert[m.mesh_vertadr[i] + m.mesh_face[faces].reshape(-1)]
    normals = m.mesh_normal[m.mesh_normaladr[i] + m.mesh_facenormal[faces].reshape(-1)]
    uv = m.mesh_texcoordnum[i] > 0
    props = mi.Properties()
    props["bsdf"] = bsdf
    if interior is not None:
        props["interior"] = interior
    mesh = mi.Mesh(
        f"mesh_{i}", len(vertices), len(vertices) // 3, props, has_vertex_normals=True, has_vertex_texcoords=bool(uv)
    )
    params = mi.traverse(mesh)
    params["vertex_positions"] = vertices.ravel()
    params["vertex_normals"] = normals.ravel()
    params["faces"] = np.arange(len(vertices), dtype=np.uint32)
    if uv:
        coords = m.mesh_texcoord[m.mesh_texcoordadr[i] + m.mesh_facetexcoord[faces].reshape(-1)]
        params["vertex_texcoords"] = coords.ravel()
    params.update()
    return mesh


def _surfaces(m, opaque, clear_water):
    textures = {}
    materials = {}
    for i in range(m.ngeom):
        mat = int(m.geom_matid[i])
        rgba = m.mat_rgba[mat] if mat >= 0 and np.all(m.geom_rgba[i] == [np.float32(0.5)] * 3 + [1]) else m.geom_rgba[i]
        if rgba[3] <= 0 or m.geom_group[i] == 3:
            continue
        key = (mat, tuple(rgba))
        if key not in materials:
            name = m.material(mat).name if mat >= 0 else ""
            tex = int(m.mat_texid[mat, 1]) if mat >= 0 else -1
            color = dict(type="rgb", value=(rgba[:3] ** 2.2).tolist())
            if tex >= 0:
                if tex not in textures:
                    textures[tex] = _texture(m, tex)
                color = textures[tex]
            interior = None
            if name.endswith("_drink"):
                desc = dict(type="dielectric", int_ior=1.333, ext_ior=1.0)
                if not clear_water:
                    interior = _liquid(name, rgba[:3])
            elif name.endswith("_pet") and not opaque:
                desc = dict(type="dielectric", int_ior=1.57, ext_ior=1.0)
            elif rgba[3] < 0.2 and not name.endswith("_pet"):
                desc = dict(type="thindielectric", int_ior=1.5)
            else:
                desc = dict(type="twosided", material=dict(type="diffuse", reflectance=color))
            materials[key] = mi.load_dict(desc), interior
        yield i, key, materials[key]


def geometry(m, d, *, opaque=False, clear_water=False):
    if mi.variant() == "cuda_ad_rgb":
        from .optics_gpu import batched_geometry

        return batched_geometry(m, d, opaque=opaque, clear_water=clear_water)[0]
    scene = {"type": "scene"}
    groups = {}
    for i, key, (bsdf, interior) in _surfaces(m, opaque, clear_water):
        pose = _pose(d.geom_xmat[i], d.geom_xpos[i])
        kind = m.geom_type[i]
        if kind == mj.mjtGeom.mjGEOM_MESH:
            mesh = int(m.geom_dataid[i])
            group = (mesh, key)
            if group not in groups:
                groups[group] = f"prototype_{len(groups)}"
                scene[groups[group]] = dict(type="shapegroup", shape=_mesh(m, mesh, bsdf, interior))
            shape = dict(type="instance", group=dict(type="ref", id=groups[group]), to_world=pose)
        elif kind == mj.mjtGeom.mjGEOM_BOX:
            shape = dict(type="cube", bsdf=bsdf, to_world=pose.scale(m.geom_size[i]))
            if interior is not None:
                shape["interior"] = interior
        elif kind == mj.mjtGeom.mjGEOM_PLANE:
            shape = dict(type="rectangle", bsdf=bsdf, to_world=pose.scale([10, 10, 1]))
        else:
            raise ValueError(f"Unsupported visible geom {i} of type {kind}")
        scene[f"geom_{i}"] = shape
    return scene


def _load(scene, m, d, camera, width, spp, bounces, strip_width, light_gain):
    if width < 4 or width % 4 or spp < 1 or bounces < 2 or strip_width <= 0:
        raise ValueError("Expected width divisible by 4, positive samples and light width, and at least two bounces")
    desc = dict(
        scene, sensor=_sensor(m, d, camera, width), integrator=dict(type="volpathmis", max_depth=bounces, rr_depth=6)
    )
    # Place the emitting face just below each ceiling fixture. Hold flux constant across widths.
    for j in range(-3, 4):
        pose = (
            mi.ScalarTransform4f().translate([1.3 * j, 0, 3.11]).rotate([1, 0, 0], 180).scale([strip_width / 2, 4.5, 1])
        )
        desc[f"strip_{j + 3}"] = dict(
            type="rectangle",
            to_world=pose,
            emitter=dict(
                type="area",
                radiance=dict(
                    type="rgb", value=(np.array([7.0, 6.9, 6.6]) * light_gain * 0.144 / strip_width).tolist()
                ),
            ),
        )
    return mi.load_dict(desc, parallel=False)


def render(scene, m, d, camera, *, width=640, spp=64, bounces=12, strip_width=0.144, light_gain=1.0):
    loaded = _load(scene, m, d, camera, width, spp, bounces, strip_width, light_gain)
    return mi.render(loaded, spp=spp, seed=42)


def denoise(image):
    height, width, _ = image.shape
    if mi.variant() == "cuda_ad_rgb":
        return mi.OptixDenoiser([width, height])(image).numpy()
    with mi.scoped_set_variant("cuda_ad_rgb"):
        denoiser = mi.OptixDenoiser([width, height])
        return denoiser(mi.TensorXf(np.asarray(image))).numpy()


def live_rgb(sim, camera):
    """Render student RGB using the explicitly selected backend."""
    mi.set_variant(sim.optical_backend)
    if sim.optical_backend == "cuda_ad_rgb":
        from .optics_gpu import GpuScene

        if getattr(sim, "_optical_scene", None) is None:
            sim._optical_scene = GpuScene(sim, camera)
        image = sim._optical_scene.image(sim, camera)
        return np.array(mi.Bitmap(image).convert(mi.Bitmap.PixelFormat.RGB, mi.Struct.Type.UInt8, srgb_gamma=True))
    if getattr(sim, "_optical_tick", None) != sim.ticks:
        sim._optical_scene = geometry(sim.model, sim.data)
        sim._optical_tick = sim.ticks
    image = render(sim._optical_scene, sim.model, sim.data, camera, spp=sim.optical_spp, light_gain=sim.light_gain)
    if "denoise" in sim.features:
        image = denoise(image)
    return np.array(mi.Bitmap(image).convert(mi.Bitmap.PixelFormat.RGB, mi.Struct.Type.UInt8, srgb_gamma=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", type=Path, help="compiled HEI supermarket MJB")
    parser.add_argument("--backend", choices=("scalar_rgb", "cuda_ad_rgb"), default="cuda_ad_rgb")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--spp", type=int, default=64)
    parser.add_argument(
        "--camera",
        nargs="+",
        choices=["front", "left_wrist", "right_wrist"],
        default=["front", "left_wrist", "right_wrist"],
    )
    parser.add_argument("--controls", action="store_true")
    parser.add_argument("--clear-water", action="store_true", help="render separate drink meshes as clear water")
    parser.add_argument("--denoise", action="store_true", help="save additional OptiX previews")
    args = parser.parse_args()
    mi.set_variant(args.backend)
    from .restocking import RestockStation

    model = mj.MjModel.from_binary_path(str(args.model)) if args.model else None
    sim = RestockStation(model=model, episode_seed=0, optical_backend=args.backend)
    try:
        args.output.mkdir(parents=True, exist_ok=True)
        for opaque in [False, True] if args.controls else [False]:
            start = perf_counter()
            scene = geometry(sim.model, sim.data, opaque=opaque, clear_water=args.clear_water)
            print(len(scene) - 1, "scene entries", round(perf_counter() - start, 2), "s", flush=True)
            variants = {"opaque": {}} if opaque else {"path": {}}
            if args.controls and not opaque:
                variants.update(direct=dict(bounces=2), narrow=dict(strip_width=0.012))
            for camera in args.camera:
                for name, opts in variants.items():
                    start = perf_counter()
                    image = render(scene, sim.model, sim.data, camera, width=args.width, spp=args.spp, **opts)
                    mi.util.write_bitmap(str(args.output / f"{camera}-{name}.png"), image, write_async=False)
                    if args.denoise:
                        clean = denoise(image)
                        mi.util.write_bitmap(str(args.output / f"{camera}-{name}-clean.png"), clean, write_async=False)
                    print(camera, name, round(perf_counter() - start, 2), "s", flush=True)
            del scene
    finally:
        sim.close()


if __name__ == "__main__":
    main()
