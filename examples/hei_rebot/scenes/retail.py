"""Two photo-referenced retail fixtures on the HEI contact model. SI units."""

import json
from io import BytesIO

import hei_robot_mujoco_physics_scene as physics
import hei_robot_mujoco_scene as scene
import mujoco as mj
import numpy as np
from PIL import Image, ImageOps

from ..resources import ASSETS as WORKSPACE_ASSETS
from ..resources import FIXTURES
from ..robot.gripper import cad_fingers, couple
from ..sim import PREFIX, URDF
from ..supermarket import DRINKS, add_package_mesh, add_supermarket
from . import cola, retail_mjcf
from .geometry import WHITE, box

ASSETS = WORKSPACE_ASSETS / "datasets/hei-retail"

LAYOUTS = ("drinks", "pegboard", "restock", "fallen", "occluded", "sparse")
GREEN = (0.04, 0.74, 0.25, 1)
# Front label UV bounds in the two reference views (normalized below).
LABELS = {
    "zero": (2798, 195, 2902, 292),
    "cola": (3208, 210, 3320, 310),
    "tea": (635, 281, 767, 467),
    "green": (1386, 186, 1471, 522),
    "sprite": (383, 229, 446, 370),
    "large": (2507, 98, 2584, 251),
    "beer": (2164, 235, 2244, 494),
    "soda": (200, 220, 273, 286),
    "brown": (529, 777, 620, 994),
    "pinkcan": (152, 800, 225, 1000),
    "pink": (1265, 754, 1340, 995),
    "coffee": (2824, 735, 2892, 983),
    "yellow": (1985, 749, 2050, 1021),
    "water": (3322, 795, 3412, 997),
    "can": (2488, 809, 2562, 1003),
    "redcan": (2443, 1358, 2527, 1526),
    "orange": (2626, 1364, 2701, 1525),
    "qoo": (1277, 2031, 1344, 2177),
    "dark": (1791, 1991, 1847, 2137),
    "jug": (1571, 2589, 1730, 2676),
    "small": (2277, 1917, 2334, 2130),
    "spring": (1728, 1560, 1798, 1640),
    "lager": (1488, 1531, 1565, 1651),
    "juice": (1292, 2207, 1340, 2332),
}
COLORS = {
    "cola": (0.18, 0.055, 0.03),
    "sprite": (0.04, 0.71, 0.26),
    "large": (0.05, 0.69, 0.25),
    "water": (0.09, 0.22, 0.65),
    "spring": (0.75, 0.84, 0.95),
    "green": (0.45, 0.68, 0.08),
    "tea": (0.8, 0.57, 0.24),
    "dark": (0.30, 0.14, 0.055),
    "jug": (0.85, 0.91, 0.96),
    "pink": (0.91, 0.31, 0.37),
    "brown": (0.32, 0.14, 0.08),
}


def label_texture(spec, key, photos):
    source = "pegboard" if key in {"spring", "lager", "juice"} else "drinks"
    image = photos[source]
    dims = (3669, 2752) if source == "drinks" else (2752, 3669)
    x, y, w, t = LABELS[key]
    x, y, w, t = np.rint(np.array([x, y, w, t]) * np.tile(np.divide(image.size, dims), 2)).astype(int)
    buf = BytesIO()
    image.crop((x, y, w, t)).save(buf, format="PNG")
    spec.assets[key + ".png"] = buf.getvalue()


def label_mesh(spec, key, r, h):
    # Map the photographed label around a curved physical container.
    spec.add_texture(name=key, type=mj.mjtTexture.mjTEXTURE_2D, file=key + ".png")
    material = spec.add_material(name=key, specular=0.15, shininess=0.4)
    material.textures[mj.mjtTextureRole.mjTEXROLE_RGB] = key
    vertices = []
    faces = []
    uv = []
    for i in range(32):
        a = i * np.pi / 16
        for z in [0, 1]:
            vertices.extend([-(r + 0.0005) * np.cos(a), -(r + 0.0005) * np.sin(a), h * (z - 0.5)])
            uv.extend([0.5 + 0.49 * np.sin(a), 1 - z])
        j = i * 2
        k = (j + 2) % 64
        faces.extend([j, k, j + 1, k, k + 1, j + 1])
    spec.add_mesh(
        name=key, uservert=vertices, userface=faces, usertexcoord=uv, inertia=mj.mjtMeshInertia.mjMESH_INERTIA_SHELL
    )


def _measured_pair(spec, geom, other, mu):
    # A pair overrides MuJoCo's max friction rule for this material pair only.
    # Preserve the original HEI solver parameters, summed margins and rolling friction.
    twist, roll = np.maximum(geom.friction, other.friction)[1:]
    spec.add_pair(
        geomname1=geom.name,
        geomname2=other.name,
        condim=6,
        solref=geom.solref,
        solimp=geom.solimp,
        margin=geom.margin + other.margin,
        friction=[mu, mu, twist, roll, roll],
    )


def build(
    layout,
    assets=ASSETS,
    fixtures=FIXTURES,
    *,
    inspection=None,
    mobile=False,
    seed=0,
    products=None,
    cad=True,
    bench=False,
    retail_pet=False,
    bottle_seed=None,
    upper_z=0.92,
):
    if retail_pet and (layout != "supermarket" or inspection is not None):
        raise ValueError("Mixed PET supermarket requires its own carton and no inspection labels")
    if not cad and (products is not None or layout != "sparse"):
        raise ValueError("Cylinder control only available for nominal sparse probe")
    if products is not None and products.keys() - cola.PRODUCTS.keys():
        raise ValueError("Unknown SKU")
    catalog = cola.PRODUCTS if products is None else cola.PRODUCTS | products
    if mj.__version__ != "3.5.0":
        raise RuntimeError("HEI requires MuJoCo 3.5.0 for retail scenes")
    if layout not in (*LAYOUTS, "supermarket", "retail_mjcf"):
        raise ValueError(layout)
    settings = json.loads(fixtures.read_text())
    cfg = settings["drinks" if layout in ("drinks", "retail_mjcf") else "pegboard"]
    if upper_z != 0.92:
        if not retail_pet or not 0.90 <= upper_z <= 1.22:
            raise ValueError("Mixed PET upper shelf height must be 0.90 to 1.22 m")
        delta = upper_z - cfg["levels"][2]
        cfg["levels"][2] = upper_z
        cfg["trays"] = [(y, z + delta) for y, z in cfg["trays"]]
        cfg["height"] += delta
    supply = settings["supply"]
    spec = mj.MjSpec.from_file(str(URDF))
    for setup in [
        scene._add_robot_cameras,
        scene._add_floor_and_sky,
        scene._add_lights,
        scene._add_table,
        scene._add_graspable_objects,
    ]:
        setup(spec)
    physics._configure_environment_contacts(spec, 1.0)
    cad_fingers(spec, URDF.parents[1] / "meshes", PREFIX.values())
    physics._add_robot_position_actuators(spec, 18.0)
    # Replace the debug props.
    for name in ["hei_table", *(o.body_name for o in scene.GRASPABLE_OBJECTS)]:
        spec.delete(spec.body(name))
    env = spec.worldbody.add_body(name="retail_fixture")
    spec.worldbody.add_light(
        name="retail_front_fill",
        pos=[-0.5, 0, 1.7],
        dir=[1, 0, -0.35],
        type=mj.mjtLightType.mjLIGHT_DIRECTIONAL,
        castshadow=False,
        ambient=[0.20] * 3,
        diffuse=[0.38] * 3,
        specular=[0.02] * 3,
    )
    x = cfg["front_x"]
    depth = cfg["depth"]
    back = x + depth
    width = cfg["bays"] * cfg["bay_width"]
    height = cfg["height"]
    box(env, [back, 0, height / 2], [0.016, width, height])
    for y in np.linspace(-width / 2, width / 2, cfg["bays"] + 1):
        box(env, [back - 0.02, y, height / 2], [0.05, 0.022, height])
    shelves = []
    for i, z in enumerate(cfg["levels"]):
        shelves.append(box(env, [x + depth / 2, 0, z - 0.012], [depth, width, 0.024], name=f"shelf_top_{i}"))
        box(env, [x - 0.004, 0, z - 0.02], [0.009, width, 0.038], GREEN)
        box(env, [x - 0.010, 0, z - 0.004], [0.004, width, 0.004], (0.53, 1, 0.62, 1), False)
    # A repeated geometric dot pattern shows the peg grid without thousands of colliders.
    tile = np.full((32, 32, 3), 232, dtype=np.uint8)
    i, j = np.indices((32, 32))
    tile[(i - 16) ** 2 + (j - 16) ** 2 < 12] = 65
    spec.add_texture(name="perforations", type=mj.mjtTexture.mjTEXTURE_2D, width=32, height=32, data=tile.flatten())
    mat = spec.add_material(name="board", texrepeat=[height / 0.05, width / 0.05])
    mat.textures[mj.mjtTextureRole.mjTEXROLE_RGB] = "perforations"
    box(
        env,
        [back - 0.009, 0, height / 2],
        [height, width, 0.001],
        WHITE,
        False,
        material="board",
        quat=[0.70710678, 0, 0.70710678, 0],
    )
    for y, z in cfg.get("trays", []):
        box(env, [back - 0.085, y, z], [0.15, 0.205, 0.008])
        box(env, [back - 0.156, y, z + 0.026], [0.008, 0.205, 0.055])
        for direction in [-1, 1]:
            box(env, [back - 0.085, y + direction * 0.10, z + 0.026], [0.15, 0.008, 0.055])
    photos = {}
    for source in () if layout == "retail_mjcf" else ("drinks", "pegboard"):
        with Image.open(assets / (source + ".jpg")) as photo:
            photos[source] = ImageOps.exif_transpose(photo).convert("RGB")
    created = set()
    count = 0

    sections = {}

    def prepare(key, package):
        if key != "fanta":
            label_texture(spec, key, photos)
        add_package_mesh(spec, key, package)
        created.add(key)

    def contacts(key, package):
        if key not in sections:
            sections[key] = []
            for i, section in enumerate(package.convex_sections()):
                mesh = f"{key}_section_{i}"
                spec.add_mesh(name=mesh, uservert=[v for point in package.rings(section) for v in point])
                sections[key].append((mesh, package.volume(section) / package.volume()))
        return sections[key]

    imported = []
    displays = []

    def item(key, px, py, z, fallen=False, stock=False, *, display="", yaw=0):
        nonlocal count
        if key not in catalog:
            if not cad or fallen:
                raise ValueError("Imported bottles require upright CAD placement")
            count += 1
            prefix = "hei_object_stock_" if stock else "hei_object_"
            if display:
                displays.append((key, display, px, py, z, yaw))
            else:
                imported.append((key, f"{prefix}{key}_{count}", px, py, z))
            return
        can = key in cola.CANS
        r, h, mass = {
            "jug": (0.054, 0.322, 4.1),
            "large": (0.043, 0.302, 1.55),
            "qoo": (0.027, 0.105, 0.25),
            "spring": (0.028, 0.175, 0.32),
        }.get(key, (0.031, 0.144, 0.34) if can else (0.031, 0.224, 0.52))
        package = catalog[key]
        if cad:
            r, h, mass = package.radius, package.height, package.mass
        label_h = h * (
            0.86 if can else 0.69 if key in {"pink", "green", "yellow", "coffee", "water", "brown", "juice"} else 0.41
        )
        if key not in created:
            if cad:
                prepare(key, package)
            else:
                label_texture(spec, key, photos)
                label_mesh(spec, key, r, label_h)
                created.add(key)
        count += 1
        name = ("hei_object_stock_" if stock else "hei_object_") + f"{key}_{count}"
        if display:
            name = "hei_object_" + display
        body = spec.worldbody.add_body(
            name=name,
            pos=[px, py, z + (0.001 + r if fallen else 0.001 + h / 2)],
            quat=[0.70710678, 0.70710678, 0, 0] if fallen else [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)],
        )
        body.add_freejoint(name=name + "_free")

        if layout == "supermarket":
            body.sleep = mj.mjtSleepPolicy.mjSLEEP_INIT if display else mj.mjtSleepPolicy.mjSLEEP_NEVER

        def cyl(radius, length, center, color, weight=0):
            g = body.add_geom(
                type=mj.mjtGeom.mjGEOM_CYLINDER,
                size=[radius, length / 2, 0],
                pos=[0, 0, center],
                rgba=[*color, 1],
                mass=weight,
                contype=0,
                conaffinity=0,
            )
            if weight:
                physics._enable_contact(g, friction=(1.0, 0.02, 0.002), condim=6)

        if cad:
            for mesh, fraction in contacts(key, package):
                g = body.add_geom(
                    name=f"{name}_{mesh}",
                    type=mj.mjtGeom.mjGEOM_MESH,
                    meshname=mesh,
                    pos=[0, 0, -h / 2],
                    rgba=[0, 0, 0, 0],
                    mass=mass * fraction,
                )
                physics._enable_contact(g, friction=(1.0, 0.02, 0.002), condim=6)
                if package.friction is not None:
                    for shelf in shelves:
                        _measured_pair(spec, g, shelf, package.friction)
                if package.pad_friction is not None:
                    for prefix in PREFIX.values():
                        for finger in "LR":
                            pad = spec.geom(f"{prefix}_end_link_{finger}_finger_contact_pad")
                            _measured_pair(spec, g, pad, package.pad_friction)
        elif can:
            cyl(r, h, 0, (0.67, 0.69, 0.7), mass)
            cyl(r * 0.94, 0.003, h * 0.5, (0.45, 0.47, 0.5))
        else:
            color = COLORS.get(key, (0.86, 0.54, 0.18))
            cyl(r, 0.76 * h, -0.12 * h, color, 0.89 * mass)
            cyl(r * 0.79, 0.09 * h, 0.305 * h, color, 0.07 * mass)
            cyl(0.014, 0.15 * h, 0.425 * h, color, 0.04 * mass)
            cap = (
                (0.24, 0.1, 0.57)
                if key == "spring"
                else (0.85, 0.02, 0.02)
                if key in ("cola", "jug")
                else (0.09, 0.12, 0.16)
                if key in ("tea", "dark")
                else (0.95, 0.74, 0.05)
            )
            cyl(0.016, 0.017, 0.5 * h - 0.0075, cap)
        body.add_geom(
            type=mj.mjtGeom.mjGEOM_MESH,
            name=display,
            meshname="store_" + key if cad else key,
            material="store_" + key if cad else key,
            contype=0,
            conaffinity=0,
            mass=0,
            pos=[0, 0, -h / 2 if cad else 0 if can else -0.01 * h],
        )

    if layout == "retail_mjcf":
        skus = list(retail_mjcf.catalog())
        # Tall bottles fit below the first two shelves or on the top deck.
        small = ["Coke375", "REN2304-00381", "REN2305-00065"]
        for level, z in enumerate(cfg["levels"]):
            row = small * 5 if level in (2, 3) else skus
            for y, key in zip(np.linspace(0.78, -0.78, len(row)), row, strict=True):
                for offset in cfg["depth_offsets"]:
                    item(key, x + offset, y, z)
    elif layout == "drinks":
        for z, row in zip(cfg["levels"], cfg["rows"], strict=True):
            products = row.split()
            radii = [catalog[k].radius if k != "-" else 0.031 for k in products]
            gap = (width - 0.05 - 2 * sum(radii)) / (len(products) - 1)
            if gap < 0:
                raise ValueError("shelf over capacity")
            edge = width / 2 - 0.025
            for key, radius in zip(products, radii, strict=True):
                y = edge - radius
                edge = y - radius - gap
                if key != "-":
                    for offset in cfg["depth_offsets"]:
                        item(key, x + offset, y, z)
    elif layout == "pegboard":
        low, mid, high = cfg["levels"]
        box(env, [x + 0.18, 0.302, high + 0.09], [0.31, 0.27, 0.18], (0.58, 0.36, 0.18, 1))
        box(env, [x + 0.17, 0.04, low + 0.106], [0.3, 0.32, 0.21], (0.59, 0.35, 0.17, 1))
        box(env, [x + 0.021, 0.302, high + 0.09], [0.004, 0.27, 0.035], (0.83, 0.46, 0.10, 1), False)
        box(env, [x + 0.018, 0.327, high + 0.114], [0.002, 0.071, 0.072], WHITE, False)
        box(env, [back - 0.063, -0.245, 1.598], [0.108, 0.073, 0.006])
        item("spring", back - 0.065, -0.245, 1.601)
        for cy in [0.31, -0.325]:
            env.add_geom(
                type=mj.mjtGeom.mjGEOM_CYLINDER,
                pos=[x + 0.13, cy, mid + 0.06],
                size=[0.038, 0.06, 0],
                rgba=[0.08, 0.16, 0.31, 1] if cy < 0 else [0.39, 0.68, 0.19, 1],
                condim=4,
            )
            env.add_geom(
                type=mj.mjtGeom.mjGEOM_CYLINDER,
                pos=[x + 0.13, cy, mid + 0.122],
                size=[0.042, 0.006, 0],
                rgba=WHITE,
                condim=4,
            )
        for y in [-0.23, -0.15, -0.07, 0.01]:
            item("juice", x + 0.16, y, mid)
        for y in [0.25, 0.33]:
            item("spring", x + 0.15, y, low)
        item("spring", x + 0.1, -0.32, high)
        item("lager", x + 0.095, -0.08, high)
        item("spring", x + 0.1, 0.045, high, True)
        item("spring", x + 0.245, -0.205, high, True)
        item("spring", x + 0.20, -0.28, low, True)
        item("juice", x - 0.18, -0.34, 0, True)
        item("spring", x - 0.08, 0.25, 0, True)
    else:
        low, mid, high = cfg["levels"]
        # Positions use distance from the shelf lip and lateral position in metres.
        if inspection is not None:
            # Shelf-edge tags stay visible even when the facing is sold out.
            for name, color in (("A", (0.02, 0.9, 0.9, 1)), ("B", (0.9, 0.02, 0.9, 1))):
                lateral = 0.07 if inspection["left"] == name else -0.07
                box(env, [x - 0.014, lateral, high - 0.02], [0.004, 0.05, 0.026], color, False)
            target_y = 0.07 if inspection["target"] == inspection["left"] else -0.07
            # Keep the third bottle clear of the hanging tray at x=0.780 m.
            for position, key in enumerate(inspection["lane"]):
                item(key, x + 0.075 + 0.090 * position, target_y, high)
            for y, key in inspection["neighbors"]:
                item(key, x + 0.1, y, high)
            for y in [-0.25, 0, 0.25]:
                item("spring", x + 0.13, y, mid)
        elif layout == "restock":
            for z, sku in zip((low, mid, high), ("juice", "spring", "lager"), strict=True):
                for distance in (0.09, 0.19, 0.29):
                    for y in (-0.36, -0.28, -0.20, 0.04, 0.12, 0.28, 0.36):
                        if distance > 0.09 or y not in (-0.20, 0.04, 0.28):
                            item(sku, x + distance, y, z)
        elif layout == "fallen":
            for z in (low, mid, high):
                for y, sku in ((-0.29, "spring"), (-0.04, "juice"), (0.24, "lager")):
                    item(sku, x + 0.08, y, z, True)
                    item(sku, x + 0.22, y, z)
            item("spring", x - 0.09, 0.22, 0, True)
        elif layout == "occluded":
            for z, center in ((mid, -0.20), (high, 0.14)):
                box(env, [x + 0.095, center, z + 0.10], [0.17, 0.30, 0.20], (0.60, 0.37, 0.21, 1))
                for y in (center - 0.09, center, center + 0.09):
                    item("spring", x + 0.25, y, z)
                for y in (-center, -center + 0.08):
                    item("juice", x + 0.075, y, z)
                    item("lager", x + 0.20, y, z)
            for y in (-0.28, 0, 0.28):
                item("juice", x + 0.12, y, low)
        else:
            item("lager", x + 0.12, -0.28, low)
            item("spring", x + 0.08, 0.24, mid)
            item("juice", x + 0.16, -0.22, high)
            item("spring", x + 0.08, 0.31, high)
        # The two lowest hanging trays have enough clearance for a can.
        for y, z in cfg["trays"][-2:]:
            item("lager", back - 0.085, y, z + 0.004)
    # A floor carton, open at the top. Its inventory has independent free joints.
    cx, cy = supply["center"]
    length, width, height = supply["size"]
    t = 0.008
    kraft = (0.63, 0.40, 0.21, 1)
    if bench:
        if layout != "sparse" or mobile:
            raise ValueError("Bench requires the parked sparse scene")
        box(env, [cx, cy, 0.2], [0.3, 0.3, 0.4], name="stock_floor")
        item("cola", cx, cy, 0.4, stock=True)
    else:
        box(env, [cx, cy, t / 2], [length, width, t], kraft, name="stock_floor")
        for sign in (-1, 1):
            box(env, [cx + sign * (length - t) / 2, cy, height / 2], [t, width, height], kraft)
            box(env, [cx, cy + sign * (width - t) / 2, height / 2], [length - 2 * t, t, height], kraft)
        rows = inspection.get("carton", supply["contents"]) if inspection is not None else supply["contents"]
        if layout == "retail_mjcf" or retail_pet:
            rows = retail_mjcf.carton()
        for i, row in enumerate(rows):
            keys = row.split()
            for j, key in enumerate(keys):
                px = cx + ((i + 0.5) / len(rows) - 0.5) * (length - 2 * t)
                py = cy + (0.5 - (j + 0.5) / len(keys)) * (width - 2 * t)
                item(key, px, py, t, stock=True)
    if layout == "supermarket":
        for key in DRINKS:
            if key not in created:
                prepare(key, catalog[key])
        spec.option.enableflags |= mj.mjtEnableBit.mjENBL_SLEEP
        if mobile:
            spec.body("base_footprint").sleep = mj.mjtSleepPolicy.mjSLEEP_NEVER
        add_supermarket(spec, env, item, seed=seed, retail_pet=retail_pet, upper_z=upper_z)
    if imported:
        retail_mjcf.attach(spec, imported, displays=displays, bottle_seed=bottle_seed)
    spec.option.timestep = 0.002
    spec.option.integrator = mj.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mj.mjtCone.mjCONE_ELLIPTIC
    spec.option.iterations = 80
    spec.option.ls_iterations = 20
    if mobile:
        # Prescribed chassis translation must carry velocity into contact dynamics.
        for axis, name in (([1, 0, 0], "base_x"), ([0, 1, 0], "base_y")):
            spec.body("base_footprint").add_joint(name=name, type=mj.mjtJoint.mjJNT_SLIDE, axis=axis)
        spec.body("base_footprint").add_joint(name="base_yaw", type=mj.mjtJoint.mjJNT_HINGE, axis=[0, 0, 1])
        if layout == "supermarket":
            from ..restocking.drive import add_base_motors

            add_base_motors(spec)
    couple(spec, PREFIX.values())
    model = spec.compile()
    original = model.geom_contype != 0
    physics._apply_physics_contact_masks(model)
    for i in range(1, model.nbody):
        name = model.body(i).name
        if not name.startswith(("hei_object_", "slosh_")):
            model.body_gravcomp[i] = 1.0
        if name.startswith("cooler_door_"):
            start = model.body_geomadr[i]
            geoms = slice(start, start + model.body_geomnum[i])
            model.geom_contype[geoms] = 16
            model.geom_conaffinity[geoms] = 1 | 2 | 4 | 8 | 16
        if name == "retail_fixture":
            for geom in np.flatnonzero(model.geom_bodyid == i):
                if model.geom_condim[geom] == 4:
                    model.geom_contype[geom] = 1
                    model.geom_conaffinity[geom] = 6
    if layout == "supermarket":
        # Restore only URDF collision meshes. Keep the CAD fingers and avoid
        # robot self-collision or double contacts with the duplicate visual meshes.
        for i in np.flatnonzero(
            original & (model.geom_bodyid > 0) & (model.geom_bodyid < model.body("retail_fixture").id)
        ):
            link = model.body(model.geom_bodyid[i]).name
            if link not in physics.FINGER_BODIES:
                model.geom_contype[i] = 8
                model.geom_conaffinity[i] = 1 if link.endswith(("_link6", "_wrist_camera_link")) else 5
        for body, geom in [(model.body_contype, model.geom_contype), (model.body_conaffinity, model.geom_conaffinity)]:
            body[:] = 0
            np.bitwise_or.at(body, model.geom_bodyid, geom)
    return model
