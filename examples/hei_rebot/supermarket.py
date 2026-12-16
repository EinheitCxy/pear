"""Static merchandise and contact shelving around the HEI restocking bay."""

from io import BytesIO
from math import cos, pi, sin
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .scenes.geometry import box

STEEL = (0.73, 0.74, 0.73, 1)
BLUE = (0.015, 0.27, 0.65, 1)
YELLOW = (0.91, 0.66, 0.055, 1)
DARK = (0.18, 0.19, 0.21, 1)
CANS = {"lager": 0.14, "beer": 0.14, "pinkcan": 0.15, "redcan": 0.12, "orange": 0.12, "qoo": 0.112, "can": 0.15}
CAPS = {"green":"#ffda18","sprite":"#20965c","tea":"#292625","water":"#123c92","pink":"#bc932b","yellow":"#d8ac26","brown":"#75412f","soda":"#ffaf12","dark":"#f9eeee"}
DRINKS = ("cola", "zero", "spring", "juice", *CAPS, *CANS)

# Four adjacent facings per block, bottom to top. The two bays flank the robot.
BAYS = (
    (("dark","tea","sprite","cola"), ("orange","redcan","water","qoo"),
     ("cola","zero","pink","yellow"), ("zero","cola","sprite","green"),
     ("pinkcan","brown","can","water"), ("soda","tea","green","sprite")),
    (("sprite","cola","dark","tea"), ("tea","qoo","redcan","orange"),
     ("water","zero","cola","green"), ("sprite","cola","zero","soda"),
     ("brown","pink","yellow","pinkcan"), ("green","beer","zero","cola")),
)


def _texture(spec, key, image, **kwargs):
    spec.add_texture(
        name=key,
        type=mj.mjtTexture.mjTEXTURE_2D,
        width=image.width,
        height=image.height,
        data=np.asarray(image, dtype=np.uint8).ravel(),
    )
    mat = spec.add_material(name=key, **kwargs)
    mat.textures[mj.mjtTextureRole.mjTEXROLE_RGB] = key


def _card(title, line, color, ink):
    image = Image.new("RGB", (256, 112), color)
    draw = ImageDraw.Draw(image)
    draw.rectangle((5, 5, 250, 106), outline=ink, width=2)
    draw.text((128, 25), title, font=ImageFont.load_default(size=20), fill=ink, anchor="mm")
    draw.text((128, 70), line, font=ImageFont.load_default(size=60), fill=ink, anchor="mm")
    return image


def _package(key, color, index):
    image = Image.new("RGB", (192, 224), color)
    draw = ImageDraw.Draw(image)
    cream = "#fff7df"
    draw.ellipse((-54, -60, 204, 112), fill=cream)
    draw.text((92, 34), "E V E R Y D A Y", font=ImageFont.load_default(size=14), fill=color, anchor="mm")
    draw.text((92, 72), key, font=ImageFont.load_default(size=42), fill=color, anchor="mm")
    if index < 6:
        for j in range(5):
            a = j * 2 * pi / 5
            x, y = 95 + 24 * cos(a), 152 + 23 * sin(a)
            draw.ellipse((x - 15, y - 15, x + 15, y + 15), fill="#e2f9fd", outline=cream, width=3)
        draw.ellipse((81, 137, 109, 165), fill="#ffcf2c")
    else:
        draw.ellipse((35, 126, 150, 186), fill="#dfd8bc")
        draw.ellipse((42, 128, 142, 172), fill=cream)
        for j in range(12):
            x, y = 61 + (j * 7) % 69, 137 + j * 17 % 26
            draw.ellipse((x, y, x + 7, y + 6), fill="#c78f49")
    draw.text(
        (96, 205),
        "SOFT TISSUE   /   4 PACK" if index < 6 else "ORIGINAL   /   500 g",
        font=ImageFont.load_default(size=13),
        fill=cream,
        anchor="mm",
    )
    return image


def _bottle(spec, key, can):
    # One mesh per SKU, reused at every facing. UVs wrap a photographed
    # label around the middle, leaving a coloured shoulder and cap above.
    label = Image.open(BytesIO(spec.assets[key + ".png"])).convert("RGB")
    color = label.resize((1, 1)).getpixel((0, 0))
    image = Image.new("RGB", (96, 192), color)
    image.paste(label.resize((96, 174 if can else 120)), (0, 9 if can else 54))
    draw = ImageDraw.Draw(image)
    if key in ("cola", "zero"):
        # Contour PET bottle. Keep the photographed Chinese label on the front.
        image = Image.new("RGB", (128, 384), "#351718")
        draw = ImageDraw.Draw(image)
        draw.rectangle((0, 0, 127, 71), fill="#948888")
        cap = "#d90c1c" if key == "cola" else "#201f28"
        draw.rectangle((0, 0, 127, 28), fill=cap)
        draw.rectangle((0, 32, 127, 35), fill=cap)
        image.paste(label.resize((128, 95)), (0, 135))
        profile = [
            (0, 0.80),
            (0.018, 0.94),
            (0.055, 1),
            (0.15, 0.96),
            (0.28, 0.82),
            (0.34, 0.85),
            (0.40, 0.98),
            (0.43, 1),
            (0.66, 1),
            (0.72, 0.965),
            (0.76, 0.88),
            (0.82, 0.61),
            (0.86, 0.44),
            (0.89, 0.44),
            (0.895, 0.54),
            (0.905, 0.54),
            (0.91, 0.44),
            (0.925, 0.44),
            (0.93, 0.49),
            (0.99, 0.49),
            (1, 0.45),
        ]
    elif can:
        draw.rectangle((0, 0, 95, 8), fill="#b8b8b8")
        draw.rectangle((0, 183, 95, 191), fill="#a8a8a8")
        profile = [(0, 0.88), (0.04, 1), (0.92, 1), (0.965, 0.90), (1, 0.91)]
    else:
        draw.rectangle((0, 0, 95, 16), fill=CAPS.get(key, "#eae9de"))
        profile = [(0, 0.9), (0.05, 1), (0.72, 1), (0.8, 0.88), (0.89, 0.41), (0.92, 0.48), (1, 0.48)]
    name = "store_" + key
    _texture(spec, name, image, specular=0.32, shininess=0.45)
    vertices, uv, faces = [], [], []
    height = (
        CANS[key] if can else {"cola": 0.224, "zero":0.224, "spring": 0.175, "juice": 0.20, "green": 0.245, "tea": 0.215}.get(key, 0.22)
    )
    n = 32 if key in ("cola","zero") else 16
    for j, (z, radius) in enumerate(profile):
        for i in range(n):
            a = i * 2 * pi / n
            vertices.extend([-0.031 * radius * cos(a), -0.031 * radius * sin(a), height * z])
            uv.extend([0.5 + 0.49 * sin(a), 0.992 - 0.984 * z])
            if j:
                p, q = n * (j - 1) + i, n * (j - 1) + (i + 1) % n
                faces.extend([p, q, p + n, q, q + n, p + n])
    top = (len(profile) - 1) * n
    for i in range(1, n - 1):
        faces.extend([0, i + 1, i, top, top + i, top + i + 1])
    spec.add_mesh(name=name, uservert=vertices, userface=faces, usertexcoord=uv)


WALL_LEVELS = (0.08, 0.55, 0.87, 1.15, 1.43, 1.79)
SCANS = ("pods", "coffee", "mocha", "cereal")


def _display_assets(spec):
    root = Path(__file__).with_name("store_assets")
    for key in ("steel", *SCANS):
        name = "display_" + key
        with Image.open(root / (key + ".jpg")) as image:
            _texture(spec, name, image, specular=0.16, shininess=0.42)
        with np.load(root / (key + ".npz")) as mesh:
            vertices = mesh["v"]
            if key == "steel":
                # Match the five original deck tops to the existing collision planes.
                vertices[:, 2] = np.interp(
                    vertices[:, 2],
                    [-0.011, 1.329, 6.386, 11.45, 16.512, 21.299, 21.395],
                    [0, *WALL_LEVELS[:5], WALL_LEVELS[4] + 0.006],
                )
            spec.add_mesh(
                name=name,
                uservert=vertices.ravel(),
                userface=mesh["f"].ravel(),
                usertexcoord=mesh["uv"].ravel(),
                inertia=mj.mjtMeshInertia.mjMESH_INERTIA_SHELL,
            )


def add_supermarket(spec, env, *, seed=0):
    """Extend the sparse bay using the photographed drink labels."""

    _display_assets(spec)
    rng = np.random.default_rng(seed)
    spec.visual.map.znear = 0.001
    spec.visual.headlight.diffuse = [0.29, 0.29, 0.29]
    spec.light("hei_key_light").diffuse = [0.36, 0.36, 0.37]
    drinks = DRINKS
    for key in drinks:
        _bottle(spec, key, key in CANS)
    packs = ("SOFT", "PURE", "BLOOM", "FRESH", "CLEAN", "LIME", "MILK", "OATS", "COCOA", "MINT")
    colors = (
        "#225593",
        "#288d8e",
        "#be5479",
        "#439acb",
        "#3350a8",
        "#6b9e30",
        "#59a4ba",
        "#b3792d",
        "#8b3832",
        "#2b8761",
    )
    for i, (key, color) in enumerate(zip(packs, colors, strict=True)):
        _texture(spec, key, _package(key, color, i), specular=0.22, shininess=0.5)
    for i, price in enumerate(("3.99", "4.50", "6.90", "9.99", "12.99", "15.90", "19.90", "29.99")):
        _texture(spec, f"price{i}", _card("MARKET   /   01", price, "#fffce9" if i % 2 else "#ffd416", "#121934"))
    for i, title in enumerate(("DRINKS", "CARE", "FOOD", "SAVE")):
        _texture(spec, title, _card(f"MARKET   /   0{i + 1}", title, "#045bbc", "#ffffff"))
    tile = np.clip(rng.normal(0, 3, (128, 128, 1)) + [180, 175, 165], 0, 255).astype(np.uint8)
    tile[0, :] = tile[:, 0] = 85
    _texture(spec, "store_tile", Image.fromarray(tile), texuniform=True, texrepeat=[5, 5], specular=0.08)
    spec.geom("hei_ground").material = "store_tile"

    count = 0
    fixtures = 0

    def display(key, pos, yaw, name):
        env.add_geom(
            type=mj.mjtGeom.mjGEOM_MESH,
            name=name,
            meshname="display_" + key,
            material="display_" + key,
            pos=pos,
            quat=[cos(yaw / 2), 0, 0, sin(yaw / 2)],
            contype=0,
            conaffinity=0,
            mass=0,
        )

    def product(key, x, y, z, yaw=0):
        nonlocal count
        count += 1
        name = f"store_product_{key}_{count}"
        a = yaw + (rng.uniform(-0.33, 0.33) if key in drinks else rng.uniform(-0.068, 0.068))
        quat = [cos(a / 2), 0, 0, sin(a / 2)]
        if key in SCANS:
            display(key, [x, y, z], yaw - pi / 2, name)
        elif key in drinks:
            env.add_geom(
                type=mj.mjtGeom.mjGEOM_MESH,
                name=name,
                meshname="store_" + key,
                material="store_" + key,
                pos=[x, y, z],
                quat=quat,
                contype=0,
                conaffinity=0,
                mass=0,
            )
        else:
            h = (0.159, 0.207, 0.182, 0.235)[packs.index(key) % 4]
            panel(x, y, z + h / 2, 0.14, 0.168, h, a, key, name=name)

    def panel(x, y, z, depth, width, height, a, mat, **kwargs):
        # Box 2D UVs lie on the local XY plane. Local +Z faces out of the shelf.
        c, s = cos(a / 2) / 2, sin(a / 2) / 2
        box(
            env,
            [x, y, z],
            [width, height, depth],
            contact=False,
            material=mat,
            quat=[c + s, c + s, s - c, s - c],
            **kwargs,
        )

    def rack(x, y, yaw, kinds, depth_rows=2, low=False, bay=None):
        nonlocal fixtures
        c, s = round(cos(yaw)), round(sin(yaw))
        levels = (0.11, 0.49, 0.89, 1.26) if low else WALL_LEVELS
        height = 1.55 if low else 2.08

        def point(d, u):
            return x + c * d - s * u, y + s * d + c * u

        def beam(d, u, z, depth, width, height, color=STEEL, solid=False):
            nonlocal fixtures
            dims = (depth, width) if c else (width, depth)
            if solid:
                fixtures += 1
            box(env, [*point(d, u), z], [*dims, height], color, solid, name=f"store_rack_{fixtures}" if solid else "")

        beam(0.443, 0, height / 2, 0.014, 1.2, height, solid=True)
        beam(0.22, 0, 0.03, 0.42, 1.18, 0.06, DARK, True)
        for u in (-0.58, 0.58):
            beam(0.410, u, height / 2, 0.05, 0.032, height)
        if not low:
            display("steel", [*point(0.215, 0), 0], yaw, f"store_frame_{fixtures}")
        for i, z in enumerate(levels):
            beam(0.215, 0, z - 0.012, 0.43, 1.20, 0.024, STEEL if low or i == 5 else (0, 0, 0, 0), solid=True)
            beam(-0.006, 0, z - 0.020, 0.012, 1.20, 0.044, YELLOW)
            kind = kinds[i % len(kinds)]
            bottles = kind in drinks
            slots, group = (16, 4) if bottles else (6, 2)
            for j in range(slots):
                u = 0.56 - (j + 0.5) * 1.12 / slots
                if j % group == 0:
                    if bay is not None:
                        key = bay[i][j // group]
                    else:
                        key = kind if j == 0 else rng.choice(drinks if bottles else kinds)
                    panel(*point(-0.014, u - 0.08), z - 0.020, 0.003, 0.082, 0.037, yaw, f"price{rng.integers(8)}")
                for k in range(depth_rows):
                    if rng.random() < 0.075:
                        continue
                    d = (0.051 + k * 0.091 if bottles else 0.09 + k * 0.174) + rng.uniform(-0.008, 0.012)
                    if low and kinds[0] == "MILK":
                        key = ("pods", "coffee", "mocha")[i % 3]
                    product(key, *point(d, u + rng.uniform(-0.002, 0.002)), z, yaw)
        title = "DRINKS" if kinds[0] in drinks else "CARE" if kinds[0] == "SOFT" else "FOOD"
        panel(*point(0.42, 0), height + 0.1, 0.025, 1.17, 0.20, yaw, title)
        if low:
            for u in (-0.59, 0.59):
                beam(0.21, u, height / 2, 0.42, 0.02, height, BLUE, True)

    # Leave the three central inspection slots and both front pick lanes clear.
    for y in np.arange(-0.385, 0.39, 0.07):
        product("beer" if y < 0 else "lager", 0.850, y, 0.92)
        if abs(y + 0.22) > 0.072 and abs(y) > 0.065:
            key = "sprite" if y > 0.18 else "spring" if y > 0.05 else "cola"
            product(key, rng.uniform(0.712, 0.738), y, 0.92)
        for z in (0.10, 0.50):
            product(rng.choice(drinks), 0.815, y, z)
    for y in (-0.397, 0.397):
        for x in (0.55, 0.637):
            product("green" if y > 0 else "juice", x, y, 0.92)
    for z in (0.10, 0.50, 0.92):
        for y in (-0.37, -0.18, 0.04, 0.24, 0.39):
            panel(0.476, y, z - 0.021, 0.003, 0.082, 0.036, 0, f"price{rng.integers(8)}")

    for sign in (-1, 1):
        rack(0.49, sign * 1.05, 0, drinks, 3, bay=BAYS[1 if sign > 0 else 0])
        rack(0.49, sign * 2.25, 0, packs[6:], low=True)
        for x in (-1.45, -0.25, 0.95):
            rack(x, sign * 4.10, sign * pi / 2, packs[:6] if x < 0 else drinks)
        for y in (-1.8, -0.6, 0.6, 1.8):
            rack(3.88 * sign, y, 0 if sign > 0 else pi, packs[:6] if y > 0 else drinks)
    for i in range(-2, 3):
        rack(-1.20, 1.2 * i, pi, packs[:6] if i else drinks, low=abs(i) == 2)

    # Low promotional islands and suspended price signs across the cross aisle.
    for sign in (-1, 1):
        x, y = 0.21, sign * 3.45
        fixtures += 1
        box(env, [x, y, 0.35], [1.1, 1.1, 0.70], BLUE, name=f"store_rack_{fixtures}")
        box(env, [x, y, 0.691], [1.12, 1.12, 0.02], STEEL, False)
        for a in (sign * pi / 2, 0, pi):
            panel(x - 0.555 * cos(a), y - 0.555 * sin(a), 0.37, 0.008, 0.98, 0.42, a, "SAVE")
        if sign == 1:
            for row in range(3):
                for col in range(12):
                    product("cola" if col < 8 else "zero", x + (col - 5.5) * 0.079, y - 0.43 + row * 0.088, 0.701, pi / 2)
        else:
            for i in range(5):
                for j in range(6):
                    product("cereal" if i < 3 else "pods", x + (i - 2) * 0.21, y + (j - 2.5) * 0.166, 0.701, 0)
        for u in (-0.27, 0.27):
            box(env, [x + u, y, 2.84], [0.008, 0.008, 1.12], DARK, False)
        panel(x, y, 2.11, 0.028, 0.90, 0.39, sign * pi / 2, "price6")
        box(env, [sign * 2.64, 0, 1.75], [0.34, 0.34, 3.5], STEEL, name=f"store_pillar_{sign}")

    # Perimeter, exposed joists and continuous strip lighting.
    for sign in (-1, 1):
        box(env, [sign * 4.5, 0, 1.75], [0.10, 9.2, 3.5], STEEL, False)
        box(env, [0, sign * 4.62, 1.75], [9.0, 0.10, 3.5], STEEL, False)
    box(env, [0, 0, 3.53], [9.0, 9.2, 0.06], DARK, False)
    spec.add_material(name="store_lamp", emission=1)
    for j in range(-4, 5):
        box(env, [0, j, 3.37], [9.0, 0.065, 0.20], STEEL, False)
    for j in range(-3, 4):
        box(env, [1.3 * j, 0, 3.20], [0.09, 9.0, 0.07], STEEL, False)
        box(env, [1.3 * j, 0, 3.16], [0.072, 9.0, 0.015], contact=False, material="store_lamp")
