"""Render a self-contained tour of the HEI supermarket in MuJoCo."""

import argparse
import base64
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from hei_robot_mujoco_zmq_protocol import CAMERA_NAMES
from PIL import Image

from .resources import TEMPLATES
from .scenes.retail import build
from .scenes.scenarios import scenario
from .sim import Station
from .visualization.media import encode


def exterior(station):
    model = station.model
    model.vis.global_.offwidth, model.vis.global_.offheight = 1280, 720
    cam = mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    with mj.Renderer(model, width=1280, height=720, max_geom=station.model.ngeom + 100) as renderer:

        def shot(center, azimuth, elevation, distance, fovy=45):
            cam.lookat[:] = center
            cam.azimuth, cam.elevation, cam.distance = azimuth, elevation, distance
            model.vis.global_.fovy = fovy
            renderer.update_scene(station.data, camera=cam)
            return encode(Image.fromarray(renderer.render()))

        # Move the camera along the opposite shelf. Keep the work bay in view
        # and widen the lens at the closest point to fit the robot.
        tour = []
        for y in np.linspace(-3.2, 3.2, 41):
            offset = np.array([1.19, -0.86 * y, -0.78])
            distance = np.linalg.norm(offset)
            tour.append(
                shot(
                    [0.14, 0.14 * y, 0.86],
                    np.degrees(np.arctan2(offset[1], offset[0])),
                    np.degrees(np.arcsin(offset[2] / distance)),
                    distance,
                    44 + 29 * np.exp(-0.65 * y * y),
                )
            )
        return dict(
            tour=tour,
            fresh=shot([2.52, 2.86, 1.09], 80, -18, 1.94, 56),
            bins=shot([2.5, 2.77, 0.82], 110, -52, 1.33, 53),
            till=shot([2.34, -2.91, 1.06], -83, -13, 2.27, 57),
            cold=shot([3.88, -1.12, 1.14], -15, -6, 1.84, 74),
            market=shot([2.5, 1.62, 1.19], 62, -14, 3.04, 61),
            wide=shot([0, 0, 0.95], 90, -12, 3.28),
            robot=shot([0.13, 0, 0.85], 52, -16, 2.0, 57),
            shelf=shot([0.53, 1.17, 1.05], -21, -9, 1.06, 52),
            variety=shot([0.55, -1.05, 1.05], 6, -5, 1.16, 60),
            promo=shot([0.21, 3.09, 0.81], 65, -18, 0.83),
            coffee=shot([0.51, 2.25, 0.82], -9, -9, 1.18, 54),
            stock=shot([0.17, -0.76, 0.12], 13, -63, 0.96),
        )


def cameras(station):
    with mj.Renderer(station.model, width=640, height=480, max_geom=station.model.ngeom + 100) as renderer:
        views = {}
        for name in CAMERA_NAMES:
            renderer.update_scene(station.data, camera=name)
            views[name] = encode(Image.fromarray(renderer.render()))
        return views


def render(seed, *, retail_pet=False):
    model = build(
        "supermarket", mobile=True, inspection=None if retail_pet else scenario(35)[1], seed=seed, retail_pet=retail_pet
    )
    station = Station("left", model=model)
    props = sum(model.geom(i).name.startswith("store_product_") for i in range(model.ngeom))
    stock = sum(name.startswith("hei_object_stock_") for name in station.objects.values())
    counts = dict(props=props, shelf=len(station.objects) - stock - props, carton=stock)
    if retail_pet:
        names = [model.geom(i).name for i in range(model.ngeom)]
        counts["pet_displays"] = sum(n.startswith(("store_product_Coke375_", "store_product_REN")) for n in names)
        from .supermarket import DRINKS

        drink_prefixes = tuple(f"store_product_{k}_" for k in DRINKS)
        counts["drink_displays"] = counts["pet_displays"] + sum(n.startswith(drink_prefixes) for n in names)
    views = exterior(station)
    views["rack"] = cameras(station)
    result = station.move_base(dy=0.15, dyaw=-1.38)
    if result["status"] != "completed":
        raise RuntimeError(result)
    result = station.set_lift(-650)
    if result["status"] != "completed":
        raise RuntimeError(result)
    views["carton"] = cameras(station)
    return dict(**views, counts=counts, seed=seed, version=mj.__version__)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--pick-replay", type=Path, help="Embed the separate Coke375 pick MP4")
    parser.add_argument("--retail-pet", action="store_true")
    args = parser.parse_args()
    scene = render(args.seed, retail_pet=args.retail_pet)
    if args.pick_replay:
        scene["replay"] = "data:video/mp4;base64," + base64.b64encode(args.pick_replay.read_bytes()).decode()
    template = (TEMPLATES / "store_view.html").read_text(encoding="utf-8")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(template.replace("/*SCENE*/", json.dumps(scene)), encoding="utf-8")
    print(args.out, args.out.stat().st_size, "bytes", scene["counts"])
