"""Build a portable spin viewer from two exported HEI simulations."""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image

from .resources import TEMPLATES
from .scenes.retail import ASSETS, LAYOUTS, build
from .visualization.media import encode


def render(folder, assets):
    report = json.loads((folder / "report.json").read_text())
    model = build(folder.name, assets) if report["compact"] else mj.MjModel.from_binary_path(str(folder / "scene.mjb"))
    data = mj.MjData(model)
    with np.load(folder / "settled.npz") as state:
        for name in ("qpos", "qvel", "ctrl"):
            getattr(data, name)[:] = state[name]
    mj.mj_forward(model, data)
    model.vis.global_.offwidth = 1280
    model.vis.global_.offheight = 960
    camera = mj.MjvCamera()
    mj.mjv_defaultCamera(camera)
    camera.lookat[:] = [0.39, 0, 0.89]
    camera.distance = 3.35
    camera.elevation = -22
    frames = []
    with mj.Renderer(model, height=960, width=1280) as renderer:
        for angle in range(0, 360, 5):
            camera.azimuth = angle
            renderer.update_scene(data, camera=camera)
            frames.append(encode(Image.fromarray(renderer.render())))
        camera.elevation = -89
        camera.azimuth = 0
        renderer.update_scene(data, camera=camera)
        top = encode(Image.fromarray(renderer.render()))
        camera.lookat[:] = model.geom("stock_floor").pos
        camera.lookat[:] += model.body(model.geom("stock_floor").bodyid[0]).pos
        camera.lookat[2] = 0.10
        camera.elevation = -68
        camera.distance = 0.97
        renderer.update_scene(data, camera=camera)
        stock = encode(Image.fromarray(renderer.render()))
    views = {}
    for key in ("overview", "front", "left_wrist", "right_wrist"):
        with Image.open(folder / f"{key}.png") as image:
            views[key] = encode(image)
    return dict(frames=frames, top=top, **views, stock=stock, report=report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--assets", type=Path, default=ASSETS)
    args = parser.parse_args()
    scenes = {}
    for key in LAYOUTS:
        scenes[key] = render(args.root / key, args.assets)
        print(key, len(scenes[key]["frames"]), flush=True)
    template = (TEMPLATES / "viewer.html").read_text()
    target = args.root / "viewer"
    target.mkdir(exist_ok=True)
    (target / "index.tmp").write_text(template.replace("/*SCENES*/", json.dumps(scenes)))
    (target / "index.tmp").replace(target / "index.html")
