"""Replay the recorded physical poses from a straight HEI floor-to-shelf probe."""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image

from .evaluation.probe import probe_model
from .resources import TEMPLATES
from .scenes.cola import Package
from .visualization.media import encode


def export(folder, viewer):
    report = json.loads((folder / "report.json").read_text())
    if not report["straight"]:
        raise ValueError("Requires --straight states")
    products = None
    # Early straight recordings used the cylinder fixture.
    if report.get("cad"):
        products = {sku: Package(**values) for sku, values in dict(report["measured_skus"]).items()}
    sku = report["object"].removeprefix("hei_object_stock_").rsplit("_", 1)[0]
    m = probe_model(True, True, products, sku)
    d = mj.MjData(m)
    frames = []
    cam = mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    cam.azimuth = 69
    cam.elevation = -22
    cam.distance = 2.48
    cam.lookat[:] = [0.05, -0.23, 0.66]
    m.vis.global_.offwidth = 960
    m.vis.global_.offheight = 720
    with np.load(folder / "states.npz") as states, mj.Renderer(m, width=960, height=720) as renderer:
        for q in states["qpos"]:
            d.qpos[:] = q
            mj.mj_forward(m, d)
            renderer.update_scene(d, camera=cam)
            frames.append(encode(Image.fromarray(renderer.render())))
    html = (TEMPLATES / "physical.html").read_text()
    (viewer / "physical.html").write_text(
        html.replace("/*RUN*/", json.dumps(dict(frames=frames, report=report)).replace("<", "\\u003c"))
    )
    print(len(frames))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("viewer", type=Path)
    args = p.parse_args()
    export(args.folder, args.viewer)
