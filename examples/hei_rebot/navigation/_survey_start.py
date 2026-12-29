"""Measure a controlled navigation fixture before the first simulation tick."""

import json
import math
import os
from pathlib import Path

from ..robot.channels import CHANNELS
from ._rgbd import Exposure, Fix, Survey
from .hei import front_geometry
from .maps import Shelf, StaticMap


def measure_start(template, reference, output, frame, robot) -> Fix:
    """Measure just the first fix for offline localization trials."""
    return bind_start(template, reference, output, frame, robot)[0]


def bind_start(template, reference, output, frame, robot) -> tuple[Fix, Survey]:
    """Bind all fixes in this episode to the very same checked map and reference set."""
    template, output = Path(template), Path(output)
    config = json.loads(template.read_text())
    if config.get("initial") is not None:
        raise ValueError("Expected an unlocated fixture with initial=null")
    if frame.world_from_camera is not None:
        raise ValueError("Capture the front image without a simulator world transform")
    if frame.tick != 0 or robot["ticks"] != frame.tick:
        raise ValueError("Expected a synchronized front exposure at tick zero")
    measured = robot["measured"]
    if tuple(robot["names"]) != CHANNELS or len(measured) != len(CHANNELS) or not all(map(math.isfinite, measured)):
        raise ValueError("Expected the 18 measured HEI channels in driver order")

    map_path = template.parent / config["map"]
    grid = StaticMap.load(map_path, name=config["name"], revision=config["revision"])
    if isinstance(reference, Survey):
        survey = reference
        bound = survey.grid
        if (
            bound.summary() != grid.summary()
            or bound._ros_resolution != grid._ros_resolution
            or bound.pixels() != grid.pixels()
        ):
            raise ValueError("Loaded survey map differs from the supplied map")
    else:
        survey = Survey.load(reference, grid)
    if tuple(Shelf(**s) for s in config["shelves"]) != survey.shelves:
        raise ValueError("Survey shelves differ from the supplied map")
    vx, vy, yaw_rate = measured[-4:-1]
    if math.hypot(vx, vy) >= 0.005 or abs(yaw_rate) >= 0.01:
        fix = Fix(None, "moving", 0, 0, 0, 0.0, None, None)
    elif frame.source not in ("rgbd", "sim_rgbd"):
        fix = Fix(None, "no_front_depth", 0, 0, 0, 0.0, None, None)
    else:
        camera, _, mask, _ = front_geometry(frame, measured)
        fix = survey.locate(Exposure(frame.rgb, frame.depth_m, frame.K, camera, mask))

    config.update(initial=fix.pose, map=os.path.relpath(map_path, output.parent))
    with output.open("x") as stream:
        json.dump(config, stream, allow_nan=False, indent=2)
    return fix, survey
