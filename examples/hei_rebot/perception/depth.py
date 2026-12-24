"""Front depth stress test. Material IDs are used only to simulate sensing failures."""

import mujoco as mj
import numpy as np


def corrupt(depth, rgb, transparent, seed, tick):
    rng = np.random.default_rng([seed, tick])
    z = depth.copy()
    edge = np.zeros_like(z, dtype=bool)
    for axis in (0, 1):
        jump = abs(np.diff(z, axis=axis)) > 0.03
        sides = edge.swapaxes(0, axis)
        sides[:-1] |= jump.swapaxes(0, axis)
        sides[1:] |= jump.swapaxes(0, axis)
    glare = rgb.min(axis=2) >= 245
    miss = 0.005 + 0.50 * transparent + 0.20 * glare + 0.30 * edge
    z[(z < 0.15) | (z > 5) | (rng.random(z.shape) < miss)] = np.nan
    z += rng.normal(size=z.shape) * (0.0007 + 0.0015 * z**2)
    return np.round(z, 3)


def sensor_depth(sim, rgb, depth):
    renderer = sim.renderer
    renderer.enable_segmentation_rendering()
    try:
        ids, kinds = renderer.render().transpose(2, 0, 1)
    finally:
        renderer.disable_segmentation_rendering()
    m = sim.model
    mats = [i for i in range(m.nmat) if m.material(i).name.endswith(("_drink", "_pet"))]
    pet = (kinds == mj.mjtObj.mjOBJ_GEOM) & np.isin(m.geom_matid[ids.clip(min=0)], mats)
    return corrupt(depth, rgb, pet, sim.realism_seed, sim.ticks)
