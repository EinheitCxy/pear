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


def _material_mask(renderer, model):
    """Use a single coverage channel only for the synthetic depth dropout model."""
    materials = {i for i in range(model.nmat) if model.material(i).name.endswith(("_drink", "_pet"))}
    scene = renderer.scene
    flags = scene.flags.copy()
    visible = [(g, g.segid) for g in scene.geoms[: scene.ngeom] if g.segid >= 0]
    try:
        # Multisampling mixes RGB codes at edges. A blended 24-bit ID may not
        # exist. Draw red coverage directly (segid + 1) without an ID lookup.
        scene.flags[mj.mjtRndFlag.mjRND_SEGMENT] = True
        scene.flags[mj.mjtRndFlag.mjRND_IDCOLOR] = True
        for g, _ in visible:
            pet = (
                g.objtype == mj.mjtObj.mjOBJ_GEOM
                and 0 <= g.objid < model.ngeom
                and model.geom_matid[g.objid] in materials
            )
            g.segid = 254 if pet else 0
        return renderer.render()[:, :, 0] >= 128
    finally:
        for g, previous in visible:
            g.segid = previous
        scene.flags[:] = flags


def sensor_depth(sim, rgb, depth):
    pet = _material_mask(sim.renderer, sim.model)
    return corrupt(depth, rgb, pet, sim.realism_seed, sim.ticks)
