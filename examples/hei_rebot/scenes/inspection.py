"""Capture initial shelf views and the separate carton inspection view."""

import numpy as np

from ..perception.camera import CAMERAS, png
from ..sim import Station
from ..tasks.prompts import SYSTEM
from .retail import build
from .scenarios import brief


def observe(case, scene, *, audit=None, layout="sparse", seed=0):
    """Record the shelf first, then turn and lower HEI for a separate carton view."""
    s = Station("left", model=build(layout, inspection=scene, mobile=True, seed=seed))
    try:
        ids = [i for i, name in s.objects.items() if not name.startswith("hei_object_store_product_")]
        before = s.data.xpos[ids].copy()
        for _ in range(150):
            s._step()
        if not np.all(np.linalg.norm(s.data.xpos[ids] - before, axis=1) < 0.005):
            raise ValueError("unstable inventory")
        blocks = [dict(type="text", text=brief(case))]
        for name in CAMERAS:
            blocks.extend([dict(type="text", text=name), dict(type="image", image=png(s.rgb(name)))])
        body = dict(max_tokens=512, messages=[dict(role="system", content=SYSTEM), dict(role="user", content=blocks)])
        for method, kwargs in [(s.move_base, dict(dy=0.15, dyaw=-1.38)), (s.set_lift, dict(height_mm=-650))]:
            result = method(**kwargs)
            if result["status"] != "completed":
                raise RuntimeError(f"Carton inspection failed: {result}")
        if np.any(np.linalg.norm(s.data.xpos[ids] - before, axis=1) >= 0.005):
            raise ValueError("Inventory moved during inspection")
        frame = s.rgb("front").copy()
        if audit is not None:
            audit(s)
        return body, frame
    finally:
        s.close()
