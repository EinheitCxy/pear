"""Read-only evaluation of a single-item order, independent of the scripted target."""

from collections import deque
from dataclasses import dataclass

import numpy as np

from ..scenes import retail_mjcf
from .neighbors import NeighborAudit

_STOCK = "hei_object_stock_"


def window_steps(dt):
    """Require half a second at any supported HEI contact timestep."""
    if dt not in (0.002, 0.001, 0.0005):
        raise ValueError("Unsupported HEI timestep")
    return round(0.5 / dt)


WINDOW = window_steps(0.002)
CHECKS = (
    "complete_window",
    "quantity",
    "same_object",
    "sku",
    "supported",
    "released",
    "upright",
    "in_region",
    "vacant",
    "stable",
    "neighbors_restored",
)


@dataclass(frozen=True)
class _Sample:
    tick: int
    supported: frozenset
    released: bool = False
    upright: float = 0.0
    in_region: bool = False
    vacant: bool = False
    speed: float = 0.0
    spin: float = 0.0


class OrderScore:
    """Observe each solved step, retaining only the final half-second of evidence."""

    def __init__(self, sim, side):
        if side not in ("left", "right"):
            raise ValueError("Expected left or right shelf half")
        self.sim = sim
        self.side = side
        self.window = deque(maxlen=WINDOW)
        self.started = False

    def _footprint(self, body):
        """Enclose the collision parts in a shelf-aligned horizontal box."""
        m, d = self.sim.model, self.sim.data
        first = m.body_geomadr[body]
        indices = np.arange(first, first + m.body_geomnum[body])
        indices = indices[m.geom_contype[indices] != 0]
        boxes = m.geom_aabb[indices]
        rotation = self.axes.T @ d.geom_xmat[indices].reshape(-1, 3, 3)
        center = (d.geom_xpos[indices] - self.origin) @ self.axes
        center += np.einsum("ijk,ik->ij", rotation, boxes[:, :3])
        half = np.einsum("ijk,ik->ij", abs(rotation), boxes[:, 3:])
        return (center - half).min(axis=0)[:2], (center + half).max(axis=0)[:2]

    def begin(self):
        """Freeze the initial display before any command, including sleeping merchandise."""
        if self.started:
            return
        s = self.sim
        self.window = deque(maxlen=window_steps(s.model.opt.timestep))
        self.origin = s.data.geom_xpos[s.shelf].copy()
        self.axes = s.data.geom_xmat[s.shelf].reshape(3, 3).copy()
        self.depth, self.width, top = s.model.geom_size[s.shelf]
        upper = s.data.geom_xpos[s.model.geom("shelf_top_2").id]
        if not np.isfinite([*self.origin, *upper, *self.axes.ravel(), self.depth, self.width, top]).all():
            raise ValueError("Missing initial shelf geometry")
        ceiling = (upper - self.origin) @ self.axes[:, 2]
        self.stock = {i: name for i, name in s.objects.items() if name.startswith(_STOCK)}
        self.matches = {i for i, name in self.stock.items() if name[len(_STOCK) :].rsplit("_", 1)[0] == s.sku}
        self.half_height = retail_mjcf.catalog()[s.sku] / 2
        self.pads = set(s.pads["left"] + s.pads["right"])
        # Goods start just above the shelf, so contacts alone would miss occupied spaces.
        display = np.array([i for i in s.objects if i not in self.stock], dtype=int)
        positions = (s.data.xpos[display] - self.origin) @ self.axes
        if not np.isfinite(positions).all():
            raise ValueError("Missing initial shelf occupancy")
        x, y, z = positions.T
        on_shelf = (abs(x) <= self.depth) & (abs(y) <= self.width) & (top < z) & (z < ceiling)
        self.occupied = np.array([self._footprint(i) for i in display[on_shelf]]).reshape(-1, 2, 2)
        if not np.isfinite(self.occupied).all():
            raise ValueError("Missing initial shelf footprint")
        self.neighbors = NeighborAudit(s, self.pads, self.matches, self.window.maxlen)
        self.started = True

    def observe(self):
        s = self.sim
        if self.window and self.window[-1].tick + 1 != s.ticks:
            self.window.clear()
        contact = s.data.contact
        pairs = contact.geom
        active = contact.efc_address >= 0
        self.neighbors.observe(contact, active)
        rows, sides = np.nonzero((pairs == s.shelf) & active[:, None])
        # Contact normals point from geom 0 to geom 1. A cap against the
        # underside or a bottle brushing the edge is not supported on top.
        normal = (contact.frame[rows, :3] @ self.axes) * (1 - 2 * sides[:, None])
        height = (contact.pos[rows] - self.origin) @ self.axes[:, 2]
        # A missing normal must not make a second supported product disappear.
        if rows.size and not (np.isfinite(normal).all() and np.isfinite(height).all()):
            self.window.clear()
            return
        on_top = (height > 0) & (normal[:, 2] > abs(normal[:, :2]).max(axis=1))
        others = s.model.geom_bodyid[pairs[rows[on_top], 1 - sides[on_top]]]
        supported = frozenset(i for i in others if i in self.stock)
        if len(supported) != 1 or supported.isdisjoint(self.matches):
            self.window.append(_Sample(s.ticks, supported))
            return
        body = next(iter(supported))
        pairs = pairs[active]
        bodies = s.model.geom_bodyid[pairs]
        released = self.pads.isdisjoint(pairs[:, ::-1][bodies == body])
        # RetailMJCF places the body origin at half height. Project the actual bottom centre.
        axis = s.data.xmat[body].reshape(3, 3)[:, 2]
        bottom = s.data.xpos[body] - self.half_height * axis
        x, y, _ = (bottom - self.origin) @ self.axes
        in_region = -self.depth <= x <= 0 and abs(y) <= self.width and (y >= 0) == (self.side == "left")
        low, high = self._footprint(body)
        overlap = (self.occupied[:, 0] < high) & (self.occupied[:, 1] > low)
        velocity = s.data.joint(self.stock[body] + "_free").qvel
        speed = float(np.linalg.norm(velocity[:3]))
        spin = float(np.linalg.norm(velocity[3:]))
        # A missing sample interrupts the half-second window. max() can silently skip a later NaN.
        if not np.isfinite([speed, spin, *axis, x, y, *low, *high]).all():
            self.window.clear()
            return
        self.window.append(
            _Sample(
                s.ticks,
                supported,
                released,
                float(axis[2]),
                bool(in_region),
                not overlap.all(axis=1).any(),
                speed,
                spin,
            )
        )

    def _current_window(self):
        # A failed step can advance ticks before producing any evidence.
        return self.window if self.window and self.window[-1].tick == self.sim.ticks else ()

    def evidence(self):
        """Archive per-step order evidence separately from the fixed-bottle log."""
        rows = []
        for sample in self._current_window():
            row = dict(tick=sample.tick, supported_objects=sorted(self.stock[i] for i in sample.supported))
            if len(sample.supported) == 1 and sample.supported <= self.matches:
                row.update(
                    released=sample.released,
                    upright=sample.upright,
                    in_region=sample.in_region,
                    vacant=sample.vacant,
                    speed_m_s=sample.speed,
                    spin_rad_s=sample.spin,
                )
            rows.append(row)
        return rows

    def result(self):
        window = self._current_window()
        counts = [len(row.supported) for row in window]
        ids = set().union(*(row.supported for row in window))
        one = bool(window) and min(counts) == max(counts) == 1
        speed = max((row.speed for row in window), default=0.0)
        spin = max((row.spin for row in window), default=0.0)
        checks = dict(
            complete_window=len(window) == self.window.maxlen,
            quantity=one,
            same_object=one and len(ids) == 1,
            sku=bool(ids) and ids <= self.matches,
            supported=bool(window) and min(counts) > 0,
            released=bool(window) and all(row.released for row in window),
            upright=bool(window) and all(row.upright > 0.98 for row in window),
            in_region=bool(window) and all(row.in_region for row in window),
            vacant=bool(window) and all(row.vacant for row in window),
            stable=one and ids <= self.matches and speed < 0.01 and spin < 0.10,
        )
        placement = all(checks.values())
        delivered = next(iter(ids)) if len(ids) == 1 and ids <= self.matches else None
        neighbors = self.neighbors.report(delivered) if self.started else dict(status="incomplete", events=[])
        checks["neighbors_restored"] = neighbors["status"] in ("clean", "contact_only", "restored")
        success = placement and checks["neighbors_restored"]
        return dict(
            success=success,
            placement_success=placement,
            neighbors=neighbors,
            samples=len(window),
            matched_object=self.stock[next(iter(ids))] if success else None,
            checks=checks,
            supported_objects=sorted(self.stock[i] for i in ids),
            max_quantity=max(counts, default=0),
            peak_speed_m_s=speed,
            peak_spin_rad_s=spin,
        )
