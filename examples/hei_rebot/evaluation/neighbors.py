"""Private, episode-wide merchandise audit. Never supply these events to the agent."""

from dataclasses import dataclass, field
from math import isfinite

import numpy as np

# Simulation tolerances for the original facing. The initial shelf clearance is 1 mm.
POSITION_M = 0.010
UPRIGHT = 0.98
DROP_M = 0.050


def verified_neighbors(report, delivered, steps, required):
    """Require consistent recovery evidence on both source and independent replay."""
    if not isinstance(report, dict) or not isinstance(report.get("events"), list) or "unassigned_candidates" in report:
        return False
    seen = {delivered}
    status = "clean" if not report["events"] else "contact_only"
    for event in report["events"]:
        if not isinstance(event, dict):
            return False
        name, shift = event.get("object"), event.get("max_shift_m")
        if (
            not isinstance(name, str)
            or not name.startswith("hei_object_")
            or name in seen
            or type(shift) not in (float, int)
            or not isfinite(shift)
            or shift < 0
            or any(type(event.get(k)) is not bool for k in ("displaced", "tipped", "dropped"))
            or event["displaced"] != (shift > POSITION_M)
            or (event["dropped"] and shift <= DROP_M)
            or any(type(event.get(k)) is not int for k in ("first_tick", "last_tick", "stable_steps", "contact_steps"))
            or event["stable_steps"] != required
            or not 0 < event["first_tick"] <= event["last_tick"] <= steps - required
            or not 0 <= event["contact_steps"] <= event["last_tick"] - event["first_tick"] + 1
            or event.get("via") not in ([], ["robot"], ["product"], ["product", "robot"])
            or bool(event["via"]) != bool(event["contact_steps"])
        ):
            return False
        seen.add(name)
        if event["displaced"] or event["tipped"]:
            status = "restored"
        elif not event["via"]:
            return False
    return report.get("status") == status


@dataclass
class _Event:
    first_tick: int
    last_tick: int
    via: set = field(default_factory=set)
    contact_steps: int = 0
    max_shift_m: float = 0
    tipped: bool = False
    dropped: bool = False
    stable_steps: int = 0

    def report(self, name):
        return dict(
            object=name,
            first_tick=self.first_tick,
            last_tick=self.last_tick,
            via=sorted(self.via),
            contact_steps=self.contact_steps,
            max_shift_m=self.max_shift_m,
            displaced=self.max_shift_m > POSITION_M,
            tipped=self.tipped,
            dropped=self.dropped,
            stable_steps=self.stable_steps,
        )


class NeighborAudit:
    """Track all merchandise, excluding only the actual delivered item at scoring time."""

    def __init__(self, sim, pads, matches, required):
        self.sim = sim
        self.required = required
        self.last = sim.ticks
        self.initial = sim.data.xpos.copy()
        self.goods = np.zeros(sim.model.nbody, dtype=bool)
        self.goods[list(sim.objects)] = True
        self.sources = np.zeros_like(self.goods)
        self.sources[list(matches)] = True
        self.robot = np.zeros(sim.model.ngeom, dtype=bool)
        self.robot[list(getattr(sim, "robot", ()))] = True
        self.robot[list(pads)] = True
        self.events = {}
        self.complete = True

    def observe(self, contact, active):
        s = self.sim
        m, d = s.model, s.data
        self.complete &= self.last + 1 == s.ticks
        self.last = s.ticks
        pairs = contact.geom[active]
        bodies = m.geom_bodyid[pairs]
        # Count a product once per tick, even across many CAD hulls and both fingers.
        opposite = bodies[:, ::-1]
        goods = self.goods[opposite]
        direct = set(opposite[goods & self.robot[pairs]])
        # Check all products for secondary impacts. A knocked-over item may never
        # have touched a robot geom, or may have fallen asleep again by the end.
        delta = d.xpos - self.initial
        shift2 = np.einsum("ij,ij->i", delta, delta)
        up = d.xmat[:, 8]
        changed = self.goods & ~((shift2 <= POSITION_M**2) & (up > UPRIGHT))
        # Count transfer and secondary impacts, never two untouched products already
        # packed against each other. A push can transmit force before a measurable shift.
        moving = changed.copy()
        moving[list(direct)] = True
        carried = set(opposite[goods & moving[bodies] & (bodies != opposite)])
        for body in direct | carried | set(np.flatnonzero(changed)):
            if body not in self.events:
                self.events[body] = _Event(s.ticks, s.ticks)
        for body, event in self.events.items():
            if not np.isfinite(shift2[body]) or not np.isfinite(up[body]):
                self.complete = False
                continue
            event.max_shift_m = max(event.max_shift_m, float(np.sqrt(shift2[body])))
            event.tipped |= bool(up[body] <= UPRIGHT)
            event.dropped |= bool(delta[body, 2] < -DROP_M)
            if body in direct:
                event.via.add("robot")
            if body in carried:
                event.via.add("product")
            touching = body in direct or body in carried
            event.contact_steps += int(touching)
            if touching or changed[body]:
                event.last_tick = s.ticks
                event.stable_steps = 0
                continue
            v = d.joint(s.objects[body] + "_free").qvel
            stable = np.linalg.norm(v[:3]) < 0.01 and np.linalg.norm(v[3:]) < 0.1
            # Sleeping islands drop their active contacts. Carry forward only a
            # previously witnessed support, never infer it from position alone.
            supported = not d.body_awake[body] and event.stable_steps > 0
            if not supported:
                rows, sides = np.nonzero((bodies == body) & (m.body_weldid[opposite] == 0))
                normals = contact.frame[active][rows, :3] * (2 * sides[:, None] - 1)
                supported = np.any(normals[:, 2] > np.abs(normals[:, :2]).max(axis=1))
            event.stable_steps = min(self.required, event.stable_steps + 1) if stable and supported else 0

    def report(self, delivered):
        events, unassigned = [], []
        for body, event in sorted(self.events.items()):
            if body == delivered:
                continue
            # In a failed or unfinished order the actual target may still be in
            # the gripper. Keep its evidence without labelling it collateral.
            rows = unassigned if delivered is None and self.sources[body] else events
            rows.append(event.report(self.sim.objects[body]))
        if not self.complete or self.last != self.sim.ticks:
            status = "incomplete"
        elif unassigned or any(e["stable_steps"] < self.required for e in events):
            status = "unresolved"
        elif any(e["displaced"] or e["tipped"] or e["dropped"] for e in events):
            status = "restored"
        else:
            status = "contact_only" if events else "clean"
        report = dict(status=status, events=events)
        if unassigned:
            report["unassigned_candidates"] = unassigned
        return report
