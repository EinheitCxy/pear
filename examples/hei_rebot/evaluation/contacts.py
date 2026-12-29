"""Contact instrumentation only. No state or command writes."""

import csv
from pathlib import Path

import mujoco as mj
import numpy as np


def components(frame, forces, velocity, object_second):
    # MuJoCo reports the force on geom[1]. Velocity is finger minus package.
    n = frame[0]
    f = forces if object_second else -forces
    return n * f[0], f[1:3] @ frame[1:], velocity - (velocity @ n) * n


def point_velocity(m, d, body, point):
    # cvel is centred on the root subtree COM, still at the solved state after mj_step.
    twist = d.cvel[body]
    return twist[3:] + np.cross(twist[:3], point - d.subtree_com[m.body_rootid[body]])


class PadGaps:
    """Longest continuous run without either pad touching the diagnostic object, per hand."""

    def __init__(self):
        self.current = dict(left=0, right=0)
        self.longest = self.current.copy()

    def observe(self, left, right):
        for arm, count in (("left", left), ("right", right)):
            self.current[arm] = 0 if count else self.current[arm] + 1
            self.longest[arm] = max(self.longest[arm], self.current[arm])


class ContactLog:
    def __init__(self, pads, obj):
        self.pads, self.obj = pads, obj
        self.rows = []
        self.phase = "approach"

    def sample(self, m, d):
        contacts = d.contact
        target = (m.geom_bodyid[contacts.geom] == self.obj).any(axis=1)
        for i in np.flatnonzero(target & (contacts.efc_address >= 0)):
            c = contacts[i]
            j = int(m.geom_bodyid[c.geom[1]] == self.obj)
            pad = c.geom[1 - j]
            if pad not in self.pads:
                continue
            f = np.empty(6)
            mj.mj_contactForce(m, d, i, f)
            v = point_velocity(m, d, m.geom_bodyid[pad], c.pos) - point_velocity(m, d, self.obj, c.pos)
            frame = c.frame.reshape(3, 3)
            n, t, slip = components(frame, f[:3], v, j)
            self.rows.append(
                (
                    d.time - m.opt.timestep,
                    self.phase,
                    self.pads.index(pad),
                    *c.pos,
                    *d.xpos[self.obj],
                    *n,
                    *t,
                    *v,
                    *slip,
                    f[0],
                    *frame[0] * (2 * j - 1),
                )
            )

    def save(self, directory):
        path = Path(directory) / "contacts.csv"
        with path.open("w") as out:
            writer = csv.writer(out)
            writer.writerow("s phase finger x y z ox oy oz nx ny nz tx ty tz vx vy vz sx sy sz force ux uy uz".split())
            writer.writerows(self.rows)

    def summary(self):
        # Sum only downward components, so the opposite finger cannot mask them.
        grouped = {}
        for r in self.rows:
            grouped[r[0]] = grouped.get(r[0], 0.0) + max(0.0, -r[11])
        return dict(
            contact_steps=len(grouped),
            peak_downward_n=float(max(grouped.values(), default=0)),
            mean_downward_n=float(sum(grouped.values()) / max(len(grouped), 1)),
        )
