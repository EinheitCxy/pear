"""Simulation-only floor-carton grasp probe. Privileged targeting with contact verification."""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from .evaluation.probe import CartonProbe, probe_model


def trial(assist=True, place=False, open_bay=False, straight=False, record=None, noslip=0, release_offset=0.0):
    open_bay = open_bay or straight
    model = probe_model(open_bay, straight)
    model.opt.noslip_iterations = noslip
    s = CartonProbe("left", model=model)
    s.track = open_bay
    s.prev_center = None
    m, d = s.model, s.data
    s.assist = assist
    s.preload = 0.012 if place or open_bay else 0.005
    contacts = [0, 0, 0]
    root = m.body("base_footprint")
    fixture = m.body("retail_fixture").id
    robot = np.where((m.geom_bodyid > 0) & (m.geom_bodyid < fixture))[0]
    shelf = np.where((m.geom_bodyid == fixture) & (m.geom_contype != 0))[0]
    aabb = m.geom_aabb[robot]
    obj = min(
        (idx for idx, name in s.objects.items() if name.startswith("hei_object_stock_")),
        key=lambda i: np.linalg.norm(d.xpos[i, :2]),
    )
    target = d.xpos[obj].copy()
    trace = []
    clearance = np.inf
    base = np.zeros(3)
    if straight:
        s.translation = base
        s.velocity = np.zeros(2)
    phase = "start"
    touched = set()
    reason = None
    max_lift = 0.0
    neighbors = [idx for idx in s.objects if idx != obj]
    centers = d.xpos[neighbors].copy()

    slot = np.array([0.535, 0.13])
    checks = dict(stable=False, supported=False, upright=False, in_slot=False, released=False)
    history = []
    speeds = []
    carrying = False
    no_contact = 0
    mid = int(next(g for g in shelf if np.isclose(d.geom_xpos[g, 2], 0.488) and m.geom_size[g, 0] > 0.20))

    def step():
        nonlocal clearance, max_lift, touched, no_contact
        s._step()
        # World-space bounds of all HEI meshes, including links ignored by HEI physics.
        axes = d.geom_xmat[robot].reshape(-1, 3, 3)
        center = d.geom_xpos[robot] + np.einsum("ijk,ik->ij", axes, aabb[:, :3])
        half = np.einsum("ijk,ik->ij", abs(axes), aabb[:, 3:])
        gap = (abs(center[:, None, :] - d.geom_xpos[shelf]) - half[:, None, :] - m.geom_size[shelf]).max(axis=2)
        # Resolve conservative AABB overlaps using MuJoCo convex geometry.
        if place:
            for i, j in np.argwhere(gap <= 0):
                gap[i, j] = mj.mj_geomDistance(m, d, int(robot[i]), int(shelf[j]), 0.05, None)
        clearance = min(clearance, float(gap.min()))
        if gap.min() <= 0:
            i, j = np.unravel_index(gap.argmin(), gap.shape)
            raise ValueError(
                f"fixture overlap {m.body(m.geom_bodyid[robot[i]]).name} {shelf[j]} {center[i]} {half[i]} {d.geom_xpos[shelf[j]]}"
            )
        touched = set()
        for c in d.contact:
            for pad, other in (c.geom, c.geom[::-1]):
                if pad in s.pads["left"]:
                    if m.geom_bodyid[other] != obj:
                        raise ValueError(f"unexpected contact with {m.body(m.geom_bodyid[other]).name}")
                    touched.add(int(pad))
        if carrying:
            contacts[len(touched)] += 1
            no_contact = 0 if touched else no_contact + 1
            if no_contact >= 6:
                raise ValueError("lost contact in transfer")
        if phase == "verify":
            support = any(mid in c.geom and obj in m.geom_bodyid[c.geom] for c in d.contact)
            vel = d.joint(s.objects[obj] + "_free").qvel
            speeds.append([np.linalg.norm(vel[:3]), np.linalg.norm(vel[3:])])
            history.append(
                (
                    support,
                    not touched and s.anchors["left"] is None,
                    d.xmat[obj, 8] > 0.98,
                    np.linalg.norm(d.xpos[obj, :2] - slot) < 0.035,
                    np.linalg.norm(vel[:3]) < 0.01 and np.linalg.norm(vel[3:]) < 0.10,
                )
            )
        rise = d.xpos[obj, 2] - target[2]
        max_lift = max(max_lift, float(rise))
        s.ticks += 1
        if record is not None and s.ticks % 50 == 0:
            record.append(d.qpos.copy())
        if s.ticks % 10 == 0:
            trace.append(
                [
                    d.time,
                    *base,
                    s.height_mm / 1000,
                    *s.goals["left"],
                    s._measured_opening("left"),
                    *d.xpos[obj],
                    len(touched),
                ]
            )

    def stage(name, seconds, apply=None):
        nonlocal phase
        phase = name
        n = int(np.ceil(seconds / m.opt.timestep))
        for i in range(1, n + 1):
            if apply:
                apply(i / n)
            step()

    def drive(destination, name="drive"):
        start = base.copy()
        delta = destination - start

        def apply(t):
            previous = base[:2].copy()
            base[:] = start + (t if name == "drive" else t * t * (3 - 2 * t)) * delta
            if straight:
                s.velocity[:] = (base[:2] - previous) / m.opt.timestep
            else:
                root.pos[:2] = base[:2]
            root.quat[:] = [np.cos(base[2] / 2), 0, 0, np.sin(base[2] / 2)]

        stage(
            name,
            (1 if name == "drive" else 2.5) * max(np.linalg.norm(delta[:2]) / 0.30, abs(delta[2]) / (np.pi / 6)),
            apply,
        )

        if straight:
            s.velocity[:] = 0

    def lift(z):
        if not m.joint("lift_joint").range[0] <= z <= m.joint("lift_joint").range[1]:
            raise ValueError("lift out of range")
        initial = s.height_mm / 1000
        if open_bay and (carrying or z == -0.42):
            duration = 1.5 * abs(z - initial) / 0.18

            def ramp(t):
                current = initial + (z - initial) * t * t * (3 - 2 * t)
                s.vertical_speed = (current - s.height_mm / 1000) / m.opt.timestep
                s.height_mm = 1000 * current

            stage("lift", duration, ramp)
            s.vertical_speed = 0.0
            return
        s.vertical_speed = (z - initial) / (m.opt.timestep * np.ceil(abs(z - initial) / 0.2 / m.opt.timestep))
        stage("lift", abs(z - initial) / 0.2, lambda t: setattr(s, "height_mm", 1000 * (initial + t * (z - initial))))
        s.vertical_speed = 0.0

    try:
        stage("settle", 0.3)
        if straight:
            drive(np.array([target[0] - 0.50, 0, 0]))
            drive(np.array([base[0], target[1] - 0.23, 0]))
        else:
            drive(np.array([target[0] - 0.23, target[1] + (0.48 if place else 0.5), 0]))
            drive(np.array([*base[:2], -np.pi / 2]))
        lift(-0.48)
        s.fk.qpos[:] = d.qpos
        start = s.goals["left"].copy()
        s.goals["left"] = np.array([0, -2.5, -1.5, 0.53, 0, 0])
        # Compute the grasp with fingers along local Y, then rotate into the world.
        rotation = Rotation.from_matrix(np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]]))
        if straight:
            rotation = Rotation.from_euler("z", 90, degrees=True) * rotation
        if place:
            rotation = Rotation.from_euler("x", -60, degrees=True) * rotation
        q = s.ik("left", [*target[:2], 0.401 if place else 0.396 if open_bay else 0.417], rotation)
        s.opening["left"] = 0.68

        def arm(t):
            s.goals["left"] = start + (q - start) * t * t * (3 - 2 * t)

        stage("approach", 1.5 * max(abs(q - start)) / 0.9, arm)
        lift(-0.65)
        s.opening["left"] = 0
        stage("close", 0.95)
        if len(touched) != 2:
            raise ValueError("no bilateral contact")
        carrying = open_bay
        lift(-0.42)
        stage("hold", 0.5)
        if len(touched) != 2 or d.xpos[obj, 2] - target[2] < 0.20:
            raise ValueError("lost grasp")
        if place or open_bay:
            carrying = True
            lift(-0.137 if open_bay else -0.151)
            if not straight:
                drive(np.array([*base[:2], 0]), "turn_to_shelf")
            if straight:
                drive(np.array([base[0], slot[1] - 0.23, 0]), "clear_carton")
            drive(np.array([-0.20, slot[1] - 0.23, 0]), "align")
            drive(np.array([slot[0] - (0.50 if open_bay else 0.48), slot[1] - 0.23, 0]), "insert")
            lift(-0.155 + release_offset)
            if (
                len(touched) != 2
                or np.linalg.norm(d.xpos[obj, :2] - slot) > 0.014
                or abs(d.xpos[obj, 2] - 0.612) > 0.012
            ):
                raise ValueError("outside release window")
            carrying = False
            s.opening["left"] = 0.9
            stage("release", 0.45)
            lift(-0.09 if open_bay else -0.151)
            stage("verify", 2.5 if straight else 0.8)
            checks = {
                name: bool(value)
                for name, value in zip(
                    ("supported", "released", "upright", "in_slot", "stable"),
                    np.all(history[-250:], axis=0),
                    strict=True,
                )
            }
            if not all(checks.values()):
                raise ValueError("shelf verification failed")
    except ValueError as error:
        reason = str(error)
    return dict(
        success=reason is None,
        straight=straight,
        release_offset=release_offset,
        tail_peak=np.max(speeds[-250:], axis=0).tolist() if speeds else None,
        **(
            dict(
                **checks, final_xyz=d.xpos[obj].tolist(), slot=slot.tolist(), contact_counts=contacts, open_bay=open_bay
            )
            if place or open_bay
            else {}
        ),
        reason=reason,
        phase=phase,
        object=s.objects[obj],
        lift_m=float(d.xpos[obj, 2] - target[2]),
        max_lift_m=max(max_lift, float(d.xpos[obj, 2] - target[2])),
        min_fixture_clearance_m=clearance,
        elapsed_s=d.time,
        contacts=len(touched),
        neighbor_shift_m=float(np.linalg.norm(d.xpos[neighbors] - centers, axis=1).max()),
        grasp_assist=assist,
        noslip=m.opt.noslip_iterations,
    ), np.array(trace)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--no-assist", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--place", action="store_true")
    mode.add_argument("--open-bay", action="store_true")
    mode.add_argument("--straight", action="store_true")
    parser.add_argument("--noslip", type=int, default=0)
    parser.add_argument("--release-offset", type=float, default=0.0)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    record = [] if args.straight else None
    report, trace = trial(
        assist=not args.no_assist,
        place=args.place,
        open_bay=args.open_bay,
        straight=args.straight,
        record=record,
        noslip=args.noslip,
        release_offset=args.release_offset,
    )
    if record:
        np.savez_compressed(args.out / "states.npz", qpos=record)
    print(report)
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    np.savetxt(
        args.out / "trace.csv",
        trace,
        delimiter=",",
        header="seconds,x,y,yaw,lift,q1,q2,q3,q4,q5,q6,opening,obj_x,obj_y,obj_z,pads",
    )
