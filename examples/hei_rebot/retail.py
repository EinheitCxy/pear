"""Two photo-referenced retail fixtures on the HEI contact model. SI units."""

import argparse
import json
from pathlib import Path

import hei_robot_mujoco_physics_scene as physics
import mujoco as mj
import numpy as np
from hei_robot_mujoco_zmq_protocol import CAMERA_NAMES
from PIL import Image

from .scenes.retail import ASSETS, LAYOUTS, build
from .sim import URDF, Station, tabletop_model


def audit(model, ref):
    """Compare robot parameters against a separately compiled HEI reference."""

    def check(label, a, b):
        if not np.array_equal(a, b):
            raise ValueError(f"HEI mismatch {label} {a} vs {b}")

    def compare(prefix, fields, ids):
        for i in ids:
            name = ref.joint(i).name if prefix == "jnt" else getattr(ref, prefix)(i).name
            check(f"{name} binding", model.joint(i).name if prefix == "jnt" else getattr(model, prefix)(i).name, name)
            for field in fields.split():
                key = prefix + "_" + field
                check(f"{name} {key}", getattr(model, key)[i], getattr(ref, key)[i])

    end = ref.body("hei_table").id
    compare("body", "parentid pos quat mass inertia ipos iquat gravcomp", range(1, end))
    joints = np.flatnonzero(ref.jnt_bodyid < end)
    compare("jnt", "bodyid range axis pos type limited stiffness margin", joints)
    for field in ["dof_damping", "dof_armature", "dof_frictionloss", "qpos0"]:
        check(field, getattr(model, field)[: len(joints)], getattr(ref, field)[: len(joints)])
    check("nu", model.nu, ref.nu)
    compare(
        "actuator", "trnid ctrlrange forcerange gainprm biasprm dynprm gear ctrllimited forcelimited", range(ref.nu)
    )
    check("ncam", model.ncam, ref.ncam)
    compare("cam", "bodyid pos quat fovy resolution intrinsic", range(ref.ncam))
    cad = tabletop_model()
    fields = "type size pos quat friction condim contype conaffinity solref solimp margin".split()
    for i in range(1, end):
        a = model.body(ref.body(i).name)
        b = ref.body(i)
        check(b.name, a.id, i)
        check(b.name, a.geomnum, b.geomnum)
        for j in range(int(b.geomnum[0])):
            actual = model.geom(int(a.geomadr[0]) + j)
            expected = ref.geom(int(b.geomadr[0]) + j)
            check(b.name + " geometry", actual.name, expected.name)
            if expected.name.endswith("_contact_pad"):
                expected = cad.geom(expected.name)
                check(b.name + " CAD mesh", model.mesh(actual.dataid[0]).name, cad.mesh(expected.dataid[0]).name)
            for field in fields:
                check(f"{b.name} {field}", getattr(actual, field), getattr(expected, field))
    for field in "timestep gravity cone integrator solver iterations ls_iterations".split():
        check(field, getattr(model.opt, field), getattr(ref.opt, field))
    return dict(
        fingertips="HEI distal STL convex hull",
        bodies=end - 1,
        joints=len(joints),
        actuators=ref.nu,
        cameras=ref.ncam,
        timestep=model.opt.timestep,
    )


def export(layout, assets, out, ref, *, compact=False):
    m = build(layout, assets)
    report = audit(m, ref)
    out.mkdir(exist_ok=True, parents=True)
    s = Station("left", model=m)
    m, d = s.model, s.data
    ids = list(s.objects)
    start = d.xpos[ids].copy()
    for _ in range(500):
        s._step()
    shift = np.linalg.norm(d.xpos[ids] - start, axis=1)
    report.update(
        layout=layout,
        products=len(ids),
        stock=sum(name.startswith("hei_object_stock_") for name in s.objects.values()),
        sku_count=len({name.split("_")[3] for name in s.objects.values() if name.startswith("hei_object_stock_")}),
        compact=compact,
        elapsed_s=d.time,
        max_shift_m=float(max(shift)),
        worst=s.objects[ids[np.argmax(shift)]],
        contacts=d.ncon,
    )
    print(report, flush=True)
    if not np.isfinite(shift).all() or max(shift) > 0.01:
        raise RuntimeError("unstable shelf")
    if not compact:
        mj.mj_saveModel(m, str(out / "scene.mjb"))
    np.savez(out / "settled.npz", qpos=d.qpos, qvel=d.qvel, ctrl=d.ctrl)
    try:
        for camera in CAMERA_NAMES:
            Image.fromarray(s.rgb(camera)).save(out / (camera + ".png"))
    finally:
        s.close()
    m.vis.global_.offwidth = 1440
    m.vis.global_.offheight = 1080
    cam = mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    with mj.Renderer(m, height=1080, width=1440) as renderer:
        cam.azimuth, cam.elevation, cam.distance = 57, -22, 3.35
        cam.lookat[:] = [0.39, 0, 0.89]
        renderer.update_scene(d, camera=cam)
        Image.fromarray(renderer.render()).save(out / "robot.png")
    cam.azimuth, cam.elevation, cam.distance = 0, -6, 2.76
    cam.lookat[:] = [0.74, 0, 0.9]
    opt = mj.MjvOption()
    m.geom_group[(m.geom_bodyid > 0) & (m.geom_bodyid < m.body("retail_fixture").id)] = 5
    opt.geomgroup[5] = 0
    with mj.Renderer(m, height=1080, width=1440) as renderer:
        renderer.update_scene(d, camera=cam, scene_option=opt)
        Image.fromarray(renderer.render()).save(out / "overview.png")
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--compact", action="store_true", help="Rebuild geometry from fixtures when viewing")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--assets", type=Path, default=ASSETS)
    p.add_argument("--layout", choices=(*LAYOUTS, "retail_mjcf"))
    args = p.parse_args()
    reference = physics.build_physics_mujoco_model(URDF)
    for layout in (args.layout,) if args.layout else LAYOUTS:
        export(layout, args.assets, args.out / layout, reference, compact=args.compact)
