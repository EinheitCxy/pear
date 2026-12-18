import numpy as np
import pytest

mj = pytest.importorskip("mujoco", minversion="3.5.0")
pytest.importorskip("hei_robot_mujoco_physics_scene")


def test_supermarket_aisle():
    from examples.hei_rebot.retail import ASSETS, build
    from examples.hei_rebot.sim import BASE, Station

    if not all((ASSETS / f"{key}.jpg").is_file() for key in ("drinks", "pegboard")):
        pytest.skip("requires local retail photos")
    model = build("supermarket", mobile=True)
    fixture = model.body("retail_fixture").id
    items = [i for i in range(model.ngeom) if model.geom(i).name.startswith("store_product_")]
    racks = [i for i in range(model.ngeom) if model.geom(i).name.startswith("store_rack_")]
    assert len(items) == 2893
    assert len(np.unique(model.geom_matid[items])) >= 15
    bodies = model.geom_bodyid[items]
    assert len(set(bodies)) == len(items) and fixture not in bodies
    assert np.all(model.jnt_type[model.body_jntadr[bodies]] == mj.mjtJoint.mjJNT_FREE)
    assert not model.body_gravcomp[bodies].any()
    assert set(bodies) <= set(model.geom_bodyid[model.geom_contype == 4])
    assert racks and np.all(model.geom_contype[racks] == 1) and np.all(model.geom_conaffinity[racks] == 6)
    sim = Station("right", model=model)
    assert len(sim.objects) == 36 + len(items)
    from examples.hei_rebot.scenes import cola as pet
    from examples.hei_rebot.supermarket import PRODUCE

    # Recover the compiled mesh coordinates after MuJoCo's inertial recentering.
    bottles = [i for i, name in sim.objects.items() if name.startswith(("hei_object_cola_", "hei_object_stock_cola_"))]
    assert bottles
    for i in bottles:
        assert model.body_mass[i] == pytest.approx(pet.MASS)
        ids = np.flatnonzero(model.geom_bodyid == i)
        contacts = ids[model.geom_contype[ids] != 0]
        assert len(contacts) == len(list(pet.PRODUCTS["cola"].convex_sections()))
        expected = np.array(list(pet.PRODUCTS["cola"].rings()))
        expected[:, 2] -= pet.HEIGHT / 2
        for group in (contacts, ids[model.geom_contype[ids] == 0]):
            points = []
            for g in group:
                mesh = model.geom_dataid[g]
                start = model.mesh_vertadr[mesh]
                v = model.mesh_vert[start : start + model.mesh_vertnum[mesh]]
                rot = np.empty(9)
                mj.mju_quat2Mat(rot, model.geom_quat[g])
                points.extend(v @ rot.reshape(3, 3).T + model.geom_pos[g])
            from scipy.spatial import cKDTree

            assert cKDTree(points).query(expected)[0].max() < 1e-6
            assert cKDTree(expected).query(points)[0].max() < 1e-6

    for fixture_name in ("store_produce", "store_checkout_-1", "store_checkout_1"):
        assert model.geom(fixture_name).contype == 1
    assert sum(model.geom(i).name.startswith("produce_bin_") for i in range(model.ngeom)) == 12
    for key in ("steel", "pods", "coffee", "mocha", "cereal", "crate", *PRODUCE):
        geoms = np.flatnonzero(model.geom_matid == model.material("display_" + key).id)
        assert geoms.size
        if key not in ("steel", "crate"):
            assert np.all(model.geom_contype[geoms] == 4)
    cola = np.flatnonzero(model.geom_matid == model.material("store_cola").id)
    zero = np.flatnonzero(model.geom_matid == model.material("store_zero").id)
    promo = sim.data.geom_xpos[np.r_[cola, zero]]
    promo = promo[(promo[:, 1] > 2.9) & (promo[:, 1] < 3.4) & (abs(promo[:, 0] - 0.21) < 0.55)]
    assert len(promo) == 36
    assert (promo[:, 0] > 0.36).sum() == 12
    assert not model.geom_contype[zero].any()
    from examples.hei_rebot.supermarket import BAYS

    for sign, bay in zip((-1, 1), BAYS, strict=True):
        positions = sim.data.geom_xpos[items]
        ids = np.array(items)[
            (abs(positions[:, 1] - sign * 1.05) < 0.59) & (positions[:, 0] > 0.49) & (positions[:, 0] < 0.9)
        ]
        assert set(model.geom_matid[ids]) == {model.material("store_" + key).id for row in bay for key in row}
    assert len(np.unique(promo[:, 1].round(2))) == 3
    positions = sim.data.geom_xpos[items]
    assert np.any(positions[:, 0] < -1.0)
    assert np.any((positions[:, 0] > 0.5) & (abs(positions[:, 1]) < 0.45))
    high = positions[(positions[:, 2] > 0.92) & (positions[:, 2] < 1.16)]
    assert not np.any((high[:, 0] > 0.49) & (high[:, 0] < 0.83) & (abs(high[:, 1]) < 0.065))
    assert positions[:, 1].min() < -3 and positions[:, 1].max() > 3
    joints = [model.joint(name).id for name in (*BASE, "lift_joint")]
    assert sim._clear_path(200, joints, np.array([0, 0.15, -1.38, 0]))
    sim.data.qpos[model.jnt_qposadr[joints]] = [0, 0.15, -1.38, 0]
    assert sim._clear_path(270, joints, np.array([0, 0.15, -1.38, -0.65]))


def test_background_labels_do_not_depend_on_available_stock():
    from examples.hei_rebot.retail import build
    from examples.hei_rebot.stock_teacher import scenario

    _, scene = scenario(39)
    model = build("supermarket", inspection=scene, seed=1)
    assert model.material("store_cola").id >= 0


def test_cola_waist_is_not_bridged_by_convex_hulls():
    from examples.hei_rebot.scenes import cola

    spec = mj.MjSpec()
    for i, section in enumerate(cola.PRODUCTS["cola"].convex_sections()):
        name = f"section{i}"
        spec.add_mesh(name=name, uservert=np.array(list(cola.PRODUCTS["cola"].rings(section))).ravel())
        spec.worldbody.add_geom(type=mj.mjtGeom.mjGEOM_MESH, meshname=name)
    probe = spec.worldbody.add_body(name="probe")
    probe.add_freejoint()
    probe.add_geom(type=mj.mjtGeom.mjGEOM_SPHERE, size=[0.0001, 0, 0], mass=0.001)
    m = spec.compile()
    d = mj.MjData(m)
    for z, r in ((0.28, 0.82), (0.5, 1), (0.76, 0.88), (0.96, 0.49)):
        d.qpos[:3] = [cola.RADIUS * r + 0.0002, 0, z * cola.HEIGHT]
        mj.mj_forward(m, d)
        gap = min(mj.mj_geomDistance(m, d, i, m.ngeom - 1, 0.01, None) for i in range(m.ngeom - 1))
        assert 0 < gap < 0.00012
        d.qpos[0] -= 0.0002
        mj.mj_forward(m, d)
        assert d.ncon > 0


def test_rear_cola_clears_hanging_tray():
    from examples.hei_rebot.retail import build
    from examples.hei_rebot.scenes.scenarios import scenario
    from examples.hei_rebot.sim import Station

    sim = Station("left", model=build("supermarket", mobile=True, inspection=scenario(35)[1]))
    ids = [i for i, name in sim.objects.items() if name.startswith(("hei_object_cola_", "hei_object_stock_cola_"))]
    assert len(ids) == 6
    for contact in sim.data.contact:
        if set(sim.model.geom_bodyid[contact.geom]).intersection(ids):
            assert contact.dist >= 0


def test_package_geometry_and_measured_contacts():
    from dataclasses import replace

    from examples.hei_rebot.retail import build
    from examples.hei_rebot.scenes.cola import PRODUCTS
    from examples.hei_rebot.scenes.scenarios import scenario
    from examples.hei_rebot.supermarket import DRINKS

    assert set(DRINKS) <= PRODUCTS.keys()
    assert len({PRODUCTS[k].profile for k in ("cola", "sprite", "fanta", "can")}) == 4
    for package in PRODUCTS.values():
        assert sum(package.volume(s) for s in package.convex_sections()) == pytest.approx(package.volume())
    override = replace(PRODUCTS["sprite"], radius=0.032, height=0.219, mass=0.55, friction=0.27, pad_friction=0.43)
    scene = scenario(35)[1]
    scene["lane"] = ["sprite", "fanta", "redcan"]
    model = build("sparse", inspection=scene, products={"sprite": override})
    for i, key in enumerate(scene["lane"], 1):
        package = override if key == "sprite" else PRODUCTS[key]
        body = model.body(f"hei_object_{key}_{i}")
        ids = np.flatnonzero(model.geom_bodyid == body.id)
        assert model.body_mass[body.id] == pytest.approx(package.mass)
        assert np.all(model.geom_type[ids] == mj.mjtGeom.mjGEOM_MESH)
        assert len(ids) == len(list(package.convex_sections())) + 1
        for group in (ids[:-1], ids[-1:]):
            points = []
            for g in group:
                mesh = model.geom_dataid[g]
                start = model.mesh_vertadr[mesh]
                v = model.mesh_vert[start : start + model.mesh_vertnum[mesh]]
                rot = np.empty(9)
                mj.mju_quat2Mat(rot, model.geom_quat[g])
                points.extend(v @ rot.reshape(3, 3).T + model.geom_pos[g])
            assert np.ptp(points, axis=0) == pytest.approx([2 * package.radius, 2 * package.radius, package.height])
    assert set(model.pair_friction[:, 0]) == {0.27, 0.43}
    data = mj.MjData(model)
    for _ in range(15):
        mj.mj_step(model, data)
    contacts = [c for c in data.contact if model.body("hei_object_sprite_1").id in model.geom_bodyid[c.geom]]
    assert contacts and all(c.friction[0] == pytest.approx(0.27) for c in contacts)
