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
    assert len(items) >= 1000 and model.ngeom < 7500
    assert len(np.unique(model.geom_matid[items])) >= 15
    assert np.all(model.geom_bodyid[items] == fixture)
    assert racks and np.all(model.geom_contype[racks] == 1) and np.all(model.geom_conaffinity[racks] == 6)
    sim = Station("right", model=model)
    assert len(sim.objects) == 36
    for key in ("steel", "pods", "coffee", "mocha", "cereal"):
        geoms = np.flatnonzero(model.geom_matid == model.material("display_" + key).id)
        assert geoms.size and not model.geom_contype[geoms].any() and not model.geom_conaffinity[geoms].any()
    cola = np.flatnonzero(model.geom_matid == model.material("store_cola").id)
    zero = np.flatnonzero(model.geom_matid == model.material("store_zero").id)
    promo = sim.data.geom_xpos[np.r_[cola,zero]]
    promo = promo[(promo[:, 1] > 2.9) & (promo[:, 1] < 3.4) & (abs(promo[:, 0] - 0.21) < 0.55)]
    assert len(promo) == 36
    assert (promo[:,0] > 0.36).sum() == 12
    assert not model.geom_contype[zero].any()
    from examples.hei_rebot.supermarket import BAYS
    for sign, bay in zip((-1,1), BAYS, strict=True):
        positions = sim.data.geom_xpos[items]
        ids = np.array(items)[(abs(positions[:,1]-sign*1.05)<0.59)&(positions[:,0]>0.49)&(positions[:,0]<0.9)]
        assert set(model.geom_matid[ids]) == {model.material("store_"+key).id for row in bay for key in row}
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
