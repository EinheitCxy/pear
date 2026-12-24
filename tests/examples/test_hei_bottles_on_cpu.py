"""CPU-only bottle dynamics on the real RetailMJCF collision hulls."""

import numpy as np
import pytest

mj = pytest.importorskip("mujoco", minversion="3.5.0")
pytest.importorskip("hei_robot_mujoco_physics_scene")

NAME = "hei_object_stock_Coke375_1"


def _build(seed=None):
    from examples.hei_rebot.restocking.bottles import configure_bottles
    from examples.hei_rebot.scenes import retail_mjcf

    if not retail_mjcf.ROOT.is_dir():
        pytest.skip("RetailMJCF assets unavailable")
    spec = mj.MjSpec()
    spec.worldbody.add_geom(type=mj.mjtGeom.mjGEOM_PLANE, size=[1, 1, 0.1])
    placements = [("Coke375", NAME, 0, 0, 0)]
    retail_mjcf.attach(spec, placements)
    sample = None if seed is None else configure_bottles(spec, placements, seed)[NAME]
    return spec.compile(), sample


def test_partial_fill_changes_mass_inertia_and_contact_friction_reproducibly():
    full, _ = _build()
    model, sample = _build(1)
    assert sample == _build(1)[1]
    other = _build(2)[1]
    assert other["mass_kg"] != sample["mass_kg"]
    assert other["friction"] != sample["friction"]
    obj = model.body(NAME).id
    assert 0.45 <= sample["fill_fraction"] <= 0.90
    assert model.body_subtreemass[obj] == pytest.approx(sample["mass_kg"])
    assert model.body_subtreemass[obj] < full.body_mass[obj]
    assert model.body_ipos[obj, 2] < full.body_ipos[obj, 2]
    assert np.all(model.body_inertia[obj] < full.body_inertia[obj])
    assert np.all(model.geom_friction[model.geom_group == 3, 0] == sample["friction"])
    assert np.array_equal(model.geom_solimp[model.geom_group == 2], full.geom_solimp[full.geom_group == 2])


def test_passive_liquid_reacts_on_free_shell_and_damps_without_external_force():
    model, sample = _build(1)
    model.opt.gravity[:] = 0
    data = mj.MjData(model)
    obj = model.body(NAME).id
    assert model.body("slosh_Coke375_1").mass[0] == pytest.approx(sample["slosh_mass_kg"])
    slide = data.joint("slosh_Coke375_1_x")
    slide.qpos[0] = 0.01
    mj.mj_forward(model, data)
    start = data.subtree_com[obj].copy()
    mj.mj_step(model, data, nstep=20)
    assert slide.qvel[0] < 0
    assert data.qvel[0] > 0
    mj.mj_step(model, data, nstep=500)
    assert abs(slide.qpos[0]) < 0.0005
    assert data.ncon == 0 and not np.any(data.xfrc_applied)
    np.testing.assert_allclose(data.subtree_com[obj], start, atol=1e-6)


def test_compliant_hulls_indent_more_under_identical_load():
    full, _ = _build()
    from examples.hei_rebot.scenes import retail_mjcf

    spec = mj.MjSpec()
    spec.worldbody.add_geom(type=mj.mjtGeom.mjGEOM_PLANE, size=[1, 1, 0.1])
    retail_mjcf.attach(spec, [("Coke375", NAME, 0, 0, 0)], bottle_seed=1)
    model = spec.compile()
    assert model.nv == full.nv + 2

    def penetration():
        data = mj.MjData(model)
        mj.mj_step(model, data, nstep=500)
        return -data.contact.dist.min()

    soft = penetration()
    model.geom_solimp[:] = full.geom_solimp
    model.geom_solref[:] = full.geom_solref
    assert 0 < penetration() < soft < 0.001
