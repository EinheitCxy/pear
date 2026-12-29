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


def test_partial_fill_changes_mass_and_inertia_but_keeps_pet_friction_fixed():
    full, _ = _build()
    model, sample = _build(1)
    assert sample == _build(1)[1]
    other = _build(2)[1]
    assert other["mass_kg"] != sample["mass_kg"]
    assert other["friction"] == sample["friction"] == 0.30
    assert np.all(full.geom_friction[full.geom_group == 3, 0] == 0.30)
    obj = model.body(NAME).id
    assert 0.45 <= sample["fill_fraction"] <= 0.90
    assert model.body_subtreemass[obj] == pytest.approx(sample["mass_kg"])
    assert model.body_subtreemass[obj] < full.body_mass[obj]
    assert model.body_ipos[obj, 2] < full.body_ipos[obj, 2]
    assert np.all(model.body_inertia[obj] < full.body_inertia[obj])
    assert np.all(model.geom_friction[model.geom_group == 3, 0] == sample["friction"])
    assert np.array_equal(model.geom_solimp[model.geom_group == 2], full.geom_solimp[full.geom_group == 2])


def test_imported_stock_and_display_have_the_same_solved_pad_contact():
    from examples.hei_rebot.scenes import retail_mjcf

    if not retail_mjcf.ROOT.is_dir():
        pytest.skip("RetailMJCF assets unavailable")
    spec = mj.MjSpec()
    for x, side in enumerate(("left", "right")):
        spec.worldbody.add_geom(
            name=f"{side}_finger_contact_pad",
            type=mj.mjtGeom.mjGEOM_BOX,
            pos=[x + 0.032, 0, 0.08],
            size=[0.008, 0.012, 0.02],
            friction=[3, 0.05, 0.005],
            condim=6,
        )
    retail_mjcf.attach(spec, [("Coke375", NAME, 0, 0, 0)], displays=[("Coke375", "store_product_1", 1, 0, 0, 0)])
    model = spec.compile()
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    for side in ("left", "right"):
        pad = model.geom(f"{side}_finger_contact_pad").id
        hits = [c for c in data.contact if pad in c.geom and c.efc_address >= 0]
        assert hits
        for c in hits:
            np.testing.assert_allclose(c.friction, [0.49, 0.49, 0.05, 0.005, 0.005])


def test_fixed_pet_friction_does_not_hold_a_bottle_with_insufficient_pinch():
    """Ideal opposing slides isolate tangential slip from the arm and motor model."""
    from examples.hei_rebot.scenes import retail_mjcf

    if not retail_mjcf.ROOT.is_dir():
        pytest.skip("RetailMJCF assets unavailable")
    spec = mj.MjSpec.from_string("""
    <mujoco>
      <option cone="elliptic" integrator="implicitfast" timestep="0.002"/>
      <default>
        <joint type="slide" limited="true" range="-.01 .021" damping="3"/>
        <geom type="box" size=".008 .012 .015" mass=".05" friction="3 .05 .005" condim="6"/>
      </default>
      <worldbody>
        <body pos="-.0366 0 .111">
          <joint name="L" axis="1 0 0"/>
          <geom name="left_finger_contact_pad"/>
        </body>
        <body pos=".0366 0 .111">
          <joint name="R" axis="-1 0 0"/>
          <geom name="right_finger_contact_pad"/>
        </body>
      </worldbody>
      <actuator><motor joint="L"/><motor joint="R"/></actuator>
    </mujoco>""")
    retail_mjcf.attach(spec, [("Coke375", NAME, 0, 0, 0)])
    model = spec.compile()

    def drop(force_n):
        data = mj.MjData(model)
        mj.mj_forward(model, data)
        z = data.body(NAME).xpos[2]
        data.ctrl[:] = force_n
        mj.mj_step(model, data, nstep=250)
        return z - data.body(NAME).xpos[2]

    # 398 g at mu=0.49 needs about 4 N per side for a static horizontal pinch.
    assert drop(3) > 0.02
    assert abs(drop(6)) < 0.01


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
