"""Exercise actual shared meshes, projection and PET material switching."""

import numpy as np
import pytest


def test_offline_camera_and_pet():
    mi = pytest.importorskip("mitsuba")
    mj = pytest.importorskip("mujoco")
    from examples.hei_rebot.optics import geometry, render

    mi.set_variant("scalar_rgb")
    m = mj.MjModel.from_xml_string("""
    <mujoco>
      <asset>
        <material name="pack_pet" rgba=".92 .97 1 .115"/>
        <mesh name="pack" vertex="-.05 -.05 0 .05 -.05 0 .05 .05 0 -.05 .05 0 0 0 .1"/>
      </asset>
      <worldbody>
        <camera name="front" pos="0 0 1" fovy="60"/>
        <geom type="mesh" mesh="pack" material="pack_pet" pos=".2 .1 0"/>
        <geom type="mesh" mesh="pack" material="pack_pet" pos=".2 -.1 0"/>
      </worldbody>
    </mujoco>""")
    d = mj.MjData(m)
    mj.mj_forward(m, d)
    before = d.geom_xpos.copy()
    scene = geometry(m, d, opaque=True)
    assert sum(k.startswith("prototype_") for k in scene) == 1

    def image(desc):
        return np.array(render(desc, m, d, "front", width=128, spp=16))

    rgb = image(scene)
    y, x = np.where(rgb.sum(axis=2) > 0)
    assert np.median(x) == pytest.approx(80, abs=3)
    assert y.min() < 42 and y.max() > 54
    assert not np.array_equal(rgb, image(geometry(m, d)))
    np.testing.assert_array_equal(d.geom_xpos, before)


def test_drink_transmits_tinted_background():
    mi = pytest.importorskip("mitsuba")
    mj = pytest.importorskip("mujoco")
    from examples.hei_rebot.optics import _sensor, geometry

    mi.set_variant("scalar_rgb")
    m = mj.MjModel.from_xml_string("""
    <mujoco>
      <asset><material name="REN2304_00368_drink" rgba="1 .549 .0157 1"/></asset>
      <worldbody>
        <camera name="front" pos="0 0 1"/>
        <geom type="box" size="1 1 .05" material="REN2304_00368_drink"/>
      </worldbody>
    </mujoco>""")
    d = mj.MjData(m)
    mj.mj_forward(m, d)

    def transmitted(clear):
        scene = geometry(m, d, clear_water=clear)
        scene.update(
            sensor=_sensor(m, d, "front", 32),
            integrator=dict(type="volpathmis", max_depth=8),
            light=dict(type="constant"),
        )
        return np.asarray(mi.render(mi.load_dict(scene), spp=32)).mean(axis=(0, 1))

    r, g, b = transmitted(False)
    assert r > g > b > 0
    np.testing.assert_allclose(transmitted(True), 1, atol=0.02)


def test_instanced_cola_absorption_depends_on_thickness():
    mi = pytest.importorskip("mitsuba")
    mj = pytest.importorskip("mujoco")
    from examples.hei_rebot.optics import _sensor, geometry

    mi.set_variant("scalar_rgb")

    def transmission(thickness):
        m = mj.MjModel.from_xml_string(f"""
        <mujoco>
          <asset>
            <material name="Coke375_drink" rgba=".139 .038 .014 1"/>
            <mesh name="slab" scale="1 1 {thickness / 2}"
                  vertex="-1 -1 -1 1 -1 -1 1 1 -1 -1 1 -1 -1 -1 1 1 -1 1 1 1 1 -1 1 1"/>
          </asset>
          <worldbody>
            <camera name="front" pos="0 0 1" fovy="5"/>
            <geom type="mesh" mesh="slab" material="Coke375_drink"/>
          </worldbody>
        </mujoco>""")
        d = mj.MjData(m)
        mj.mj_forward(m, d)
        scene = geometry(m, d)
        scene.update(
            sensor=_sensor(m, d, "front", 32),
            integrator=dict(type="volpathmis", max_depth=8),
            light=dict(type="constant"),
        )
        return np.asarray(mi.render(mi.load_dict(scene), spp=128, seed=42)).mean(axis=(0, 1))

    thin, thick = transmission(0.02), transmission(0.06)
    # Front reflection provides a small, thickness-independent floor.
    assert np.all(thick < thin * 0.4)
    assert thick[0] > thick[1] > thick[2] > 0


def test_scattering_is_independent_of_artwork_color():
    mi = pytest.importorskip("mitsuba")
    from examples.hei_rebot.optics import _liquid

    mi.set_variant("scalar_rgb")
    rgb = [1, 0.549, 0.0157]
    absorption = []
    for sku, expected in [("REN2304_00368", 8), ("REN2304_00383", 6), ("Coke375", 0)]:
        medium = _liquid(f"{sku}_drink", rgb)
        scattering, _, extinction = medium.get_scattering_coefficients(mi.MediumInteraction3f())
        np.testing.assert_allclose(scattering, expected, atol=1e-5)
        absorption.append(np.array(extinction - scattering))
    np.testing.assert_allclose(absorption, np.tile(1 - np.log(rgb) / 0.065, (3, 1)), atol=1e-5)


def test_material_batch_moves_one_object_without_moving_its_neighbor():
    """Exercise the CUDA scene layout with the CPU renderer in CI."""
    from types import SimpleNamespace

    mi = pytest.importorskip("mitsuba")
    mj = pytest.importorskip("mujoco")
    from examples.hei_rebot.optics_gpu import GpuScene

    mi.set_variant("scalar_rgb")
    model = mj.MjModel.from_xml_string("""
    <mujoco><worldbody><camera name="front" pos="0 0 1"/>
      <body><freejoint/><geom type="box" size=".08 .08 .05"/></body>
      <geom type="box" size=".08 .08 .05" pos="-.25 0 0"/>
    </worldbody></mujoco>""")
    sim = SimpleNamespace(model=model, data=mj.MjData(model), ticks=0, features=set(), optical_spp=1, light_gain=1)
    mj.mj_forward(model, sim.data)
    renderer = GpuScene(sim, "front")
    assert len(renderer.batches) == 1
    first = np.array(renderer.image(sim, "front"))
    sim.data.qpos[0] = 0.25
    mj.mj_forward(model, sim.data)
    sim.ticks += 1
    second = np.array(renderer.image(sim, "front"))
    assert first[:, 300:340].max() > 0 and second[:, 300:340].max() == 0
    assert first[:, 445:485].max() == 0 and second[:, 445:485].max() > 0
    assert min(im[:, 155:195].max() for im in (first, second)) > 0
