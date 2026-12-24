"""Seeded simulation-only observation and control effects."""

import numpy as np
import pytest

mj = pytest.importorskip("mujoco")
pytest.importorskip("hei_robot_mujoco_physics_scene")


def test_packet_cadence_delay_hold_and_jitter():
    from examples.hei_rebot.restocking.realism import MotorBus

    bus = MotorBus(-1, 47, jitter_s=0)
    samples = [bus.sample(i * 0.002, i) for i in range(50)]
    assert samples == [-1] * 4 + [0] * 17 + [17] * 17 + [34] * 12
    assert bus.history[21] == pytest.approx(0.034)
    bus = MotorBus(-1, 47)
    age = [i - bus.sample(i * 0.002, i) for i in range(500)]
    assert len(set(age[i] for i in range(1, 500) if age[i] < age[i - 1])) > 1


def test_depth_holes_are_reproducible_and_material_dependent():
    from examples.hei_rebot.perception.depth import corrupt

    z = np.ones((160, 320), dtype=np.float32)
    z[0] = np.nan
    z[-1] = 6
    rgb = np.zeros((*z.shape, 3), np.uint8)
    rgb[:, 100:200] = 255
    pet = np.zeros(z.shape, bool)
    pet[:, 200:] = True
    noisy = corrupt(z, rgb, pet, 27, 1)
    np.testing.assert_equal(noisy, corrupt(z, rgb, pet, 27, 1))
    assert np.isnan(noisy[[0, -1]]).all()
    holes = np.isnan(noisy[1:-2]).mean(axis=0)
    assert holes[:100].mean() < 0.02 < holes[100:200].mean() < 0.3 < holes[200:].mean()
    assert not np.array_equal(noisy, corrupt(z, rgb, pet, 27, 2), equal_nan=True)
    assert np.nanstd(noisy) > 0.001
    assert z[1, 0] == 1


def test_seeded_domain_changes_preserve_robot():
    from examples.hei_rebot.restocking.realism import vary_scene

    m = mj.MjModel.from_xml_string("""
    <mujoco>
    <asset><texture name="a_label" type="2d" builtin="flat" width="4" height="4" rgb1=".5 .5 .5"/></asset>
    <worldbody>
      <camera name="front"/><camera name="left_wrist"/><camera name="right_wrist"/><light/>
      <body name="hei_object_stock_1"><freejoint/><geom size=".1"/></body>
      <body name="robot"><geom size=".1"/></body>
    </worldbody></mujoco>""")
    from copy import copy

    a, b = copy(m), copy(m)
    vary_scene(a, 13)
    vary_scene(b, 13)
    for key in ("cam_pos", "cam_quat", "light_diffuse", "body_mass", "geom_friction", "tex_data"):
        np.testing.assert_equal(getattr(a, key), getattr(b, key))
        assert not np.array_equal(getattr(a, key), getattr(m, key))
    assert a.body_mass[2] == m.body_mass[2]


def test_live_mitsuba_updates_on_physics_tick():
    from types import SimpleNamespace

    pytest.importorskip("mitsuba")
    from examples.hei_rebot.optics import live_rgb

    m = mj.MjModel.from_xml_string("""
    <mujoco><worldbody><camera name="front" pos="0 0 1"/>
    <body><freejoint/><geom type="box" size=".08 .08 .05" rgba="1 .2 .1 1"/></body>
    </worldbody></mujoco>""")
    s = SimpleNamespace(
        model=m,
        data=mj.MjData(m),
        ticks=0,
        features={"mitsuba"},
        optical_spp=1,
        optical_backend="scalar_rgb",
        light_gain=1,
    )
    mj.mj_forward(m, s.data)
    first = live_rgb(s, "front")
    assert first.dtype == np.uint8 and first.shape == (480, 640, 3)
    assert first[:, 300:340].max() > 0
    s.data.qpos[0] = 0.25
    mj.mj_forward(m, s.data)
    s.ticks += 1
    second = live_rgb(s, "front")
    assert second[:, 300:340].max() == 0 and second[:, 430:].max() > 0
