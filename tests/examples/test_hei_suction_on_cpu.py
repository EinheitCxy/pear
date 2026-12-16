"""Offline end-effector comparison. No HEI transport or MuJoCo station."""

import pytest

pytest.importorskip("mujoco")


def test_wide_cup_requires_contact_and_full_footprint():
    from examples.hei_rebot.suction import trial

    can = trial("can")
    cap = trial("bottle")
    assert can["contact"] and can["sealed"] and can["held"]
    assert 0.095 < can["final_lift_m"] < 0.105
    assert 0 < can["peak_force_n"] <= 9
    assert cap["contact"] and not cap["sealed"] and not cap["held"]
    assert cap["peak_force_n"] == 0
    assert cap["peak_lift_m"] < 0.002
    miss = trial("can", offset_m=0.06)
    assert not miss["contact"] and not miss["sealed"] and not miss["held"]


def test_small_cup_requires_pressure_and_alignment():
    from examples.hei_rebot.suction import trial

    centered = trial("bottle", radius_m=0.012)
    assert centered["held"]
    off_axis = trial("bottle", radius_m=0.012, offset_m=0.006)
    assert off_axis["contact"] and not off_axis["sealed"]
    weak = trial("bottle", radius_m=0.012, pressure_pa=5000)
    assert weak["sealed"] and weak["detached"] and not weak["held"]
    assert weak["peak_force_n"] == pytest.approx(2.26195, abs=0.0001)


def test_lost_vacuum_drops_load():
    from examples.hei_rebot.suction import trial

    drop = trial("can", vent=True)
    assert drop["sealed"] and drop["detached"] and not drop["held"]
    assert drop["peak_lift_m"] > 0.09 and drop["final_lift_m"] < 0.002
