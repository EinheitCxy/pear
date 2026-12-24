import json

import pytest

pytest.importorskip("mujoco", minversion="3.5.0")
from examples.hei_rebot.robot.calibration import fit
from examples.hei_rebot.robot.gripper import Drive

# Synthetic only. Repeat the middle setpoint to exercise averaging.
ROWS = [[0.8, 0.48, 20], [0.4, 0.26, 10], [0.2, 0.16, 7], [0.4, 0.30, 12]]


def test_curve_fit_and_command(tmp_path):
    drive, errors = fit(20, ROWS)
    assert errors["distinct_currents"] == 3
    assert errors["pad_rmse_n"] == pytest.approx(0.5**0.5)
    path = tmp_path / "drive.json"
    path.write_text(json.dumps(drive.config()))
    assert Drive.load(path) == drive
    assert drive.command(0, -4.5, 0) == 0.8
    assert drive.command(-4.5, 0, 0) == -0.8
    assert drive.command(0, -4.5, 5.25) == pytest.approx(0.6)
    assert drive.torque(-0.6) == pytest.approx(-0.38)
    assert drive.pad_force(-0.6) == pytest.approx(-15.5)
    assert drive.pad_force(0) == 0
    assert drive.pad_force(0.1) == pytest.approx(3.5)
    assert drive.describe()["symmetric_pad_limit_n"] == 20
    assert fit(12, ROWS)[0].describe()["symmetric_pad_limit_n"] == pytest.approx(15.5)


@pytest.mark.parametrize("row", [[0.9, 0.55, 40], [0.9, 0.4, 21], [0.9, 0.55, 19], [21, 1, 21], [0.9, 1, float("nan")]])
def test_invalid_curve(row):
    with pytest.raises(ValueError):
        fit(20, [*ROWS, row])


def test_rack_limits_and_signed_forces():
    pytest.importorskip("hei_robot_mujoco_physics_scene")
    from examples.hei_rebot.sim import Station

    sim = Station("left", drive=fit(20, ROWS)[0])
    try:
        sim.opening["left"] = 0
        sim._step()
        assert sim.current["left"] == pytest.approx(0.8)
        for finger, expected in zip(sim.fingers["left"], (-20, 20), strict=True):
            name = "hei_physics_" + finger
            assert sim.model.actuator(name).forcerange == pytest.approx([-20, 20])
            assert sim.data.actuator(name).ctrl[0] == pytest.approx(expected)
    finally:
        sim.close()
