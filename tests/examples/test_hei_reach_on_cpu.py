import numpy as np
import pytest

pytest.importorskip("mujoco", minversion="3.5.0")
pytest.importorskip("hei_robot_mujoco_physics_scene")


def test_reposition_and_pick():
    from examples.hei_rebot.reach import trial
    from examples.hei_rebot.retail import ASSETS

    if not all((ASSETS / f"{name}.jpg").exists() for name in ("drinks", "pegboard")):
        pytest.skip("requires local retail photos")
    result, trace = trial()
    assert result["success"], result
    assert result["lift_m"] > 0.16
    assert result["min_fixture_clearance_m"] > 0
    delta = np.abs(np.diff(trace[:, :5], axis=0))
    assert (delta[:, 1:] <= delta[:, :1] * [0.30, 0.30, np.pi / 6, 0.20] + 1e-8).all()


def test_middle_shelf_rejects_spring_only_hold():
    from examples.hei_rebot.reach import trial
    from examples.hei_rebot.retail import ASSETS

    if not all((ASSETS / f"{name}.jpg").exists() for name in ("drinks", "pegboard")):
        pytest.skip("requires local retail photos")
    result, trace = trial(place=True)
    assert not result["success"]
    assert result["reason"] == "lost grasp"
    assert result["phase"] == "hold"
    assert result["lift_m"] > 0.20 and result["contacts"] == 0
    assert not result["released"] and not result["supported"]
    assert trace[-1, 0] > 13


def test_open_bay_rejects_contact_loss_on_turn():
    from examples.hei_rebot.reach import trial
    from examples.hei_rebot.retail import ASSETS

    if not all((ASSETS / f"{name}.jpg").exists() for name in ("drinks", "pegboard")):
        pytest.skip("requires local retail photos")
    result, trace = trial(open_bay=True)
    assert result["open_bay"] and result["grasp_assist"]
    assert result["max_lift_m"] > 0.50
    assert result["reason"] == "lost contact in transfer"
    assert result["phase"] == "turn_to_shelf"
    assert result["contact_counts"][0] >= 6 and result["contacts"] == 0
    assert not result["success"] and not result["released"]
    assert np.all(np.abs(np.diff(trace[:, 4])) <= 0.20 * np.diff(trace[:, 0]) + 1e-8)
