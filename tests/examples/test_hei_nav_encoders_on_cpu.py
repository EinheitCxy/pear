from math import pi

import numpy as np
import pytest

from examples.hei_rebot.navigation._encoders import WheelOdometry


@pytest.mark.parametrize(
    ("wheel", "vx", "vy"),
    [(0, -0.1, -0.1), (1, -0.1, 0.1), (2, 0.1, 0.1), (3, 0.1, -0.1)],
)
def test_one_wheel_feedback_in_rf_rr_lr_lf_order_returns_body_si(wheel, vx, vy):
    speeds = np.zeros(4)
    speeds[wheel] = 3.6
    odom = WheelOdometry(0, 0.002, lambda: speeds)
    assert odom.read(0) == [0.0, 0.0, 0.0]
    np.testing.assert_allclose(odom.body(0), [vx, vy, -pi / 20], rtol=1e-13)


def test_30hz_sampling_uses_actual_intervals_and_ignores_world_velocity():
    samples = iter([[-v, -v, v, v] for v in (0, 0.9, 1.8, 2.7)])
    odom = WheelOdometry(0, 0.002, lambda: next(samples))
    expected = {0: (0, 0), 17: (0.0017, 0.1), 34: (0.0068, 0.2), 50: (0.0148, 0.3)}
    for tick in range(1, 51):
        odom.sample(dict(ticks=tick, measured=[np.nan] * 18, target=[99] * 18), 0.002)
        last = max(t for t in expected if t <= tick)
        x, vx = expected[last]
        assert odom.last_tick == last
        assert odom.read(tick) == pytest.approx([x, 0, 0], abs=1e-14)
        assert odom.body(tick) == pytest.approx([vx, 0, 0], abs=1e-14)
    for other in (49, 51):
        assert odom.read(other) is None
        assert np.isnan(odom.body(other)).all()
    assert odom.read(50) == pytest.approx([0.0148, 0, 0])
    assert odom.body(50) == pytest.approx([0.3, 0, 0])


def test_diagonal_arc_is_in_start_frame_and_yaw_is_unwrapped():
    # (0.2 m/s, -0.1 m/s, pi/6 rad/s) for one full turn and a quarter.
    odom = WheelOdometry(0, 0.01, lambda: [-3.9, -5.7, -2.1, -0.3])
    for tick in range(1, 1501):
        odom.sample({"ticks": tick}, 0.01)
    np.testing.assert_allclose(odom.read(1500), [1.8 / pi, 0.6 / pi, 5 * pi / 2], atol=1e-12, rtol=0)
    np.testing.assert_allclose(odom.body(1500), [0.2, -0.1, pi / 6], atol=1e-14)


def test_initial_timeout_does_not_publish_a_stationary_origin():
    def disconnected():
        raise TimeoutError

    odom = WheelOdometry(0, 0.002, disconnected)
    assert odom.last_tick is None
    assert odom.read(0) is None
    assert np.isnan(odom.body(0)).all()


@pytest.mark.parametrize("bad", [None, [0] * 3, [0, np.nan, 0, 0], [0, 0, 0, np.inf]])
def test_missing_wheel_measurement_breaks_continuity_even_after_recovery(bad):
    speeds = [0] * 4
    odom = WheelOdometry(0, 1 / 30, lambda: speeds)
    speeds = bad
    odom.sample({"ticks": 1}, 1 / 30)
    speeds = [0] * 4
    odom.sample({"ticks": 2}, 1 / 30)
    assert odom.read(2) is None
    assert np.isnan(odom.body(2)).all()
    assert odom.last_tick == 0


@pytest.mark.parametrize(
    ("state", "dt"),
    [({}, 0.002), (dict(ticks=0), 0.002), (dict(ticks=2), 0.002), (dict(ticks=1), None), (dict(ticks=1), np.nan)],
)
def test_lost_physics_step_invalidates_even_between_encoder_updates(state, dt):
    odom = WheelOdometry(0, 0.002, lambda: np.zeros(4))
    odom.sample(state, dt)
    for now in range(state.get("ticks", 0) + 1, 18):
        odom.sample({"ticks": now}, 0.002)
    assert odom.read(17) is None
    assert np.isnan(odom.body(17)).all()


def test_camera_clock_projects_last_twist_without_double_integrating():
    odom = WheelOdometry(0, 0.002, lambda: [-0.9, -0.9, 0.9, 0.9])
    for tick in range(1, 51):
        odom.sample({"ticks": tick}, 0.002)
        assert odom.at_exposure(tick) == pytest.approx([0.0002 * tick, 0, 0])
        assert odom.read(tick)[0] == pytest.approx(0.0002 * odom.last_tick)
    assert odom.at_exposure(30) is None
