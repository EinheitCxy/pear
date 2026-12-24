import pytest

from examples.hei_rebot.robot.channels import CHANNELS, VELOCITIES, complete_action


def test_partial_action_holds_positions_and_stops_unspecified_base_axes():
    joints = [f"joint_{i}" for i in range(1, 7)] + ["gripper"]
    arms = [f"{side}_{joint}.pos" for side in ("right", "left") for joint in joints]
    assert VELOCITIES == ("x.vel", "y.vel", "theta.vel")
    assert CHANNELS == (*arms, *VELOCITIES, "height.pos")
    previous = dict.fromkeys(reversed(CHANNELS), -0.1)
    previous["height.pos"] = -340.0
    original = previous.copy()
    action = complete_action(previous, {"right_gripper.pos": 0, "y.vel": 0.15})
    assert tuple(action) == CHANNELS
    assert action == {**original, "right_gripper.pos": 0, "x.vel": 0, "y.vel": 0.15, "theta.vel": 0}
    assert complete_action(action, {}) == {**action, "y.vel": 0}
    assert previous == original


def test_previous_must_be_complete_even_when_patched():
    previous = dict.fromkeys(CHANNELS, 0)
    del previous["x.vel"]
    with pytest.raises(ValueError, match="x.vel"):
        complete_action(previous, {"x.vel": 0})


@pytest.mark.parametrize("invalid", [True, False, None, "1", float("nan"), float("inf"), -float("inf")])
def test_invalid_values_even_when_overridden(invalid):
    previous = dict.fromkeys(CHANNELS, 0)
    with pytest.raises(ValueError, match="x.vel"):
        complete_action({**previous, "x.vel": invalid}, {"x.vel": 0})
    with pytest.raises(ValueError, match="height.pos"):
        complete_action(previous, {"height.pos": invalid})


def test_unknown_channels():
    previous = dict.fromkeys(CHANNELS, 0)
    with pytest.raises(ValueError, match="camera"):
        complete_action({**previous, "camera": 0}, {})
    with pytest.raises(ValueError, match="right_joint_1"):
        complete_action(previous, {"right_joint_1": 0})


def test_nominal_host_mapping_matches_wheel_model():
    import numpy as np

    from examples.hei_rebot.robot import driver
    from examples.hei_rebot.robot.channels import host_velocity, world_velocity

    for yaw in (0, np.pi / 2, -0.32):
        v = np.array([0.10, -0.05, np.pi / 6])
        patch = host_velocity(*v, yaw=yaw)
        assert patch["theta.vel"] == pytest.approx(1)
        assert world_velocity(patch, yaw=yaw) == pytest.approx(v)
        scaled = np.array(list(patch.values())) * [-9, -9, 3]
        wheels = np.array([[-1, -1, -1], [-1, 1, -1], [1, 1, -1], [1, -1, -1]]) @ scaled
        start = np.array([0.0, 0.0, yaw])
        assert driver.wheel_speeds(start, np.array([start + v * 0.02]), 0.02)[0] == pytest.approx(wheels)
    with pytest.raises(ValueError):
        host_velocity(0, 0, 0, yaw=float("nan"))


def test_dry_loop_rejects_stale_duplicate_and_reconnected_commands():
    from examples.hei_rebot.robot.dry_run import DryRun

    state = dict.fromkeys(CHANNELS, -0.3)
    loop = DryRun(state, session="a")
    cmd = dict(session="a", sequence=1, observed_at=0, expires_at=10, patch={"height.pos": -120, "x.vel": 0.2})
    first = loop.tick(1, **cmd)
    assert first["target"]["height.pos"] == -120 and first["target"]["x.vel"] == 0.2
    assert first["target"]["left_gripper.pos"] == -0.3
    assert loop.tick(2)["target"]["x.vel"] == 0
    with pytest.raises(ValueError, match="sequence"):
        loop.tick(3, **cmd)
    with pytest.raises(ValueError, match="expired"):
        loop.tick(11, **{**cmd, "sequence": 2})
    other = DryRun(state, session="b")
    with pytest.raises(ValueError, match="session"):
        other.tick(1, **cmd)
    assert other.tick(2)["target"]["height.pos"] == -0.3


def test_observation_uses_per_source_times_and_distinguishes_targets():
    import numpy as np

    from examples.hei_rebot.robot.channels import observation

    state = dict.fromkeys(CHANNELS, -0.1)
    frames = {k: np.zeros((480, 640, 3), dtype=np.uint8) for k in ("front", "left_wrist", "right_wrist")}
    times = dict.fromkeys((*state, *frames, "yaw"), 1.0)
    kw = dict(now=1.04, max_age=0.1, max_skew=0.02, yaw=0.0, sample_times=times)
    packet = observation(state, frames, **kw)
    assert packet["measured"]["x.vel"] == 0.1 and packet["measured"]["height.pos"] == -0.1
    assert "target" not in packet
    frames["front"][:] = 255
    assert not packet["rgb"]["front"].any()
    for t, reason in ((0.5, "stale"), (0.96, "skew"), (1.1, "future")):
        times["front"] = t
        with pytest.raises(ValueError, match=reason):
            observation(state, frames, **kw)
    del times["front"]
    with pytest.raises(ValueError, match="timestamp"):
        observation(state, frames, **kw)


def test_loop_rejects_expired_update_and_clears_base():
    from queue import Queue
    from threading import Event

    from examples.hei_rebot.robot.dry_run import DryRun

    loop = DryRun(dict.fromkeys(CHANNELS, -0.2), session="a")
    queue = Queue()
    queue.put(dict(session="a", sequence=0, observed_at=0, expires_at=1e12, patch={"x.vel": 0.1}))
    queue.put(dict(session="a", sequence=1, observed_at=0, expires_at=0, patch={"height.pos": -25}))
    queue.put({"unknown": 1})
    stop = Event()
    rows = []

    def capture(row):
        rows.append(row)
        if len(rows) == 3:
            stop.set()

    loop.run(queue, stop, capture)
    assert rows[0]["target"]["x.vel"] == 0.1
    assert rows[1]["target"]["x.vel"] == 0
    assert rows[1]["target"]["height.pos"] == -0.2
    assert "expired" in rows[1]["rejected"]
    assert "Malformed" in rows[2]["rejected"]
