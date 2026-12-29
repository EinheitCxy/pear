"""Inference latency must consume physics time without inventing a motion."""

import json
from types import SimpleNamespace

import pytest

pytest.importorskip("pyrualean")
pytest.importorskip("rpent")
pytest.importorskip("hei_robot_mujoco_physics_scene")

from pyrualean._backend import Ledger

from examples.hei_rebot.restocking import online


def make_agent():
    sim = SimpleNamespace(
        ticks=0,
        dt=0.002,
        phase="lift",
        timeline=[],
        failure=None,
        claim=None,
        checks={"stable": True},
        tail_peak=[0, 0],
    )

    def step():
        assert sim.phase == "inference"
        sim.ticks += 1

    sim._step = step

    def state():
        measured = [0.0] * 18
        measured[6] = -1.5
        measured[13] = -max(0, 2 - sim.ticks / 4)
        return dict(ticks=sim.ticks, measured=measured, target=[0.0] * 18)

    bridge = SimpleNamespace(
        ledger=Ledger(),
        student=SimpleNamespace(sensors=SimpleNamespace(state=state), navigation=None),
        views=SimpleNamespace(frames={"front": 1}, focus=1),
    )
    agent = SimpleNamespace(sim=sim, bridge=bridge, history=[], request=lambda: {"tick": sim.ticks})

    def execute(code):
        agent.history.append({"code": code, "tick": sim.ticks})
        if code == "finish":
            sim.claim = "stuck"

    agent.execute = execute
    return agent


def test_inference_physics_accumulates_and_replays(monkeypatch, tmp_path):
    agent = make_agent()
    clock = iter([0, 0.0032, 1, 1.0032])
    monkeypatch.setattr(online, "monotonic", lambda: next(clock))
    replies = iter(["observe", "finish"])
    online.interact(agent, lambda _: next(replies), tmp_path, inference_physics=True)
    assert [row["tick"] for row in agent.history] == [1, 3]
    assert agent.bridge.ledger.env_steps() == 3
    # Queries keep the exposure from the outstanding student request.
    assert agent.bridge.views.frames == {"front": 1} and agent.bridge.views.focus is None
    assert agent.sim.phase == "lift" and not agent.sim.checks and not hasattr(agent.sim, "tail_peak")
    replay = make_agent()
    for row in agent.history:
        online.advance_wait(replay, row["wait_steps"])
    assert replay.sim.timeline == agent.sim.timeline and replay.sim.ticks == 3
    waits = [row.to_dict()["summary"] for row in agent.bridge.ledger]
    assert waits == [row.to_dict()["summary"] for row in replay.bridge.ledger]
    assert waits[1] == {
        "before": {"tick": 1, "gap_mm": {"right": 24.0, "left": 28.0}},
        "after": {"tick": 3, "gap_mm": {"right": 24.0, "left": 20.0}},
        "duration_s": 0.004,
        "gap_delta_mm": {"right": 0.0, "left": -8.0},
    }
    assert "gap_delta_mm" not in agent.history[1]


def test_lost_encoder_sample_does_not_turn_into_a_zero_gap_or_a_motion():
    agent = make_agent()
    sensors = agent.bridge.student.sensors
    state = sensors.state

    def fail_at_reply():
        if agent.sim.ticks:
            raise ValueError("Motor feedback unavailable")
        return state()

    sensors.state = fail_at_reply
    online.advance_wait(agent, 3)
    (record,) = agent.bridge.ledger
    assert record.ok and record.env_steps == 3
    assert record.summary["before"]["gap_mm"]["left"] == 32
    assert record.summary["after"] == {"tick": 3, "unavailable": "Motor feedback unavailable"}
    assert record.summary["gap_delta_mm"] == {"left": None, "right": None}
    assert not agent.history


def test_wait_rejects_stale_readings_and_reports_out_of_range_per_hand():
    agent = make_agent()
    sensors = agent.bridge.student.sensors
    state = sensors.state
    before = state()
    before["measured"][6] = 0.1
    sensors.state = lambda: before
    online.advance_wait(agent, 2)
    (wait,) = agent.bridge.ledger
    assert wait.summary["before"]["gap_mm"] == {"left": 32.0, "right": None}
    assert wait.summary["after"] == {"tick": 2, "unavailable": "Motor sample is not current"}
    assert wait.summary["gap_delta_mm"] == {"left": None, "right": None}


@pytest.mark.parametrize("archived", [False, True])
def test_interrupted_cell_assigns_inference_delay_only_to_the_just_recorded_turn(tmp_path, monkeypatch, archived):
    agent = make_agent()
    clock = iter([0, 0.005])
    monkeypatch.setattr(online, "monotonic", lambda: next(clock))
    agent.history.append(dict(code="earlier", model_seconds=1, wait_steps=500))

    def interrupt(code):
        if archived:
            agent.history.append(dict(code=code))
        raise OSError("sensor failed")

    agent.execute = interrupt
    with pytest.raises(OSError, match="sensor failed"):
        online.interact(agent, lambda _: "later", tmp_path, inference_physics=True)
    assert agent.history[0] == dict(code="earlier", model_seconds=1, wait_steps=500)
    if archived:
        assert agent.history[1] == dict(code="later", model_seconds=0.005, wait_steps=2)
    else:
        assert len(agent.history) == 1


def test_timeout_still_advances_physics(monkeypatch, tmp_path):
    agent = make_agent()
    clock = iter([0, 6.52])
    monkeypatch.setattr(online, "monotonic", lambda: next(clock))

    def fail(body):
        raise TimeoutError("no reply")

    with pytest.raises(TimeoutError, match="no reply"):
        online.interact(agent, fail, tmp_path, inference_physics=True)
    assert not agent.history and agent.sim.ticks == agent.bridge.ledger.env_steps() == 3260
    (wait,) = agent.bridge.ledger
    assert wait.summary["after"]["tick"] == 3260
    assert wait.summary["gap_delta_mm"]["left"] == -32.0


@pytest.mark.parametrize("second_bad", [False, True])
def test_bad_model_output_reobserves_once_without_executing_the_prefix(monkeypatch, tmp_path, second_bad):
    from examples.hei_rebot.student import InvalidModelReply

    agent = make_agent()
    agent.request = lambda: dict(tick=agent.sim.ticks, messages=[dict(role="system", content="HEI")])
    clock = iter([0, 0.004, 1, 1.006])
    monkeypatch.setattr(online, "monotonic", lambda: next(clock))
    received = []

    def policy(body):
        received.append(body)
        if len(received) == 1 or second_bad:
            raise InvalidModelReply("private partial answer")
        return "finish"

    if second_bad:
        with pytest.raises(InvalidModelReply):
            online.interact(agent, policy, tmp_path, inference_physics=True)
        assert not agent.history
    else:
        online.interact(agent, policy, tmp_path, inference_physics=True)
        assert [step["code"] for step in agent.history] == ["finish"]
        assert agent.history[0]["wait_steps"] == 5
        assert agent.history[0]["model_seconds"] == pytest.approx(0.010)
        # Both observations matter. A single five-tick wait would execute against the stale first view.
        replay = make_agent()
        replay.request = lambda: dict(tick=replay.sim.ticks, messages=[dict(role="system", content="HEI")])
        folder = tmp_path / "replay"
        folder.mkdir()
        online.replay_sensors(replay, agent.history, folder, inference_physics=True)
        assert list(map(json.loads, (folder / "requests.jsonl").read_text().splitlines())) == received
        assert [r.env_steps for r in replay.bridge.ledger] == [2, 3]
        assert replay.history == [
            dict(code="finish", tick=5, wait_steps=5, model_attempts=2, attempt_wait_steps=[2, 3])
        ]
    assert [body["tick"] for body in received] == [0, 2]
    assert received[0]["messages"] != received[1]["messages"]
    assert "private" not in str(received[1])
    assert agent.sim.ticks == agent.bridge.ledger.env_steps() == 5
    assert list(map(json.loads, (tmp_path / "requests.jsonl").read_text().splitlines())) == received


def test_sensor_replay_archives_each_exposure_before_its_recorded_wait(tmp_path):
    agent = make_agent()
    turns = [dict(code="observe", wait_steps=2), dict(code="finish", wait_steps=3)]
    online.replay_sensors(agent, turns, tmp_path, inference_physics=True)
    assert list(map(json.loads, (tmp_path / "requests.jsonl").read_text().splitlines())) == [dict(tick=0), dict(tick=2)]
    assert [t["tick"] for t in agent.history] == [2, 5]
    assert [t["wait_steps"] for t in agent.history] == [2, 3]


@pytest.mark.parametrize("split", [None, [1, 1], [False, 5], [-1, 6], [1, 3, 1]])
def test_replay_rejects_unreproducible_retry_without_motion(tmp_path, split):
    agent = make_agent()
    turn = dict(code="finish", wait_steps=5, model_attempts=2, attempt_wait_steps=split)
    with pytest.raises(ValueError, match="attempt"):
        online.replay_sensors(agent, [turn], tmp_path, inference_physics=True)
    assert not agent.history and agent.sim.ticks == 0


def test_interrupted_wait_records_only_executed_ticks():
    agent = make_agent()

    def interrupt():
        agent.sim.ticks += 1
        raise KeyboardInterrupt

    agent.sim._step = interrupt
    with pytest.raises(KeyboardInterrupt):
        online.advance_wait(agent, 50)
    assert agent.bridge.ledger.env_steps() == 1
    assert not agent.bridge.ledger.records[0].ok
    assert agent.bridge.ledger.records[0].summary["duration_s"] == 0.002
    assert agent.sim.phase == "lift"
