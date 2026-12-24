"""Inference latency must consume physics time without inventing a motion."""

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
    bridge = SimpleNamespace(ledger=Ledger(), views=SimpleNamespace(frames={"front": 1}, focus=1))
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
    assert not agent.bridge.views.frames and agent.bridge.views.focus is None
    assert agent.sim.phase == "lift" and not agent.sim.checks and not hasattr(agent.sim, "tail_peak")
    replay = make_agent()
    for row in agent.history:
        online.advance_wait(replay, row["wait_steps"])
    assert replay.sim.timeline == agent.sim.timeline and replay.sim.ticks == 3


def test_timeout_still_advances_physics(monkeypatch, tmp_path):
    agent = make_agent()
    clock = iter([0, 6.52])
    monkeypatch.setattr(online, "monotonic", lambda: next(clock))

    def fail(body):
        raise TimeoutError("no reply")

    with pytest.raises(TimeoutError, match="no reply"):
        online.interact(agent, fail, tmp_path, inference_physics=True)
    assert not agent.history and agent.sim.ticks == agent.bridge.ledger.env_steps() == 3260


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
    assert agent.sim.phase == "lift"
