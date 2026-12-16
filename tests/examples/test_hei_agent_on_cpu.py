import numpy as np
import pytest

pytest.importorskip("pyrualean")
pytest.importorskip("rpent")
from examples.hei_rebot.agent import Agent


class Fake:
    ticks = 0
    claim = None
    success = False
    task = "Move cube"

    def __init__(self):
        self.sim = self

    def state(self):
        return dict(measured=[0] * 18, target=[0] * 18)

    def rgb(self, camera):
        return np.zeros((10, 10, 3), dtype=np.uint8)

    def finish(self, status, summary):
        self.claim = status
        return dict(status="finished")

    def ground(self, query, camera):
        return dict(status="execution_failed", reason="occluded")


def test_no_false_positive_or_extra_tools():
    a = Agent(Fake())
    assert a.execute("robo.pick(arm='left')")["exception"]
    result = a.execute("robo.ground(query='red cube')\nrobo.finish(status='success',summary='bad')")
    assert result["call_results"][0]["result"]["reason"] == "occluded"
    assert a.sim.claim is None
    prompt = a.request()["messages"][1]["content"]
    assert len(prompt) == 7 and "occluded" in prompt[0]["text"]
    a.execute("robo.finish(status='success',summary='unverified')")
    assert not a.success
