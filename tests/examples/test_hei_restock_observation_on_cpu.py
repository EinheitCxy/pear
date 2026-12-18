"""The student must get the same public measurements from prompts and tool calls."""

import json

import numpy as np
import pytest

pytest.importorskip("pyrualean")
pytest.importorskip("rpent")
pytest.importorskip("hei_robot_mujoco_physics_scene")

from examples.hei_rebot.agent import Agent
from examples.hei_rebot.restocking.decision import Decisions


class Inputs:
    restock = mobile = True
    tabletop = False
    task = "hidden target hei_object_stock_Coke375_7"
    ticks = 42
    sku = "Coke375"
    source_index = 0
    slot = (0.535, 0.13)
    claim = None
    secret = "hidden object position"

    def __init__(self):
        self.sim = self
        self.decisions = Decisions()

    def state(self):
        return dict(
            ticks=self.ticks,
            names=[f"joint{i}" for i in range(18)],
            measured=[0.25] * 18,
            target=[0.5] * 18,
            base_xyyaw=[1.0, 2.0, 3.0],
            arms={side: {"xyz": [1, 2, 3]} for side in ("left", "right")},
            restock=dict(object_mm=self.secret, pads=2, shelf_support=True),
        )

    def rgb(self, camera):
        return np.zeros((6, 8, 3), dtype=np.uint8)

    def propose_grasps(self, **kwargs):
        return dict(status="completed", count=1, candidates=[{"xyz": [0, 0, 0.2]}])


def observe(agent):
    body = agent.request()
    content = body["messages"][1]["content"]
    assert sum(part["type"] == "image" for part in content) == 3
    return body["messages"][0]["content"], json.loads(content[0]["text"])


def test_student_only_receives_public_work_order_motors_and_rgb():
    sim = Inputs()
    agent = Agent(sim)
    prompt, data = observe(agent)
    assert "robo.propose_grasps" in prompt and "robo.move_delta" in prompt
    assert "Coke375" in data["task"] and "0.535" in data["task"]
    assert not {"recall", "tune_segment", "execute_segment"} & set(agent.cells.tools)
    assert "propose_grasps" in agent.cells.tools
    assert set(data["robot"]) == {"ticks", "names", "measured", "target"}
    assert data["robot"]["measured"] != data["robot"]["target"]
    receipt = agent.execute("s = robo.state()")
    assert receipt["call_results"][0]["result"] == data["robot"] == agent.cells._locals["s"]
    assert "hidden" not in json.dumps([prompt, data, receipt, agent.bridge.ledger.records[-1].to_dict()])
    previous = agent.request()
    sim.secret = "another hidden value"
    assert agent.request() == previous
    assert agent.execute('p=robo.tune_segment(segment="approach")')["exception"]
    assert not agent.execute('p=robo.propose_grasps(sku="Coke375", bottom_xyz=[0,0,0])')["exception"]
    _, after = observe(agent)
    assert after["prior"][0]["result"] == agent.cells._locals["p"]


def test_teacher_keeps_private_measurements_and_references():
    agent = Agent(Inputs(), privileged=True)
    _, data = observe(agent)
    assert data["robot"]["restock"]["object_mm"] == Inputs.secret
    assert {"recall", "tune_segment", "execute_segment"} <= set(agent.cells.tools)
    assert agent.bridge.call("state", {})["restock"] == data["robot"]["restock"]


def test_export_keeps_student_inputs_and_rejects_privileged_data(tmp_path):
    from examples.hei_rebot.restocking.samples import export_verified

    body = Agent(Inputs()).request()
    code = 'robo.finish(status="success",summary="Released on shelf")'
    report = dict(
        controller="astra_student_tools",
        privileged=False,
        grasp_assist=False,
        success=True,
        physical_success=True,
        steps=250,
        ledger_steps=250,
        cells=1,
    )
    turn = dict(
        code=code, feedback=dict(exception=None, call_results=[dict(tool="finish", result=dict(status="finished"))])
    )
    source = tmp_path / "astra" / "0001"
    source.mkdir(parents=True)
    meta = dict(model="gpt-6.3-astra", reasoning_effort="medium", returncode=0)
    (source / "metadata.json").write_text(json.dumps(meta))
    (source / "response.txt").write_text(json.dumps(dict(code=code)))
    (tmp_path / "turns.json").write_text(json.dumps([turn]))
    (tmp_path / "report.json").write_text(json.dumps(report))
    requests = tmp_path / "requests.jsonl"
    requests.write_text(json.dumps(Agent(Inputs(), privileged=True).request()))
    with pytest.raises(ValueError, match="public"):
        export_verified(tmp_path)
    assert not (tmp_path / "sft.jsonl").exists()
    requests.write_text(json.dumps(body))
    export_verified(tmp_path)
    sample = json.loads((tmp_path / "sft.jsonl").read_text())
    assert sample["body"] == body and sample["code"] == code
    (tmp_path / "report.json").write_text(json.dumps(dict(report, physical_success=False)))
    with pytest.raises(ValueError, match="physically"):
        export_verified(tmp_path)
