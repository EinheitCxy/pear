import json
from unittest.mock import patch

import numpy as np
import pytest

pytest.importorskip("hei_robot_mujoco_physics_scene")


def test_decision_replay_and_tool_choice():
    from examples.hei_rebot.inventory import verify_moves
    from examples.hei_rebot.stock_teacher import scenario

    case, scene = scenario(14)
    assert scene["lane"] == ["lager", "spring"]
    moves = [["B", "buffer", "suction"], ["B", "A", "grip"], ["buffer", "B", "suction"]]
    assert verify_moves(case, "misplaced", moves)["ok"]
    moves[1][2] = "suction"
    assert verify_moves(case, "misplaced", moves)["reason"] == "wrong_tool"


def test_stop_before_model_call(tmp_path):
    from examples.hei_rebot import stock_teacher as teacher

    with (
        patch.object(teacher, "weekly", return_value={"usedPercent": 49}),
        patch.object(teacher, "observe", return_value={}),
        patch.object(teacher, "Astra") as model,
    ):
        with pytest.raises(RuntimeError, match="quota guard"):
            teacher.collect(tmp_path, 0)
        model.assert_not_called()


RESTOCK = """for i in range(2):
    robo.pick(source="A", tool="grip")
    robo.place(target="buffer")
robo.pick(source="stock", tool="grip")
robo.place(target="A")
for i in range(2):
    robo.pick(source="buffer", tool="grip")
    robo.place(target="A")
robo.finish(finding="low",visible_stock=3)"""


@pytest.fixture
def run_stock():
    from examples.hei_rebot.ari import CAMERAS, png
    from examples.hei_rebot.stock_program import decide
    from examples.hei_rebot.stock_teacher import SYSTEM, brief, scenario

    case = scenario(2)[0]
    frame = np.zeros((480, 640, 3), np.uint8)
    blocks = [dict(type="text", text=brief(case))]
    for camera in CAMERAS:
        blocks.extend([dict(type="text", text=camera), dict(type="image", image=png(frame))])
    body = dict(messages=[dict(role="system", content=SYSTEM), dict(role="user", content=blocks)], max_tokens=512)

    def run(code, ledger=None):
        cells = iter(['robo.get_inventory(sku="spring")', code])
        return decide(case, body, lambda _: next(cells), ledger, turns=2, carton=frame)[0]

    return run


def test_code_restock_replays_only_completed_pairs(tmp_path, run_stock):
    ledger = tmp_path / "ledger.jsonl"
    result = run_stock(RESTOCK, ledger)
    assert result["ok"] and result["finding"] == "low"
    assert [t["item"] for t in result["trace"]] == ["A0", "A1", "stock0", "A1", "A0"]
    calls = [json.loads(line) for line in ledger.read_text().splitlines()]
    assert [c["tool"] for c in calls] == ["get_inventory"] + ["pick", "place"] * 5 + ["finish"]
    assert result["feedback"]["call_results"][0]["result"] == {"holding": True}
    assert result == run_stock(RESTOCK)
    assert run_stock(RESTOCK.replace("grip", "suction"))["reason"] == "wrong_tool"
    assert run_stock(RESTOCK.replace('"low"', '"ok"'))["reason"] == "wrong_finding"


def test_cannot_execute_without_observations():
    from examples.hei_rebot.stock_program import StockProgram, decide
    from examples.hei_rebot.stock_teacher import scenario

    with pytest.raises(ValueError, match="observed case"):
        decide(scenario(2)[0], None, lambda _: pytest.fail("policy invoked without an observation"))
    with pytest.raises(ValueError, match="two-message"):
        StockProgram(None)


@pytest.mark.parametrize(
    "code",
    [
        'robo.finish(finding="low")',
        'robo.place(target="A")',
        'robo.pick(source="stock",tool="grip")\nrobo.finish(finding="low")',
        'robo.pick(source="A",tool="grip")\nrobo.pick(source="A",tool="grip")',
        'robo.move_pose(arm="left")',
        "import os",
        RESTOCK.split("robo.finish")[0],
        RESTOCK + '\nrobo.pick(source="stock",tool="grip")',
        '{"finding":"low","moves":[]}',
    ],
)
def test_reject_invalid_inventory_program(code, run_stock):
    assert not run_stock(code)["ok"]


def test_archive_without_turns_cannot_be_exported(tmp_path):
    from examples.hei_rebot.stock_dataset import export

    folder = tmp_path / "cases" / "case-0002"
    folder.mkdir(parents=True)
    (folder / "result.json").write_text(json.dumps(dict(index=2, code=RESTOCK, ok=True)))
    out = tmp_path / "sft"
    with pytest.raises(ValueError, match="turns"):
        export(folder.parent, out)
    assert not (out / "train.jsonl").read_text()
