import json
from unittest.mock import patch

import pytest

pytest.importorskip("hei_robot_mujoco_physics_scene")


def test_decision_replay_and_tool_choice():
    from examples.hei_rebot.inventory import verify
    from examples.hei_rebot.stock_teacher import scenario

    case, scene = scenario(14)
    assert scene["lane"] == ["lager", "spring"]
    code = json.dumps(
        dict(finding="misplaced", moves=[["B", "buffer", "suction"], ["B", "A", "grip"], ["buffer", "B", "suction"]])
    )
    assert verify(case, code)["ok"]
    assert not verify(case, code.replace("grip", "suction"))["ok"]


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
robo.finish(finding="low")"""


def test_code_restock_replays_only_completed_pairs(tmp_path):
    from examples.hei_rebot.stock_program import replay
    from examples.hei_rebot.stock_teacher import scenario

    case, _ = scenario(2)
    ledger = tmp_path / "ledger.jsonl"
    result = replay(case, RESTOCK, ledger)
    assert result["ok"] and result["finding"] == "low"
    assert [t["item"] for t in result["trace"]] == ["A0", "A1", "stock0", "A1", "A0"]
    calls = [json.loads(line) for line in ledger.read_text().splitlines()]
    assert [c["tool"] for c in calls] == ["pick", "place"] * 5 + ["finish"]
    assert result["feedback"]["call_results"][0]["result"] == {"holding": True}
    assert result == replay(case, RESTOCK)
    assert replay(case, RESTOCK.replace("grip", "suction"))["reason"] == "wrong_tool"
    assert replay(case, RESTOCK.replace('"low"', '"ok"'))["reason"] == "wrong_finding"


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
def test_reject_invalid_inventory_program(code):
    from examples.hei_rebot.stock_program import replay
    from examples.hei_rebot.stock_teacher import scenario

    assert not replay(scenario(2)[0], code)["ok"]


def test_program_export_replays_code_and_keeps_failures_out_of_sft(tmp_path):
    from examples.hei_rebot.stock_dataset import export
    from examples.hei_rebot.stock_program import replay
    from examples.hei_rebot.stock_teacher import SYSTEM, scenario

    root = tmp_path / "cases"
    for i in (2, 12):
        case, _ = scenario(i)
        folder = root / f"case-{i:04d}"
        path = folder / "astra/0001"
        path.mkdir(parents=True)
        receipt = replay(case, RESTOCK, folder / "ledger.jsonl")
        split = "train" if i == 2 else "validation"
        result = dict(index=i, split=split, code=RESTOCK, **receipt)
        meta = dict(model="gpt-6.3-astra", reasoning_effort="medium", returncode=0, elapsed_s=2, usage={})
        for file, doc in [
            (folder / "case.json", case),
            (folder / "request.json", {"messages": [{"role": "system", "content": SYSTEM}]}),
            (folder / "quota.json", {"usedPercent": 30}),
            (folder / "result.json", result),
            (path / "response.txt", {"code": RESTOCK}),
            (path / "metadata.json", meta),
        ]:
            file.write_text(json.dumps(doc))
    out = tmp_path / "sft"
    summary = export(root, out)
    assert summary["accepted"] == 1 and summary["attempts"] == 2
    assert summary["findings"] == {"low": 1}
    assert json.loads((out / "train.jsonl").read_text())["code"] == RESTOCK
    assert (out / "validation.jsonl").read_text() == ""
    assert (out / "programs/case-0002.py").read_text().strip() == RESTOCK
    (path / "response.txt").write_text(json.dumps({"code": RESTOCK + "\n"}))
    with pytest.raises(ValueError, match="Replay mismatch"):
        export(root, tmp_path / "bad")
