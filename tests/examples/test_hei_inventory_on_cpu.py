"""Decision replay for front-access store lanes."""

import json
from copy import deepcopy

import pytest

from examples.hei_rebot.inventory import verify


@pytest.fixture
def case():
    return {
        "task": "inspect",
        "lane": "A",
        "sku": "cola",
        "capacity": 3,
        "threshold": 2,
        "source": "stock",
        "plan": {"A": "cola", "B": "tea"},
        "slots": {"A": ["a", "b"], "B": [], "stock": ["c"], "order": [], "buffer": []},
        "items": {
            "a": {"sku": "cola", "lot": 1, "tool": "suction"},
            "b": {"sku": "cola", "lot": 2, "tool": "grip"},
            "c": {"sku": "cola", "lot": 3, "tool": "grip"},
            "x": {"sku": "tea", "lot": 1, "tool": "grip"},
        },
    }


def check(case, finding, *moves):
    return verify(case, json.dumps({"finding": finding, "moves": moves}))


def test_rear_restock(case):
    before = deepcopy(case)
    a = ["A", "buffer", "suction"]
    b = ["A", "buffer", "grip"]
    c = ["stock", "A", "grip"]
    restore = [["buffer", "A", "grip"], ["buffer", "A", "suction"]]
    result = check(case, "low", a, b, c, *restore)
    assert result["ok"]
    assert [step["item"] for step in result["trace"]] == ["a", "b", "c", "b", "a"]
    assert not check(case, "low", c)["ok"]
    assert not check(case, "low", a, b, c, restore[0])["ok"]
    assert not check(case, "low", a, b, c, *restore, a, restore[1])["ok"]
    assert not check(case, "low", b, a, c, *restore)["ok"]
    assert not check(case, "low", a, b, ["stock", "B", "grip"], ["B", "A", "grip"], *restore)["ok"]
    assert case == before


def test_empty_requires_full_and_oldest_first(case):
    case["slots"].update(A=[], stock=["c", "b", "a"])
    grip = ["stock", "A", "grip"]
    suction = ["stock", "A", "suction"]
    assert check(case, "empty", grip, grip, suction)["ok"]
    assert not check(case, "empty", grip)["ok"]
    case["slots"]["stock"] = ["a", "b", "c"]
    assert not check(case, "empty", suction, grip, grip)["ok"]
    assert check(
        case,
        "empty",
        ["stock", "buffer", "suction"],
        ["stock", "buffer", "grip"],
        grip,
        ["buffer", "A", "grip"],
        ["buffer", "A", "suction"],
    )["ok"]


def test_misplacement_takes_priority(case):
    case["slots"]["A"] = ["a", "x"]
    assert not check(case, "low")["ok"]
    assert check(case, "misplaced", ["A", "buffer", "suction"], ["A", "B", "grip"], ["buffer", "A", "suction"])["ok"]
    assert not check(case, "misplaced", ["A", "B", "suction"])["ok"]


@pytest.mark.parametrize("stock", [[], ["x", "c"], ["c", "x", "b"]])
def test_blocked_replenishment(case, stock):
    case["slots"].update(A=["a"], stock=stock)
    assert check(case, "unavailable")["ok"]
    assert not check(case, "unavailable", ["A", "buffer", "suction"])["ok"]


def test_order_and_noop(case):
    case["threshold"] = 1
    assert check(case, "ok")["ok"]
    case["task"] = "order"
    for src, tool in [("stock", "grip"), ("A", "suction")]:
        case["source"] = src
        assert check(case, "pick", [src, "order", tool])["ok"]
        assert not check(case, "pick", [src, "order", tool], [src, "order", tool])["ok"]
    case["sku"] = "tea"
    assert check(case, "unavailable")["ok"]


@pytest.mark.parametrize(
    "code",
    [
        'open("/etc/passwd")',
        "null",
        "{}",
        '{"finding":"low","finding":"ok","moves":[]}',
        '{"finding":"low","moves":[[{},1,"grip"]]}',
        '{"finding":"low","moves":[["A","stock","suction"]]}',
        '{"finding":"low","moves":[["order","A","suction"]]}',
        '{"finding":"low","moves":[["A","A","suction"]]}',
        '{"finding":"low","moves":[["A","buffer","suction","extra"]]}',
    ],
)
def test_reject_unsafe_decisions(case, code):
    assert not verify(case, code)["ok"]


def test_equal_new_lots_and_bad_fifo(case):
    case["slots"].update(A=["a"], stock=["c", "b"])
    case["items"]["c"]["lot"] = 2
    steps = [["A", "buffer", "suction"], ["stock", "A", "grip"], ["stock", "A", "grip"], ["buffer", "A", "suction"]]
    assert check(case, "low", *steps)["ok"]
    case["items"]["a"]["lot"] = 4
    assert check(case, "low", *steps)["reason"] == "fifo_violation"


def test_no_using_unrelated_shelf_as_buffer(case):
    case["slots"].update(A=["a", "x"], C=[])
    case["plan"]["C"] = "juice"
    assert not check(case, "misplaced", ["A", "C", "suction"], ["A", "B", "grip"], ["C", "A", "suction"])["ok"]
