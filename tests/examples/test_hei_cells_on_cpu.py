"""Restricted code cells run without a simulator or model."""

import pytest

from examples.hei_rebot.cells import Cells


def test_persistent_observations_and_control_flow():
    calls = []

    def dispatch(name, args):
        calls.append((name, args))
        return {"robot": {"xyz": [1, 2, 3]}, "status": "ok"}

    cells = Cells(("sense", "move"))
    cells.execute("result = robo.sense()", dispatch)
    cells.execute(
        """x = result["robot"]["xyz"][0]
for i in range(3):
    if i < 2:
        robo.move(delta=[-x / 2, i * 2, x + i])
    else:
        robo.move(delta=[0, 0, x - i], options={"wait": True})
""",
        dispatch,
    )
    assert calls == [
        ("sense", {}),
        ("move", {"delta": [-0.5, 0, 1]}),
        ("move", {"delta": [-0.5, 2, 2]}),
        ("move", {"delta": [0, 0, -1], "options": {"wait": True}}),
    ]


@pytest.mark.parametrize("result", [None, {"status": "execution_failed"}])
def test_failure_or_finish_stops_nested_execution(result):
    calls = []
    Cells(("move",)).execute(
        "for i in range(3):\n    if i == 0:\n        r = robo.move()\nrobo.move()",
        lambda name, args: calls.append(name) or result,
    )
    assert calls == ["move"]


@pytest.mark.parametrize(
    "tail",
    [
        "import os",
        "if False:\n    robo.other()",
        "robo.move(1)",
        "robo.move(**a)",
        "robo.move(x=1,x=2)",
        "robo.move(x=[1e999])",
        "robo.move(x=b'abc')",
        "robo.move(x=(1,2))",
        "robo.move(x={1: 2})",
        "robo.move(x=robo.move())",
        "x = robo.__class__",
        "robo = 2",
        "x = 2 ** 1000000",
        "while True: pass",
        "for i in range(33):\n    robo.move()",
        "for i in range(6):\n    for j in range(6):\n        robo.move()",
        "x = " + "-" * 200 + "1",
        "x = [" + "0," * 600 + "]",
        "x =",
    ],
)
def test_validate_whole_cell_before_motion(tail):
    calls = []
    with pytest.raises(ValueError):
        Cells(("move",)).execute("robo.move()\n" + tail, lambda *args: calls.append(args))
    assert not calls


@pytest.mark.parametrize(
    "source",
    [
        "x = 1/0",
        "x = 1e300 * 1e300",
        "x = 'a' * 999999",
        "x = missing",
        "x = [1][5]",
        "x = [0]\nfor i in range(32):\n    x = [x, x]",
    ],
)
def test_invalid_runtime_data(source):
    with pytest.raises(ValueError):
        Cells(()).execute(source, None)


def test_exact_call_limit_and_instruction_limit():
    calls = []
    session = Cells(("move",))
    session.execute("for i in range(32):\n    robo.move(x=i)", lambda _, args: calls.append(args["x"]) or {})
    assert calls == list(range(32))
    with pytest.raises(ValueError, match="instructions"):
        session.execute(
            "robo.move(x=42)\nfor i in range(32):\n    for j in range(32):\n        x = i + j + 1",
            lambda _, args: calls.append(args["x"]) or {},
        )
    assert len(calls) == 32


@pytest.mark.parametrize("bad", [{"v": float("nan")}, {"v": "x" * 5000}, [1]])
def test_bad_result_stops_before_next_call(bad):
    calls = []
    with pytest.raises(ValueError):
        Cells(("sense", "move")).execute("x = robo.sense()\nrobo.move()", lambda name, _: calls.append(name) or bad)
    assert calls == ["sense"]
