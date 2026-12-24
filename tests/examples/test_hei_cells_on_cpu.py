"""Restricted code cells run without a simulator or model."""

import pytest

from examples.hei_rebot.cells import Cells


def test_unpacking_error_explains_how_to_split_assignments_before_motion():
    calls = []
    code = "fx, fy = 0.0721, -0.9974\nrobo.move(dx=fx)"
    with pytest.raises(ValueError, match="one name per statement"):
        Cells(("move",)).execute(code, lambda name, args: calls.append(args))
    assert not calls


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


def test_print_obeys_loop_and_failed_call_semantics():
    calls = []
    session = Cells(("sense",))

    def dispatch(name, args):
        calls.append(args)
        return {"status": "execution_failed" if args["i"] else "ok"}

    session.execute("for i in range(3):\n    print(robo.sense(i=i))", dispatch)
    assert calls == [{"i": 0}, {"i": 1}]
    assert session.stdout == "{'status': 'ok'}\n{'status': 'execution_failed'}\n"


def test_print_measurements_does_not_prevent_the_next_proposal():
    session = Cells(("propose_grasps",))
    calls = []
    session.execute(
        "bottom_est = [0.02208, -0.55462, 0.21892 - 0.2105]\n"
        'print("bottom estimate:", bottom_est)\n'
        'result = robo.propose_grasps(sku="Coke375", bottom_xyz=bottom_est, approach="top", top_k=3)\n'
        'print("items", result["count"], "z", bottom_est[2])',
        lambda name, kwargs: calls.append((name, kwargs)) or {"count": 1},
    )
    assert len(calls) == 1 and calls[0][0] == "propose_grasps"
    xyz = calls[0][1]["bottom_xyz"]
    assert xyz == pytest.approx([0.02208, -0.55462, 0.00842])
    assert session.stdout == f"bottom estimate: {xyz}\nitems 1 z {xyz[2]}\n"
    with pytest.raises(ValueError, match="output too large"):
        session.execute('x="' + "x" * 2100 + '"\nprint(x,x)', None)


@pytest.mark.parametrize("status", ["moved", "execution_failed"])
def test_literal_after_motion_is_only_stdout_and_never_runs_on_failure(status):
    calls = []
    session = Cells(("move_pose",))
    session.execute(
        'g = {"pre_xyz": [0.01, -0.65, 0.35]}\n'
        'robo.move_pose(arm="right", xyz=g["pre_xyz"])\n'
        'print("moved to pre-grasp")',
        lambda name, args: calls.append((name, args)) or {"status": status},
    )
    assert calls == [("move_pose", {"arm": "right", "xyz": [0.01, -0.65, 0.35]})]
    assert session.stdout == ("moved to pre-grasp\n" if status == "moved" else "")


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
        "print(robo.other())",
        "print(robo.move(1))",
        "print(robo.move(), file=out)",
        "print(robo.move(), robo.move())",
        'print("a",robo.move())',
        "print(b'bytes')",
        "print(open('file'))",
        "print(print(robo.move()))",
        "print(x.__class__)",
        "print(x, file=out)",
        "print(robo.move()['status'])",
        "v = print(robo.move())",
        "for i in range(32):\n    print(robo.move())",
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
