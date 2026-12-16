import numpy as np
import pytest

pytest.importorskip("hei_robot_mujoco_physics_scene")
pytest.importorskip("pyrualean")
pytest.importorskip("rpent")
from examples.hei_rebot.agent import png
from examples.hei_rebot.dataset import compare_inputs, target


def view(values, text="state"):
    image = png(np.array([values], dtype=np.uint8))
    return dict(messages=[dict(role="user", content=[dict(type="text", text=text), dict(type="image", image=image)])])


def test_render_rounding():
    frame = view([[0, 0, 0], [0, 0, 0]])
    assert compare_inputs(frame, frame) == 0
    assert compare_inputs(frame, view([[0, 1, 0], [0, 0, 0]])) == 1
    for changed in (view([[2, 0, 0], [0, 0, 0]]), view([[0, 1, 0], [1, 0, 0]]), view([[0, 0, 0], [0, 0, 0]], "other")):
        with pytest.raises(ValueError):
            compare_inputs(frame, changed)


def test_failed_cell_excluded():
    assert (
        target(dict(receipt=dict(exception=None, call_results=[dict(result=dict(status="execution_failed"))]))) is None
    )


def test_passive_reads_can_be_supervised():
    receipt = dict(exception=None, call_results=[dict(tool="state", result=dict(measured=[0] * 18))])
    assert target(dict(receipt=receipt, code="s = robo.state()")) == "s = robo.state()"
