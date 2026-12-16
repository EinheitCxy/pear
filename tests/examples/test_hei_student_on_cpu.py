import json
from io import BytesIO
from unittest.mock import patch

import pytest

from examples.hei_rebot.student import QwenStudent


def response(**payload):
    return BytesIO(json.dumps(payload).encode())


def model(tmp_path, quant="fp8"):
    path = tmp_path / "Qwen3.8-27B-FP8"
    path.mkdir()
    (path / "config.json").write_text(json.dumps({"quantization_config": {"quant_method": quant}}))
    return dict(status="ok", model=str(path), draft=3, thinking=False, adapter=None)


def test_student_uses_only_policy_input(tmp_path):
    code = "robo.finish(finding='ok')"
    body = dict(messages=[{"role": "system", "content": "inspect"}], max_tokens=512)
    answer = dict(images=3, thinking=False, finish_reason="stop", text=json.dumps(dict(code=code)))
    with patch(
        "examples.hei_rebot.student.urlopen", side_effect=[response(**model(tmp_path)), response(**answer)]
    ) as http:
        assert QwenStudent()(body) == code
    request = json.loads(http.call_args.args[0].data)
    assert request.pop("response_schema")["required"] == ["code"]
    assert request == body and "response_schema" not in body


@pytest.mark.parametrize("quant,change", [("int4", {}), ("fp8", {"draft": 1}), ("fp8", {"thinking": True})])
def test_student_refuses_other_settings(tmp_path, quant, change):
    with patch("examples.hei_rebot.student.urlopen", return_value=response(**(model(tmp_path, quant) | change))):
        with pytest.raises(ValueError):
            QwenStudent()


def test_truncated_response_is_not_executed(tmp_path):
    truncated = response(
        images=3, thinking=False, finish_reason="length", text='{"code":"robo.finish(finding=\'ok\')"}'
    )
    with patch("examples.hei_rebot.student.urlopen", side_effect=[response(**model(tmp_path)), truncated]):
        with pytest.raises(ValueError, match="length"):
            QwenStudent()({"messages": [], "max_tokens": 512})
