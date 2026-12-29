import json
from io import BytesIO
from unittest.mock import patch
from urllib.error import HTTPError

import pytest

from examples.hei_rebot.student import InvalidModelReply, QwenStudent


def response(**payload):
    return BytesIO(json.dumps(payload).encode())


def model(tmp_path, *, bits=4, activation=None, dtype="bfloat16", method="compressed-tensors"):
    path = tmp_path / "Qwen3.8-27B-AWQ-INT4"
    path.mkdir()
    group = dict(weights=dict(num_bits=bits, type="int"), input_activations=activation, output_activations=None)
    quant = dict(quant_method=method, config_groups=dict(group_0=group))
    (path / "config.json").write_text(json.dumps(dict(text_config=dict(dtype=dtype), quantization_config=quant)))
    return dict(
        status="ok",
        model=str(path),
        draft=3,
        thinking=False,
        adapter=None,
        kv_cache_memory_bytes=3221225472,
        max_model_len=24576,
    )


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
    assert [c.kwargs["timeout"] for c in http.call_args_list] == [120, 120]


@pytest.mark.parametrize(
    "config,change",
    [
        (dict(method="fp8"), {}),
        (dict(bits=8), {}),
        (dict(activation={"num_bits": 4}), {}),
        (dict(dtype="float32"), {}),
        ({}, {"draft": 1}),
        ({}, {"thinking": True}),
        ({}, {"kv_cache_memory_bytes": 3000000000}),
        ({}, {"kv_cache_memory_bytes": None}),
        ({}, {"model": "/models/Qwen3.8-27B-FP8"}),
    ],
)
def test_student_refuses_other_settings(tmp_path, config, change):
    with patch("examples.hei_rebot.student.urlopen", return_value=response(**(model(tmp_path, **config) | change))):
        with pytest.raises(ValueError):
            QwenStudent()


@pytest.mark.parametrize("size", ["missing", None, 12288, 24575, 24576.0, True, "32768"])
def test_student_requires_a_large_enough_integer_context(tmp_path, size):
    health = model(tmp_path)
    if size == "missing":
        del health["max_model_len"]
    else:
        health["max_model_len"] = size
    with patch("examples.hei_rebot.student.urlopen", return_value=response(**health)):
        with pytest.raises(ValueError, match="max_model_len.*24576"):
            QwenStudent()


def test_student_accepts_an_explicit_larger_context(tmp_path):
    health = dict(model(tmp_path), max_model_len=32768)
    with patch("examples.hei_rebot.student.urlopen", return_value=response(**health)):
        assert QwenStudent().health["max_model_len"] == 32768


@pytest.mark.parametrize(
    "output",
    [
        {},
        {"text": '{"code":"robo.move_base(dx=0.1)"}'},
        {"finish_reason": "stop"},
        {"finish_reason": "stop", "text": None},
        {"finish_reason": "stop", "text": "robo.move_base(dx=0.1)"},
        {"finish_reason": "stop", "text": '{"code":'},
        {"finish_reason": "stop", "text": '{"code":"   "}'},
        {"finish_reason": "stop", "text": '{"code":["robo.move_base(dx=0.1)"]}'},
        {"finish_reason": "stop", "text": '{"code":"a","code":"b"}'},
        {"finish_reason": "stop", "text": '{"code":"a","note":1}'},
        {"finish_reason": "length", "text": '{"code":"robo.move_base(dx=0.1)"}'},
    ],
)
def test_malformed_model_output_is_archived_and_never_executed(tmp_path, output):
    reply = dict(images=3, thinking=False, **output)
    archived = []
    with patch("examples.hei_rebot.student.urlopen", side_effect=[response(**model(tmp_path)), response(**reply)]):
        with pytest.raises(InvalidModelReply):
            QwenStudent(record=archived.append)(dict(messages=[], max_tokens=512))
    assert archived == [reply]


@pytest.mark.parametrize(
    "data",
    [
        b"not-json",
        b"null",
        b"[]",
        b"{}",
        b'{"images":3}',
        b'{"images":4,"thinking":false}',
        b'{"images":3,"thinking":true}',
    ],
)
def test_service_and_mode_failures_are_not_retryable_model_replies(tmp_path, data):
    with patch("examples.hei_rebot.student.urlopen", side_effect=[response(**model(tmp_path)), BytesIO(data)]):
        with pytest.raises(ValueError) as error:
            QwenStudent()(dict(messages=[], max_tokens=512))
    assert not isinstance(error.value, InvalidModelReply)


def test_truncated_response_is_not_executed(tmp_path):
    truncated = response(
        images=3, thinking=False, finish_reason="length", text='{"code":"robo.finish(finding=\'ok\')"}'
    )
    with patch("examples.hei_rebot.student.urlopen", side_effect=[response(**model(tmp_path)), truncated]):
        with pytest.raises(ValueError, match="length"):
            QwenStudent()({"messages": [], "max_tokens": 512})


def test_thinking_failure_reports_the_server_reason_and_never_becomes_a_cell(tmp_path):
    problem = "Thinking exhausted output budget (3072/3072 tokens)"
    error = HTTPError("http://127.0.0.1:5599/sample", 400, "Bad Request", {}, response(error=problem))
    replies = []
    with patch(
        "examples.hei_rebot.student.urlopen", side_effect=[response(**(model(tmp_path) | dict(thinking=True))), error]
    ) as http:
        policy = QwenStudent(thinking=True, record=replies.append)
        with pytest.raises(RuntimeError, match="exhausted output budget.*3072/3072"):
            policy(dict(messages=[], max_tokens=3072))
    assert not replies and http.call_count == 2


def test_thinking_requires_opt_in_and_only_executes_the_final_json(tmp_path):
    health = model(tmp_path) | dict(thinking=True)
    code = "print(robo.get_planogram())"
    answer = dict(
        images=3,
        thinking=True,
        thinking_tokens=25,
        thinking_end="model",
        finish_reason="stop",
        text=json.dumps(dict(code=code)),
    )
    body = dict(messages=[], max_tokens=5120, answer_reserve=512)
    with patch(
        "examples.hei_rebot.student.urlopen",
        side_effect=[
            response(**health),
            response(**answer),
            response(**(answer | dict(thinking_tokens=0))),
            response(**(answer | dict(thinking=False))),
            response(**(answer | dict(thinking_end=None))),
        ],
    ) as http:
        policy = QwenStudent(thinking=True)
        assert policy(body) == code
        assert json.loads(http.call_args.args[0].data)["answer_reserve"] == 512
        # Health waits behind active generation on the same single-threaded server.
        assert [c.kwargs["timeout"] for c in http.call_args_list] == [600, 600]
        for _ in range(3):
            with pytest.raises(ValueError, match="thinking"):
                policy(body)
