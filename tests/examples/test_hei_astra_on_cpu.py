"""Exercise the Astra CLI transport without contacting a model."""

import base64
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from examples.hei_rebot.astra import Astra, _inputs, _response


def body():
    parts = [{"type": "text", "text": "lift"}]
    for label in ("front", "left_wrist", "right_wrist"):
        image = base64.b64encode(label.encode()).decode()
        parts.extend([{"type": "text", "text": label}, {"type": "image", "image": "data:image/png;base64," + image}])
    return {"messages": [{"role": "system", "content": "rules"}, {"role": "user", "content": parts}]}


def fake_cli(response, tool=False, *, effort="low", usage=None):
    def start(args, **kw):
        cwd = Path(kw["cwd"])
        assert not list(cwd.iterdir())
        images = [Path(args[i + 1]).read_text() for i, a in enumerate(args) if a == "--image"]
        assert images == ["front", "left_wrist", "right_wrist"]
        assert args[args.index("--model") + 1] == "gpt-6.3-astra"
        assert f'model_reasoning_effort="{effort}"' in args and "--ignore-user-config" in args
        assert "--ephemeral" in args and "--skip-git-repo-check" in args and "read-only" in args
        assert json.loads(Path(args[args.index("--output-schema") + 1]).read_text())["required"] == ["code"]
        events = [{"type": "turn.started"}, {"type": "error", "message": "Reconnecting... 2/5"}]
        if tool:
            events.append({"type": "item.started", "item": {"type": "command_execution"}})
        events.extend(
            [
                {"type": "item.completed", "item": {"type": "agent_message", "text": response}},
                {"type": "turn.completed", **({"usage": usage} if usage is not None else {})},
            ]
        )
        kw["stdout"].write("".join(json.dumps(e) + "\n" for e in events).encode())
        kw["stderr"].write(b"diagnostic")
        return MagicMock(returncode=0)

    return start


def test_astra_prompt_and_logs(tmp_path):
    raw = '{"code":"robo.move()"}'
    with patch("subprocess.Popen", side_effect=fake_cli(raw)):
        assert Astra(tmp_path)(body()) == "robo.move()"
    out = tmp_path / "astra/0001"
    assert (out / "response.txt").read_text() == raw
    assert (out / "stderr.log").read_text() == "diagnostic"
    meta = json.loads((out / "metadata.json").read_text())
    assert meta["returncode"] == 0 and meta["reasoning_effort"] == "low"
    assert meta["usage"] is None


def test_robot_code_is_an_artifact_with_task_only_comments(tmp_path):
    request = body()
    prompt, _ = _inputs(request, tmp_path)
    assert "omit greetings, names and sign-offs" in prompt
    assert "rules\n\nlift\n\nAttached images in order: front, left_wrist, right_wrist" in prompt
    assert request == body()


@pytest.mark.parametrize("focused", [False, True])
@pytest.mark.parametrize("num_notes", [2, 3, 4])
def test_astra_preserves_all_sensor_notes_in_order(tmp_path, focused, num_notes):
    request = body()
    blocks = request["messages"][1]["content"]
    if focused:
        blocks.extend([dict(type="text", text="focus"), blocks[2].copy()])
    notes = ["map", "motion", "grip", "odometry"][:num_notes]
    blocks.extend(dict(type="text", text=text) for text in notes)
    saved = json.dumps(request)
    prompt, images = _inputs(request, tmp_path)
    assert prompt.endswith("\n\n".join(notes))
    assert images[::2] == ["--image"] * (3 + focused)
    assert (tmp_path / "focus.png").exists() is focused
    assert json.dumps(request) == saved


@pytest.mark.parametrize(
    "value", [dict(type="image", image="x"), dict(type="text", text=4), dict(type="text", text="focus")]
)
def test_astra_rejects_incomplete_focus_or_nontext_feedback(tmp_path, value):
    request = body()
    request["messages"][1]["content"].append(value)
    with pytest.raises(ValueError):
        _inputs(request, tmp_path)


def test_completed_astra_turn_with_transport_warning(tmp_path):
    warning = dict(
        type="error",
        severity="warning",
        message="Falling back from WebSockets to HTTPS transport. stream disconnected before completion: tls handshake eof",
    )
    reply = dict(type="agent_message", text=json.dumps(dict(code="robo.state()")))
    usage = dict(output_tokens=122, reasoning_output_tokens=13)
    events = [
        dict(type="item.completed", item=warning),
        dict(type="item.completed", item=reply),
        dict(type="turn.completed", usage=usage),
    ]
    path = tmp_path / "events.jsonl"
    path.write_text("".join(json.dumps(event) + "\n" for event in events))
    meta = {}
    assert _response(tmp_path, meta) == "robo.state()"
    assert meta["usage"] == usage
    for changed in ({"severity": "error"}, {"message": "Unrelated warning"}, {"type": "command_execution"}):
        events[0]["item"] = dict(warning, **changed)
        path.write_text("".join(json.dumps(event) + "\n" for event in events))
        with pytest.raises(ValueError, match="Unexpected Astra tool activity"):
            _response(tmp_path, {})


def test_medium_usage_includes_rejected_completion(tmp_path):
    usage = {"input_tokens": 64, "cached_input_tokens": 12, "output_tokens": 9}
    teacher = Astra(tmp_path, effort="medium")
    with patch("subprocess.Popen", side_effect=fake_cli('{"code":"ok"}', effort="medium", usage=usage)):
        assert teacher(body()) == "ok"
    with patch("subprocess.Popen", side_effect=fake_cli("{}", effort="medium", usage=usage)), pytest.raises(ValueError):
        teacher(body())
    for index in ("0001", "0002"):
        meta = json.loads((tmp_path / "astra" / index / "metadata.json").read_text())
        assert meta["reasoning_effort"] == "medium" and meta["usage"] == usage


def test_invalid_effort(tmp_path):
    with pytest.raises(ValueError, match="effort"):
        Astra(tmp_path, effort="unknown")


@pytest.mark.parametrize(
    "raw,tool",
    [
        ('{"code":"a"}', True),
        ('{"code":"a","code":"b"}', False),
        ('{"code":7}', False),
        ("{}{}", False),
        ('{"code":"a","extra":true}', False),
    ],
)
def test_invalid_response(tmp_path, raw, tool):
    with patch("subprocess.Popen", side_effect=fake_cli(raw, tool)), pytest.raises(ValueError):
        Astra(tmp_path)(body())


def test_wait_for_single_teacher_process_without_deadline(tmp_path):
    with patch("subprocess.Popen") as proc, patch("os.killpg") as kill:
        child = proc.return_value
        child.returncode = 0
        with patch("examples.hei_rebot.astra._response", return_value="robo.state()"):
            assert Astra(tmp_path)(body()) == "robo.state()"
        proc.assert_called_once()
        child.communicate.assert_called_once()
        assert child.communicate.call_args.kwargs.get("timeout") is None
        kill.assert_not_called()


def test_manual_cancel_cleans_up_teacher(tmp_path):
    with patch("subprocess.Popen") as proc, patch("os.killpg") as kill:
        proc.return_value.communicate.side_effect = KeyboardInterrupt()
        proc.return_value.returncode = -9
        with pytest.raises(KeyboardInterrupt):
            Astra(tmp_path)(body())
        kill.assert_called_once()
        proc.return_value.wait.assert_called_once()


def test_cli_error_and_prompt(tmp_path):
    with patch("subprocess.Popen") as proc:
        proc.return_value.returncode = 2
        with pytest.raises(RuntimeError, match="exited with 2"):
            Astra(tmp_path)(body())
        prompt = proc.return_value.communicate.call_args.kwargs["input"].decode()
        assert "rules" in prompt and "lift" in prompt and "base64" not in prompt
        assert "front, left_wrist, right_wrist" in prompt
    meta = json.loads((tmp_path / "astra/0001/metadata.json").read_text())
    assert meta["returncode"] == 2 and "error" in meta


def test_terminal_timeout_waits_and_reuses_the_same_teacher_observation(tmp_path):
    calls = []

    def start(args, **kw):
        if calls:
            result = fake_cli('{"code":"robo.state()"}', effort="medium")(args, **kw)
        else:
            kw["stdout"].write(b'{"type":"turn.failed","error":{"message":"workspace routing discovery timed out"}}\n')
            result = MagicMock(returncode=1)
        calls.append(result)
        return result

    with patch("subprocess.Popen", side_effect=start), patch("time.sleep") as delay:
        teacher = Astra(tmp_path, effort="medium")
        assert teacher(body()) == "robo.state()"
        assert teacher.index == 1
        delay.assert_called_once()
    assert len(calls) == 2 and calls[0].communicate.call_args == calls[1].communicate.call_args
    attempt = tmp_path / "astra/0001"
    assert "timed out" in (attempt / "timeout-0001/events.jsonl").read_text()
    assert json.loads((attempt / "metadata.json").read_text())["timeouts"] == 1
    assert not (attempt.parent / "0002").exists()


@pytest.mark.parametrize("has_reply", [True, False])
def test_never_resubmit_a_reply_or_a_non_timeout_failure(tmp_path, has_reply):
    def start(args, **kw):
        if has_reply:
            kw["stdout"].write(b'{"type":"item.completed","item":{"type":"agent_message"}}\n')
        reason = "request timed out" if has_reply else "quota exceeded"
        kw["stdout"].write(json.dumps(dict(type="turn.failed", error=dict(message=reason))).encode())
        return MagicMock(returncode=1)

    with patch("subprocess.Popen", side_effect=start) as call, patch("time.sleep") as delay:
        with pytest.raises(RuntimeError, match="exited with 1"):
            Astra(tmp_path)(body())
        call.assert_called_once()
        delay.assert_not_called()
