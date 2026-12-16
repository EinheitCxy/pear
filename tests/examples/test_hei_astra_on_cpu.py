"""Exercise the Astra CLI transport without contacting a model."""

import base64
import json
import subprocess
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from examples.hei_rebot.astra import Astra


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


def test_timeout(tmp_path):
    with patch("subprocess.Popen") as proc, patch("os.killpg") as kill:
        proc.return_value.returncode = -9
        proc.return_value.communicate.side_effect = subprocess.TimeoutExpired("codex", 120)
        with pytest.raises(TimeoutError):
            Astra(tmp_path)(body())
        kill.assert_called_once()
        assert "error" in json.loads((tmp_path / "astra/0001/metadata.json").read_text())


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
