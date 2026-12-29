"""One ephemeral, image-conditioned Codex CLI request per HEI motion cell."""

import base64
import json
import os
import signal
import subprocess
import time
from contextlib import suppress
from pathlib import Path
from tempfile import TemporaryDirectory

from .agents.protocol import CODE_SCHEMA, parse_code
from .perception.camera import CAMERAS

_MODEL = "gpt-6.3-astra"


def sensor_layout(body):
    """Validate the on-wire camera order for teacher inference and subsequent training."""
    system, user = body["messages"]
    blocks = user["content"]
    end = 1 + 2 * len(CAMERAS)
    if system["role"] != "system" or user["role"] != "user" or len(blocks) < end or blocks[0]["type"] != "text":
        raise ValueError("Expected HEI prompt and three RGB views")
    labels = CAMERAS
    if len(blocks) > end and blocks[end].get("text") == "focus":
        labels += ("focus",)
        end += 2
        if len(blocks) < end:
            raise ValueError("Expected focus image")
    notes = blocks[end:]
    if any(n.get("type") != "text" or not isinstance(n.get("text"), str) for n in notes):
        raise ValueError("Expected text feedback after the images")
    for index, camera in enumerate(labels):
        label, image = blocks[1 + 2 * index : 3 + 2 * index]
        if label != {"type": "text", "text": camera} or image.get("type") != "image":
            raise ValueError(f"Expected {camera} image")
    return labels, notes


def _inputs(body, tmp):
    labels, notes = sensor_layout(body)
    system, user = body["messages"]
    blocks = user["content"]
    prompt = "\n\n".join(
        [
            "Return one JSON object with a code string. Do not use tools, files, shell, or web.",
            "This code runs on the robot and becomes part of its observation history. "
            "Keep comments task-specific and omit greetings, names and sign-offs.",
            system["content"],
            blocks[0]["text"],
            "Attached images in order: " + ", ".join(labels),
            *(n["text"] for n in notes),
        ]
    )
    images = []
    for index, camera in enumerate(labels):
        image = blocks[2 + 2 * index]
        header, data = image["image"].split(",", 1)
        if header != "data:image/png;base64" or not data:
            raise ValueError("Expected a PNG data URI")
        path = tmp / f"{camera}.png"
        path.write_bytes(base64.b64decode(data, validate=True))
        images.extend(["--image", str(path)])
    return prompt, images


def _response(out, meta):
    answers = []
    completed = False
    for line in (out / "events.jsonl").read_text().splitlines():
        event = json.loads(line)
        kind = event["type"]
        if kind in ("item.started", "item.updated", "item.completed"):
            item = event["item"]
            # Codex can finish the same request over HTTPS after a WebSocket interruption.
            if (
                kind == "item.completed"
                and item["type"] == "error"
                and item.get("severity") == "warning"
                and item.get("message", "").startswith("Falling back from WebSockets to HTTPS transport.")
            ):
                continue
            if item["type"] not in ("agent_message", "reasoning"):
                raise ValueError(f"Unexpected Astra tool activity: {item['type']}")
            if kind == "item.completed" and item["type"] == "agent_message":
                answers.append(item["text"])
        elif kind == "error" and event.get("message", "").startswith("Reconnecting..."):
            continue
        elif kind == "turn.completed":
            meta["usage"] = event.get("usage")
            completed = True
        elif kind not in ("thread.started", "turn.started"):
            raise ValueError(f"Unexpected Astra event: {kind}")
    if not completed or len(answers) != 1:
        raise ValueError("Expected a completed turn with a single response")
    raw = answers[0]
    (out / "response.txt").write_text(raw)
    return parse_code(raw)


def _unanswered_timeout(out):
    """Only retry an explicit transport timeout before the teacher produced an answer."""
    events = [json.loads(line) for line in (out / "events.jsonl").read_text().splitlines()]
    if not events or events[-1].get("type") != "turn.failed":
        return False
    reason = events[-1].get("error", {}).get("message", "")
    if reason not in {"workspace routing discovery timed out", "request timed out"}:
        return False
    for event in events[:-1]:
        if event.get("type") in {"thread.started", "turn.started", "error"}:
            continue
        item = event.get("item", {})
        if event.get("type") == "item.completed" and item.get("type") == "error" and item.get("severity") == "warning":
            continue
        return False
    return True


def _request(args, cwd, prompt, out, meta):
    with (out / "events.jsonl").open("xb") as stdout, (out / "stderr.log").open("xb") as stderr:
        proc = subprocess.Popen(
            args, cwd=cwd, stdin=subprocess.PIPE, stdout=stdout, stderr=stderr, start_new_session=True
        )
        try:
            proc.communicate(input=prompt.encode())
        except KeyboardInterrupt:
            with suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            raise
        finally:
            meta["returncode"] = proc.returncode
    return proc.returncode


class Astra:
    model = _MODEL

    def __init__(self, out: Path, effort: str = "low"):
        if effort not in ("low", "medium"):
            raise ValueError("Astra effort must be low or medium")
        self.effort = effort
        self.out = out / "astra"
        self.index = 0

    def __call__(self, body) -> str:
        self.index += 1
        out = self.out / f"{self.index:04d}"
        out.mkdir(parents=True, exist_ok=False)
        start = time.monotonic()
        meta = dict(model=_MODEL, reasoning_effort=self.effort, cameras=CAMERAS, returncode=None, usage=None)
        try:
            with TemporaryDirectory(prefix="hei-astra-") as directory:
                tmp = Path(directory)
                cwd = tmp / "empty"
                cwd.mkdir()
                schema = tmp / "schema.json"
                schema.write_text(json.dumps(CODE_SCHEMA))
                prompt, images = _inputs(body, tmp)
                args = [
                    "codex",
                    "exec",
                    "--model",
                    _MODEL,
                    "-c",
                    f'model_reasoning_effort="{self.effort}"',
                    "--ignore-user-config",
                    "--ephemeral",
                    "--skip-git-repo-check",
                    "--sandbox",
                    "read-only",
                    "-c",
                    'approval_policy="never"',
                    "-c",
                    "features.shell_tool=false",
                    "-c",
                    'web_search="disabled"',
                    "-c",
                    "features.apps=false",
                    "--json",
                    "--output-schema",
                    str(schema),
                    *images,
                    "-",
                ]
                delay = 15
                while status := _request(args, cwd, prompt, out, meta):
                    if status != 1 or not _unanswered_timeout(out):
                        raise RuntimeError(f"Codex exited with {status}, see {out / 'stderr.log'}")
                    # Reuse the exact observation. Never count a failed connection as a new turn.
                    meta["timeouts"] = meta.get("timeouts", 0) + 1
                    archived = out / f"timeout-{meta['timeouts']:04d}"
                    archived.mkdir()
                    for name in ("events.jsonl", "stderr.log"):
                        (out / name).rename(archived / name)
                    time.sleep(delay)
                    delay = min(120, 2 * delay)
                return _response(out, meta)
        except Exception as exc:
            meta["error"] = str(exc)
            raise
        finally:
            meta["elapsed_s"] = time.monotonic() - start
            (out / "metadata.json").write_text(json.dumps(meta, indent=2))
