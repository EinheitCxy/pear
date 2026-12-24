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


def _inputs(body, tmp):
    system, user = body["messages"]
    blocks = user["content"]
    note = None
    if len(blocks) in (8, 10):
        note = blocks[-1]
        if note.get("type") != "text" or not isinstance(note.get("text"), str):
            raise ValueError("Expected motion feedback after the images")
        blocks = blocks[:-1]
    if system["role"] != "system" or user["role"] != "user" or len(blocks) not in (7, 9) or blocks[0]["type"] != "text":
        raise ValueError("Expected HEI prompt and three RGB views")
    labels = CAMERAS + (("focus",) if len(blocks) == 9 else ())
    prompt = "\n\n".join(
        [
            "Return one JSON object with a code string. Do not use tools, files, shell, or web.",
            "This code runs on the robot and becomes part of its observation history. "
            "Keep comments task-specific and omit greetings, names and sign-offs.",
            system["content"],
            blocks[0]["text"],
            "Attached images in order: " + ", ".join(labels),
        ]
    )
    if note:
        prompt += "\n\n" + note["text"]
    images = []
    for index, camera in enumerate(labels):
        label, image = blocks[1 + 2 * index : 3 + 2 * index]
        if label["type"] != "text" or label["text"] != camera or image["type"] != "image":
            raise ValueError(f"Expected {camera} image")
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
                with (out / "events.jsonl").open("xb") as stdout, (out / "stderr.log").open("xb") as stderr:
                    proc = subprocess.Popen(
                        args, cwd=cwd, stdin=subprocess.PIPE, stdout=stdout, stderr=stderr, start_new_session=True
                    )
                    try:
                        # A slow reply still belongs to this exact observation.
                        proc.communicate(input=prompt.encode())
                    except KeyboardInterrupt:
                        with suppress(ProcessLookupError):
                            os.killpg(proc.pid, signal.SIGKILL)
                        proc.wait()
                        raise
                    finally:
                        meta["returncode"] = proc.returncode
                if proc.returncode:
                    raise RuntimeError(f"Codex exited with {proc.returncode}, see {out / 'stderr.log'}")
                return _response(out, meta)
        except Exception as exc:
            meta["error"] = str(exc)
            raise
        finally:
            meta["elapsed_s"] = time.monotonic() - start
            (out / "metadata.json").write_text(json.dumps(meta, indent=2))
