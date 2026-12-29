"""Evaluate the local Qwen3.8-27B W4A16 student on saved HEI observations."""

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean, median
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from ..so_arm.serve_qwen_mtp import DEFAULT_HEI_CONTEXT, DEFAULT_KV_CACHE_BYTES, DEFAULT_MODEL
from .agents.protocol import CODE_SCHEMA, parse_code
from .carton import load_carton
from .perception.client import SegmentClient
from .perception.sku import SkuClassifier

REQUEST_TIMEOUT = 120
THINKING_TIMEOUT = 600


class InvalidModelReply(ValueError):
    """The service responded in the expected mode but the model produced no complete code cell."""


class QwenStudent:
    """A callable cell policy for the existing PEAR MTP-3 service."""

    def __init__(self, port=5599, *, record=None, thinking=False):
        self.thinking = thinking
        self.record = record
        self.url = f"http://127.0.0.1:{port}"
        # Health checks wait in the same serial queue as inference.
        self._timeout = THINKING_TIMEOUT if thinking else REQUEST_TIMEOUT
        with urlopen(self.url + "/health", timeout=self._timeout) as response:
            self.health = json.load(response)
        if not isinstance(self.health, dict) or not isinstance(self.health.get("model"), str):
            raise ValueError("Invalid Qwen service health response")
        context = self.health.get("max_model_len")
        if type(context) is not int or context < DEFAULT_HEI_CONTEXT:
            raise ValueError(f"Expected max_model_len >= {DEFAULT_HEI_CONTEXT}, got {context!r}")
        model = Path(self.health["model"])
        if (
            self.health.get("status") != "ok"
            or model.name != DEFAULT_MODEL.name
            or self.health.get("kv_cache_memory_bytes") != DEFAULT_KV_CACHE_BYTES
            or self.health.get("draft") != 3
            or self.health.get("thinking") is not thinking
        ):
            raise ValueError(
                f"Expected {DEFAULT_MODEL.name}, 3 GiB KV, MTP-3 with thinking={thinking}, got {self.health}"
            )
        config = json.loads((model / "config.json").read_text())
        quant = config.get("quantization_config") or {}
        groups = quant.get("config_groups") or {}
        if (
            quant.get("quant_method") != "compressed-tensors"
            or config.get("text_config", {}).get("dtype") not in ("bfloat16", "float16")
            or not groups
            or any(
                group.get("weights", {}).get("type") != "int"
                or group.get("weights", {}).get("num_bits") != 4
                or group.get("input_activations") is not None
                or group.get("output_activations") is not None
                for group in groups.values()
            )
        ):
            raise ValueError("Expected a W4A16 student checkpoint")

    def sample(self, body):
        data = dict(messages=body["messages"], max_tokens=body["max_tokens"], response_schema=CODE_SCHEMA)
        if "answer_reserve" in body:
            data["answer_reserve"] = body["answer_reserve"]
        request = Request(self.url + "/sample", json.dumps(data).encode(), {"Content-Type": "application/json"})
        try:
            with urlopen(request, timeout=self._timeout) as response:
                reply = json.load(response)
        except HTTPError as exc:
            # Keep the local service's diagnostic in report.reason. A failed
            # request has no model reply to archive or execute.
            with exc:
                try:
                    problem = json.loads(exc.read(4096))
                except ValueError:
                    raise exc from None
            if isinstance(problem, dict) and isinstance(problem.get("error"), str):
                raise RuntimeError(f"Qwen HTTP {exc.code} — {problem['error'][:512]}") from exc
            raise
        if not isinstance(reply, dict):
            raise ValueError("Expected a Qwen service response object")
        if self.record is not None:
            self.record(reply)
        focus = any(
            b.get("text") == "focus" for m in body["messages"] if isinstance(m["content"], list) for b in m["content"]
        )
        if (
            type(reply.get("images")) is not int
            or reply["images"] != 3 + focus
            or reply.get("thinking") is not self.thinking
        ):
            raise ValueError("Unexpected HEI views or thinking mode")
        if self.thinking and not (type(reply.get("thinking_tokens")) is int and reply["thinking_tokens"] > 0):
            raise ValueError("Missing thinking token count")
        if "answer_reserve" in data and reply.get("thinking_end") not in ("budget", "model"):
            raise ValueError("Expected explicit thinking boundary from the Qwen service")
        return reply

    @staticmethod
    def code(reply):
        if reply.get("finish_reason") != "stop":
            raise InvalidModelReply(f"Incomplete response: {reply.get('finish_reason')}")
        text = reply.get("text")
        if not isinstance(text, str):
            raise InvalidModelReply("Expected a JSON string containing one code cell")
        try:
            code = parse_code(text)
        except (ValueError, RecursionError) as exc:
            raise InvalidModelReply("Expected a JSON object containing exactly one code string") from exc
        if not code.strip():
            raise InvalidModelReply("Expected a nonempty code cell")
        return code

    def __call__(self, body):
        return self.code(self.sample(body))


def evaluate(root, out, student, *, segment=None):
    from .stock_program import decide

    folders = sorted(root.glob("case-*"))
    if not folders:
        raise ValueError("Expected a stock teacher case directory")
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    client = SegmentClient() if segment is None else segment
    for folder in folders:
        replies = []

        def sample(body, replies=replies):
            replies.append(student.sample(body))
            return student.code(replies[-1])

        body = json.loads((folder / "request.json").read_text())
        case = json.loads((folder / "case.json").read_text())
        try:
            result, turns = decide(case, body, sample, carton=load_carton(folder), segment=client)
        except ValueError as exc:
            if not replies:
                raise
            turns = []
            result = dict(ok=False, reason=str(exc))
        seconds = sum(r["seconds"] for r in replies)
        code = turns[-1]["code"] if turns else None
        row = dict(
            case_id=folder.name,
            code=code,
            responses=replies,
            seconds=seconds,
            receipts=[t["feedback"] for t in turns],
            **result,
        )
        (out / f"{folder.name}.json").write_text(json.dumps(row, indent=2))
        rows.append(row)
        print(folder.name, result["reason"], round(seconds, 2), code, flush=True)
    times = [r["seconds"] for r in rows]
    summary = dict(
        student=student.health,
        accepted=sum(r["ok"] for r in rows),
        attempts=len(rows),
        reasons=dict(Counter(r["reason"] for r in rows)),
        mean_s=mean(times),
        median_s=median(times),
    )
    (out / "report.json").write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--port", type=int, default=5599)
    parser.add_argument("--segment-port", type=int, default=5598)
    parser.add_argument("--sku-port", type=int, help="Classify beverage inventory on this local port")
    args = parser.parse_args()
    classifier = SkuClassifier("beverage", port=args.sku_port) if args.sku_port is not None else None
    client = SegmentClient(args.segment_port, classifier=classifier)
    print(evaluate(args.root, args.out, QwenStudent(args.port), segment=client))
