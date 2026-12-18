"""Evaluate the local Qwen3.8-27B-FP8 student on saved HEI observations."""

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean, median
from urllib.request import Request, urlopen

from .agents.protocol import CODE_SCHEMA, parse_code
from .carton import load_carton
from .perception.client import SegmentClient


class QwenStudent:
    """A callable cell policy for the existing PEAR MTP-3 service."""

    def __init__(self, port=5599, *, record=None):
        self.record = record
        self.url = f"http://127.0.0.1:{port}"
        with urlopen(self.url + "/health", timeout=10) as response:
            self.health = json.load(response)
        model = Path(self.health["model"])
        if (
            self.health["status"] != "ok"
            or model.name != "Qwen3.8-27B-FP8"
            or self.health["draft"] != 3
            or self.health["thinking"] is not False
        ):
            raise ValueError(f"Expected Qwen3.8-27B-FP8 MTP-3 with thinking off, got {self.health}")
        config = json.loads((model / "config.json").read_text())
        if config.get("quantization_config", {}).get("quant_method") != "fp8":
            raise ValueError("Student checkpoint must use FP8")

    def sample(self, body):
        data = dict(messages=body["messages"], max_tokens=body["max_tokens"], response_schema=CODE_SCHEMA)
        request = Request(self.url + "/sample", json.dumps(data).encode(), {"Content-Type": "application/json"})
        with urlopen(request, timeout=120) as response:
            reply = json.load(response)
        if self.record is not None:
            self.record(reply)
        focus = any(
            b.get("text") == "focus" for m in body["messages"] if isinstance(m["content"], list) for b in m["content"]
        )
        if reply["images"] != 3 + focus or reply["thinking"] is not False:
            raise ValueError("Expected HEI views, any requested crop and thinking off")
        return reply

    @staticmethod
    def code(reply):
        if reply["finish_reason"] != "stop":
            raise ValueError(f"Incomplete response: {reply['finish_reason']}")
        return parse_code(reply["text"])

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
    args = parser.parse_args()
    print(evaluate(args.root, args.out, QwenStudent(args.port), segment=SegmentClient(args.segment_port)))
