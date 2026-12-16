"""Revalidate archived Astra runs on the installed simulator and build a camera-complete SFT split."""

import argparse
import base64
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .agents.episode import episode
from .memory import Experience


def compare_inputs(original, replay):
    """Report EGL rounding, requiring exact nonvisual inputs."""
    if original == replay:
        return 0

    def pixels(uri):
        with Image.open(io.BytesIO(base64.b64decode(uri.split(",")[1], validate=True)), formats=["PNG"]) as frame:
            return np.array(frame, dtype=np.int16)

    changed = 0
    for a, b in zip(original["messages"], replay["messages"], strict=True):
        if not isinstance(a["content"], list):
            continue
        for x, y in zip(a["content"], b["content"], strict=True):
            if x["type"] != "image" or x == y:
                continue
            left, right = pixels(x["image"]), pixels(y["image"])
            if (
                left.shape != right.shape
                or np.max(abs(left - right)) > 1
                or np.count_nonzero(left != right) > max(1, left.size // 10000)
            ):
                raise ValueError(
                    f"Rendered image mismatch at {changed} prior differences, shapes {left.shape}, {right.shape}"
                )
            changed += int(np.count_nonzero(left != right))
            y["image"] = x["image"]
    if original != replay:
        raise ValueError("Nonvisual input mismatch")
    return changed


def target(row):
    receipt = row["receipt"]
    calls = receipt["call_results"]
    if receipt["exception"] or not calls or any(c["result"].get("status") == "execution_failed" for c in calls):
        return None
    return row["code"]


def verify(folder):
    result = json.loads((folder / "result.json").read_text())
    if not result["accepted"]:
        raise ValueError(f"{folder}: unverified teacher")
    rows = list(map(json.loads, (folder / "turns.jsonl").read_text().splitlines()))
    for index, row in enumerate(rows, 1):
        path = folder / "astra" / f"{index:04d}"
        meta = json.loads((path / "metadata.json").read_text())
        if (meta["model"], meta["reasoning_effort"], meta["returncode"]) != (
            "gpt-6.3-astra",
            "low",
            0,
        ) or "error" in meta:
            raise ValueError(f"{folder}: invalid teacher metadata")
        if json.loads((path / "response.txt").read_text())["code"] != row["code"]:
            raise ValueError("Teacher code mismatch")
    side, variant = result["side"], result["variant"]
    codes = iter(r["code"] for r in rows)
    replay, observed = episode(side, variant, lambda _: next(codes), Experience(folder / "memory"), len(rows))
    if not replay["success"] or len(observed) != len(rows):
        raise ValueError(f"{folder}: replay failed")
    examples = []
    rounding = 0
    for row, check in zip(rows, observed, strict=True):
        rounding += compare_inputs(row["body"], check["body"])
        if row["receipt"] != check["receipt"]:
            raise ValueError(f"{folder}: observation or receipt mismatch at step {row['turn']}")
        code = target(row)
        if code:
            examples.append(
                dict(
                    episode=folder.name,
                    turn=row["turn"],
                    teacher="gpt-6.3-astra",
                    effort="low",
                    side=side,
                    variant=variant,
                    body=row["body"],
                    code=code,
                )
            )
    return examples, dict(
        **replay, rounded_channels=rounding, samples=len(examples), latency_s=[row["latency_s"] for row in rows]
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("episodes", nargs="+", type=Path)
    args = parser.parse_args()
    splits = {"train": [], "validation": []}
    reports = {}
    cases = set()
    for folder in args.episodes:
        examples, report = verify(folder)
        key = report["side"], report["variant"]
        if key in cases or folder.name in reports:
            raise ValueError("Duplicate initial state or episode name")
        cases.add(key)
        reports[folder.name] = report
        splits["validation" if report["variant"] else "train"].extend(examples)
    args.out.mkdir(parents=True, exist_ok=False)
    for split, examples in splits.items():
        with (args.out / f"{split}.jsonl").open("x") as f:
            for row in examples:
                print(json.dumps(row, allow_nan=False), file=f)
    (args.out / "report.json").write_text(json.dumps(reports, indent=2))
    print({k: len(v) for k, v in splits.items()})


if __name__ == "__main__":
    main()
