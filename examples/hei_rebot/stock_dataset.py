"""Export only accepted retail decisions and keep a separate audit of failed attempts."""

import argparse
import json
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from statistics import mean

from .carton import load_carton
from .resources import TEMPLATES
from .scenes.scenarios import scenario
from .stock_program import MAX_TURNS, decide


def read(path):
    return json.loads(path.read_text())


def replay_segments(folder):
    responses = iter(read(folder / "segments.json"))

    def replay(_image, prompt):
        response = next(responses, None)
        if response is None or response["prompt"] != prompt:
            raise ValueError("Replay mismatch in segmentation prompt")
        return response

    return replay


def verified_program(folder):
    """Return split, public training rows and a separate evaluator audit after exact replay."""
    result = read(folder / "result.json")
    total = result.get("turns")
    if type(total) is not int or not 1 <= total <= MAX_TURNS:
        raise ValueError(f"Invalid turns {folder}")
    index = result["index"]
    split = "validation" if (index // 10) % 2 else "train"
    case = read(folder / "case.json")
    if folder.name != f"case-{index:04d}" or case != scenario(index)[0] or split != result["split"]:
        raise ValueError(f"Invalid program fixture or split {folder}")
    body = read(folder / "request.json")
    records = [json.loads(line) for line in (folder / "turns.jsonl").read_text().splitlines()]
    if len(records) != total or records[0]["body"] != body:
        raise ValueError(f"Replay mismatch {folder}")
    metadata = []
    codes = []
    for i in range(total):
        astra = folder / "astra" / f"{i + 1:04d}"
        meta = read(astra / "metadata.json")
        if (meta["model"], meta["reasoning_effort"], meta["returncode"]) != ("gpt-6.3-astra", "medium", 0):
            raise ValueError(f"Invalid teacher {folder}")
        metadata.append(meta)
        codes.append(read(astra / "response.txt")["code"])
    source = iter(codes)
    check, turns = decide(
        case, body, lambda _: next(source), turns=total, carton=load_carton(folder), segment=replay_segments(folder)
    )
    if (
        len(turns) != total
        or codes[-1] != result["code"]
        or any(result[k] != v for k, v in check.items())
        or any(row[k] != turn[k] for row, turn in zip(records, turns, strict=True) for k in ("code", "body"))
    ):
        raise ValueError(f"Replay mismatch {folder}")
    examples = []
    if check["ok"]:
        examples = [
            dict(body=row["body"], code=row["code"], turn=i, case_id=folder.name, level="inventory_program")
            for i, row in enumerate(records)
        ]
    result["code"] = "\n\n".join(codes)
    result["feedback"]["call_results"] = [c for turn in turns for c in turn["feedback"]["call_results"]]
    audit = dict(
        **result,
        case=case,
        seconds=sum(m["elapsed_s"] for m in metadata),
        usage=[m["usage"] for m in metadata],
        quota=read(folder / "quota.json"),
    )
    return split, examples, audit


def export(root, out, viewer=None):
    rows = []
    counts = Counter()
    out.mkdir(parents=True, exist_ok=False)
    programs = out / "programs"
    programs.mkdir()
    with ExitStack() as stack:
        files = {s: stack.enter_context((out / f"{s}.jsonl").open("x")) for s in ("train", "validation")}
        for folder in sorted(root.glob("case-*")):
            split, examples, audit = verified_program(folder)
            if examples:
                for i, example in enumerate(examples):
                    files[split].write(json.dumps(example) + "\n")
                    suffix = f"-turn-{i + 1}" if len(examples) > 1 else ""
                    (programs / f"{folder.name}{suffix}.py").write_text(example["code"])
                counts[split] += 1
            rows.append(audit)
    if not rows:
        raise ValueError("No teacher results")
    summary = dict(
        attempts=len(rows),
        accepted=sum(counts.values()),
        samples=sum(r["turns"] for r in rows if r["ok"]),
        splits=dict(counts),
        transfers=sum(len(r["trace"]) for r in rows if r["ok"]),
        mean_seconds=mean(r["seconds"] for r in rows),
        reasons=dict(Counter(r["reason"] for r in rows)),
        findings=dict(Counter(r["finding"] for r in rows if r["ok"])),
    )
    (out / "report.json").write_text(json.dumps(dict(summary=summary, episodes=rows), indent=2))
    if viewer:
        for row in rows:
            # Keep account data in the audit report only.
            del row["quota"], row["usage"]
            request = read(root / f"case-{row['index']:04d}" / "request.json")
            blocks = request["messages"][1]["content"]
            row.update(prompt=blocks[0]["text"], images=[b["image"] for b in blocks if b["type"] == "image"])
        template = (TEMPLATES / "decisions.html").read_text()
        (viewer / "programs.html").write_text(template.replace("/*ROWS*/", json.dumps(rows).replace("<", "\\u003c")))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--viewer", type=Path)
    args = parser.parse_args()
    print(export(args.root, args.out, args.viewer))
