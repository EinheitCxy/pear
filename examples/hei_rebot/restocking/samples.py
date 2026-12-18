"""Export successful Astra restocking cells using the student request verbatim."""

import json
from tempfile import TemporaryDirectory

from ..agents.protocol import parse_code
from ..ari.schemas import GRASPS, MOBILE, MOTION, VISION
from ..perception.camera import CAMERAS


def export_verified(folder):
    report = json.loads((folder / "report.json").read_text())
    if (
        report["controller"] != "astra_student_tools"
        or report["privileged"]
        or report["grasp_assist"]
        or not report["success"]
        or not report["physical_success"]
        or report["steps"] != report["ledger_steps"]
        or not report["steps"]
    ):
        raise ValueError("Expected a physically verified student-interface Astra episode")
    turns = json.loads((folder / "turns.json").read_text())
    if not turns or len(turns) != report["cells"]:
        raise ValueError("Incomplete episode")
    tools = GRASPS | MOBILE | MOTION | VISION
    with TemporaryDirectory(dir=folder) as tmp, (folder / "requests.jsonl").open() as requests:
        with open(f"{tmp}/sft.jsonl", "x") as output:
            for index, (line, turn) in enumerate(zip(requests, turns, strict=True), 1):
                body = json.loads(line)
                blocks = body["messages"][1]["content"]
                robot = json.loads(blocks[0]["text"])["robot"]
                labels = [b["text"] for b in blocks[1::2]]
                if (
                    set(robot) != {"ticks", "names", "measured", "target"}
                    or labels not in (list(CAMERAS), [*CAMERAS, "focus"])
                    or len(blocks) != 1 + 2 * len(labels)
                    or any(
                        b["type"] != "image" or not b["image"].startswith("data:image/png;base64,")
                        for b in blocks[2::2]
                    )
                ):
                    raise ValueError("Expected public robot measurements and ordered RGB inputs")
                source = folder / "astra" / f"{index:04d}"
                meta = json.loads((source / "metadata.json").read_text())
                if (
                    meta["model"] != "gpt-6.3-astra"
                    or meta["reasoning_effort"] != "medium"
                    or meta["returncode"] != 0
                    or "error" in meta
                    or parse_code((source / "response.txt").read_text()) != turn["code"]
                ):
                    raise ValueError("Unverified teacher response")
                feedback = turn["feedback"]
                calls = feedback["call_results"]
                if any(c["tool"] not in tools for c in calls):
                    raise ValueError("Unexpected privileged tool")
                if (
                    feedback["exception"]
                    or not calls
                    or any(c["result"].get("status") == "execution_failed" for c in calls)
                ):
                    continue
                row = dict(episode=folder.name, turn=index, teacher=meta["model"], body=body, code=turn["code"])
                output.write(json.dumps(row, allow_nan=False) + "\n")
            if not output.tell():
                raise ValueError("No usable cells")
        (folder / "sft.jsonl").hardlink_to(f"{tmp}/sft.jsonl")
