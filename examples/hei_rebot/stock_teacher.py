"""Collect RGB-conditioned retail decisions and independently replay stock transfers."""

import argparse
import json
import subprocess
import time
from pathlib import Path

from PIL import Image

from .astra import Astra
from .perception.client import SegmentClient
from .scenes.inspection import observe
from .scenes.scenarios import brief, scenario
from .stock_program import decide
from .tasks.prompts import SYSTEM

__all__ = ["SYSTEM", "brief", "collect", "observe", "scenario", "weekly"]


def _read_weekly():
    req = [
        dict(id=1, method="initialize", params={"clientInfo": {"name": "hei_quota", "version": "1.0"}}),
        dict(id=2, method="account/rateLimits/read", params={}),
    ]
    with subprocess.Popen(
        ["codex", "app-server", "--listen", "stdio://"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    ) as p:
        try:
            for msg in req:
                p.stdin.write(json.dumps(msg) + "\n")
                p.stdin.flush()
                for line in p.stdout:
                    result = json.loads(line)
                    if result.get("id") == msg["id"]:
                        break
                else:
                    raise RuntimeError("Missing quota response")
            if "error" in result:
                raise RuntimeError(f"Quota RPC failed {result['error'].get('code')}")
            limits = result["result"]["rateLimits"]
            window = next(w for w in (limits["primary"], limits["secondary"]) if w and w["windowDurationMins"] == 10080)
            return {k: window[k] for k in ("usedPercent", "resetsAt")}
        finally:
            p.terminate()


def weekly():
    for delay in (3, 8, 16):
        try:
            return _read_weekly()
        except RuntimeError as exc:
            print(exc, flush=True)
            time.sleep(delay)
    return _read_weekly()


def collect(root, index, *, segment=None, layout="sparse", seed=0):
    case, scene = scenario(index)
    folder = root / f"case-{index:04d}"
    if (folder / "astra").exists() or (folder / "result.json").exists():
        raise FileExistsError(folder)
    folder.mkdir(parents=True, exist_ok=True)

    def check_budget():
        quota = weekly()
        if not 0 <= quota["usedPercent"] < 49:
            raise RuntimeError("weekly quota guard")
        return quota

    first_quota = check_budget()
    body, carton = observe(case, scene, layout=layout, seed=seed)
    client = SegmentClient() if segment is None else segment
    evidence = []

    def record(image, prompt):
        response = client(image, prompt)
        evidence.append(response)
        return response

    Image.fromarray(carton).save(folder / "carton.png")
    (folder / "request.json").write_text(json.dumps(body))
    (folder / "case.json").write_text(json.dumps(case))
    (folder / "quota.json").write_text(json.dumps(first_quota))
    teacher = Astra(folder, effort="medium")
    calls = 0

    def sample(request):
        nonlocal calls
        quota = first_quota if calls == 0 else check_budget()
        calls += 1
        code = teacher(request)
        with (folder / "turns.jsonl").open("a") as f:
            print(json.dumps(dict(body=request, code=code, quota=quota)), file=f)
        return code

    receipt, rows = decide(case, body, sample, folder / "ledger.jsonl", carton=carton, segment=record)
    (folder / "segments.json").write_text(json.dumps(evidence))
    result = dict(
        index=index,
        layout=layout,
        seed=seed,
        split="validation" if (index // 10) % 2 else "train",
        code=rows[-1]["code"],
        turns=len(rows),
        **receipt,
    )
    (folder / "result.json").write_text(json.dumps(result, indent=2))
    print(index, [r["code"] for r in rows], receipt["reason"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--segment-port", type=int, default=5598)
    parser.add_argument("--layout", choices=["sparse", "supermarket"], default="sparse")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("indices", type=int, nargs="+")
    args = parser.parse_args()
    client = SegmentClient(args.segment_port)
    for i in args.indices:
        collect(args.root, i, segment=client, layout=args.layout, seed=args.seed)
