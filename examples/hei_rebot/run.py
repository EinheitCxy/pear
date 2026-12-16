"""Collect, replay and train on HEI Min ARI episodes."""

import argparse
import json
from pathlib import Path

from .agents.episode import episode
from .astra import Astra
from .memory import Experience


def collect(out, side, variant, memory, cells):
    out.mkdir(parents=True, exist_ok=False)
    teacher = Astra(out)
    result, rows = episode(side, variant, teacher, memory, cells, out)
    codes = [r["code"] for r in rows]
    actions = iter(codes)
    replay, rerun = episode(side, variant, lambda _: next(actions), memory, len(codes))
    accepted = (
        result["success"]
        and replay["success"]
        and len(rerun) == len(rows)
        and all(a["receipt"] == b["receipt"] for a, b in zip(rows, rerun, strict=True))
    )
    result.update(replay=replay, accepted=accepted)
    (out / "result.json").write_text(json.dumps(result, indent=2))
    if accepted:
        with (out / "sft.jsonl").open("x") as f:
            for row in rows:
                receipt = row["receipt"]
                calls = receipt["call_results"]
                if (
                    receipt["exception"]
                    or not calls
                    or any(c["result"].get("status") == "execution_failed" for c in calls)
                ):
                    continue
                print(
                    json.dumps(
                        dict(
                            teacher="gpt-6.3-astra",
                            effort="low",
                            side=side,
                            variant=variant,
                            turn=row["turn"],
                            body=row["body"],
                            code=row["code"],
                        )
                    ),
                    file=f,
                )
        if memory.tag:
            memory.draft(side, codes)
    print(json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["collect", "grpo", "eval"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--side", choices=["left", "right"], required=True)
    parser.add_argument("--variant", type=int, choices=[0, 1], default=0)
    parser.add_argument("--cells", type=int, default=7)
    parser.add_argument("--memory", type=Path)
    parser.add_argument("--draft-tag")
    parser.add_argument("--model")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if not 1 <= args.cells <= 16:
        parser.error("Use 1..16 cells")
    if args.draft_tag and (args.mode != "collect" or not args.memory):
        parser.error("Drafts require collect and --memory")
    memory = Experience(args.memory or args.out / "memory", args.draft_tag)
    if args.mode == "collect":
        collect(args.out, args.side, args.variant, memory, args.cells)
        return
    if not args.model:
        parser.error("Supply a local HF VLM via --model")
    import torch

    from .learning import CodePolicy, train_step

    args.out.mkdir(parents=True, exist_ok=False)
    policy = CodePolicy.from_pretrained(args.model, args.device)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=1e-5)
    if args.checkpoint:
        policy.load(args.checkpoint, optimizer)
    if args.mode == "eval":
        print(episode(args.side, args.variant, policy, memory, args.cells, args.out)[0])
    else:

        def rollout(sample):
            return float(episode(args.side, args.variant, sample, memory, args.cells)[0]["success"])

        metrics = train_step(policy, optimizer, rollout)
        policy.save(args.out / "adapter.pt", optimizer)
        (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2))
        print(metrics)


if __name__ == "__main__":
    main()
