"""On-policy PEAR GRPO for three-camera HEI ReBot Lift code cells."""

import argparse
import json
import math
from pathlib import Path

import torch
from torch import nn

from pear.models.qwen3_5.mlx_trainer.objective import grpo_advantages

from .training.policy import CodePolicy, InvalidCompletion, messages_from_body, prepare_sft_turn

__all__ = [
    "CodePolicy",
    "InvalidCompletion",
    "messages_from_body",
    "prepare_sft_turn",
    "train_step",
    "sft_step",
    "main",
]


def train_step(policy, optimizer, episode, *, group_size=4, max_group_attempts=8):
    """Reset the same scene in each episode. Replace constant reward groups before updating."""
    if group_size < 2 or max_group_attempts < 1:
        raise ValueError("Need at least two episodes and one group attempt")
    for attempt in range(max_group_attempts):
        trajectories, rewards = [], []
        for _ in range(group_size):
            cells = []
            try:
                reward = float(episode(lambda body, cells=cells: policy.sample(body, cells)))
            except InvalidCompletion:
                reward = 0.0
            if not cells or not math.isfinite(reward):
                raise ValueError("Expected generated tokens and a finite reward")
            trajectories.append(cells)
            rewards.append(reward)
        if min(rewards) != max(rewards):
            filtered_groups = attempt
            break
    else:
        raise RuntimeError("No usable GRPO group; all rewards constant, no update performed")

    advantages = grpo_advantages(rewards)
    count = sum(len(cell.tokens) for cells in trajectories for cell in cells)
    optimizer.zero_grad(set_to_none=True)
    total = 0.0
    max_logp_error = 0.0
    # Single synchronous update, no IS. For identical sampler/trainer distributions PEAR's
    # Score Centering residual vanishes. Normalize across all generated tokens, including failures.
    for cells, advantage in zip(trajectories, advantages, strict=True):
        for cell in cells:
            logp = policy.log_probs(cell)
            error = (logp.detach().cpu() - cell.old_log_probs).abs().max().item()
            if not math.isfinite(error):
                raise FloatingPointError("Nonfinite sampled or replayed token probability")
            max_logp_error = max(max_logp_error, error)
            loss = -advantage * logp.sum() / count
            loss.backward()
            total += loss.detach().item()
    norm = nn.utils.clip_grad_norm_(policy.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    return dict(
        rewards=rewards,
        advantages=advantages,
        generated_tokens=count,
        filtered_groups=filtered_groups,
        loss=total,
        grad_norm=norm.item(),
        max_logp_error=max_logp_error,
    )


def sft_step(policy, optimizer, body, code):
    """Teacher-force the JSON cell and EOS, excluding all prompt and image tokens from loss."""
    if not isinstance(code, str) or not code.strip():
        raise ValueError("Expected a nonempty code cell")
    text = json.dumps({"code": code}, separators=(",", ":"), ensure_ascii=False)
    ids = policy.processor.tokenizer.encode(text, add_special_tokens=False)
    tokens = torch.tensor([*ids, policy.eos[0]], dtype=torch.long)
    if len(tokens) > min(policy.max_tokens, body["max_tokens"]):
        raise ValueError("SFT cell exceeds the generation budget including EOS")
    optimizer.zero_grad(set_to_none=True)
    loss = -policy.completion_log_probs(body, tokens).mean()
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite SFT loss")
    loss.backward()
    norm = nn.utils.clip_grad_norm_(policy.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    return dict(loss=loss.item(), grad_norm=norm.item(), supervised_tokens=len(tokens))


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train the HEI ReBot Lift code adapter on JSONL demonstrations.")
    parser.add_argument("--sft", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--lr", type=float, default=1e-4)
    args = parser.parse_args(argv)
    policy = CodePolicy.from_pretrained(args.model, device=args.device)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=args.lr)
    steps = 0
    with args.sft.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            metrics = sft_step(policy, optimizer, row["body"], row["code"])
            steps += 1
            print(json.dumps(dict(step=steps, **metrics)), flush=True)
    if not steps:
        raise ValueError("No SFT samples")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    policy.save(args.out, optimizer)


if __name__ == "__main__":
    main()
