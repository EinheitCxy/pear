"""Fit the HEI code adapter from independently reproduced physical orders."""

import argparse
import json
import random
from pathlib import Path

import torch

from ...so_arm.serve_qwen_mtp import DEFAULT_HEI_CONTEXT
from ..agents.protocol import observation_text
from .policy import CodePolicy, encode_label, force_prefix, frozen_step, generation_eos_ids, label_tokens, sensor_inputs


def _inputs(processor, row, context_size):
    """Count the exact text and image tokens, retaining the complete reply budget."""
    body = row["body"]
    system, user = body["messages"]
    text, *images_and_notes = user["content"]
    rendered = observation_text(json.loads(text["text"]))
    prompt = dict(user, content=[dict(text, text=rendered), *images_and_notes])
    inputs = sensor_inputs(processor, dict(body, messages=[system, prompt]))
    n = inputs["input_ids"].shape[1]
    extra = n + body["max_tokens"] - context_size
    if extra > 0:
        raise ValueError(
            f"Turn {row['turn']} needs {n} input + {body['max_tokens']} reply tokens. "
            f"The serving context of {context_size} is short by {extra} token{'s' if extra != 1 else ''}."
        )
    return inputs


@torch.no_grad()
def features(policy, row, device, *, context_size=DEFAULT_HEI_CONTEXT):
    """Compute each labelled token's causal state from the same public prompt served to Qwen."""
    inputs = _inputs(policy.processor, row, context_size)
    n = inputs["input_ids"].shape[1]
    targets = label_tokens(policy, row["body"], row["code"])
    batch = {k: v.to(device) for k, v in force_prefix(inputs, targets).items()}
    outputs = policy.model.model(**batch, use_cache=False)
    hidden = outputs.last_hidden_state[0, n - 1 :].to("cpu", copy=True)
    if len(hidden) != len(targets) or not torch.isfinite(hidden).all():
        raise ValueError(f"Invalid decoder states at turn {row['turn']}")
    return hidden, targets, n


@torch.no_grad()
def _metrics(head, states):
    loss = correct = count = 0
    for hidden, targets, _ in states:
        labels = targets.to(head.weight.device)
        logits = head(hidden.to(head.weight)).float()
        loss += torch.nn.functional.cross_entropy(logits, labels, reduction="sum").item()
        correct += (logits.argmax(-1) == labels).sum().item()
        count += len(labels)
        del logits
    return dict(nll=loss / count, top1=correct / count)


def fit(policy, states, checkpoint, *, device, lr=1e-4, seed=2712):
    """One pass over a verified order. Nothing here changes the serving process."""
    if not states or any(p.requires_grad for p in policy.model.parameters()):
        raise ValueError("Expected nonempty supervision and a frozen base model")
    head = policy.model.get_output_embeddings().to(device)
    policy.adapter.to(device)
    policy.device = head.weight.device
    optimizer = torch.optim.AdamW(policy.parameters(), lr=lr, weight_decay=0.01)
    initial = [p.detach().clone() for p in policy.parameters()]
    before = _metrics(head, states)
    order = list(range(len(states)))
    random.Random(seed).shuffle(order)
    tokens = 0
    for i in order:
        hidden, labels, _ = states[i]
        result = frozen_step(policy, optimizer, hidden, labels)
        tokens += result["supervised_tokens"]
    after = _metrics(head, states)
    weights = [p.detach().clone() for p in policy.parameters()]
    change = sum((new - old).square().sum().item() for new, old in zip(weights, initial, strict=True)) ** 0.5
    if not change > 0 or head.weight.grad is not None:
        raise RuntimeError("Expected only an adapter update")
    policy.save(checkpoint, optimizer)
    with torch.no_grad():
        for p in policy.parameters():
            p.zero_()
    policy.load(checkpoint, optimizer)
    if (
        any(not torch.equal(a, b) for a, b in zip(weights, policy.parameters(), strict=True))
        or _metrics(head, states) != after
    ):
        raise RuntimeError("Adapter did not reproduce the saved training-set metrics")
    return dict(
        steps=len(states),
        tokens=tokens,
        base=before,
        adapted=after,
        update_l2=change,
        trainable=sum(p.numel() for p in weights),
        reload_exact=True,
    )


def _processor(path):
    from transformers import AutoProcessor

    return AutoProcessor.from_pretrained(path, local_files_only=True)


def _generation_eos(path):
    from transformers import GenerationConfig

    return generation_eos_ids(GenerationConfig.from_pretrained(path, local_files_only=True))


def _frozen_student(path, device, processor):
    """Stage a private training copy. Preserve asymmetric INT4 zero points during decompression."""
    from accelerate import cpu_offload
    from compressed_tensors.compressors import decompress_module
    from transformers import AutoModelForImageTextToText

    model, info = AutoModelForImageTextToText.from_pretrained(
        path,
        dtype="auto",
        device_map={"": "cpu"},
        attn_implementation="sdpa",
        local_files_only=True,
        output_loading_info=True,
    )
    if any(info.values()):
        raise ValueError(f"Incomplete frozen model load: {[k for k, v in info.items() if v]}")
    policy = CodePolicy(model, processor)
    if policy.eos[0] != processor.tokenizer.eos_token_id:
        raise ValueError("Inconsistent Qwen EOS token")
    packed = [m for m in model.modules() if hasattr(m, "weight_packed")]
    if not packed or any(not hasattr(m, "weight_zero_point") for m in packed):
        raise ValueError("Expected the asymmetric compressed-tensors AWQ checkpoint")
    with torch.no_grad():
        for layer in packed:
            layer.to(device)
            decompress_module(layer)
            layer.cpu()
    model.hf_quantizer.compressor.remove_decompression_hook(model)
    if any(hasattr(m, "weight_packed") for m in packed) or any(p.requires_grad for p in model.parameters()):
        raise RuntimeError("Expected a fully frozen, decompressed training copy")
    torch.cuda.empty_cache()
    # Preload the vision tower before it constructs the position grid from its embedding device.
    cpu_offload(
        model.model,
        execution_device=device,
        offload_buffers=False,
        preload_module_classes=["Qwen3_5DecoderLayer", "Qwen3_5VisionModel"],
    )
    return policy


def main(argv=None):
    from .sensor_orders import verified_full_orders, verified_sensor_order

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--order", type=Path, action="append", required=True, help="Repeat for full Astra orders")
    parser.add_argument("--replay", type=Path, action="append", required=True, help="One replay per order, in order")
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--max-model-len",
        type=int,
        default=DEFAULT_HEI_CONTEXT,
        help="Context limit including the full reply, matching the intended Qwen service",
    )
    args = parser.parse_args(argv)
    if args.max_model_len <= 0:
        parser.error("--max-model-len must be positive")
    if len(args.order) != len(args.replay):
        parser.error("Supply exactly one --replay per --order")
    pairs = list(zip(args.order, args.replay, strict=True))
    if len(pairs) == 1:
        source, replay = pairs[0]
        rows = verified_sensor_order(source, replay)
        sources = [(source, rows)]
        provenance = dict(order=str(source), replay=str(replay), turns=[x["turn"] for x in rows])
    else:
        batch = verified_full_orders(pairs)
        sources = list(zip(args.order, batch.values(), strict=True))
        provenance = dict(
            orders=[
                dict(order=str(order), replay=str(replay), seed=seed, turns=[x["turn"] for x in rows])
                for (order, replay), (seed, rows) in zip(pairs, batch.items(), strict=True)
            ]
        )
    samples = [row for _, rows in sources for row in rows]
    if not samples:
        raise ValueError("No eligible teacher decisions")
    # Check even the last cell before GPU allocation. Discard the image tensors
    # here so preflight memory stays bounded by one observation.
    processor = _processor(args.model)
    for source, rows in sources:
        for row in rows:
            try:
                _inputs(processor, row, args.max_model_len)
            except ValueError as error:
                raise ValueError(f"{source}: {error}") from error
    eos = _generation_eos(args.model)
    if eos[0] != processor.tokenizer.eos_token_id:
        raise ValueError("Inconsistent Qwen EOS token")
    for source, rows in sources:
        for row in rows:
            try:
                encode_label(processor.tokenizer, eos, row["body"]["max_tokens"], row["code"])
            except ValueError as error:
                raise ValueError(f"{source}: Turn {row['turn']}: {error}") from error
    device = torch.device("cuda:0")
    free, total = torch.cuda.mem_get_info(device)
    if free < 7 * 2**30:
        raise RuntimeError("Select an available training GPU with at least 7 GiB free")
    torch.cuda.set_per_process_memory_fraction(min(6 * 2**30, free - 2 * 2**30) / total, device)
    torch.manual_seed(2712)
    args.out.mkdir(parents=True, exist_ok=False)
    policy = _frozen_student(args.model, device, processor)
    states = []
    for row in samples:
        states.append(features(policy, row, device, context_size=args.max_model_len))
        print(f"Turn {row['turn']}: {states[-1][2]} input, {len(states[-1][1])} supervised tokens", flush=True)
    torch.cuda.empty_cache()
    metrics = fit(policy, states, args.out / "adapter.pt", device=device)
    result = dict(
        **metrics,
        model=args.model,
        max_model_len=args.max_model_len,
        **provenance,
        input_lengths=[s[2] for s in states],
        peak_gib=torch.cuda.max_memory_allocated(device) / 2**30,
        served=False,
    )
    (args.out / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(metrics), flush=True)


if __name__ == "__main__":
    main()
