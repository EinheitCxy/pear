"""Offline dual-camera generation with the native Qwen MTP draft head."""

import argparse
import json
import statistics
import time
from pathlib import Path

from PIL import Image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--global-image", type=Path, required=True)
    parser.add_argument("--wrist-image", type=Path, required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument(
        "--draft",
        type=int,
        choices=(0, 1, 3, 4),
        default=3,
        help="Draft tokens per round (default %(default)s, 0 disables MTP)",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output file.")
    from vllm import LLM, SamplingParams

    images = [Image.open(p).convert("RGB") for p in (args.global_image, args.wrist_image)]
    spec = {"method": "mtp", "num_speculative_tokens": args.draft} if args.draft else None
    start = time.perf_counter()
    engine = LLM(
        model=str(args.model.resolve()),
        speculative_config=spec.copy() if spec else None,
        limit_mm_per_prompt={"image": 2, "video": 0},
        max_model_len=4096,
        max_num_seqs=1,
        gpu_memory_utilization=0.83,
        enable_prefix_caching=False,
        mm_processor_cache_gb=0,
        enforce_eager=True,
        disable_log_stats=False,
        generation_config="vllm",
    )
    load_s = time.perf_counter() - start
    content = [{"type": "image"}, {"type": "image"}, {"type": "text", "text": args.prompt}]
    params = SamplingParams(temperature=0, max_tokens=96)
    rows = []
    for _ in range(4):
        start = time.perf_counter()
        prompt = engine.get_tokenizer().apply_chat_template(
            [{"role": "user", "content": content}],
            add_generation_prompt=True,
            tokenize=False,
            enable_thinking=False,
        )
        if not prompt.rstrip().endswith("</think>"):
            raise RuntimeError("Thinking must be off")
        result = engine.generate(
            {"prompt": prompt, "multi_modal_data": {"image": images}},
            params,
            use_tqdm=False,
        )[0]
        elapsed = time.perf_counter() - start
        out = result.outputs[0]
        row = dict(
            seconds=elapsed,
            input_tokens=len(result.prompt_token_ids),
            ids=list(out.token_ids),
            text=out.text,
            finish=out.finish_reason,
        )
        print(json.dumps(row), flush=True)
        rows.append(row)
    metrics = {m.name: m.value for m in engine.get_metrics() if "spec_decode" in m.name and hasattr(m, "value")}
    report = dict(
        load_s=load_s, spec=spec, metrics=metrics, warm_median_s=statistics.median(r["seconds"] for r in rows[1:])
    )
    print(report)
    args.output.write_text(json.dumps(dict(**report, rows=rows), indent=2))
    if spec and not any("num_drafts" in k and v > 0 for k, v in metrics.items()):
        raise RuntimeError("No MTP drafts recorded")


if __name__ == "__main__":
    main()
