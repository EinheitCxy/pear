"""Serve HEI and SO-101 camera policies via a single vLLM MTP engine."""

import argparse
import base64
import json
import time
import traceback
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import BytesIO
from pathlib import Path

from PIL import Image

DEFAULT_MODEL = Path("/fast_data2/data/xingyu-robotics-models/Qwen3.8-27B-AWQ-INT4")
DEFAULT_KV_CACHE_BYTES = 3 * 1024**3
DEFAULT_HEI_CONTEXT = 24 * 1024


def prepare_request(body):
    """Preserve interleaving of camera labels and frames, including the previous observation."""
    messages = body["messages"]
    schema = body["response_schema"]
    limit = body.get("max_tokens", 1024)
    if type(limit) is not int or not 0 < limit <= 16384:
        raise ValueError("Invalid max_tokens")
    if not isinstance(schema, dict) or not schema:
        raise ValueError("A structured response_schema is required")
    if not isinstance(messages, list) or not messages or messages[0]["role"] != "system":
        raise ValueError("Expected a system message first")
    images = []
    chat = []
    for message in messages:
        role, content = message["role"], message["content"]
        if role not in ("system", "assistant", "user"):
            raise ValueError("Unexpected message role")
        if isinstance(content, list):
            blocks = []
            for block in content:
                if block["type"] == "text":
                    blocks.append({"type": "text", "text": block["text"]})
                elif block["type"] == "image":
                    prefix, _, encoded = block["image"].partition(",")
                    if prefix != "data:image/png;base64" or len(images) >= 4:
                        raise ValueError("Expected up to four inline PNG images")
                    with Image.open(BytesIO(base64.b64decode(encoded, validate=True)), formats=["PNG"]) as frame:
                        images.append(frame.convert("RGB"))
                    blocks.append({"type": "image"})
                else:
                    raise ValueError("Expected a text or image block")
            content = blocks
        elif not isinstance(content, str):
            raise ValueError("Invalid message content")
        chat.append({"role": role, "content": content})
    if not images:
        raise ValueError("A camera observation is required")
    chat[0]["content"] += "\n\nReturn only a JSON object matching this schema.\n" + json.dumps(schema)
    return chat, images, schema, limit


def _prompt_tokens(engine, prompt, images, limit, context):
    """Count the full HEI request with the serving engine's own multimodal processor."""
    renderer = engine.renderer
    # The default text tokenizer can stop counting at context + 1, before expanding images.
    params = replace(renderer.default_cmpl_tok_params, max_total_tokens=None, truncate_prompt_tokens=None)
    (rendered,) = renderer.render_cmpl([dict(prompt=prompt, multi_modal_data={"image": images})], params)
    count = len(rendered["prompt_token_ids"])
    short = count + limit - context
    if short > 0:
        raise ValueError(
            f"HEI request needs {count} input + {limit} reply tokens. "
            f"The serving context of {context} is short by {short} token{'s' if short != 1 else ''}."
        )
    return count


def _generate(engine, inputs, params, expected, prefix_length=0):
    result = engine.generate(inputs, params, use_tqdm=False)[0]
    if expected is not None:
        actual = len(result.prompt_token_ids) - prefix_length
        if actual != expected:
            raise RuntimeError(f"HEI prompt token count mismatch: rendered {expected}, generated with {actual}")
    return result


def sample(engine, body, *, thinking=False, max_model_len=None):
    from vllm import SamplingParams
    from vllm.sampling_params import StructuredOutputsParams

    start = time.monotonic()
    chat, images, schema, limit = prepare_request(body)
    reserve = body.get("answer_reserve")
    if "answer_reserve" in body and (not thinking or type(reserve) is not int or not 0 < reserve <= limit - 2):
        raise ValueError("Invalid answer_reserve for thinking request")
    tokenizer = engine.get_tokenizer()
    prompt = tokenizer.apply_chat_template(
        chat, add_generation_prompt=True, tokenize=False, enable_thinking=thinking, reasoning_effort="low"
    )
    if not prompt.rstrip().endswith("<think>" if thinking else "</think>"):
        raise RuntimeError("Chat template does not match the selected thinking mode")
    expected = None
    if max_model_len is not None:
        expected = _prompt_tokens(engine, prompt, images, limit, max_model_len)
    data = {"image": images}
    inputs = {"prompt": prompt, "multi_modal_data": data}
    prefix = []
    sampled_prefix = 0
    extra = {}
    if thinking:
        # An MTP batch can cross </think> before the JSON mask takes effect.
        # Stop there and constrain the answer from its very first token.
        end = tokenizer.convert_tokens_to_ids("</think>")
        # A bounded request leaves room for both the closing delimiter and JSON.
        budget = limit - reserve - 1 if reserve else limit
        think = SamplingParams(temperature=0, max_tokens=budget, stop_token_ids=[end])
        reasoning = _generate(engine, inputs, think, expected)
        thought = reasoning.outputs[0]
        prefix = list(thought.token_ids)
        sampled_prefix = len(prefix)
        if sampled_prefix >= limit:
            raise ValueError(f"Thinking exhausted output budget ({len(prefix)}/{limit} tokens)")
        if reserve and sampled_prefix == budget and thought.finish_reason == "length" and end not in prefix:
            prefix.append(end)
            extra["thinking_end"] = "budget"
        elif 2 <= sampled_prefix <= budget and prefix[-1] == end and prefix.count(end) == 1:
            extra["thinking_end"] = "model"
        else:
            raise ValueError(
                f"Missing or malformed thinking boundary ({sampled_prefix}/{budget} tokens, finish={thought.finish_reason})"
            )
        extra["thinking_tokens"] = len(prefix) - 1
        # Reuse the original placeholders. vLLM expands each image to visual tokens.
        ids = tokenizer.encode(prompt, add_special_tokens=False)
        inputs = {"prompt_token_ids": ids + prefix, "multi_modal_data": data}
    params = SamplingParams(
        temperature=0, max_tokens=limit - len(prefix), structured_outputs=StructuredOutputsParams(json=schema)
    )
    result = _generate(engine, inputs, params, expected, len(prefix))
    out = result.outputs[0]
    text = out.text
    report = dict(
        seconds=time.monotonic() - start,
        images=len(images),
        finish_reason=out.finish_reason,
        prompt_tokens=len(result.prompt_token_ids) - len(prefix),
        generated_tokens=len(out.token_ids) + sampled_prefix,
        thinking=thinking,
        **extra,
        cumulative_mtp={
            m.name: m.value for m in engine.get_metrics() if "spec_decode" in m.name and hasattr(m, "value")
        },
    )
    print(json.dumps(report), flush=True)
    return dict(**report, text=text, assistant_message={"role": "assistant", "content": text})


class PlannerHandler(BaseHTTPRequestHandler):
    def _json(self, status, data):
        payload = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):
        if self.path != "/health":
            return self.send_error(404)
        self._json(200, self.server.health)

    def do_POST(self):
        if self.path != "/sample":
            return self.send_error(404)
        try:
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= 32 * 1024**2:
                raise ValueError("Invalid request length")
            health = self.server.health
            response = sample(
                self.server.engine,
                json.loads(self.rfile.read(size)),
                thinking=health["thinking"],
                max_model_len=health["max_model_len"] if Path(health["model"]).name == DEFAULT_MODEL.name else None,
            )
        except (KeyError, ValueError, TypeError, OSError) as error:
            self._json(400, {"error": str(error)})
        except Exception as error:
            traceback.print_exc()
            self._json(500, {"error": str(error)})
        else:
            self._json(200, response)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="Local checkpoint (default: %(default)s)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5599)
    parser.add_argument("--draft", type=int, choices=(1, 3, 4), default=3)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.83)
    parser.add_argument(
        "--max-model-len", type=int, help=f"Context tokens ({DEFAULT_HEI_CONTEXT} for HEI AWQ, 4096 otherwise)"
    )
    parser.add_argument(
        "--thinking", action="store_true", help="Qwen reasoning before the structured answer (low effort)"
    )
    args = parser.parse_args()
    from vllm import LLM

    model = args.model.resolve()
    # Keep the shared SO-101 service's explicit checkpoints on their original automatic cache budget.
    awq = model.name == DEFAULT_MODEL.name
    kv_bytes = DEFAULT_KV_CACHE_BYTES if awq else None
    context = args.max_model_len if args.max_model_len is not None else (DEFAULT_HEI_CONTEXT if awq else 4096)
    residency = dict(cpu_offload_gb=0, kv_offloading_size=None, enable_sleep_mode=False)
    with HTTPServer((args.host, args.port), PlannerHandler) as server:
        server.engine = LLM(
            model=str(model),
            kv_cache_memory_bytes=kv_bytes,
            speculative_config={"method": "mtp", "num_speculative_tokens": args.draft},
            limit_mm_per_prompt={"image": 4, "video": 0},
            max_model_len=context,
            # Keep both views in one prefill. A split at the second image can
            # leave the MTP lookahead without its encoder output in vLLM 0.18.
            max_num_batched_tokens=context,
            max_num_seqs=1,
            gpu_memory_utilization=args.gpu_memory_utilization,
            enable_prefix_caching=False,
            mm_processor_cache_gb=0,
            enforce_eager=True,
            disable_log_stats=False,
            generation_config="vllm",
            **residency,
        )
        server.health = dict(
            status="ok",
            model=str(model),
            adapter=None,
            draft=args.draft,
            thinking=args.thinking,
            kv_cache_memory_bytes=kv_bytes,
            max_model_len=context,
            **residency,
        )
        print(json.dumps(server.health), flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
