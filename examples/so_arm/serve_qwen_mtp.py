"""Serve the SO-101 camera planner and verifier via a single vLLM MTP engine."""

import argparse
import base64
import json
import time
import traceback
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import BytesIO
from pathlib import Path

from PIL import Image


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


def sample(engine, body):
    from vllm import SamplingParams
    from vllm.sampling_params import StructuredOutputsParams

    start = time.monotonic()
    chat, images, schema, limit = prepare_request(body)
    prompt = engine.get_tokenizer().apply_chat_template(
        chat, add_generation_prompt=True, tokenize=False, enable_thinking=False
    )
    if not prompt.rstrip().endswith("</think>"):
        raise RuntimeError("Thinking must be off")
    params = SamplingParams(temperature=0, max_tokens=limit, structured_outputs=StructuredOutputsParams(json=schema))
    result = engine.generate({"prompt": prompt, "multi_modal_data": {"image": images}}, params, use_tqdm=False)[0]
    out = result.outputs[0]
    report = dict(
        seconds=time.monotonic() - start,
        images=len(images),
        finish_reason=out.finish_reason,
        prompt_tokens=len(result.prompt_token_ids),
        generated_tokens=len(out.token_ids),
        thinking=False,
        cumulative_mtp={
            m.name: m.value for m in engine.get_metrics() if "spec_decode" in m.name and hasattr(m, "value")
        },
    )
    print(json.dumps(report), flush=True)
    return dict(**report, text=out.text, assistant_message={"role": "assistant", "content": out.text})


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
            response = sample(self.server.engine, json.loads(self.rfile.read(size)))
        except (KeyError, ValueError, TypeError, OSError) as error:
            self._json(400, {"error": str(error)})
        except Exception as error:
            traceback.print_exc()
            self._json(500, {"error": str(error)})
        else:
            self._json(200, response)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5599)
    parser.add_argument("--draft", type=int, choices=(1, 3, 4), default=3)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.83)
    parser.add_argument("--max-model-len", type=int, default=4096)
    args = parser.parse_args()
    from vllm import LLM

    with HTTPServer((args.host, args.port), PlannerHandler) as server:
        server.engine = LLM(
            model=str(args.model.resolve()),
            speculative_config={"method": "mtp", "num_speculative_tokens": args.draft},
            limit_mm_per_prompt={"image": 4, "video": 0},
            max_model_len=args.max_model_len,
            # Keep both views in one prefill. A split at the second image can
            # leave the MTP lookahead without its encoder output in vLLM 0.18.
            max_num_batched_tokens=args.max_model_len,
            max_num_seqs=1,
            gpu_memory_utilization=args.gpu_memory_utilization,
            enable_prefix_caching=False,
            mm_processor_cache_gb=0,
            enforce_eager=True,
            disable_log_stats=False,
            generation_config="vllm",
        )
        server.health = dict(status="ok", model=str(args.model), adapter=None, draft=args.draft, thinking=False)
        print(json.dumps(server.health), flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
