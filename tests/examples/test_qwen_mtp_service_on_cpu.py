import base64
import json
import sys
import unittest
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from PIL import Image

from examples.so_arm.serve_qwen_mtp import DEFAULT_MODEL, PlannerHandler, prepare_request


def camera(value):
    buf = BytesIO()
    Image.new("RGB", (2, 2), (value, 0, 0)).save(buf, "PNG")
    return {"type": "image", "image": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()}


@dataclass(frozen=True)
class TokenizeParams:
    max_total_tokens: int
    truncate_prompt_tokens: int | None = None


class DeploymentTest(unittest.TestCase):
    def launch(self, *options):
        from examples.so_arm import serve_qwen_mtp as service

        with patch.object(service, "HTTPServer") as http, patch.dict(sys.modules, vllm=SimpleNamespace(LLM=dict)):
            with patch.object(sys, "argv", ["serve_qwen_mtp.py", *options]):
                service.main()
            return http.return_value.__enter__.return_value

    def test_default_deployment_matches_the_advertised_student(self):
        server = self.launch()
        engine, health = server.engine, server.health
        expected = Path("/fast_data2/data/xingyu-robotics-models/Qwen3.8-27B-AWQ-INT4")
        self.assertEqual(Path(engine["model"]), expected.resolve())
        self.assertEqual(engine["kv_cache_memory_bytes"], 3221225472)
        self.assertEqual(engine["speculative_config"], {"method": "mtp", "num_speculative_tokens": 3})
        self.assertEqual(health["model"], engine["model"])
        self.assertEqual(health["draft"], 3)
        self.assertEqual(health["kv_cache_memory_bytes"], engine["kv_cache_memory_bytes"])
        self.assertFalse(health["thinking"])
        self.assertEqual(engine["max_model_len"], 24576)
        self.assertEqual(engine["max_num_batched_tokens"], 24576)
        self.assertEqual(health["max_model_len"], engine["max_model_len"])
        self.assertEqual(engine["cpu_offload_gb"], 0)
        self.assertIsNone(engine["kv_offloading_size"])
        self.assertFalse(engine["enable_sleep_mode"])
        for name in ("cpu_offload_gb", "kv_offloading_size", "enable_sleep_mode"):
            self.assertEqual(health[name], engine[name])

    def test_explicit_awq_path_uses_the_same_cache_for_thinking(self):
        server = self.launch("--model", "Qwen3.8-27B-AWQ-INT4", "--thinking", "--max-model-len", "32768")
        self.assertEqual(server.health["model"], str(Path("Qwen3.8-27B-AWQ-INT4").resolve()))
        self.assertEqual(server.engine["kv_cache_memory_bytes"], 3221225472)
        self.assertEqual(server.engine["max_model_len"], 32768)
        self.assertEqual(server.health["max_model_len"], 32768)
        self.assertTrue(server.health["thinking"])

    def test_explicit_so101_checkpoint_keeps_its_existing_budget(self):
        server = self.launch("--model", "Qwen3.8-27B-FP8", "--gpu-memory-utilization", "0.71", "--draft", "1")
        self.assertEqual(server.engine["model"], str(Path("Qwen3.8-27B-FP8").resolve()))
        self.assertEqual(server.engine["gpu_memory_utilization"], 0.71)
        self.assertIsNone(server.engine.get("kv_cache_memory_bytes"))
        self.assertEqual(server.engine["max_model_len"], 4096)
        self.assertEqual(server.health["draft"], 1)


class CameraRequestTest(unittest.TestCase):
    def post(self, *, text_tokens, context=24576, model=DEFAULT_MODEL, thinking=False, drift=0):
        # The renderer expands each image into 300 visual tokens. Text alone always fits.
        engine = Mock()
        engine.renderer.default_cmpl_tok_params = TokenizeParams(context)

        def render(prompts, tok_params):
            (prompt,) = prompts
            images = prompt["multi_modal_data"]["image"]
            return [dict(prompt_token_ids=[1] * (text_tokens + 300 * len(images)))]

        engine.renderer.render_cmpl.side_effect = render
        tokenizer = engine.get_tokenizer.return_value
        tokenizer.apply_chat_template.return_value = "prompt<think>" if thinking else "prompt</think>"
        tokenizer.encode.return_value = [7] * text_tokens
        tokenizer.convert_tokens_to_ids.return_value = 99
        engine.get_metrics.return_value = []
        ids = [1] * (text_tokens + 1200 + drift)
        answer = SimpleNamespace(token_ids=[5], finish_reason="stop", text='{"code":"print(1)"}')
        outputs = []
        if thinking:
            reason = SimpleNamespace(token_ids=[5, 99], finish_reason="stop")
            outputs.append([SimpleNamespace(prompt_token_ids=ids, outputs=[reason])])
            ids = ids + reason.token_ids
        outputs.append([SimpleNamespace(prompt_token_ids=ids, outputs=[answer])])
        engine.generate.side_effect = outputs
        health = dict(model=str(model), max_model_len=context, thinking=thinking)
        body = dict(self.body, answer_reserve=90) if thinking else self.body
        raw = json.dumps(body).encode()
        request = SimpleNamespace(
            path="/sample",
            headers={"Content-Length": str(len(raw))},
            server=SimpleNamespace(engine=engine, health=health),
            rfile=BytesIO(raw),
            _json=Mock(),
        )
        fake = {
            "vllm": SimpleNamespace(SamplingParams=SimpleNamespace),
            "vllm.sampling_params": SimpleNamespace(StructuredOutputsParams=SimpleNamespace),
        }
        with patch.dict(sys.modules, fake):
            PlannerHandler.do_POST(request)
        return engine, *request._json.call_args.args

    def test_hei_rejects_a_one_token_overrun_before_any_generation(self):
        for thinking in (True, False):
            with self.subTest(thinking=thinking):
                engine, status, problem = self.post(text_tokens=23281, thinking=thinking)
                self.assertEqual(status, 400)
                self.assertRegex(problem["error"], r"24481 input.*96 reply.*24576.*short by 1 token")
                engine.generate.assert_not_called()

    def test_hei_exact_fit_and_larger_context_keep_all_images_and_reply_tokens(self):
        for text_tokens, context, thinking in ((23280, 24576, False), (23281, 32768, True)):
            engine, status, reply = self.post(text_tokens=text_tokens, context=context, thinking=thinking)
            self.assertEqual(status, 200)
            self.assertEqual(reply["prompt_tokens"], text_tokens + 1200)
            self.assertEqual(reply["images"], 4)
            self.assertEqual(engine.generate.call_args.args[1].max_tokens, 94 if thinking else 96)
            self.assertEqual(engine.renderer.render_cmpl.call_count, 1)

    def test_hei_rejects_an_engine_count_inconsistent_with_its_renderer(self):
        engine, status, problem = self.post(text_tokens=10992, thinking=True, drift=-1)
        self.assertEqual(status, 500)
        self.assertIn("prompt token count", problem["error"])
        self.assertEqual(engine.generate.call_count, 1)

    def test_so101_keeps_the_existing_generation_path(self):
        engine, status, _ = self.post(text_tokens=50, context=4096, model="Qwen3.8-27B-FP8")
        self.assertEqual(status, 200)
        engine.renderer.render_cmpl.assert_not_called()

    def test_thinking_stops_before_constrained_answer_and_shares_budget(self):
        from examples.so_arm.serve_qwen_mtp import sample

        engine = Mock()
        tokenizer = engine.get_tokenizer.return_value
        tokenizer.apply_chat_template.return_value = "prompt<think>"
        tokenizer.convert_tokens_to_ids.return_value = 99
        tokenizer.encode.return_value = [8, 9]
        engine.get_metrics.return_value = []
        reason = SimpleNamespace(token_ids=[11, 12, 99], finish_reason="stop", text="private")
        answer = SimpleNamespace(token_ids=[20, 21], finish_reason="stop", text='{"code":"print(1)"}')
        fake = {
            "vllm": SimpleNamespace(SamplingParams=SimpleNamespace),
            "vllm.sampling_params": SimpleNamespace(StructuredOutputsParams=SimpleNamespace),
        }
        with patch.dict(sys.modules, fake):
            engine.generate.side_effect = [
                [SimpleNamespace(prompt_token_ids=[1, 2], outputs=[reason])],
                [SimpleNamespace(prompt_token_ids=[1, 2, 11, 12, 99], outputs=[answer])],
            ]
            result = sample(engine, self.body, thinking=True)
            first, second = engine.generate.call_args_list
            self.assertEqual(first.args[1].stop_token_ids, [99])
            self.assertEqual(second.args[0]["prompt_token_ids"], [8, 9, 11, 12, 99])
            self.assertIs(first.args[0]["multi_modal_data"], second.args[0]["multi_modal_data"])
            self.assertEqual(second.args[1].structured_outputs.json, self.body["response_schema"])
            self.assertEqual(second.args[1].max_tokens, 93)
            self.assertEqual(result["text"], answer.text)
            self.assertEqual((result["thinking_tokens"], result["generated_tokens"]), (2, 5))
            self.assertNotIn("private", json.dumps(result))
            for invalid in ([1, 2], [99], [1, 99, 3], [1, 99, 99]):
                reason.token_ids = invalid
                engine.generate.side_effect = [[SimpleNamespace(prompt_token_ids=[1, 2], outputs=[reason])]]
                with self.assertRaisesRegex(ValueError, "thinking boundary"):
                    sample(engine, self.body, thinking=True)
            for prefix, finish in [([11] * 96, "length"), ([11] * 95 + [99], "stop")]:
                reason.token_ids, reason.finish_reason = prefix, finish
                engine.generate.side_effect = [[SimpleNamespace(prompt_token_ids=[1, 2], outputs=[reason])]]
                with self.assertRaisesRegex(ValueError, "exhausted output budget.*96/96") as error:
                    sample(engine, self.body, thinking=True)
                self.assertNotIn("private", str(error.exception))

    def test_explicit_reserve_ends_reasoning_at_its_limit_only(self):
        from examples.so_arm.serve_qwen_mtp import sample

        engine = Mock()
        tokenizer = engine.get_tokenizer.return_value
        tokenizer.apply_chat_template.return_value = "prompt<think>"
        tokenizer.convert_tokens_to_ids.return_value = 99
        tokenizer.encode.return_value = [8, 9]
        engine.get_metrics.return_value = []
        body = dict(self.body, answer_reserve=90)
        answer = SimpleNamespace(token_ids=[20, 21], finish_reason="stop", text='{"code":"print(1)"}')
        fake = {
            "vllm": SimpleNamespace(SamplingParams=SimpleNamespace),
            "vllm.sampling_params": SimpleNamespace(StructuredOutputsParams=SimpleNamespace),
        }
        with patch.dict(sys.modules, fake):
            for ids, stop, boundary in (([2, 3, 4, 5, 6], "length", "budget"), ([2, 3, 99], "stop", "model")):
                first = SimpleNamespace(token_ids=ids, finish_reason=stop, text="private")
                prefix = ids + [99] if boundary == "budget" else ids
                engine.generate.side_effect = [
                    [SimpleNamespace(prompt_token_ids=[1, 2], outputs=[first])],
                    [SimpleNamespace(prompt_token_ids=[1, 2] + prefix, outputs=[answer])],
                ]
                reply = sample(engine, body, thinking=True)
                a, b = engine.generate.call_args_list[-2:]
                self.assertEqual(a.args[1].max_tokens, 5)
                self.assertEqual(b.args[0]["prompt_token_ids"], [8, 9] + prefix)
                self.assertEqual(b.args[1].max_tokens, 96 - len(prefix))
                self.assertEqual(reply["thinking_end"], boundary)
                self.assertEqual(reply["thinking_tokens"], len(prefix) - 1)
                self.assertEqual(reply["generated_tokens"], len(ids) + 2)
                self.assertEqual(reply["prompt_tokens"], 2)
                self.assertEqual(reply["text"], answer.text)
                self.assertNotIn("private", json.dumps(reply))
            for invalid, stop in (([2, 3], "length"), ([2] * 5, "stop"), ([2, 3, 99, 4, 5], "length")):
                engine.generate.side_effect = [
                    [SimpleNamespace(outputs=[SimpleNamespace(token_ids=invalid, finish_reason=stop)])]
                ]
                with self.assertRaisesRegex(ValueError, "thinking boundary"):
                    sample(engine, body, thinking=True)
            for value in (True, 0, -1, 95, 96):
                with self.assertRaisesRegex(ValueError, "answer_reserve"):
                    sample(engine, dict(body, answer_reserve=value), thinking=True)
            with self.assertRaisesRegex(ValueError, "answer_reserve"):
                sample(engine, body, thinking=False)

    def setUp(self):
        self.blocks = []
        for i, label in enumerate(("Previous global", "Previous wrist", "Current global", "Current wrist")):
            self.blocks.extend([{"type": "text", "text": label}, camera(i)])
        self.body = {
            "messages": [{"role": "system", "content": "Assess"}, {"role": "user", "content": self.blocks}],
            "response_schema": {"type": "object"},
            "max_tokens": 96,
        }

    def test_previous_and_current_pairs_keep_order(self):
        chat, images, schema, limit = prepare_request(self.body)
        self.assertEqual([im.getpixel((0, 0))[0] for im in images], list(range(4)))
        self.assertEqual(chat[1]["content"][::2], self.blocks[::2])
        self.assertEqual(chat[1]["content"][1::2], [{"type": "image"}] * 4)
        self.assertIn(json.dumps(schema), chat[0]["content"])
        self.assertEqual(self.body["messages"][0]["content"], "Assess")
        self.assertEqual(limit, 96)

    def test_invalid_camera_inputs(self):
        for blocks in ([], [camera(0)] * 5, [{"type": "image", "image": "file:///tmp/frame.png"}]):
            self.blocks[:] = blocks
            with self.assertRaises(ValueError):
                prepare_request(self.body)
