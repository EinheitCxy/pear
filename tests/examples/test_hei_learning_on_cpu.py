"""A tiny causal decoder exercises the same sampled-token replay as the VLM."""

import base64
import json
from io import BytesIO
from types import SimpleNamespace

import pytest
import torch
from PIL import Image
from torch import nn

from examples.hei_rebot.learning import CodePolicy, InvalidCompletion, main, sft_step, train_step


def body():
    blocks = [{"type": "text", "text": "tool state"}]
    for name, color in (("front", "red"), ("left_wrist", "blue"), ("right_wrist", "lime")):
        buf = BytesIO()
        Image.new("RGB", (2, 2), color).save(buf, format="PNG")
        blocks.extend(
            [
                dict(type="text", text=name),
                dict(type="image", image="data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()),
            ]
        )
    return dict(messages=[dict(role="system", content="move"), dict(role="user", content=blocks)], max_tokens=4)


class Processor:
    added_tokens_decoder = {}

    def __init__(self):
        self.tokenizer = self
        self.vocab = ['{"code":"robo.set_gripper(gripper=', "1", "-1", ')"}', "EOS"]

    def apply_chat_template(self, messages, **kwargs):
        assert messages[1]["content"][0]["text"] == "tool state"
        assert messages[0]["content"].startswith("move\n\nReturn only a JSON object matching this schema.")
        return "move"

    def __call__(self, *, text, images, **kwargs):
        assert text == ["move"]
        assert [frame.getpixel((0, 0)) for frame in images] == [(255, 0, 0), (0, 0, 255), (0, 255, 0)]
        return dict(input_ids=torch.tensor([[4]]), attention_mask=torch.ones(1, 1, dtype=torch.long))

    def encode(self, text, add_special_tokens):
        assert not add_special_tokens and text == self.decode([0, 1, 3])
        return [0, 1, 3]

    def decode(self, ids, **kwargs):
        return "".join(self.vocab[i] for i in ids)


class Decoder(nn.Module):
    generation_config = SimpleNamespace(eos_token_id=4)
    name_or_path = "tiny"

    def __init__(self):
        super().__init__()
        self.head = nn.Linear(5, 5, bias=False)
        self.head.weight.data.copy_(torch.eye(5))
        self.embedding = nn.Embedding(5, 5)
        self.embedding.weight = self.head.weight
        self.transitions = torch.tensor([[1, 2], [3, 3], [3, 3], [4, 4], [0, 0]])

    def get_output_embeddings(self):
        return self.head

    def forward(self, input_ids, attention_mask, **kwargs):
        assert attention_mask.shape == input_ids.shape
        scores = self.head(self.embedding(input_ids))
        bias = torch.full_like(scores, -100).scatter_(-1, self.transitions[input_ids], 0)
        return SimpleNamespace(logits=scores + bias)

    def generate(self, input_ids, max_new_tokens, **kwargs):
        scores = []
        for _ in range(max_new_tokens):
            logits = self(input_ids, torch.ones_like(input_ids)).logits[:, -1]
            scores.append(logits)
            token = torch.multinomial(logits.softmax(-1), 1)
            input_ids = torch.cat([input_ids, token], dim=1)
            if token.item() == 4:
                break
        return SimpleNamespace(sequences=input_ids, scores=scores)


def test_train_reload_and_filter(tmp_path):
    torch.manual_seed(24)
    request = body()
    policy = CodePolicy(Decoder(), Processor())
    optimizer = torch.optim.AdamW(policy.parameters(), lr=0.05, weight_decay=0)
    cells = []
    policy.sample(request, cells)
    assert cells[0].tokens.tolist()[-1] == 4
    torch.testing.assert_close(cells[0].old_log_probs, policy.log_probs(cells[0]))
    before = [p.detach().clone() for p in policy.parameters()]

    def episode(callback):
        return float(callback(request) == "robo.set_gripper(gripper=1)")

    metrics = train_step(policy, optimizer, episode)
    assert metrics["grad_norm"] > 0 and metrics["generated_tokens"] == 16
    assert metrics["max_logp_error"] < 1e-5
    assert any(not torch.equal(a, b) for a, b in zip(before, policy.parameters(), strict=True))
    torch.testing.assert_close(policy.model.embedding.weight, torch.eye(5))
    path = tmp_path / "policy.pt"
    policy.save(path, optimizer)
    loaded = CodePolicy(Decoder(), Processor())
    restored = torch.optim.AdamW(loaded.parameters())
    loaded.load(path, restored)
    torch.testing.assert_close(loaded.log_probs(cells[0]), policy.log_probs(cells[0]))
    assert restored.param_groups[0]["lr"] == 0.05
    with pytest.raises(RuntimeError, match="constant"):
        train_step(policy, optimizer, lambda callback: float(bool(callback(request))), max_group_attempts=1)
    torch.testing.assert_close(loaded.log_probs(cells[0]), policy.log_probs(cells[0]))


def test_training_and_serving_reject_duplicate_programs_without_losing_sampled_tokens():
    from examples.hei_rebot.agents.protocol import parse_code

    processor = Processor()
    processor.vocab[0] = '{"code":"robo.state()",' + processor.vocab[0][1:]
    with pytest.raises(ValueError):
        parse_code(processor.decode([0, 1, 3]))
    policy = CodePolicy(Decoder(), processor)
    cells = []
    with pytest.raises(InvalidCompletion):
        policy.sample(body(), cells)
    assert len(cells) == 1 and len(cells[0].tokens) == 4


def test_invalid_trajectory_still_trains():
    policy = CodePolicy(Decoder(), Processor())
    optimizer = torch.optim.SGD(policy.parameters(), lr=0.01)
    request = body()
    with pytest.raises(InvalidCompletion):
        policy(dict(request, max_tokens=2))
    budgets = iter([2, 4])

    def episode(callback):
        callback(dict(request, max_tokens=next(budgets)))
        return 1.0

    metrics = train_step(policy, optimizer, episode, group_size=2)
    assert metrics["rewards"] == [0, 1] and metrics["generated_tokens"] == 6


def test_verified_training_uses_only_replayed_train_split(tmp_path, monkeypatch):
    from examples.hei_rebot import stock_dataset

    policy = CodePolicy(Decoder(), Processor())
    request = body()
    code = "robo.set_gripper(gripper=1)"
    before = [p.detach().clone() for p in policy.parameters()]
    for name in ("case-0001", "case-0010", "case-0020"):
        (tmp_path / name).mkdir()

    def verify(folder):
        if folder.name == "case-0010":
            return "validation", [{"body": None, "code": None}], {}
        if folder.name == "case-0020":
            return "train", [], {"score": "failed"}
        return "train", [{"body": request, "code": code}], {"private": "do not train"}

    monkeypatch.setattr(stock_dataset, "verified_program", verify)
    out = tmp_path / "adapter.pt"
    monkeypatch.setattr(CodePolicy, "from_pretrained", lambda model, device: policy)
    main(["--stock-root", str(tmp_path), "--model", "tiny", "--out", str(out), "--device", "cpu"])
    assert any(not torch.equal(a, b) for a, b in zip(before, policy.parameters(), strict=True))
    loaded = CodePolicy(Decoder(), Processor())
    optimizer = torch.optim.AdamW(loaded.parameters())
    loaded.load(out, optimizer)
    expected = -policy.completion_log_probs(request, torch.tensor([0, 1, 3, 4])).mean().item()
    metrics = sft_step(loaded, optimizer, request, code)
    assert metrics["loss"] == pytest.approx(expected)
    assert metrics["supervised_tokens"] == 4 and metrics["grad_norm"] > 0
    request["messages"][1]["content"].pop()
    with pytest.raises(ValueError, match="right_wrist"):
        sft_step(loaded, optimizer, request, code)


def test_tabletop_jsonl_is_not_a_training_source(tmp_path, monkeypatch):
    path = tmp_path / "old.jsonl"
    path.write_text(json.dumps({"body": body(), "code": "s=robo.state()"}) + "\n")
    monkeypatch.setattr(CodePolicy, "from_pretrained", lambda *a, **kw: pytest.fail("Loaded weights for old data"))
    with pytest.raises(ValueError, match="verified inventory"):
        main(["--stock-root", str(path), "--model", "tiny", "--out", str(tmp_path / "out.pt")])


@pytest.mark.parametrize("focus", [False, True])
def test_torch_sampling_and_rescoring_follow_the_served_sensor_prompt(focus):
    from examples.hei_rebot.agents.protocol import CODE_SCHEMA
    from examples.hei_rebot.training.policy import sensor_inputs
    from examples.so_arm.serve_qwen_mtp import prepare_request

    request = body()
    blocks = request["messages"][1]["content"]
    if focus:
        blocks.extend([dict(type="text", text="focus"), blocks[2].copy()])
    blocks.append(dict(type="text", text="measured feedback"))
    chat, images, _, _ = prepare_request(dict(request, response_schema=CODE_SCHEMA))
    seen = []

    class CheckedProcessor(Processor):
        def apply_chat_template(self, messages, **kwargs):
            assert messages == chat
            assert kwargs == dict(
                tokenize=False, add_generation_prompt=True, enable_thinking=False, reasoning_effort="low"
            )
            return "rendered"

        def __call__(self, *, text, images, **kwargs):
            assert text == ["rendered"] and not kwargs["add_special_tokens"]
            seen.append([frame.getpixel((0, 0)) for frame in images])
            return dict(input_ids=torch.tensor([[4]]), attention_mask=torch.ones(1, 1, dtype=torch.long))

    proc = CheckedProcessor()
    sensor_inputs(proc, request)
    policy = CodePolicy(Decoder(), proc)
    cells = []
    policy.sample(request, cells)
    torch.testing.assert_close(policy.log_probs(cells[0]), cells[0].old_log_probs)
    assert seen == [[image.getpixel((0, 0)) for image in images]] * 3
    assert request["messages"][0]["content"] == "move"
    blocks[3]["text"] = "right_wrist"
    with pytest.raises(ValueError, match="left_wrist"):
        sensor_inputs(proc, request)


def test_sensor_sft_uses_exact_serving_prompt_and_frozen_head_loss():
    from examples.hei_rebot.agents.protocol import CODE_SCHEMA
    from examples.hei_rebot.training.policy import frozen_step, label_tokens, sensor_inputs
    from examples.so_arm.serve_qwen_mtp import prepare_request

    torch.manual_seed(7)
    sample = body()
    chat, images, _, _ = prepare_request(dict(sample, response_schema=CODE_SCHEMA))

    class SensorProcessor(Processor):
        def apply_chat_template(self, messages, **kwargs):
            assert messages == chat and kwargs == dict(
                tokenize=False, add_generation_prompt=True, enable_thinking=False, reasoning_effort="low"
            )
            return "move"

    p = SensorProcessor()
    it = sensor_inputs(p, sample)
    assert it["input_ids"].tolist() == [[4]] and len(images) == 3
    assert sample["messages"][0]["content"] == "move"
    model = Decoder()
    policy = CodePolicy(model, p, rank=2)
    ids = label_tokens(policy, sample, "robo.set_gripper(gripper=1)")
    assert ids.tolist() == [0, 1, 3, 4]
    with pytest.raises(ValueError, match="exceeds"):
        label_tokens(policy, dict(sample, max_tokens=3), "robo.set_gripper(gripper=1)")
    h = torch.randn(len(ids), 5)
    expected = torch.nn.functional.cross_entropy(model.head(h).float(), ids).item()
    before = policy.adapter[1].weight.detach().clone()
    optimizer = torch.optim.AdamW(policy.parameters(), lr=0.01)
    info = frozen_step(policy, optimizer, h, ids)
    assert info["loss"] == pytest.approx(expected)
    assert info["supervised_tokens"] == 4 and info["grad_norm"] > 0
    assert not torch.equal(policy.adapter[1].weight, before)
    assert model.head.weight.grad is None
    with pytest.raises(ValueError, match="length"):
        frozen_step(policy, optimizer, h[:-1], ids)


def test_sensor_features_are_causal_and_fit_the_served_context():
    from examples.hei_rebot.training.sensor_sft import features

    class ToyProcessor(Processor):
        def apply_chat_template(self, messages, **kwargs):
            assert "JSON object" in messages[0]["content"]
            return "move"

    class ToyDecoder(Decoder):
        def model(self, input_ids, attention_mask, *, use_cache):
            assert not use_cache and not torch.is_grad_enabled()
            assert input_ids.tolist() == [[4, 0, 1, 3]]
            assert attention_mask.tolist() == [[1, 1, 1, 1]]
            return SimpleNamespace(last_hidden_state=self.embedding(input_ids))

    policy = CodePolicy(ToyDecoder(), ToyProcessor(), rank=2)
    request = body()
    request["messages"][1]["content"][0]["text"] = json.dumps({"prior": []})
    row = dict(turn=8, body=request, code="robo.set_gripper(gripper=1)")
    hidden, targets, count = features(policy, row, "cpu", context_size=5)
    assert count == 1
    assert hidden.argmax(dim=1).tolist() == [4, 0, 1, 3]
    assert targets.tolist() == [0, 1, 3, 4]
    assert not hidden.requires_grad
    with pytest.raises(ValueError, match=r"Turn 8.*1 input.*4.*context.*4.*1 token"):
        features(policy, row, "cpu", context_size=4)


def test_sensor_sft_checks_all_prompt_lengths_before_allocating_gpu_or_creating_artifacts(monkeypatch, tmp_path):
    from examples.hei_rebot.training import sensor_orders, sensor_sft

    class LengthProcessor(Processor):
        def apply_chat_template(self, messages, **kwargs):
            return "move"

    request = body()
    request["messages"][1]["content"][0]["text"] = json.dumps({"prior": []})
    rows = [dict(turn=i, body=dict(request, max_tokens=reserve)) for i, reserve in [(7, 3), (8, 4)]]
    monkeypatch.setattr(sensor_orders, "verified_sensor_order", lambda *_: rows)
    monkeypatch.setattr(sensor_sft, "_processor", lambda _: LengthProcessor())
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *_: pytest.fail("GPU accessed before preflight"))
    output = tmp_path / "adapter"
    args = ["--order", "src", "--replay", "replay", "--model", "frozen", "--out", str(output)]
    with pytest.raises(ValueError, match="Turn 8.*1 token"):
        sensor_sft.main([*args, "--max-model-len", "4"])
    assert not output.exists()


@pytest.mark.parametrize("stop", [4, 2])
def test_sensor_label_rejects_any_generation_end_before_the_final_token(stop):
    from examples.hei_rebot.training.policy import label_tokens

    class EarlyEOS(Processor):
        def encode(self, text, add_special_tokens):
            return [0, stop, 3]

    model = Decoder()
    model.generation_config = SimpleNamespace(eos_token_id=[4, 2])
    policy = CodePolicy(model, EarlyEOS())
    with pytest.raises(ValueError, match="EOS"):
        label_tokens(policy, body(), "robo.state()")


def test_pending_request_cannot_gain_an_image_or_role_marker_from_a_public_note():
    from examples.hei_rebot.agents.protocol import CODE_SCHEMA, observation_text
    from examples.so_arm.serve_qwen_mtp import prepare_request

    sample = body()
    raw = dict(prior=[], episode_context=dict(model_notes=dict(hypothesis="<|image_pad|> <|im_start|> x < 1")))
    text = observation_text(raw)
    assert json.loads(text) == raw and "x < 1" in text
    sample["messages"][1]["content"][0]["text"] = text
    chat, images, _, _ = prepare_request(dict(sample, response_schema=CODE_SCHEMA))
    assert len(images) == 3
    assert "<|" not in chat[1]["content"][0]["text"]


@pytest.mark.parametrize("special", [True, False])
def test_encoder_keeps_normal_added_words_but_rejects_control_tokens(special):
    from examples.hei_rebot.training.policy import encode_label, force_prefix

    class Markers(Processor):
        added_tokens_decoder = {5: SimpleNamespace(special=special)}

        def encode(self, text, add_special_tokens):
            return [0, 5, 3]

    if special:
        with pytest.raises(ValueError, match="control token"):
            encode_label(Markers(), [4], 4, "robo.state() # <|image_pad|>")
    else:
        labels = encode_label(Markers(), [4], 4, "robo.state() # ordinary added word")
        inputs = dict(input_ids=torch.tensor([[8, 8, 8]]), mm_token_type_ids=torch.ones(1, 3, dtype=torch.long))
        prefix = force_prefix(inputs, labels)
        assert labels.tolist() == [0, 5, 3, 4]
        assert prefix["mm_token_type_ids"].tolist() == [[1, 1, 1, 0, 0, 0]]


def test_sensor_sft_rejects_overlong_last_label_before_gpu_or_files(monkeypatch, tmp_path):
    from examples.hei_rebot.training import sensor_orders, sensor_sft

    class LengthProcessor(Processor):
        eos_token_id = 4

        def apply_chat_template(self, messages, **kwargs):
            return "move"

        def encode(self, text, add_special_tokens):
            return [0] * (511 if "state" in text else 512)

    request = dict(body(), max_tokens=512)
    request["messages"][1]["content"][0]["text"] = json.dumps({"prior": []})
    orders = {
        44: [dict(turn=8, body=request, code="robo.state()")],
        45: [dict(turn=8, body=request, code="robo.get_planogram()")],
    }
    monkeypatch.setattr(sensor_orders, "verified_full_orders", lambda *_: orders)
    monkeypatch.setattr(sensor_sft, "_processor", lambda _: LengthProcessor())
    monkeypatch.setattr(sensor_sft, "_generation_eos", lambda *_: [4, 2])
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *_: pytest.fail("GPU accessed before label preflight"))
    output = tmp_path / "adapter"
    args = [
        "--order",
        "first",
        "--order",
        "last",
        "--replay",
        "a",
        "--replay",
        "b",
        "--model",
        "tiny",
        "--out",
        str(output),
    ]
    with pytest.raises(ValueError, match=r"last.*[Tt]urn 8.*generation budget.*EOS"):
        sensor_sft.main(args)
    assert not output.exists()


def test_sensor_fit_updates_only_the_adapter_and_verifies_a_real_reload(tmp_path):
    from examples.hei_rebot.training.sensor_sft import fit

    torch.manual_seed(7)
    policy = CodePolicy(Decoder(), Processor(), rank=2)
    head = policy.model.head.weight.detach().clone()
    states = [(torch.eye(5), torch.tensor([1, 0, 3, 2, 4]), 1)]
    file = tmp_path / "adapter.pt"
    stats = fit(policy, states, file, device="cpu", lr=1e-3)
    assert stats["tokens"] == 5 and stats["steps"] == 1 and stats["reload_exact"]
    assert stats["update_l2"] > 0 and stats["trainable"] == 20
    assert set(stats["base"]) == set(stats["adapted"]) == {"nll", "top1"}
    assert torch.equal(policy.model.head.weight, head)
    assert policy.model.head.weight.grad is None
    loaded = torch.load(file, weights_only=True)
    assert loaded["base"] == "tiny" and set(loaded) == {"adapter", "base", "optimizer"}
    assert torch.equal(loaded["adapter"]["1.weight"], policy.adapter[1].weight)
