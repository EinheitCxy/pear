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
    def __init__(self):
        self.tokenizer = self
        self.vocab = ['{"code":"robo.set_gripper(gripper=', "1", "-1", ')"}', "EOS"]

    def apply_chat_template(self, messages, **kwargs):
        assert messages[1]["content"][0]["text"] == "tool state"
        return messages[0]["content"]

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


def test_sft_jsonl_updates_and_saves(tmp_path, monkeypatch):
    policy = CodePolicy(Decoder(), Processor())
    request = body()
    code = "robo.set_gripper(gripper=1)"
    before = [p.detach().clone() for p in policy.parameters()]
    data = tmp_path / "examples.jsonl"
    data.write_text(json.dumps(dict(body=request, code=code)) + "\n")
    out = tmp_path / "adapter.pt"
    monkeypatch.setattr(CodePolicy, "from_pretrained", lambda model, device: policy)
    main(["--sft", str(data), "--model", "tiny", "--out", str(out), "--device", "cpu"])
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
