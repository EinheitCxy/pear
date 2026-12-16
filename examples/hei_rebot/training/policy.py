"""On-policy PEAR GRPO for three-camera HEI ReBot Lift code cells."""

import base64
import json
from dataclasses import dataclass
from io import BytesIO

import torch
from PIL import Image
from torch import nn


def messages_from_body(body):
    """Preserve all prompt text and camera ordering, replacing only the PNG data URLs."""
    system, user = body["messages"]
    blocks = []
    cameras = []
    for block in user["content"]:
        if block["type"] == "image":
            prefix, data = block["image"].split(",", 1)
            if prefix != "data:image/png;base64":
                raise ValueError("Expected PNG camera data")
            cameras.append(blocks[-1]["text"])
            with Image.open(BytesIO(base64.b64decode(data, validate=True)), formats=["PNG"]) as frame:
                block = dict(block, image=frame.convert("RGB"))
        blocks.append(block)
    if cameras[:3] != ["front", "left_wrist", "right_wrist"] or cameras[3:] not in ([], ["focus"]):
        raise ValueError("Expected front, left_wrist and right_wrist images in that order")
    return [system, dict(user, content=blocks)]


def prepare_sft_turn(processor, model_config, body, code):
    from pear.models.qwen3_5.mlx_trainer.sft_data import prepare_supervised_turn

    target = json.dumps({"code": code}, separators=(",", ":"), ensure_ascii=False)
    return prepare_supervised_turn(processor, model_config, messages_from_body(body), target)


class InvalidCompletion(ValueError):
    """A sampled turn that earns zero reward, while retaining its generated tokens."""


@dataclass
class Cell:
    body: dict
    tokens: torch.Tensor
    old_log_probs: torch.Tensor


class CodePolicy:
    """Frozen decoder-only HF VLM with a low-rank residual before its vocabulary projection."""

    @classmethod
    def from_pretrained(cls, model_path, device="cuda", max_tokens=512):
        from transformers import AutoModelForImageTextToText, AutoProcessor

        processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
        model = AutoModelForImageTextToText.from_pretrained(model_path, local_files_only=True, torch_dtype="auto").to(
            device
        )
        return cls(model, processor, max_tokens=max_tokens)

    def __init__(self, model, processor, *, max_tokens=512, rank=16):
        if max_tokens < 1:
            raise ValueError("max_tokens must be positive")
        self.model = model.eval().requires_grad_(False)
        self.processor = processor
        self.max_tokens = max_tokens
        head = model.get_output_embeddings()
        self.device = head.weight.device
        width = head.weight.shape[1]
        self.adapter = nn.Sequential(nn.Linear(width, rank, bias=False), nn.Linear(rank, width, bias=False))
        nn.init.zeros_(self.adapter[1].weight)
        self.adapter.to(self.device)
        # Keep even tied input embeddings frozen. Only the vocabulary projection receives this residual.
        head.register_forward_pre_hook(self._adapt)
        eos = model.generation_config.eos_token_id
        self.eos = [eos] if isinstance(eos, int) else list(eos)

    def _adapt(self, module, args):
        (hidden,) = args
        return (hidden + self.adapter(hidden.float()).to(hidden.dtype),)

    def parameters(self):
        return self.adapter.parameters()

    def save(self, path, optimizer):
        torch.save(
            dict(base=self.model.name_or_path, adapter=self.adapter.state_dict(), optimizer=optimizer.state_dict()),
            path,
        )

    def load(self, path, optimizer):
        state = torch.load(path, map_location=self.device, weights_only=True)
        if state["base"] != self.model.name_or_path:
            raise ValueError("Checkpoint has a different base model")
        self.adapter.load_state_dict(state["adapter"])
        optimizer.load_state_dict(state["optimizer"])

    def _inputs(self, body):
        messages = messages_from_body(body)
        images = [block["image"] for block in messages[1]["content"] if block["type"] == "image"]
        prompt = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        batch = self.processor(text=[prompt], images=images, return_tensors="pt", add_special_tokens=False)
        return {name: value.to(self.device) for name, value in batch.items()}

    @torch.no_grad()
    def sample(self, body, cells):
        inputs = self._inputs(body)
        result = self.model.generate(
            **inputs,
            do_sample=True,
            num_beams=1,
            temperature=1.0,
            top_k=0,
            top_p=1.0,
            repetition_penalty=1.0,
            max_new_tokens=min(self.max_tokens, body["max_tokens"]),
            return_dict_in_generate=True,
            output_scores=True,
            pad_token_id=self.eos[0],
        )
        tokens = result.sequences[0, inputs["input_ids"].shape[1] :]
        selected = torch.stack(
            [scores[0].float().log_softmax(-1)[token] for scores, token in zip(result.scores, tokens, strict=True)]
        )
        cells.append(Cell(body, tokens.cpu(), selected.cpu()))
        if tokens[-1].item() not in self.eos:
            raise InvalidCompletion("Incomplete code cell")
        text = self.processor.tokenizer.decode(tokens[:-1].tolist(), skip_special_tokens=False)
        try:
            obj = json.loads(text)
        except json.JSONDecodeError as exc:
            raise InvalidCompletion("Malformed JSON") from exc
        if (
            not isinstance(obj, dict)
            or set(obj) != {"code"}
            or not isinstance(obj["code"], str)
            or not obj["code"].strip()
        ):
            raise InvalidCompletion("Expected a single code string")
        return obj["code"]

    def __call__(self, body):
        return self.sample(body, [])

    def log_probs(self, cell):
        return self.completion_log_probs(cell.body, cell.tokens)

    def completion_log_probs(self, body, tokens):
        inputs = self._inputs(body)
        targets = tokens.to(self.device)
        # Teacher force exactly the sampled prefix; the final prediction scores EOS or the truncated token.
        inputs["input_ids"] = torch.cat((inputs["input_ids"], targets[None, :-1]), dim=1)
        for key in ("attention_mask", "token_type_ids", "mm_token_type_ids"):
            if key in inputs:
                inputs[key] = nn.functional.pad(inputs[key], (0, len(targets) - 1), value=int(key == "attention_mask"))
        logits = self.model(**inputs, use_cache=False).logits[0, -len(targets) :]
        return -nn.functional.cross_entropy(logits.float(), targets, reduction="none")
