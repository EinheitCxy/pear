"""On-policy PEAR GRPO for three-camera HEI ReBot Lift code cells."""

import base64
import json
from dataclasses import dataclass
from io import BytesIO

import torch
from PIL import Image
from torch import nn

from ..agents.protocol import parse_code


def _check_views(blocks):
    cameras = []
    for i, block in enumerate(blocks):
        if block["type"] == "image":
            label = blocks[i - 1] if i else {}
            cameras.append(label.get("text") if label.get("type") == "text" else None)
    if cameras[:3] != ["front", "left_wrist", "right_wrist"] or cameras[3:] not in ([], ["focus"]):
        raise ValueError("Expected front, left_wrist and right_wrist images in that order")


def messages_from_body(body):
    """Preserve all prompt text and camera ordering, replacing only the PNG data URLs."""
    system, user = body["messages"]
    _check_views(user["content"])
    blocks = []
    for block in user["content"]:
        if block["type"] == "image":
            prefix, data = block["image"].split(",", 1)
            if prefix != "data:image/png;base64":
                raise ValueError("Expected PNG camera data")
            with Image.open(BytesIO(base64.b64decode(data, validate=True)), formats=["PNG"]) as frame:
                block = dict(block, image=frame.convert("RGB"))
        blocks.append(block)
    return [system, dict(user, content=blocks)]


def prepare_sft_turn(processor, model_config, body, code):
    from pear.models.qwen3_5.mlx_trainer.sft_data import prepare_supervised_turn

    target = json.dumps({"code": code}, separators=(",", ":"), ensure_ascii=False)
    return prepare_supervised_turn(processor, model_config, messages_from_body(body), target)


def sensor_inputs(processor, body):
    """Use exactly the schema suffix, camera order and chat template served by Qwen MTP."""
    from ...so_arm.serve_qwen_mtp import prepare_request
    from ..agents.protocol import CODE_SCHEMA

    _, user = body["messages"]
    _check_views(user["content"])
    chat, images, _, _ = prepare_request(dict(body, response_schema=CODE_SCHEMA))
    prompt = processor.tokenizer.apply_chat_template(
        chat, tokenize=False, add_generation_prompt=True, enable_thinking=False, reasoning_effort="low"
    )
    return processor(text=[prompt], images=images, return_tensors="pt", add_special_tokens=False)


def generation_eos_ids(config):
    eos = config.eos_token_id
    return [eos] if isinstance(eos, int) else list(eos)


def encode_label(tokenizer, eos, budget, code):
    if not isinstance(code, str) or not code.strip():
        raise ValueError("Expected a nonempty code cell")
    text = json.dumps({"code": code}, separators=(",", ":"), ensure_ascii=False)
    ids = tokenizer.encode(text, add_special_tokens=False)
    if any(i in eos for i in ids):
        raise ValueError("SFT cell contains an internal EOS token")
    added = tokenizer.added_tokens_decoder
    if any(i in added and added[i].special for i in ids):
        raise ValueError("SFT cell contains a reserved control token")
    if len(ids) + 1 > budget:
        raise ValueError(
            f"SFT cell exceeds the generation budget of {budget} tokens including EOS (needs {len(ids) + 1})"
        )
    return torch.tensor([*ids, eos[0]], dtype=torch.long)


def label_tokens(policy, body, code):
    return encode_label(policy.processor.tokenizer, policy.eos, min(policy.max_tokens, body["max_tokens"]), code)


def force_prefix(inputs, targets):
    """The final prompt position predicts target zero. The final target is never an input."""
    inputs = dict(inputs)
    inputs["input_ids"] = torch.cat((inputs["input_ids"], targets[None, :-1]), dim=1)
    for key in ("attention_mask", "token_type_ids", "mm_token_type_ids"):
        if key in inputs:
            inputs[key] = nn.functional.pad(inputs[key], (0, len(targets) - 1), value=int(key == "attention_mask"))
    return inputs


def update_adapter(policy, optimizer, loss, count):
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite SFT loss")
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    norm = nn.utils.clip_grad_norm_(policy.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    return dict(loss=loss.item(), grad_norm=norm.item(), supervised_tokens=count)


def frozen_step(policy, optimizer, hidden, targets):
    """Train the same pre-projection adapter from frozen decoder states, one cell at a time."""
    if hidden.ndim != 2 or targets.ndim != 1 or len(hidden) != len(targets) or len(targets) == 0:
        raise ValueError("Expected matching nonempty hidden and target lengths")
    head = policy.model.get_output_embeddings()
    logits = head(hidden.detach().to(head.weight))
    loss = nn.functional.cross_entropy(logits.float(), targets.to(logits.device))
    return update_adapter(policy, optimizer, loss, len(targets))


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
        self.eos = generation_eos_ids(model.generation_config)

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
        batch = sensor_inputs(self.processor, body)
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
            code = parse_code(text)
        except ValueError as exc:
            raise InvalidCompletion(str(exc)) from exc
        if not code.strip():
            raise InvalidCompletion("Expected a single code string")
        return code

    def __call__(self, body):
        return self.sample(body, [])

    def log_probs(self, cell):
        return self.completion_log_probs(cell.body, cell.tokens)

    def completion_log_probs(self, body, tokens):
        inputs = self._inputs(body)
        targets = tokens.to(self.device)
        inputs = force_prefix(inputs, targets)
        logits = self.model(**inputs, use_cache=False, logits_to_keep=len(targets)).logits[0, -len(targets) :]
        return -nn.functional.cross_entropy(logits.float(), targets, reduction="none")
