from __future__ import annotations

from dataclasses import dataclass
from typing import Any

@dataclass(frozen=True)
class SupervisedTurn:
    """The exact model input of one turn and the boundary of the tokens it supervises."""

    input_ids: list[int]
    prompt_length: int
    model_inputs: dict[str, Any]

    @property
    def supervised_token_count(self) -> int:
        return len(self.input_ids) - self.prompt_length


def render_sft_parts(
    processor: Any, model_config: Any, messages: list[dict[str, Any]], action_text: str
) -> tuple[str, str]:
    """The exact prompt and completion strings of one supervised turn."""
    from mlx_vlm.prompt_utils import apply_chat_template

    images = message_images(messages)
    prompt = apply_chat_template(
        processor,
        model_config,
        messages,
        num_images=len(images),
        enable_thinking=True,
        preserve_thinking=True,
    )
    if not isinstance(prompt, str):
        raise TypeError("the Qwen chat template must produce a text prompt")
    completion = "\n</think>\n\n" + action_text + "<|im_end|>\n"
    return prompt, completion


def prepare_supervised_turn(
    processor: Any, model_config: Any, messages: list[dict[str, Any]], action_text: str
) -> SupervisedTurn:
    """Tokenizes the exact prompt and completion and prepares the complete sequence with its images once."""
    import mlx.core as mx
    from mlx_vlm.utils import prepare_inputs

    images = message_images(messages)
    prompt, completion = render_sft_parts(processor, model_config, messages, action_text)
    tokenize = lambda text: processor.tokenizer.encode(text, add_special_tokens=False)  # noqa: E731
    # prepare_inputs expands the prompt's image markers; the completion has no images and is appended as its own
    # tokens, exactly as sampling recorded the prompt boundary. Re-tokenizing the concatenated text would merge the
    # newline the template puts at that boundary.
    inputs = dict(
        prepare_inputs(
            processor,
            images=images or None,
            prompts=prompt,
            add_special_tokens=False,
            padding=False,
        )
    )
    ids = inputs.pop("input_ids")
    if not isinstance(ids, mx.array):
        ids = mx.array(ids)
    if ids.ndim != 2 or ids.shape[0] != 1:
        raise ValueError("prepare_inputs must return exactly one sequence")
    prompt_ids = ids[0].tolist()
    completion_ids = tokenize(completion)
    if not images and prompt_ids != tokenize(prompt):
        raise ValueError("the prepared prompt differs from the tokenized prompt")
    return SupervisedTurn(prompt_ids + completion_ids, len(prompt_ids), inputs)


def message_images(messages: list[dict[str, Any]]) -> list[Any]:
    """Every image a conversation's user turns carry, in order."""
    images = []
    for message in messages:
        content = message.get("content")
        if isinstance(content, list):
            images.extend(block["image"] for block in content if block.get("type") == "image")

    return images
