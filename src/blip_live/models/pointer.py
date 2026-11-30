"""Candidate-conditioned streaming controller.

Pointer readout adapted from JevAny (Apache-2.0, SimpleJev/JevAny commit
b273aea682e5b748a2605808e52ccafb7a378924).
"""

from __future__ import annotations

import torch

from .controller import language_backbone

ACTIONS = ("Silence", "Hold", "Response")
DESCRIPTIONS = {"Response": "There is sufficient new visual evidence to answer the user's request now.", "Silence": "There is no relevant visual evidence that warrants a response now.", "Hold": "Relevant evidence is present, but no new response should be made because it would repeat an ongoing or previous response."}


def decision_messages(row: dict, images: list) -> list[dict]:
    """Build system, memory, timestamp, and causal assistant-history messages."""
    from blip_live._vendor.runtime.config import SYSTEM_PROMPT
    from blip_live._vendor.runtime.v24_memory import (
        MemoryRecord, question_for_mode, system_prompt_for_mode,
    )

    memory = MemoryRecord(**row["memory"]) if row.get("memory") else None
    messages = [
        {"role": "system", "content": [{"type": "text", "text": system_prompt_for_mode(
            SYSTEM_PROMPT, "last-response", "v2")}]},
        {"role": "user", "content": [{"type": "text", "text": question_for_mode(
            row["question"], "last-response", memory)}]},
    ]
    turns = row["turns"]
    if len(turns) != len(images) or not turns:
        raise ValueError("turn/image alignment failed")
    for index, (turn, image) in enumerate(zip(turns, images, strict=True)):
        content = [
            {"type": "text", "text": f'{turn["ts"]} '},
            {"type": "image", "image": image},
        ]
        if index == len(turns) - 1:
            if row.get("subtitle"):
                content.append({"type": "text", "text": row["subtitle"] + "\n"})
            content.append({"type": "text", "text": option_text()})
        messages.append({"role": "user", "content": content})
        if index < len(turns) - 1:
            messages.append({"role": "assistant", "content": [
                {"type": "text", "text": turn["emit"]},
            ]})
    return messages


def option_text() -> str:
    lines = ["\nSelect the streaming action for the current frame:"]
    for action in ACTIONS:
        lines.append(f"[Option {action}] {DESCRIPTIONS[action]} [/Option {action}]")
    lines.append("[Decision]")
    return "\n".join(lines)


def _render_with_expanded_images(runtime, messages: list[dict], vision: list) -> str:
    rendered = runtime.processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    parts = rendered.split(runtime.processor.image_token)
    if len(parts) - 1 != len(vision):
        raise ValueError("image placeholder count differs from causal frames")
    return "".join(
        [parts[0], *(fragment for frame, tail in zip(vision, parts[1:], strict=True)
                     for fragment in (runtime.processor.image_token * frame.num_tokens, tail))]
    )


def decision_inputs(runtime, messages: list[dict], vision: list, *,
                    device=None) -> tuple[dict, list[int], int]:
    from blip_live._vendor.runtime.qwen_adapters import remove_empty_think_generation_suffix

    rendered = _render_with_expanded_images(runtime, messages, vision)
    encoded = runtime.tokenizer(
        rendered, add_special_tokens=False, return_offsets_mapping=True, return_tensors="pt",
    )
    offsets = encoded["offset_mapping"][0].tolist()
    candidate_positions = []
    for action in ACTIONS:
        needle = f"[/Option {action}]"
        end = rendered.rfind(needle) + len(needle)
        if end < len(needle):
            raise ValueError(f"missing {needle}")
        candidate_positions.append(max(i for i, (start, stop) in enumerate(offsets) if start < end <= stop))
    marker = "[Decision]"
    end = rendered.rfind(marker) + len(marker)
    if end < len(marker):
        raise ValueError("missing decision marker")
    decision_position = max(i for i, (start, stop) in enumerate(offsets) if start < end <= stop)
    single_pass = getattr(runtime, 'single_pass_inputs', False)
    assembled = (runtime.inputs_from_tokens(encoded, vision) if single_pass
                 else runtime.assemble_turn(messages, vision))
    inputs = remove_empty_think_generation_suffix(assembled, runtime.tokenizer)
    if inputs["input_ids"].shape[1] > 0 and not torch.equal(
        inputs["input_ids"][0, :min(decision_position + 1, inputs["input_ids"].shape[1])],
        encoded["input_ids"][0, :min(decision_position + 1, inputs["input_ids"].shape[1])],
    ):
        raise ValueError("offset tokenizer disagrees with model processor")
    if decision_position >= inputs["input_ids"].shape[1]:
        raise ValueError("decision marker was removed with generation suffix")
    if any(pos >= decision_position for pos in candidate_positions):
        raise ValueError("candidate is not causal to decision marker")
    alignment = getattr(runtime, 'input_alignment', 1)
    padding = (-inputs['input_ids'].shape[1]) % alignment
    if padding:
        from torch.nn.functional import pad
        inputs = dict(inputs)
        for key, value in (('input_ids', runtime.tokenizer.pad_token_id),
                           ('attention_mask', 0), ('mm_token_type_ids', 0)):
            inputs[key] = pad(inputs[key], (0, padding), value=value)
    target = runtime.device if device is None else device
    return ({key: value.to(target) if hasattr(value, "to") else value
             for key, value in inputs.items()}, candidate_positions, decision_position)


class PointerHead(torch.nn.Module):
    """JevAny's q/k pointer readout, without modifying its head semantics."""

    def __init__(self, hidden_size: int, pointer_width: int = 256):
        super().__init__()
        self.q = torch.nn.Linear(hidden_size, pointer_width)
        self.k = torch.nn.Linear(hidden_size, pointer_width)
        self.scale = pointer_width ** -0.5

    def forward(self, decision: torch.Tensor, options: torch.Tensor) -> torch.Tensor:
        return self.k(options).matmul(self.q(decision)) * self.scale


def controller_logits(runtime, head: PointerHead, inputs: dict, vision: list,
                      options: list[int], decision: int, *, train_decoder: bool) -> torch.Tensor:
    backbone = language_backbone(runtime.model)
    with torch.set_grad_enabled(train_decoder):
        with runtime._cached_image_features(vision):
            hidden = backbone(**inputs, use_cache=False, return_dict=True).last_hidden_state
    return head(hidden[0, decision].float(), hidden[0, options].float())
