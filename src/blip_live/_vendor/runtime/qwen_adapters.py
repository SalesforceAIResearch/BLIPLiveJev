from __future__ import annotations

import math

import torch

EMPTY_THINK_SUFFIX = "<think>\n\n</think>\n\n"

_SEQUENCE_SKIP_KEYS = frozenset({"pixel_values", "image_grid_thw"})

def empty_think_suffix_ids(tokenizer) -> list[int]:
    ids = tokenizer.encode(EMPTY_THINK_SUFFIX, add_special_tokens=False)
    if not ids:
        raise ValueError("tokenizer produced no ids for the empty-think suffix")
    return [int(token) for token in ids]

def remove_empty_think_generation_suffix(inputs: dict, tokenizer) -> dict:
    """Strip the native empty-think generation suffix from sequence tensors.

    Asserts that ``input_ids`` ends in exactly the tokenized
    ``EMPTY_THINK_SUFFIX``. Leaves ``pixel_values`` and ``image_grid_thw``
    unchanged. Slices every other tensor whose last dimension matches the
    input sequence length.
    """
    suffix = empty_think_suffix_ids(tokenizer)
    packed = dict(inputs)
    input_ids = packed.get("input_ids")
    if not torch.is_tensor(input_ids) or input_ids.ndim != 2:
        raise ValueError("remove_empty_think_generation_suffix requires 2D input_ids")
    seq = [int(token) for token in input_ids[0].tolist()]
    n_suffix = len(suffix)
    if len(seq) < n_suffix or seq[-n_suffix:] != suffix:
        raise ValueError(
            "expected empty-think generation suffix missing from input_ids; "
            "refusing to slice an arbitrary prefix"
        )
    keep = int(input_ids.shape[1]) - n_suffix
    seq_len = int(input_ids.shape[1])
    trimmed: dict = {}
    for key, value in packed.items():
        if key in _SEQUENCE_SKIP_KEYS or not torch.is_tensor(value):
            trimmed[key] = value
            continue
        if value.ndim >= 1 and int(value.shape[-1]) == seq_len:
            trimmed[key] = value[..., :keep]
        else:
            trimmed[key] = value
    return trimmed

def apply_adapter_scale(model, scale: float) -> int:
    """Set every active LoRA layer to ``scale * (alpha / r)``. Returns layer count."""
    if not math.isfinite(scale) or scale < 0:
        raise ValueError(f"adapter_scale must be finite and >= 0, got {scale!r}")
    from peft.tuners.lora.layer import LoraLayer

    n_scaled = 0
    for module in model.modules():
        if not isinstance(module, LoraLayer):
            continue
        names = [str(name) for name in getattr(module, "active_adapters", []) or []]
        if not names:
            names = [str(name) for name in getattr(module, "scaling", {})]
        for name in names:
            module.set_scale(name, scale)
            n_scaled += 1
    if n_scaled == 0:
        raise RuntimeError("checkpoint supplied but no LoRA layers were found to scale")
    return n_scaled
