from __future__ import annotations

import hashlib

import re

from collections.abc import Sequence

from dataclasses import dataclass

from blip_live._vendor.runtime.episode import SILENCE_TAG, FrameTurn, format_frame_time

MEMORY_MODES = ("none", "empty", "last-response")

MEMORY_INSTRUCTION = (
    'A "Prior response memory" field may be included with the question. It contains '
    "the latest response that is older than the recent frame window. Treat it as "
    "immutable past output. Do not repeat it unless the current frames provide "
    "materially new evidence."
)

MEMORY_INSTRUCTION_V2 = (
    'A "Prior response memory" field may be included with the question. It contains '
    "the latest answer you already delivered to the user, from before the recent "
    "frame window. Treat it as immutable past output that the user has already "
    "received and still knows.\n"
    "\n"
    "Never restate an answer you have already delivered, either in the same words "
    "or reworded. Repeating yourself is worse than saying nothing. The longer a "
    "video runs the more answers you have already given, so as time goes on "
    "staying silent becomes the more likely correct action, not less. Emit "
    "</Response> only when the current frames provide materially new evidence that "
    "your earlier answers do not already cover; if the only thing you could say is "
    "something the user has already been told, use </Silence> instead."
)

_MEMORY_INSTRUCTIONS = {
    "v1": MEMORY_INSTRUCTION,
    "v2": MEMORY_INSTRUCTION_V2,
}

_EMPTY_BLOCK = "Prior response memory:\n- none"

def memory_instruction_for_version(instruction_version: str = "v1") -> str:
    try:
        return _MEMORY_INSTRUCTIONS[instruction_version]
    except KeyError:
        raise ValueError(
            f"unknown memory instruction version: {instruction_version!r}"
        ) from None

@dataclass(frozen=True)
class MemoryRecord:
    frame_index: int
    time_seconds: float
    content: str

def normalize_memory_content(text: str) -> str:
    cleaned = (text or "").replace("</Response>", " ")
    return " ".join(cleaned.strip().split())

def format_memory_timestamp(time_seconds: float) -> str:
    """Same MM:SS formatter as v24 frame turns."""
    return format_frame_time(time_seconds)

def format_memory_block(
    record: MemoryRecord | Sequence[MemoryRecord] | None,
) -> str:
    if record is None:
        return _EMPTY_BLOCK
    records = [record] if isinstance(record, MemoryRecord) else list(record)
    if not records:
        return _EMPTY_BLOCK
    lines = [
        f"- At {format_memory_timestamp(row.time_seconds)}: {row.content}"
        for row in records
    ]
    return "Prior response memory:\n" + "\n".join(lines)

def system_prompt_for_mode(
    system_prompt: str,
    memory_mode: str,
    instruction_version: str = "v1",
    *,
    instruction_text: str | None = None,
) -> str:
    if memory_mode not in MEMORY_MODES:
        raise ValueError(f"unknown v24 memory mode: {memory_mode!r}")
    if memory_mode == "none":
        return system_prompt
    text = (
        instruction_text
        if instruction_text is not None
        else memory_instruction_for_version(instruction_version)
    )
    return f"{system_prompt}\n\n{text}"

def question_for_mode(
    question: str,
    memory_mode: str,
    record: MemoryRecord | Sequence[MemoryRecord] | None,
) -> str:
    if memory_mode == "none":
        return question
    if memory_mode not in MEMORY_MODES:
        raise ValueError(f"unknown v24 memory mode: {memory_mode!r}")
    block = format_memory_block(None if memory_mode == "empty" else record)
    return f"{question}\n\n{block}"
