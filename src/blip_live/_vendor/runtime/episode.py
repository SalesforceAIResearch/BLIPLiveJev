from __future__ import annotations

import random

from dataclasses import dataclass

from typing import TypedDict

SILENCE_TAG = "</Silence>"

STANDBY_TAG = "</Standby>"

RESPONSE_TAG = "</Response>"

STATE_TAGS = {
    "Silence": SILENCE_TAG,
    "Standby": STANDBY_TAG,
    "Response": RESPONSE_TAG,
}

STANDBY_POLICY_LEAD = "lead"

STANDBY_POLICY_EVENT_INTERIOR = "event_interior"

STANDBY_POLICIES = frozenset({STANDBY_POLICY_LEAD, STANDBY_POLICY_EVENT_INTERIOR})

SILENCE_SAMPLING_UNIFORM = "uniform"

SILENCE_SAMPLING_BOUNDARY = "boundary"

SILENCE_SAMPLINGS = frozenset({SILENCE_SAMPLING_UNIFORM, SILENCE_SAMPLING_BOUNDARY})

class FrameTurn(TypedDict):
    role: str
    ts: str
    emit: str
    learn: bool
    state: str
    kind: str
    frame_index: int

class Event:
    start: int
    end: int
    content: str

class PaintedStates:
    states: list[str]
    kinds: list[str]
    events: list[Event]
    kept_events: list[Event]
    events_by_start: dict[int, Event]

class ChunkedEpisode:
    start: int
    end: int
    turns: list[FrameTurn]
    supplemental: bool = False
    target_transition: int | None = None

def format_frame_time(frame_index: int, frame_fps: float = 1.0) -> str:
    seconds = max(0, int(frame_index / float(frame_fps or 1.0)))
    return f"{seconds // 60:02d}:{seconds % 60:02d}"

def state_runs(states: list[str]) -> list[tuple[int, int, str]]:
    """Return maximal ``(start, inclusive_end, state)`` runs."""
    if not states:
        return []
    runs: list[tuple[int, int, str]] = []
    start = 0
    for index in range(1, len(states) + 1):
        if index == len(states) or states[index] != states[start]:
            runs.append((start, index - 1, states[start]))
            start = index
    return runs

def paint_v24_states(
    per_frame_emits: list[str],
    *,
    frame_fps: float = 1.0,
    silent_marker: str = "silent",
    standby_lead_seconds: float = 4.0,
    drop_first_fire_at_zero: bool = True,
    standby_override_hold: bool = True,
    standby_policy: str = STANDBY_POLICY_LEAD,
) -> PaintedStates:
    """Paint the implemented v24 state machine.

    Consecutive identical captions are one event. Under the ``lead`` policy the
    standby override paints from ``onset - lead`` regardless of what precedes
    it, while never overwriting a prior Response onset.

    Under the ``event_interior`` policy no pre-onset lead is painted at all.
    Standby instead covers the frames after the onset on which the annotation
    still carries the same caption, which is the only span the raw data supports
    and the one the system prompt describes. See
    ``agent_notes/docs/experiments/exp_v27.md`` §2: under ``lead``, 97.4% of
    Standby frames carry no annotation and 13.9% of captioned frames are taught
    as Silence, so the target is a function of time-to-next-answer rather than
    of pixels.
    """
    if standby_policy not in STANDBY_POLICIES:
        raise ValueError(
            f"unknown standby_policy {standby_policy!r}; expected one of {sorted(STANDBY_POLICIES)}"
        )
    frame_count = len(per_frame_emits)
    lead = max(1, round(standby_lead_seconds * float(frame_fps or 1.0)))

    events: list[Event] = []
    index = 0
    while index < frame_count:
        emit = per_frame_emits[index]
        if emit == silent_marker:
            index += 1
            continue
        start = index
        while index + 1 < frame_count and per_frame_emits[index + 1] == emit:
            index += 1
        events.append(Event(start=start, end=index, content=emit))
        index += 1

    kept = [event for event in events if not (drop_first_fire_at_zero and event.start == 0)]
    states = ["Silence"] * frame_count
    standby_starts = [False] * frame_count
    events_by_start: dict[int, Event] = {}

    for event_index, event in enumerate(kept):
        painted_first: int | None = None
        if standby_policy == STANDBY_POLICY_LEAD:
            if standby_override_hold:
                standby_start = max(0, event.start - lead)
            else:
                previous_end = kept[event_index - 1].end if event_index else -1
                standby_start = max(previous_end + 1, event.start - lead)
                standby_start = max(0, min(standby_start, event.start))
            span = range(standby_start, event.start)
        else:
            span = range(event.start + 1, event.end + 1)

        for frame_index in span:
            if states[frame_index] == "Response":
                continue
            states[frame_index] = "Standby"
            if painted_first is None:
                painted_first = frame_index
        if painted_first is not None:
            standby_starts[painted_first] = True
        states[event.start] = "Response"
        events_by_start[event.start] = event

    kinds = ["continuation"] * frame_count
    for frame_index, state in enumerate(states):
        if state == "Response":
            kinds[frame_index] = "transition"
        elif state == "Standby":
            if standby_starts[frame_index]:
                kinds[frame_index] = "transition"
        elif frame_index and states[frame_index - 1] == "Response":
            kinds[frame_index] = "transition"

    return PaintedStates(states, kinds, events, kept, events_by_start)

def _choose_continuation_frames(
    candidates: list[int],
    keep: int,
    *,
    rng: random.Random,
    tail_keep: int,
) -> list[int]:
    """Pick ``keep`` frames of a continuation run to supervise.

    ``tail_keep`` reserves that many frames closest to the end of the run and
    samples the remainder uniformly from earlier candidates. The quota is
    unchanged, so only negative placement moves.
    """
    if keep <= 0 or not candidates:
        return []
    if keep >= len(candidates):
        return candidates
    tail_keep = min(max(0, int(tail_keep)), keep)
    tail = candidates[-tail_keep:] if tail_keep else []
    pool = candidates[:-tail_keep] if tail_keep else candidates
    uniform_keep = keep - len(tail)
    uniform = rng.sample(pool, uniform_keep) if uniform_keep else []
    return sorted([*uniform, *tail])

def _build_episode_from_painted(
    painted: PaintedStates,
    *,
    start: int,
    end: int,
    rng: random.Random,
    frame_fps: float,
    zero_fire_silence_quota: int,
    keep_first_of_run: bool,
    continuation_keep_silence: int,
    continuation_keep_standby: int,
    silence_sampling: str = SILENCE_SAMPLING_UNIFORM,
    silence_boundary_frames: int = -1,
    ts_origin: int = 0,
) -> list[FrameTurn]:
    if start < 0 or end > len(painted.states) or start >= end:
        return []
    if silence_sampling not in SILENCE_SAMPLINGS:
        raise ValueError(
            f"unknown silence_sampling {silence_sampling!r}; expected one of {sorted(SILENCE_SAMPLINGS)}"
        )

    states = painted.states[start:end]
    frame_count = len(states)
    supervised = [False] * frame_count
    if "Response" not in states:
        quota = max(0, int(zero_fire_silence_quota))
        chosen = (
            rng.sample(range(frame_count), quota) if frame_count > quota else range(frame_count)
        )
        for frame_index in chosen:
            supervised[frame_index] = True
    else:
        for run_start, run_end, state in state_runs(states):
            if state == "Response":
                for frame_index in range(run_start, run_end + 1):
                    supervised[frame_index] = True
                continue
            keep = continuation_keep_silence if state == "Silence" else continuation_keep_standby
            rest_start = run_start
            if keep_first_of_run:
                supervised[run_start] = True
                rest_start += 1
            candidates = list(range(rest_start, run_end + 1))
            keep = max(0, int(keep))
            # A run that ends the episode is not followed by an onset, so its
            # tail frames are ordinary negatives; only bias runs that lead
            # somewhere.
            use_boundary = (
                state == "Silence"
                and silence_sampling == SILENCE_SAMPLING_BOUNDARY
                and run_end + 1 < frame_count
            )
            tail_keep = (
                keep
                if use_boundary and silence_boundary_frames < 0
                else max(0, int(silence_boundary_frames))
                if use_boundary
                else 0
            )
            chosen = _choose_continuation_frames(
                candidates, keep, rng=rng, tail_keep=tail_keep
            )
            for frame_index in chosen:
                supervised[frame_index] = True

    origin = int(ts_origin)
    episode: list[FrameTurn] = []
    for local_index, state in enumerate(states):
        absolute_index = start + local_index
        source_index = origin + absolute_index
        emit = STATE_TAGS[state]
        if state == "Response":
            emit = f"{RESPONSE_TAG} {painted.events_by_start[absolute_index].content}"
        episode.append(
            {
                "role": "frame",
                "ts": format_frame_time(source_index, frame_fps),
                "emit": emit,
                "learn": supervised[local_index],
                "state": state,
                "kind": painted.kinds[absolute_index],
                "frame_index": source_index,
            }
        )
    return episode

def _protected_span(painted: PaintedStates, event: Event, window_start: int) -> tuple[int, int]:
    """The ``[first, last]`` frames of ``event`` that must stay in one chunk.

    Under the lead policy that is the Standby run-up plus the onset; under the
    event-interior policy it is the onset plus the frames still carrying its
    caption. Splitting either orphans Standby frames from their Response.
    """
    first = event.start
    while first > window_start and painted.states[first - 1] == "Standby":
        first -= 1
    last = event.start
    while last + 1 <= event.end and painted.states[last + 1] == "Standby":
        last += 1
    return first, last

def chunk_v25_ranges(painted: PaintedStates, max_frames: int = 32) -> list[tuple[int, int]]:
    """Cut consecutive windows without splitting an event's Standby span."""
    frame_count = len(painted.states)
    width = max(1, int(max_frames))
    ranges: list[tuple[int, int]] = []
    start = 0
    while start < frame_count:
        end = min(start + width, frame_count)
        if end < frame_count:
            for event in painted.kept_events:
                span_start, span_end = _protected_span(painted, event, start)
                if span_end < end:
                    continue
                if span_start < end <= span_end:
                    # A span wider than the window cannot be protected; keep the
                    # full-width cut rather than emitting an empty chunk.
                    if span_start > start:
                        end = span_start
                    break
                if span_start >= end:
                    break
        if end <= start:
            raise RuntimeError(
                f"could not place v25 chunk boundary after frame {start} "
                f"with max_frames={width}"
            )
        ranges.append((start, end))
        start = end
    return ranges

def v25_chunks_from_painted(
    painted: PaintedStates,
    *,
    seed: int,
    frame_fps: float = 1.0,
    zero_fire_silence_quota: int = 2,
    keep_first_of_run: bool = True,
    continuation_keep_silence: int = 2,
    continuation_keep_standby: int = 2,
    silence_sampling: str = SILENCE_SAMPLING_UNIFORM,
    silence_boundary_frames: int = -1,
    max_frames: int = 32,
    ts_origin: int = 0,
    keep_response_free_chunks: bool = False,
    post_response_negative_min: int = 0,
    post_response_negative_max: int = 0,
) -> list[ChunkedEpisode]:
    """Chunk an already-painted video with the v25 response-bearing policy."""
    ranges = chunk_v25_ranges(painted, max_frames=max_frames)
    if not painted.kept_events:
        ranges = ranges[:1]
    elif not keep_response_free_chunks:
        ranges = [
            (start, end)
            for start, end in ranges
            if "Response" in painted.states[start:end]
        ]

    episodes: list[ChunkedEpisode] = []
    build_kwargs = dict(
        painted=painted,
        frame_fps=frame_fps,
        zero_fire_silence_quota=zero_fire_silence_quota,
        keep_first_of_run=keep_first_of_run,
        continuation_keep_silence=continuation_keep_silence,
        continuation_keep_standby=continuation_keep_standby,
        silence_sampling=silence_sampling,
        silence_boundary_frames=silence_boundary_frames,
        ts_origin=ts_origin,
    )
    for chunk_index, (start, end) in enumerate(ranges):
        chunk_seed = (int(seed) + chunk_index * 0x85EBCA6B) & 0xFFFFFFFF
        turns = _build_episode_from_painted(
            start=start,
            end=end,
            rng=random.Random(chunk_seed),
            **build_kwargs,
        )
        episodes.append(ChunkedEpisode(start=start, end=end, turns=turns))

    neg_max = max(0, int(post_response_negative_max))
    neg_min = max(0, int(post_response_negative_min))
    if neg_max and painted.kept_events:
        rng = random.Random((int(seed) ^ 0xC2B2AE35) & 0xFFFFFFFF)
        n_states = len(painted.states)
        for event_index, event in enumerate(painted.kept_events):
            window = rng.randint(neg_min, neg_max) if neg_max >= neg_min else neg_max
            start = event.start + 1
            end = min(n_states, start + window)
            if end <= start:
                continue
            if "Silence" not in painted.states[start:end]:
                continue
            chunk_seed = (int(seed) + (event_index + 1) * 0x27D4EB2F) & 0xFFFFFFFF
            turns = _build_episode_from_painted(
                start=start,
                end=end,
                rng=random.Random(chunk_seed),
                **build_kwargs,
            )
            origin = int(ts_origin)
            for turn in turns:
                painted_index = int(turn["frame_index"]) - origin
                if turn["state"] == "Silence" and start <= painted_index < end:
                    turn["learn"] = True
            episodes.append(ChunkedEpisode(start=start, end=end, turns=turns))
    return episodes

def flatten_stream_conversation(
    conversation: list[dict],
    *,
    frame_stride: int = 1,
    silent_marker: str = "silent",
) -> list[str]:
    """Flatten stream/assistant blocks to source-aligned per-frame emits."""
    if frame_stride < 1:
        raise ValueError("frame_stride must be at least one")
    emits: list[str] = []
    index = 0
    while index < len(conversation):
        message = conversation[index]
        if message.get("role") != "stream":
            index += 1
            continue
        block_frames = int(message.get("num_frames", 0))
        if block_frames <= 0:
            index += 1
            continue
        kept = [
            frame_index
            for frame_index in range(block_frames)
            if (block_frames - 1 - frame_index) % frame_stride == 0
        ]
        following = conversation[index + 1] if index + 1 < len(conversation) else {}
        fires = following.get("role") == "assistant" and following.get("learn", False)
        emits.extend([silent_marker] * max(0, len(kept) - 1))
        emits.append(following["content"] if fires else silent_marker)
        index += 2 if fires else 1
    return emits
