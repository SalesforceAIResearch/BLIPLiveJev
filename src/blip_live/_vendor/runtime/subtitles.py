from __future__ import annotations

import hashlib

from collections.abc import Sequence

def bin_subtitles(
    extra_turns: Sequence[dict] | None,
    frame_times: Sequence[float],
) -> list[list[str]]:
    """Assign each subtitle turn to the decision step that first sees it.

    Step ``i`` receives every turn in ``(frame_times[i - 1], frame_times[i]]``,
    with step 0 covering everything up to and including its own timestamp. This
    is the causal analogue of VideoChat3's fixed one-second rounds; binning off
    measured frame times rather than integer seconds keeps the mapping exact
    when TV is decoded with ``--source-fps 0``.

    Turns after the final frame have no step left to carry them and are
    dropped, matching VideoChat3, which only renders rounds it processes.
    """
    bins: list[list[str]] = [[] for _ in frame_times]
    if not extra_turns or not frame_times:
        return bins
    ordered = sorted(
        (
            (float(turn.get("time", 0.0)), str(turn["content"]).strip())
            for turn in extra_turns
            if turn.get("content")
        ),
        key=lambda item: item[0],
    )
    step = 0
    for time_seconds, content in ordered:
        while step < len(frame_times) and time_seconds > float(frame_times[step]):
            step += 1
        if step >= len(frame_times):
            break
        bins[step].append(content)
    return bins

def format_subtitle_lines(lines: Sequence[str]) -> str:
    """Render one step's subtitles verbatim, one per line, or empty for none."""
    return "\n".join(lines)
