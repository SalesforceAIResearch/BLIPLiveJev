from __future__ import annotations

import hashlib
import math
from blip_live.data.schema import validate_episode as validate_spec

EXPLICIT_TASKS = (
    'Object Recognition', 'Attribute Perception', 'Text-Rich Understanding',
    'Object Localization', 'Object State Change Recognition',
    'Ego Object Localization', 'Ego Object State Change Recognition', 'Action Recognition',
)


def priority(value):
    return hashlib.sha256(('estp-it-split-42:' + value).encode()).hexdigest()



def video_splits(videos):
    ordered = sorted(videos, key=priority)
    held = round(len(ordered) * .1)
    return dict(train=ordered[:-2 * held], dev=ordered[-2 * held:-held], test=ordered[-held:])



def estp_spec(video, clip, index, qa, path, *, training=True, frame_count=None, benchmark=False):
    """Preserve native windows; train only on complete, reachable SQ targets.

    Frames remain 1 FPS, starting at the first physical 2-FPS frame at or
    after the annotated clip start. No window is widened or gold-dependent
    sampling phase selected. Missing/invalid annotations are never negatives.
    """
    start = float(qa.get('clip_start_time', qa.get('start_time', float('nan'))))
    end = float(qa.get('clip_end_time', qa.get('end_time', float('nan'))))
    question = qa.get('question')
    users = [t for t in qa.get('conversation', []) if t.get('role') == 'user']
    if not question:
        if training or len(users) != 1:
            raise ValueError('not_single_question')
        question = users[0].get('content')
    if not question or not math.isfinite(start) or not math.isfinite(end) or not 0 <= start < end:
        raise ValueError('missing_or_invalid_clip_bounds')
    query = float(qa.get('question_time', qa.get('query_time', start)))
    if query > start or (training and users):
        raise ValueError('dynamic_question_requires_separate_protocol')
    first = math.ceil(start * 2 - 1e-7)
    stop = math.ceil(end * 2 - 1e-7)
    indices = list(range(first, stop, 2))
    if benchmark and frame_count is not None:
        indices = [i for i in indices if i < frame_count]
    if not indices or (frame_count is not None and indices[-1] >= frame_count):
        raise ValueError('clip_outside_media')
    times = [i / 2 - start for i in indices]
    gold = []
    for turn in qa.get('conversation', []):
        if turn.get('role') != 'assistant':
            continue
        left, right = float(turn['start_time']), float(turn['end_time'])
        valid = left <= right if benchmark else start <= left < right <= end
        if not math.isfinite(left) or not math.isfinite(right) or not valid:
            raise ValueError('invalid_or_unbounded_answer_window')
        content = str(turn.get('content', '')).strip()
        if not content:
            raise ValueError('empty_gold_answer')
        if training:
            k = max(0, math.ceil(left - first / 2 - 1e-7))
            if k >= len(indices) or first / 2 + k > right + 1e-7:
                raise ValueError('answer_window_unreachable_at_1fps')
        gold.append(dict(content=content, reply_timespan=[left - start, right - start],
                         related_timespan=[left - start, right - start]))
    if not gold:
        raise ValueError('missing_gold_answers')
    result = dict(span_id=f'estp-{ "it" if training else "eval"}:{video}/{clip}/{index}',
                  native_question_id=f'{video}/{clip}/{index}', domain='ego',
                  data_source='estp_it' if training else 'estp_bench', video_id=video,
                  video_path=str(path), question=question, decode_start=0,
                  rollout_start=0, rollout_stop=len(indices), rollout_frames=len(indices),
                  prefix_turns=[], initial_memory=None, source_indices=indices, timestamps=times,
                  gold_answers=gold, gold_points=[dict(time_seconds=g['reply_timespan'][0],
                  content=g['content']) for g in gold], source_fps=2, clip_start_time=start,
                  clip_end_time=end, clip_id=clip, qa_index=index,
                  task_type=str(qa.get('Task Type', '')).strip())
    if not benchmark:
        validate_spec(result)
    return result

