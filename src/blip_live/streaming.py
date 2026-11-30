"""Causal observations shared by collection, replay, and evaluation."""
from __future__ import annotations

from blip_live._vendor.runtime.v24_memory import normalize_memory_content

TAGS = {'Silence': '</Silence>', 'Hold': '</Standby>', 'Response': '</Response>'}


def observation(spec, history, frame):
    if not 0 <= frame < spec['rollout_frames']:
        raise IndexError(frame)
    if len(history) != frame or [t['frame_index'] for t in history] != list(range(frame)):
        raise ValueError('History has gaps or is out of order')
    start = max(0, frame - 31)
    times = spec['timestamps']
    turns = [dict(t) for t in history[start:frame]]
    turns.append(dict(frame_index=frame, emit='', state='Silence'))
    for turn in turns:
        seconds = int(times[turn['frame_index']])
        turn['ts'] = f'{seconds//60:02d}:{seconds%60:02d}'
    old = [t for t in history[:start] if t['emit'].startswith('</Response>')]
    memory = None
    if old:
        last = old[-1]
        memory = dict(frame_index=last['frame_index'], time_seconds=times[last['frame_index']],
                      content=last.get('memory_content', last['emit'][len('</Response>'):].strip()))
    return dict(episode_id=spec['span_id'], video_id=spec['video_id'], video_path=spec['video_path'],
                question=spec['question'], frame_index=frame, turns=turns, memory=memory,
                _source_indices=spec['source_indices'],
                subtitle=spec.get('subtitles', [''] * spec['rollout_frames'])[frame])


def physical_row(row):
    if '_source_indices' not in row:
        return row
    return {**row, 'turns': [{**t, 'frame_index': row['_source_indices'][t['frame_index']]}
                           for t in row['turns']]}


def record_action(frame, action, answer=''):
    if action == 'Response' and not answer.strip():
        raise ValueError('A Response requires a nonempty generated answer')
    return dict(frame_index=frame, state=action,
                emit=TAGS[action] + (' ' + answer if action == 'Response' else ''),
                memory_content=normalize_memory_content(answer))
