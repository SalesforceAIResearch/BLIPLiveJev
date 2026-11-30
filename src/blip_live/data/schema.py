"""Validation at dataset boundaries; malformed annotations never become negatives."""
from __future__ import annotations

import math

ACTIONS = ('Silence', 'Hold', 'Response')
SOURCES = ('blip_live_780k', 'estp_it')


def validate_decision(row, *, training=False):
    for key in ('episode_id', 'video_id', 'video_path', 'question', 'frame_index', 'turns'):
        if key not in row:
            raise ValueError(f'Missing decision field: {key}')
    turns = row['turns']
    if not turns or len(turns) > 32:
        raise ValueError('Expected 1–32 causal frame turns')
    indices = [t['frame_index'] for t in turns]
    if indices[-1] != row['frame_index'] or any(b <= a for a, b in zip(indices, indices[1:])):
        raise ValueError('Invalid causal frame ordering')
    if any(not t.get('emit') for t in turns[:-1]):
        raise ValueError('Missing prior action history')
    # Old SFT exports include the current target in the last turn. It is never
    # rendered by decision_messages; remove it at the boundary as extra defense.
    row = {**row, 'turns': [dict(t) for t in turns]}
    row['turns'][-1].update(emit='', state='Silence')
    if training:
        if row.get('split') != 'train':
            raise ValueError('Non-training example in training manifest')
        label = row.get('label', row.get('gold_action'))
        row['label'] = 'Hold' if label == 'Standby' else label
        if row['label'] not in ACTIONS:
            raise ValueError(f'Unknown action label: {label}')
        if row.get('source', 'blip_live_780k') != 'blip_live_780k':
            raise ValueError('SFT accepts blip-live-780k only')
        row['source'] = 'blip_live_780k'
    return row


def validate_episode(spec, *, training=False):
    n = spec['rollout_stop']
    if (spec['rollout_start'] != 0 or spec['decode_start'] != 0 or
            spec['prefix_turns'] or spec['initial_memory'] or n <= 0):
        raise ValueError('Expected a complete episode with empty initialization')
    if spec['rollout_frames'] != n or len(spec['source_indices']) != n or len(spec['timestamps']) != n:
        raise ValueError('Frame map length mismatch')
    if any(not math.isfinite(t) or t < 0 for t in spec['timestamps']):
        raise ValueError('Invalid timestamps')
    if any(b <= a for a, b in zip(spec['timestamps'], spec['timestamps'][1:])):
        raise ValueError('Timestamps must increase strictly')
    if any(int(i) != i or i < 0 for i in spec['source_indices']):
        raise ValueError('Invalid physical frame indices')
    if any(b <= a for a, b in zip(spec['source_indices'], spec['source_indices'][1:])):
        raise ValueError('Physical frame indices must increase strictly')
    for answer in spec['gold_answers']:
        left, right = answer['reply_timespan']
        if not all(math.isfinite(v) for v in (left, right)) or left > right or (training and (left < 0 or left == right)):
            raise ValueError('Invalid native reply window')
        if not answer['content'].strip():
            raise ValueError('Empty gold answer')
    if training:
        if spec.get('split') != 'train' or spec.get('data_source') not in SOURCES:
            raise ValueError('RL accepts training blip-live-780k and ESTP-IT only')
    return spec


def episode(*, identifier, video_id, path, question, indices, times, gold, source, split):
    return validate_episode(dict(span_id=identifier, video_id=video_id, video_path=str(path),
        question=question, source_indices=list(indices), timestamps=list(times),
        gold_answers=gold, data_source=source, split=split, decode_start=0,
        rollout_start=0, rollout_stop=len(times), rollout_frames=len(times),
        prefix_turns=[], initial_memory=None))
