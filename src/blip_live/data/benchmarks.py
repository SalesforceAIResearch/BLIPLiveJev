"""Native WEB/EGO/TV/VAD and explicit ESTP-Bench preparation."""
from __future__ import annotations

import math
from pathlib import Path

from blip_live._vendor.runtime.subtitles import bin_subtitles, format_subtitle_lines
from blip_live.io import read_json
from .schema import episode
from .video import video_metadata


def web_episodes(annotations, video_root, suite, *, subtitles=True):
    if suite not in ('web', 'ego', 'tv', 'vad'):
        raise ValueError(suite)
    videos = {}
    for path in sorted(Path(video_root).rglob('*.mp4')):
        videos[str(path.relative_to(video_root).with_suffix(''))] = path
        videos.setdefault(path.stem, path)
    for item in read_json(annotations):
        qid = str(item['question_id'])
        key = str(Path(qid).with_suffix(''))
        path = videos.get(key) or videos.get(Path(key).name)
        if path is None:
            raise FileNotFoundError(f'{suite}: no media for {qid}')
        users = [t for t in item.get('conversation', []) if t.get('role') == 'user' and t.get('content')]
        if not users:
            raise ValueError(f'Missing question: {qid}')
        count, fps = video_metadata(path)
        # Match the native WEB/EGO evaluator's pinned media rates and
        # end-aligned sampling, including fractional response timestamps.
        source_fps = {'web': 2, 'ego': 6}.get(suite, fps)
        if suite in ('web', 'ego') and abs(fps - source_fps) > .01:
            raise ValueError(f'{suite}: expected native {source_fps}-FPS evaluation media, got {fps}')
        stride = max(1, round(source_fps))
        first = (count - 1) % stride if suite in ('web', 'ego') else 0
        indices = list(range(first, count, stride))
        times = [i / source_fps for i in indices]
        spec = episode(identifier=qid, video_id=key, path=path, question=users[0]['content'],
            indices=indices, times=times, gold=item['answer'], source=suite, split='evaluation')
        spec.update(suite=suite, source_fps=source_fps, measured_fps=fps, gold_record=item)
        if suite == 'tv' and subtitles:
            bins = bin_subtitles([dict(time=float(t.get('time', 0)), content=t['content']) for t in users[1:]], times)
            spec['subtitles'] = [format_subtitle_lines(b) for b in bins]
        yield spec


def estp_bench_episodes(annotations, video_root):
    from blip_live._vendor.metrics.estp import build_manifest
    payload = build_manifest(Path(annotations), Path(video_root), expected_sha256=None)
    for record in payload['records']:
        count, fps = video_metadata(record['video_path'])
        if abs(fps - 2) > .01:
            raise ValueError('ESTP protocol expects native 2-FPS media')
        start, end = record['eval_start_time'], record['eval_end_time']
        indices = list(range(math.ceil(start * 2 - 1e-7), min(count, math.ceil(end * 2 - 1e-7)), 2))
        spec = episode(identifier=record['question_id'], video_id=record['video_id'],
            path=record['video_path'], question=record['question'], indices=indices,
            times=[i / 2 - start for i in indices], gold=[], source='estp_bench', split='evaluation')
        spec.update(suite='estp_bench', estp_record=record, time_origin=start)
        yield spec
