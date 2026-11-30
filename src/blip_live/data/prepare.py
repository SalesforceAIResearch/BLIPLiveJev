"""Prepare portable, validated manifests without copying videos."""
from __future__ import annotations

from collections import Counter
from pathlib import Path

from blip_live.io import atomic_json, dump_rows, read_json, rows, sha256
from .schema import validate_episode


def prepare(config):
    kind = config['kind']
    output = Path(config['output'])
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite {output}')
    excluded = set(read_json(config['excluded_videos'])) if config.get('excluded_videos') else set()
    counts = Counter()

    def checked(records):
        seen = set()
        for record in records:
            if str(record['video_id']) in excluded:
                counts['excluded'] += 1
                continue
            if not Path(record['video_path']).is_file():
                raise FileNotFoundError(record['video_path'])
            if kind == 'episodes':
                validate_episode(record)
            if record['span_id'] in seen:
                raise ValueError('Duplicate episode ID')
            seen.add(record['span_id'])
            counts['accepted'] += 1
            yield record
        if not counts['accepted']:
            raise ValueError('No accepted examples')

    if kind == 'episodes':
        dump_rows(output, checked(rows(config['input'])))
    elif kind in ('web', 'ego', 'tv', 'vad', 'estp_bench'):
        from .benchmarks import web_episodes, estp_bench_episodes
        records = (estp_bench_episodes(config['annotations'], config['video_root'])
                   if kind == 'estp_bench' else web_episodes(config['annotations'], config['video_root'], kind,
                                                           subtitles=config.get('subtitles', True)))
        dump_rows(output, checked(records))
    else:
        raise ValueError(f'Unknown preparation kind: {kind}')
    audit = dict(config=config, counts=dict(counts), manifest_sha256=sha256(output))
    atomic_json(output.with_suffix('.audit.json'), audit)
    return audit
