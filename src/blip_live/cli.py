"""Small CLI; imports GPU/runtime dependencies only for commands that use them."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from blip_live import __version__
from blip_live.io import load_config


def main(argv=None):
    parser = argparse.ArgumentParser(prog='blip-live', description='Pretrained streaming controller inference and evaluation')
    parser.add_argument('--version', action='version', version=__version__)
    commands = parser.add_subparsers(dest='command', required=True)
    for name, help_text in (
        ('prepare', 'Prepare a dataset or benchmark manifest'),
        ('evaluate', 'Run checkpoint inference; safe to resume'),
        ('score', 'Merge saved inference and run benchmark judging/scoring'),
        ('cache-visual', 'Build reusable frozen-vision features for prepared evaluation manifests'),
    ):
        command = commands.add_parser(name, help=help_text)
        command.add_argument('--config', type=Path, required=True)
        if name == 'evaluate':
            command.add_argument('--model-config', type=Path, help='Explicit model contract for legacy checkpoints')
    command = commands.add_parser('merge', help='Verify and merge completed evaluation shards')
    command.add_argument('--output', type=Path, required=True)
    command = commands.add_parser('import-checkpoint', help='Import a legacy controller_adapter + pointer_head checkpoint')
    command.add_argument('--source', type=Path, required=True)
    command.add_argument('--output', type=Path, required=True)
    command.add_argument('--model-config', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == 'prepare':
        from .data.prepare import prepare
        result = prepare(load_config(args.config))
    elif args.command == 'evaluate':
        from .evaluation.runner import evaluate
        result = evaluate(load_config(args.config), model_fallback=load_config(args.model_config) if args.model_config else None)
    elif args.command == 'score':
        from .evaluation.reporting import score_saved
        result = score_saved(load_config(args.config))
    elif args.command == 'cache-visual':
        from .data.visual_cache import build_cache
        result = build_cache(load_config(args.config))
    elif args.command == 'merge':
        from .evaluation.runner import merge
        result = {'episodes': len(merge(args.output))}
    else:
        from .models.checkpoints import import_checkpoint
        result = import_checkpoint(args.source, args.output, load_config(args.model_config))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
