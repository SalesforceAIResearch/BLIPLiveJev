"""Causal streaming rollout, shared by RL collection and standalone evaluation."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import torch

from blip_live.data.schema import ACTIONS, validate_episode
from blip_live.io import atomic_json, dump_rows, read_json, rows, sha256
from blip_live.streaming import observation, record_action


def rollout(spec, policy, generator, *, sample=False, seed=42, trajectory_id=0, on_step=None):
    """Policy may be a real model or a synthetic CPU policy for contract checks."""
    validate_episode(spec)
    rng = torch.Generator(device='cpu')
    digest = hashlib.sha256(f'{seed}:{spec["span_id"]}:{trajectory_id}'.encode()).digest()
    rng.manual_seed(int.from_bytes(digest[:8], 'big') % (2**63 - 1))
    history, steps, responses = [], [], []
    for frame in range(spec['rollout_frames']):
        row = observation(spec, history, frame)
        with torch.no_grad():
            logits = policy(row).detach().float().cpu()
        if logits.shape != (3,) or not torch.isfinite(logits).all():
            raise ValueError('Expected three finite controller scores')
        logp = logits.log_softmax(-1)
        action = int(torch.multinomial(logp.exp(), 1, generator=rng)) if sample else int(logits.argmax())
        answer = generator(row) if action == 2 else ''
        history.append(record_action(frame, ACTIONS[action], answer))
        if action == 2:
            responses.append(dict(role='assistant', time=spec['timestamps'][frame], content=answer))
        steps.append(dict(frame_index=frame, action=action, logits=logits.tolist(), old_log_probs=logp.tolist(), answer=answer))
        if on_step is not None:
            on_step(frame + 1, len(responses))
    return dict(spec=spec, trajectory_id=trajectory_id, steps=steps, history=history,
                model_response_list=responses)


class ControllerPolicy:
    def __init__(self, runtime, head, *, cache_frames=256, fast_eval=False, optimized=False):
        from blip_live.data.frames import EpisodeFrames
        self.runtime, self.head = runtime, head
        self.frames = EpisodeFrames(runtime, cache_frames=cache_frames, persistent_decoder=fast_eval)
        runtime.cached_vision_inputs = fast_eval
        runtime.single_pass_inputs = optimized

    def __call__(self, row):
        from blip_live.models.pointer import controller_logits
        inputs, vision, options, decision = self.frames.prepare(row)
        return controller_logits(self.runtime, self.head, inputs, vision, options, decision,
                                 train_decoder=torch.is_grad_enabled())


def evaluation_assignments(specs, world, *, balanced=False):
    """Deterministic work balance, retaining WEB before EGO within each rank."""
    assigned = [[] for _ in range(world)]
    if not balanced:
        for index, spec in enumerate(specs):
            assigned[index % world].append(spec)
        return assigned
    order = ('web', 'ego', 'tv', 'vad', 'estp_bench')
    loads = [0] * world
    for suite in order:
        selected = sorted((s for s in specs if s['suite'] == suite),
                          key=lambda s: (-s['rollout_frames'], s['span_id']))
        for spec in selected:
            rank = min(range(world), key=lambda r: (loads[r], r))
            assigned[rank].append(spec)
            loads[rank] += spec['rollout_frames']
    return assigned


def evaluate(config, *, model_fallback=None):
    import os
    from blip_live.models.checkpoints import checkpoint_path, inference_config, verify
    from blip_live.models.controller import load_controller
    from blip_live.models.generator import FrozenGenerator
    rank, world = int(os.environ.get('RANK', 0)), int(os.environ.get('WORLD_SIZE', 1))
    checkpoint = checkpoint_path(config['checkpoint'])
    if (checkpoint / 'commit.json').exists():
        verify(checkpoint)
    model = inference_config(checkpoint, model_fallback)
    directory = Path(config['output_dir'])
    directory.mkdir(parents=True, exist_ok=True)
    specs = list(rows(config['manifest']))
    ids = [s['span_id'] for s in specs]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError('Empty or duplicate evaluation IDs')
    if any(s.get('split') == 'train' or s.get('suite') not in ('web', 'ego', 'tv', 'vad', 'estp_bench') for s in specs):
        raise ValueError('Expected benchmark-only evaluation manifest')
    identity = dict(config=config, model=model, manifest_sha256=sha256(config['manifest']), world=world,
                    adapter_sha256=sha256(checkpoint / 'controller_adapter/adapter_model.safetensors'),
                    head_sha256=sha256(checkpoint / 'pointer_head.pt'), policy='raw-argmax')
    optimized = config.get('inference_optimized', False)
    if optimized:
        import importlib.metadata
        import platform
        identity['runtime'] = dict(python=platform.python_version(), packages={
            name: importlib.metadata.version(name) for name in
            ('torch', 'torchvision', 'transformers', 'peft', 'flash-linear-attention', 'causal-conv1d')})
        source = Path(__file__).resolve().parents[1]
        identity['implementation_sha256'] = {name: sha256(source / name) for name in (
            'evaluation/runner.py', 'models/controller.py', 'models/generator.py',
            'models/pointer.py', 'data/frames.py', '_vendor/runtime/qwen.py', 'streaming.py')}
        if config.get('visual_cache_root'):
            identity['implementation_sha256']['data/visual_cache.py'] = sha256(source / 'data/visual_cache.py')
    # Per-rank identity avoids racing on a shared manifest during independent inference.
    contract = directory / f'contract.rank{rank:02d}.json'
    if contract.exists() and read_json(contract) != identity:
        raise ValueError('Evaluation configuration changed; use a new output directory')
    atomic_json(contract, identity)
    shard = directory / f'predictions.rank{rank:02d}.jsonl'
    done = list(rows(shard)) if shard.exists() else []
    completed = [p['question_id'] for p in done]
    fast_eval = config.get('fast_eval', False)
    work = evaluation_assignments(specs, world, balanced=fast_eval)[rank]
    assigned = {s['span_id'] for s in work}
    if len(completed) != len(set(completed)) or not set(completed) <= assigned:
        raise ValueError('Invalid resumed prediction shard')
    pending = [s for s in work if s['span_id'] not in set(completed)]
    if pending:
        merge_lora = config.get('merge_lora', False)
        conv_compat = config.get('conv_activation_compat', False)
        runtime, head = load_controller(model['controller'], checkpoint, merge_lora=merge_lora,
                                        conv_activation_compat=conv_compat)
        policy = ControllerPolicy(runtime, head, cache_frames=config.get('cache_frames', 256),
                                  fast_eval=fast_eval, optimized=optimized)
        generator = FrozenGenerator(config['generator'], fast_eval=fast_eval,
                                    optimized=optimized, merge_lora=merge_lora,
                                    conv_activation_compat=conv_compat)
        if fast_eval:
            generator.image_source = policy.frames
        visual_cache = None
        if config.get('visual_cache_root'):
            if not fast_eval:
                raise ValueError('Visual-cache loading requires fast_eval')
            from blip_live.data.visual_cache import EvaluationVisualCache
            visual_cache = EvaluationVisualCache(config['visual_cache_root'], runtime, generator.runtime)
            runtime.cached_vision_inputs = generator.runtime.cached_vision_inputs = True
        print(json.dumps(dict(rank=rank, state='models_ready', episodes=len(pending))), flush=True)
        from concurrent.futures import ThreadPoolExecutor
        pool = ThreadPoolExecutor(max_workers=1) if optimized and fast_eval and visual_cache is None else None
        future = pool.submit(policy.frames.prepare_episode_cpu, pending[0]) if pool else None
        try:
            for episode_index, spec in enumerate(pending):
                tick = time.monotonic()
                last_progress, phase = tick, 'inference'
                def report_step(frame, fires):
                    nonlocal last_progress
                    now = time.monotonic()
                    if now - last_progress >= 30:
                        progress = dict(rank=rank, completed=len(done), total=len(work),
                                        phase=phase, suite=spec['suite'], question_id=spec['span_id'],
                                        frame=frame, frames=spec['rollout_frames'], fires=fires,
                                        episode_seconds=now-tick)
                        atomic_json(directory / f'progress.rank{rank:02d}.json', progress)
                        print(json.dumps(progress), flush=True)
                        last_progress = now
                if visual_cache is not None:
                    visual_cache.prepare(spec, policy.frames, generator.frames)
                elif fast_eval:
                    prepared = future.result() if future is not None else None
                    if pool:
                        future = (pool.submit(policy.frames.prepare_episode_cpu, pending[episode_index + 1])
                                  if episode_index + 1 < len(pending) else None)
                    policy.frames.prefetch_episode(spec, prepared=prepared)
                    generator.frames.frames.clear()
                with torch.inference_mode(optimized):
                    trace = rollout(spec, policy, generator, on_step=report_step)
                if config.get('verify_reference', False):
                    # Pilot only: replay the complete episode with the original
                    # singleton inputs/decoding using these same loaded weights.
                    reference_policy = ControllerPolicy(runtime, head)
                    generator.image_source = None
                    generator.frames.frames.clear()
                    try:
                        phase = 'reference'
                        reference = rollout(spec, reference_policy, generator, on_step=report_step)
                        errors = [(torch.tensor(a['logits']).softmax(-1) -
                                   torch.tensor(b['logits']).softmax(-1)).abs().max().item()
                                  for a, b in zip(trace['steps'], reference['steps'], strict=True)]
                        parity = dict(question_id=spec['span_id'], decisions=len(errors),
                                      action_mismatches=sum(a['action'] != b['action'] for a, b in
                                          zip(trace['steps'], reference['steps'], strict=True)),
                                      answers_identical=trace['model_response_list'] == reference['model_response_list'],
                                      max_probability_error=max(errors))
                        atomic_json(directory / f'parity.rank{rank:02d}.json', parity)
                        if parity['action_mismatches'] or not parity['answers_identical'] or max(errors) > .005:
                            raise RuntimeError(f'Fast evaluation differs from singleton reference: {parity}')
                    finally:
                        reference_policy.frames.close()
                        runtime.cached_vision_inputs = fast_eval
                        runtime.single_pass_inputs = optimized
                        generator.image_source = policy.frames if fast_eval else None
                done.append(dict(question_id=spec['span_id'], suite=spec['suite'], video_id=spec['video_id'],
                    model_response_list=trace['model_response_list'], action_trace=trace['steps'],
                    inference_seconds=time.monotonic()-tick))
                # Atomic episode checkpoints allow safe resume after partial writes.
                dump_rows(shard, done)
                progress = dict(rank=rank, completed=len(done), total=len(work), suite=spec['suite'],
                                question_id=spec['span_id'], episode_seconds=done[-1]['inference_seconds'])
                atomic_json(directory / f'progress.rank{rank:02d}.json', progress)
                print(json.dumps(progress), flush=True)
        finally:
            if pool:
                pool.shutdown(wait=True, cancel_futures=True)
            policy.frames.close()
            generator.frames.close()
    if not shard.exists():
        dump_rows(shard, [])
    atomic_json(directory / f'complete.rank{rank:02d}.json', {'episodes': len(done)})
    return dict(rank=rank, episodes=len(done), predictions=str(shard))


def merge(directory):
    directory = Path(directory)
    contracts = sorted(directory.glob('contract.rank*.json'))
    if not contracts:
        raise ValueError('No evaluation contracts')
    identity = read_json(contracts[0])
    world = identity['world']
    predictions = []
    for rank in range(world):
        if read_json(directory / f'contract.rank{rank:02d}.json') != identity:
            raise ValueError('Worker evaluation contracts differ')
        read_json(directory / f'complete.rank{rank:02d}.json')
        predictions.extend(rows(directory / f'predictions.rank{rank:02d}.jsonl'))
    specs = list(rows(identity['config']['manifest']))
    expected = {s['span_id'] for s in specs}
    actual = [p['question_id'] for p in predictions]
    if set(actual) != expected or len(actual) != len(expected):
        raise ValueError('Incomplete or duplicate evaluation predictions')
    predictions.sort(key=lambda p: p['question_id'])
    dump_rows(directory / 'predictions.jsonl', predictions)
    return predictions
