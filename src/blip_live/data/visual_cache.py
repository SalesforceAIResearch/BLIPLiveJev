"""Versioned frozen-vision features on FSx, staged to each node's NVMe."""
from __future__ import annotations

import fcntl
import hashlib
import importlib.metadata
import inspect
import json
import os
import shutil
import time
from pathlib import Path

import torch
from PIL import Image
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from blip_live._vendor.runtime.qwen import FrameVision, QwenRuntime
from blip_live.io import atomic_json, read_json, rows, sha256
from .video import SequentialVideoCache

FORMAT = 'frozen-vision-v1'


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def encoder_identity(runtime):
    """Exclude language adapters/head so identical frozen encoders share a cache."""
    visual = runtime._conditional_model().model.visual
    digest = hashlib.sha256()
    for name, value in sorted(visual.state_dict().items()):
        digest.update(name.encode())
        digest.update(str((tuple(value.shape), value.dtype)).encode())
        digest.update(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    identity = dict(format=FORMAT, vision_weights_sha256=digest.hexdigest(),
                    vision_config=visual.config.to_dict(),
                    processor=json.loads(runtime.processor.image_processor.to_json_string()),
                    frame_resolution=runtime.frame_resolution,
                    frame_num_tokens=runtime.frame_num_tokens,
                    dtype=str(next(visual.parameters()).dtype),
                    versions={name: importlib.metadata.version(name) for name in
                              ('torch', 'torchvision', 'transformers', 'Pillow', 'numpy')},
                    encoding_source_sha256=hashlib.sha256(''.join(inspect.getsource(method) for method in
                        (QwenRuntime._resize, QwenRuntime.encode_frame,
                         QwenRuntime.encode_frames_features)).encode()).hexdigest())
    # Normalize Torch config dtype objects before writing and comparing JSON.
    identity = json.loads(json.dumps(identity, default=str))
    return _digest(identity), identity


def media_identity(spec):
    path = Path(spec['video_path']).resolve()
    stat = path.stat()
    identity = dict(path=str(path), bytes=stat.st_size, mtime_ns=stat.st_mtime_ns,
                    source_indices=spec['source_indices'])
    return _digest(identity), identity


def _entry(root, encoder_key, video_key):
    return Path(root) / 'visual-features' / FORMAT / encoder_key / f'{video_key}.safetensors'


def _verify(path, encoder_key, video_key):
    metadata = read_json(path.with_suffix('.json'))
    if metadata['encoder_key'] != encoder_key or metadata['video_key'] != video_key:
        raise ValueError(f'Visual cache identity mismatch: {path}')
    if path.stat().st_size != metadata['bytes'] or sha256(path) != metadata['sha256']:
        raise ValueError(f'Visual cache integrity failure: {path}')
    return metadata


def _write_video(root, encoder_key, runtime, spec, decoder):
    video_key, media = media_identity(spec)
    path = _entry(root, encoder_key, video_key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists() and path.with_suffix('.json').exists():
            return _verify(path, encoder_key, video_key), True
        images = runtime._resize(decoder.decode(spec['video_path'], spec['source_indices']))
        parts, grids = [], []
        # Match the online frozen-vision batch size and bound temporary GPU memory.
        for start in range(0, len(images), 8):
            frames = [runtime.encode_frame(image) for image in images[start:start + 8]]
            runtime.encode_frames_features(frames, chunk=8)
            parts.append(torch.stack([frame.image_embeds for frame in frames]).cpu().contiguous())
            grids.append(torch.cat([frame.grid for frame in frames], dim=0).cpu().contiguous())
        tensors = dict(image_embeds=torch.cat(parts, dim=0), image_grid_thw=torch.cat(grids, dim=0),
                       source_indices=torch.tensor(spec['source_indices'], dtype=torch.int64))
        temporary = path.with_name(path.name + f'.incomplete.{os.getpid()}')
        try:
            save_file(tensors, str(temporary), metadata=dict(encoder_key=encoder_key, video_key=video_key))
            metadata = dict(encoder_key=encoder_key, video_key=video_key, media=media,
                            shape=list(tensors['image_embeds'].shape), dtype=str(tensors['image_embeds'].dtype),
                            bytes=temporary.stat().st_size, sha256=sha256(temporary))
            temporary.replace(path)
            atomic_json(path.with_suffix('.json'), metadata)
        finally:
            temporary.unlink(missing_ok=True)
    return metadata, False


class EvaluationVisualCache:
    """Load only verified, matching encoder features; never encode dummy pixels."""

    def __init__(self, root, controller, generator):
        scratch = os.environ.get('TMPDIR')
        if not scratch or not Path(scratch).is_absolute():
            raise ValueError('Set absolute TMPDIR on verified NVMe before staging visual features')
        self.root, self.stage_root = Path(root), Path(scratch) / 'evaluation-datasets'
        self.runtimes = dict(controller=controller, generator=generator)
        self.keys = {}
        for role, runtime in self.runtimes.items():
            key, identity = encoder_identity(runtime)
            descriptor = self.root / 'visual-features' / FORMAT / key / 'encoder.json'
            if read_json(descriptor) != identity:
                raise ValueError(f'Encoder cache configuration differs: {descriptor}')
            self.keys[role] = key

    def _stage(self, spec, role):
        key = self.keys[role]
        video_key, _ = media_identity(spec)
        source = _entry(self.root, key, video_key)
        destination = _entry(self.stage_root, key, video_key)
        metadata = read_json(source.with_suffix('.json'))
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.with_suffix('.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if destination.exists() and destination.with_suffix('.json').exists():
                _verify(destination, key, video_key)
                return destination
            if metadata['encoder_key'] != key or metadata['video_key'] != video_key:
                raise ValueError(f'Persistent visual cache identity differs: {source}')
            temporary = destination.with_name(destination.name + f'.incomplete.{os.getpid()}')
            try:
                shutil.copyfile(source, temporary)
                if temporary.stat().st_size != metadata['bytes'] or sha256(temporary) != metadata['sha256']:
                    raise ValueError(f'Visual cache copy checksum mismatch: {source}')
                temporary.replace(destination)
                atomic_json(destination.with_suffix('.json'), metadata)
            finally:
                temporary.unlink(missing_ok=True)
        return destination

    def prepare(self, spec, controller_frames, generator_frames):
        for role, frames in (('controller', controller_frames), ('generator', generator_frames)):
            path = self._stage(spec, role)
            with safe_open(str(path), framework='pt', device='cpu') as cache:
                metadata = cache.metadata()
                if metadata['encoder_key'] != self.keys[role] or metadata['video_key'] != media_identity(spec)[0]:
                    raise ValueError(f'Feature tensor identity mismatch: {path}')
            tensors = load_file(str(path), device='cpu')
            indices = spec['source_indices']
            if not torch.equal(tensors['source_indices'], torch.tensor(indices, dtype=torch.int64)):
                raise ValueError('Cached physical frames differ from evaluation manifest')
            runtime = self.runtimes[role]
            embeds = tensors['image_embeds'].to(runtime.device)
            hidden = runtime._conditional_model().config.text_config.hidden_size
            if (tuple(embeds.shape) != (len(indices), runtime.frame_num_tokens, hidden)
                    or not torch.isfinite(embeds).all()):
                raise ValueError(f'Invalid cached vision feature tensor: {path}')
            grid = tensors['image_grid_thw']
            if tuple(grid.shape) != (len(indices), 3):
                raise ValueError(f'Invalid cached image grid: {path}')
            # Images are used only as chat-template placeholders. Every real
            # embedding is supplied by the guarded frozen-feature cache.
            image = Image.new('RGB', (runtime.frame_resolution, runtime.frame_resolution))
            pixels = torch.empty(1, 1)
            frames.frames.clear()
            frames.cache_frames = max(32, len(indices))
            for index, physical in enumerate(indices):
                vision = FrameVision(pixels, grid[index:index + 1], runtime.frame_num_tokens, embeds[index])
                frames.frames[(spec['video_path'], physical)] = (image, vision)


def build_cache(config):
    """Sharded offline cache construction; original media is never copied."""
    from blip_live.models.checkpoints import checkpoint_path, inference_config
    from blip_live.models.controller import load_controller
    from blip_live.models.generator import FrozenGenerator
    rank, world = int(os.environ.get('RANK', 0)), int(os.environ.get('WORLD_SIZE', 1))
    root, output = Path(config['cache_root']), Path(config['output_dir'])
    output.mkdir(parents=True, exist_ok=True)
    specs = list(rows(config['manifest']))
    if not specs or any(spec.get('split') == 'train' or spec.get('suite') not in
                        ('web', 'ego', 'tv', 'vad', 'estp_bench') for spec in specs):
        raise ValueError('Expected prepared evaluation-only manifests for visual caching')
    if len({spec['span_id'] for spec in specs}) != len(specs):
        raise ValueError('Duplicate evaluation IDs in visual-cache manifest')
    checkpoint = checkpoint_path(config['checkpoint'])
    runtime, _ = load_controller(inference_config(checkpoint)['controller'], checkpoint)
    generator = FrozenGenerator(config['generator'], fast_eval=True)
    encoders = dict(controller=runtime, generator=generator.runtime)
    keys = {}
    for role, encoder in encoders.items():
        key, identity = encoder_identity(encoder)
        keys[role] = key
        path = root / 'visual-features' / FORMAT / key / 'encoder.json'
        if path.exists() and read_json(path) != identity:
            raise ValueError('Existing encoder cache contract changed')
        atomic_json(path, identity)
    contract = dict(config=config, encoder_keys=keys, world=world)
    contract_path = output / f'contract.rank{rank:02d}.json'
    if contract_path.exists() and read_json(contract_path) != contract:
        raise ValueError('Visual cache build inputs changed')
    atomic_json(contract_path, contract)
    assigned = [spec for index, spec in enumerate(sorted(specs, key=lambda s: s['span_id'])) if index % world == rank]
    started = time.monotonic()
    decoder = SequentialVideoCache(maximum=1)
    entries = []
    try:
        with torch.inference_mode():
            for index, spec in enumerate(assigned, 1):
                for role, encoder in encoders.items():
                    metadata, reused = _write_video(root, keys[role], encoder, spec, decoder)
                    entries.append(dict(question_id=spec['span_id'], suite=spec['suite'], role=role,
                                        reused=reused, **metadata))
                progress = dict(rank=rank, completed=index, total=len(assigned),
                                question_id=spec['span_id'], seconds=time.monotonic()-started)
                atomic_json(output / f'progress.rank{rank:02d}.json', progress)
                print(json.dumps(progress), flush=True)
    finally:
        decoder.close()
    atomic_json(output / f'entries.rank{rank:02d}.json', entries)
    result = dict(rank=rank, episodes=len(assigned), encoder_keys=keys,
                  bytes=sum(entry['bytes'] for entry in entries), seconds=time.monotonic()-started)
    atomic_json(output / f'complete.rank{rank:02d}.json', result)
    return result
