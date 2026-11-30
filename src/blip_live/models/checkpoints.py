"""Portable pretrained-inference checkpoint validation and import."""
from __future__ import annotations

from pathlib import Path

from blip_live.data.schema import ACTIONS
from blip_live.io import atomic_json, read_json, sha256


def validate_model_config(config):
    if config.get('streaming') != {'fps': 1, 'window_frames': 32, 'vision_tokens_per_frame': 144,
                                    'history': 'self_generated'}:
        raise ValueError('Supported streaming contract: 1 FPS, 32 frames, 144 tokens, self-generated history')
    if tuple(config['controller'].get('actions', ())) != ACTIONS:
        raise ValueError('Checkpoint action order mismatch')
    return config


def checkpoint_path(path, *, committed=False):
    path = Path(path).resolve()
    if (path / 'latest.json').is_file():
        name = read_json(path / 'latest.json')['checkpoint']
        candidate = Path(name)
        path = candidate if candidate.is_absolute() else path / candidate
    if committed:
        verify(path)
    return path


def verify(path):
    path = Path(path)
    commit = read_json(path / 'commit.json')
    for name, digest in commit['files'].items():
        candidate = path / name
        if not candidate.resolve().is_relative_to(path.resolve()) or sha256(candidate) != digest:
            raise ValueError(f'Checkpoint integrity failure: {name}')
    for required in ('model.json', 'pointer_head.pt', 'controller_adapter/adapter_config.json'):
        if required not in commit['files']:
            raise ValueError(f'Incomplete checkpoint: {required}')
    return commit


def inference_config(path, fallback=None):
    path = checkpoint_path(path)
    if (path / 'model.json').exists():
        return validate_model_config(read_json(path / 'model.json'))
    if fallback is None:
        raise ValueError('Legacy checkpoint needs --model-config; import it first for portable evaluation')
    config = validate_model_config(fallback)
    identity = path / 'model_identity.json'
    if identity.exists():
        saved = read_json(identity)
        if (saved['model_name'], saved['model_revision']) != (config['controller']['backbone'], config['controller']['revision']):
            raise ValueError('Legacy model identity disagrees with configuration')
    adapter = read_json(path / 'controller_adapter/adapter_config.json')
    if adapter.get('base_model_name_or_path') != config['controller']['backbone']:
        raise ValueError('Adapter backbone disagrees with configuration')
    if not (path / 'pointer_head.pt').is_file():
        raise FileNotFoundError(path / 'pointer_head.pt')
    return config


def import_checkpoint(source, destination, model_config):
    """Copy a legacy adapter/head to the portable inference format; never mutate source."""
    import shutil
    source, destination = checkpoint_path(source), Path(destination)
    config = inference_config(source, model_config)
    if destination.exists():
        raise FileExistsError(destination)
    staging = destination.with_name(destination.name + '.incomplete')
    staging.mkdir(parents=True)
    shutil.copytree(source / 'controller_adapter', staging / 'controller_adapter')
    shutil.copy2(source / 'pointer_head.pt', staging / 'pointer_head.pt')
    atomic_json(staging / 'model.json', config)
    atomic_json(staging / 'import.json', {'source': str(source)})
    commit(staging)
    staging.rename(destination)
    return str(destination)


def commit(path):
    atomic_json(path / 'commit.json', {'files': {str(p.relative_to(path)): sha256(p)
                for p in sorted(path.rglob('*')) if p.is_file() and p.name != 'commit.json'}})
