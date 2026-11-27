"""Verify and assemble the exact executed runtime, without importing PyTorch."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

ROOT = Path(__file__).resolve().parent


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def materialize_runtime(name):
    manifest = json.loads((ROOT/'runtime_manifest.json').read_text())[name]
    signature = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()[:16]
    cache = ROOT/'.runtime'
    target = cache/(name+'-'+signature)
    # Verify both archived input files and existing assembled files on every use.
    for rel, info in manifest.items():
        if sha(ROOT/info['file']) != info['sha256']:
            raise RuntimeError('Archived source was changed: '+info['file'])
        if target.exists() and sha(target/rel) != info['sha256']:
            raise RuntimeError('Assembled runtime was changed: '+rel)
    if target.exists():
        return target
    cache.mkdir(exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=name+'-', dir=cache))
    try:
        for rel, info in manifest.items():
            dest = stage/rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT/info['file'], dest)
        try:
            stage.rename(target)
        except OSError:
            if not target.exists():
                raise
            # Another launcher completed the same content-addressed snapshot.
            for rel, info in manifest.items():
                if sha(target/rel) != info['sha256']:
                    raise RuntimeError('Concurrent runtime assembly mismatch: '+rel)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    return target


def load_inputs(release=None):
    location = release or os.environ.get('SPECTRAL_LISA_DATA_RELEASE')
    if not location:
        raise ValueError('Set SPECTRAL_LISA_DATA_RELEASE to the extracted FLAIR release')
    release = Path(location).resolve()
    metadata = json.loads((ROOT/'data_manifest.json').read_text())
    if sha(ROOT/'sampler_order.json') != metadata['sampler_order_sha256']:
        raise RuntimeError('Fixed sampler order changed')
    result = {}
    for role, info in metadata['splits'].items():
        path = release/info['file']
        if sha(path) != info['sha256']:
            raise RuntimeError('Published manifest differs: '+str(path))
        if len(json.loads(path.read_text())) != info['queries']:
            raise RuntimeError('Unexpected query count: '+role)
        result[role] = {**info, 'path': str(path)}
    return result
