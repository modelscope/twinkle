# Copyright (c) ModelScope Contributors. All rights reserved.
"""One durable selection for research, review, code generation, and training."""
import time
from pathlib import Path

from twinkle.harness.engine import atomic_json, digest, file_sha, read_json


def checkpoint_identity(checkpoint):
    path = Path(checkpoint).resolve(strict=True)
    config = path / 'config.json'
    read_json(config)
    index = path / 'model.safetensors.index.json'
    if index.exists():
        names = set(read_json(index)['weight_map'].values())
        if not names:
            raise ValueError('Empty checkpoint index')
        files = [path / name for name in sorted(names)]
    else:
        files = list(path.glob('*.safetensors'))
    if not files or any(not p.is_file() or p.stat().st_size == 0 or not p.resolve().is_relative_to(path)
                        for p in files):
        raise ValueError('Checkpoint weights are missing or incomplete')
    # No second copy or full reread of multi-shard weights on every tool turn.
    identity = {
        'config_sha256': file_sha(config),
        'index_sha256': file_sha(index) if index.exists() else None,
        'files': {
            p.name: [p.stat().st_size, p.stat().st_mtime_ns]
            for p in files
        }
    }
    return str(path), digest(identity)


class Checkpoints:

    def __init__(self, root):
        self.root = Path(root)
        self.path = self.root / 'active_checkpoint.json'

    def initialize(self, checkpoint):
        if self.path.exists() or any(
            (self.root / name).exists() for name in ('initialized.json', 'state.json', 'config.json')):
            raise ValueError('Run already initialized; resume its selected checkpoint')
        model, identity = checkpoint_identity(checkpoint)
        self.root.mkdir(parents=True, exist_ok=True)
        atomic_json(self.root / 'initialized.json', {'at': time.time()})
        atomic_json(
            self.path, {
                'schema_version': 1,
                'generation': 0,
                'checkpoint': model,
                'identity': identity,
                'lineage': [],
                'at': time.time()
            })
        return self.load()

    def load(self):
        # Missing or corrupt state is an error, including after a controller restart.
        state = read_json(self.path)
        records = sorted((self.root / 'selections').glob('*.json'))
        if records:
            committed = read_json(records[-1])
            if state['generation'] < committed['generation']:
                # Adoption was committed before a crash while updating the pointer.
                state = committed
            elif state != committed:
                raise ValueError('Selected checkpoint disagrees with committed adoption')
        if state['generation'] != len(state['lineage']):
            raise ValueError('Checkpoint lineage is incomplete')
        for entry in state['lineage']:
            for ref in entry['evidence'].values():
                if file_sha(ref['path']) != ref['sha256']:
                    raise ValueError('Adopted checkpoint evidence changed')
        model, identity = checkpoint_identity(state['checkpoint'])
        if model != state['checkpoint'] or identity != state['identity']:
            raise ValueError('Selected checkpoint changed since adoption')
        if records and read_json(self.path) != state:
            atomic_json(self.path, state)
        return state

    def adopt(self, checkpoint, parent, training, dev, selection, evidence):
        active = self.load()
        model, identity = checkpoint_identity(checkpoint)
        if model == active['checkpoint']:
            raise ValueError('Select a newly trained candidate')
        if str(Path(parent).resolve()) != active['checkpoint']:
            raise ValueError('Training parent differs from the current researcher')
        updates = training.get('optimizer_updates', training.get('steps'))
        if (training.get('status') != 'succeeded' or training.get('mode') != 'sft' or type(updates) is not int
                or updates <= 0 or training.get('parent_model', training.get('model')) != parent
                or training.get('checkpoint') != model):
            raise ValueError('Candidate needs its successful training receipt and actual updates')
        if (dev.get('status') != 'succeeded' or dev.get('model') != model
                or dev.get('evaluation_role') != 'independent_dev' or not dev.get('scores')):
            raise ValueError('Candidate needs measured independent-dev scores')
        for item in dev['scores'].values():
            import math
            if (type(item.get('value')) not in (int, float) or not math.isfinite(item['value'])
                    or type(item.get('n')) is not int or item['n'] <= 0 or not item.get('metric')
                    or item['metric'] in ('loss', 'token_loss', 'mixed_loss')):
                raise ValueError('Selection requires finite per-capability metrics and sample counts')
        if (selection.get('accepted') is not True or selection.get('selected') != model
                or selection.get('parent_model') != parent or selection.get('dev_sha256') != digest(dev)):
            raise ValueError('Selection must bind this candidate and its independent-dev report')
        entry = {
            'parent': parent,
            'checkpoint': model,
            'optimizer_updates': updates,
            'evidence': evidence,
            'at': time.time()
        }
        selected = {
            'schema_version': 1,
            'generation': active['generation'] + 1,
            'checkpoint': model,
            'identity': identity,
            'lineage': [*active['lineage'], entry],
            'at': time.time()
        }
        record = self.root / 'selections' / f'{selected["generation"]:08d}.json'
        if record.exists():
            raise ValueError('An adoption record already exists for this generation')
        atomic_json(record, selected)
        atomic_json(self.path, selected)
        return self.load()
