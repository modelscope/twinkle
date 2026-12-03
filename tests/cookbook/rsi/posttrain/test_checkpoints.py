import json
import pytest
from pathlib import Path

from cookbook.rsi.posttrain.checkpoints import Checkpoints
from twinkle.harness.engine import atomic_json, digest


def model(path):
    path.mkdir(parents=True)
    atomic_json(path / 'config.json', {'architectures': ['FixtureModel']})
    (path / 'model.safetensors').write_bytes(b'fixture weights')
    return str(path.resolve())


def results(parent, candidate):
    training = {
        'status': 'succeeded',
        'mode': 'sft',
        'parent_model': parent,
        'checkpoint': candidate,
        'optimizer_updates': 3
    }
    dev = {
        'status': 'succeeded',
        'evaluation_role': 'independent_dev',
        'model': candidate,
        'scores': {
            'task': {
                'value': .8,
                'metric': 'accuracy',
                'n': 10
            }
        }
    }
    selection = {'accepted': True, 'selected': candidate, 'parent_model': parent, 'dev_sha256': digest(dev)}
    return training, dev, selection


def test_adopted_model_survives_resume_and_stale_pointer(tmp_path):
    store = Checkpoints(tmp_path / 'run')
    base, candidate = model(tmp_path / 'base'), model(tmp_path / 'trained')
    initial = store.initialize(base)
    store.adopt(candidate, base, *results(base, candidate), {})
    atomic_json(store.path, initial)  # Crash restored an old pointer.
    resumed = Checkpoints(store.root).load()
    assert resumed['checkpoint'] == candidate
    assert resumed['generation'] == 1
    assert json.loads(store.path.read_text()) == resumed


def test_missing_selection_never_reinitializes_to_base(tmp_path):
    store = Checkpoints(tmp_path / 'run')
    base = model(tmp_path / 'base')
    store.initialize(base)
    store.path.unlink()
    with pytest.raises(FileNotFoundError):
        store.load()
    with pytest.raises(ValueError, match='resume'):
        store.initialize(base)


@pytest.mark.parametrize('mutation',
                         ['zero_updates', 'wrong_parent', 'test_selection', 'loss_selection', 'unbound_selection'])
def test_adoption_requires_actual_trained_dev_selected_model(tmp_path, mutation):
    store = Checkpoints(tmp_path / 'run')
    base = model(tmp_path / 'base')
    candidate = model(tmp_path / 'trained')
    store.initialize(base)
    training, dev, selection = results(base, candidate)
    if mutation == 'zero_updates': training['optimizer_updates'] = 0
    if mutation == 'wrong_parent': training['parent_model'] = candidate
    if mutation == 'test_selection': dev['evaluation_role'] = 'final_test'
    if mutation == 'loss_selection': dev['scores']['task']['metric'] = 'loss'
    if mutation == 'unbound_selection': selection['dev_sha256'] = 'wrong'
    with pytest.raises(ValueError):
        store.adopt(candidate, base, training, dev, selection, {})
    assert store.load()['checkpoint'] == base


def test_incomplete_or_modified_weights_are_rejected(tmp_path):
    store = Checkpoints(tmp_path / 'run')
    base = model(tmp_path / 'base')
    store.initialize(base)
    (Path(base) / 'model.safetensors').write_bytes(b'changed checkpoint')
    with pytest.raises(ValueError, match='changed'):
        store.load()
    broken = tmp_path / 'broken'
    broken.mkdir()
    atomic_json(broken / 'config.json', {})
    atomic_json(broken / 'model.safetensors.index.json', {'weight_map': {'tensor': 'missing.safetensors'}})
    with pytest.raises(ValueError, match='incomplete'):
        Checkpoints(tmp_path / 'second').initialize(broken)
