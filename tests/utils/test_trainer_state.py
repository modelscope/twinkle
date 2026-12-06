# Copyright (c) ModelScope Contributors. All rights reserved.

"""trainer_state.json + component_states.safetensors: what the checkpoint writes and a resume reads back."""

import json
import os

import numpy as np
import pytest
import torch
from PIL import Image

from twinkle.utils.trainer_state import (
    COMPONENT_STATES_FILE,
    dump_trainer_state,
    load_trainer_state,
)


def _image():
    image = Image.new('RGB', (3, 2))
    image.putpixel((1, 1), (12, 34, 56))
    return image


def test_trainer_state_round_trips_multimodal_component_states(tmp_path):
    """Kills: a resume that loses a tensor / image / bytes of a re-submitted prompt row.
    Oracle: the values written by hand, compared by content and dtype, not by the codec's own output."""
    path = str(tmp_path / 'trainer_state.json')
    tensor = torch.arange(12, dtype=torch.bfloat16).reshape(3, 4)
    grid = torch.tensor([[1, 2, 3]], dtype=torch.int64)
    array = np.arange(6, dtype=np.int16).reshape(2, 3)
    image = _image()
    state = {
        'cur_step': 7,
        'component_states': {
            'streaming_driver': {
                'format': 'twinkle.streaming-driver.v1',
                'handed': 1,
                'queries': [{'key': '0', 'row': {'messages': [{'role': 'user', 'content': 'one'}], 'pixel_values': tensor,
                                                     'image_grid_thw': grid, 'image_array': array, 'image': image,
                                                     'images': [{'bytes': b'\x89PNG\r\n', 'path': None}]}}],
            },
            'weight_manager': {'format': 'twinkle.checkpoint-engine-manager.v1', 'version': 3},
        },
    }
    dump_trainer_state(state, path, indent=2)

    on_disk = json.load(open(path, encoding='utf-8'))
    row = on_disk['component_states']['streaming_driver']['queries'][0]['row']
    assert set(row['pixel_values']) == {'__tensor__'}  # the JSON holds a reference, never the bytes
    assert on_disk['component_states']['weight_manager'] == {'format': 'twinkle.checkpoint-engine-manager.v1', 'version': 3}
    assert os.path.isfile(tmp_path / COMPONENT_STATES_FILE)

    restored = load_trainer_state(path)
    assert restored['cur_step'] == 7
    assert restored['component_states']['weight_manager']['version'] == 3
    row = restored['component_states']['streaming_driver']['queries'][0]['row']
    assert torch.equal(row['pixel_values'], tensor) and row['pixel_values'].dtype == torch.bfloat16
    assert torch.equal(row['image_grid_thw'], grid)
    assert torch.equal(row['image_array'], torch.from_numpy(array))  # an ndarray comes back a tensor
    assert row['image'].tobytes() == image.tobytes()
    assert row['images'] == [{'bytes': b'\x89PNG\r\n', 'path': None}]
    assert row['messages'] == [{'role': 'user', 'content': 'one'}]


def test_text_only_trainer_state_is_unchanged_and_writes_no_sidecar(tmp_path):
    """Kills: a checkpoint format change for every non-RL run (the file must stay what json.dump wrote).
    Reverse: the same state with one tensor does write the sidecar."""
    state = {'cur_step': 2, 'consumed_train_samples': 8, 'component_states': {'loader': {'cursor': 4}}}
    path = str(tmp_path / 'trainer_state.json')
    dump_trainer_state(state, path, indent=2)
    assert not os.path.exists(tmp_path / COMPONENT_STATES_FILE)
    assert open(path, encoding='utf-8').read() == json.dumps(state, indent=2)
    assert load_trainer_state(path) == state

    dump_trainer_state(dict(state, component_states={'loader': {'cursor': 4, 'w': torch.ones(2)}}), path, indent=2)
    assert os.path.isfile(tmp_path / COMPONENT_STATES_FILE)
    assert load_trainer_state(path)['component_states']['loader']['w'].tolist() == [1.0, 1.0]


def test_tensor_keys_do_not_collide_across_paths(tmp_path):
    """Kills: a flat key derived from the path (``a.b``) shadowing a nested one (``a`` -> ``b``),
    which would hand one position the other's tensor. Reverse: with shared keys the assertion fails."""
    path = str(tmp_path / 'trainer_state.json')
    state = {'component_states': {'s': {'a.b': torch.tensor([1]), 'a': {'b': torch.tensor([2])}, 'l': [torch.tensor([3])]}}}
    dump_trainer_state(state, path)
    restored = load_trainer_state(path)['component_states']['s']
    assert (restored['a.b'].item(), restored['a']['b'].item(), restored['l'][0].item()) == (1, 2, 3)


@pytest.mark.parametrize('case', ['missing_sidecar', 'unknown_key', 'extra_tensor'])
def test_resume_refuses_a_trainer_state_and_sidecar_that_do_not_match(tmp_path, case):
    """Kills: a resume that silently trains on with a component state missing a tensor.
    Reverse: the untouched pair loads."""
    path = str(tmp_path / 'trainer_state.json')
    state = {'component_states': {'s': {'w': torch.ones(2)}}}
    dump_trainer_state(state, path)
    sidecar = str(tmp_path / COMPONENT_STATES_FILE)
    if case == 'missing_sidecar':
        os.remove(sidecar)
        with pytest.raises(FileNotFoundError, match='component_states.safetensors'):
            load_trainer_state(path)
    else:
        from safetensors.torch import load_file, save_file

        tensors = load_file(sidecar)
        if case == 'unknown_key':
            del tensors['s.w']
        elif case == 'extra_tensor':
            tensors['other'] = torch.zeros(1)
        save_file(tensors, sidecar)
        with pytest.raises(ValueError, match='component_states.safetensors'):
            load_trainer_state(path)


@pytest.mark.parametrize('kind, message', [
    ('object', r'queries\[0\]\.row\.bad.*unsupported'),
    ('dict_key', r'dict key'),
    ('quantized', r'quantized'),
])
def test_dump_names_the_field_it_cannot_write(tmp_path, kind, message):
    """Kills: a TypeError without the path, found at save time on a deep row nobody can locate."""
    quantized = torch.quantize_per_tensor(torch.ones(1), 0.1, 0, torch.quint8)
    bad = {
        'object': {'queries': [{'row': {'bad': object()}}]},
        'dict_key': {'row': {(1, 2): 1}},
        'quantized': {'w': quantized},
    }[kind]
    with pytest.raises(TypeError, match=message):
        dump_trainer_state({'component_states': bad}, str(tmp_path / 'trainer_state.json'))
