# Copyright (c) ModelScope Contributors. All rights reserved.
import json
import os

import torch
from safetensors.torch import save_file

from twinkle.model.state_dict_utils import checkpoint_weight_keys, verify_saved_checkpoint_keys

MODEL_KEYS = {'model.layers.0.w', 'model.norm.weight', 'lm_head.weight'}


def _write_single(dir_path, keys):
    save_file({key: torch.zeros(1) for key in keys}, os.path.join(dir_path, 'model.safetensors'))


def test_checkpoint_weight_keys_reads_single_file(tmp_path):
    _write_single(tmp_path, MODEL_KEYS)
    assert checkpoint_weight_keys(str(tmp_path)) == MODEL_KEYS


def test_checkpoint_weight_keys_reads_index(tmp_path):
    weight_map = dict.fromkeys(MODEL_KEYS, 'model-00001-of-00001.safetensors')
    with open(os.path.join(tmp_path, 'model.safetensors.index.json'), 'w') as f:
        json.dump({'weight_map': weight_map}, f)
    assert checkpoint_weight_keys(str(tmp_path)) == MODEL_KEYS


def test_verify_accepts_clean_checkpoint(tmp_path):
    _write_single(tmp_path, MODEL_KEYS)
    assert verify_saved_checkpoint_keys(str(tmp_path), MODEL_KEYS) is None


def test_verify_reports_prefixed_keys(tmp_path):
    prefixed = {f'model.language_model.{key}' for key in MODEL_KEYS}
    _write_single(tmp_path, prefixed)
    assert verify_saved_checkpoint_keys(str(tmp_path), MODEL_KEYS) == prefixed


def test_verify_ignores_collector_extras(tmp_path):
    # HostEmbedding tables are added by the collector and are not a prefixed model key.
    _write_single(tmp_path, MODEL_KEYS | {'model.embed.weight'})
    assert verify_saved_checkpoint_keys(str(tmp_path), MODEL_KEYS) is None


def test_verify_without_safetensors_is_skipped(tmp_path):
    assert verify_saved_checkpoint_keys(str(tmp_path), MODEL_KEYS) is None