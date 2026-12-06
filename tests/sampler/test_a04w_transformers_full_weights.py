# Copyright (c) ModelScope Contributors. All rights reserved.
"""A-04w: the transformers (torch) backend can install a full checkpoint from a path.

Regression for the A-04 hub/infer red: ``ServerTransformersSampler`` (and the bare
``TransformersSampler`` it subclasses) had no ``load_full_weights_from_path``, so the served
full-checkpoint route (``twinkle_server.sampler.weights.resolve_sampler_weights``) raised
``AttributeError``. These tests pin the vLLM-parity contract on a REAL tiny CPU model -- no
mocks of the load path itself:

- a full checkpoint actually changes the live weights (and matches the checkpoint tensors);
- a second call with the same resolved path is idempotent (returns 0);
- a missing/empty/corrupt checkpoint dir raises BEFORE any live weight is mutated;
- a hub id is resolved through ``HubOperation.download_model``;
- an adapter directory is NOT treated as full weights;
- a wrong-architecture checkpoint fails loud (no silent ``strict=False`` no-op);
- the server resolves a hub adapter id to a local dir so it routes to ``load_lora``, not to
  the full-weight installer.

Zero-card: run with ``CUDA_VISIBLE_DEVICES=''``.
"""
from __future__ import annotations

import os

import pytest
import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import LlamaConfig, LlamaForCausalLM, LlamaTokenizerFast

from twinkle.hub import HubOperation
from twinkle.sampler import TransformersSampler
from twinkle.utils import FullWeightLoadError

KEY = 'model.layers.0.self_attn.q_proj.weight'


def _config():
    return LlamaConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                       num_key_value_heads=2, vocab_size=64, max_position_embeddings=64)


def _tokenizer():
    vocab = {f'<t{i}>': i for i in range(64)}
    obj = Tokenizer(WordLevel(vocab=vocab, unk_token='<t0>'))
    obj.pre_tokenizer = Whitespace()
    return LlamaTokenizerFast(tokenizer_object=obj, unk_token='<t0>', bos_token='<t1>',
                              eos_token='<t2>', pad_token='<t3>')


def _checkpoint(dir_path, seed):
    torch.manual_seed(seed)
    model = LlamaForCausalLM(_config())
    model.save_pretrained(dir_path)
    return model.state_dict()


def _sampler(model_dir):
    return TransformersSampler(model_id=model_dir, engine_args={
        'dtype': 'float32', 'device_map': 'cpu', 'attn_implementation': 'eager', 'tokenizer': _tokenizer()})


@pytest.fixture
def base(tmp_path):
    d = str(tmp_path / 'base')
    os.makedirs(d)
    _checkpoint(d, seed=0)
    sampler = _sampler(d)
    yield sampler
    sampler.shutdown()


def _weight(sampler):
    return sampler.engine.model.state_dict()[KEY].clone()


def test_full_load_changes_weights_and_matches_checkpoint(base, tmp_path):
    before = _weight(base)
    ck = str(tmp_path / 'ck')
    os.makedirs(ck)
    expected = _checkpoint(ck, seed=1)[KEY]
    assert base.load_full_weights_from_path(ck) == 1
    after = _weight(base)
    assert not torch.equal(before, after), 'full load must change the live weights'
    assert torch.equal(after, expected), 'installed weights must equal the checkpoint tensors'


def test_second_call_is_idempotent(base, tmp_path):
    ck = str(tmp_path / 'ck')
    os.makedirs(ck)
    _checkpoint(ck, seed=2)
    assert base.load_full_weights_from_path(ck) == 1
    assert base.load_full_weights_from_path(ck) == 0


def test_empty_dir_raises_before_mutating(base, tmp_path):
    empty = str(tmp_path / 'empty')
    os.makedirs(empty)
    before = _weight(base)
    with pytest.raises(FileNotFoundError):
        base.load_full_weights_from_path(empty)
    assert torch.equal(before, _weight(base)), 'weights must be untouched on a bad checkpoint'
    assert getattr(base, '_loaded_full_weights_path', None) is None


def test_corrupt_shard_raises_before_mutating(base, tmp_path):
    bad = str(tmp_path / 'bad')
    os.makedirs(bad)
    with open(os.path.join(bad, 'model.safetensors'), 'wb') as f:
        f.write(b'not a safetensors file')
    before = _weight(base)
    with pytest.raises(Exception):
        base.load_full_weights_from_path(bad)
    assert torch.equal(before, _weight(base))


def test_adapter_dir_is_not_full_weights(base, tmp_path):
    ad = str(tmp_path / 'adapter')
    os.makedirs(ad)
    with open(os.path.join(ad, 'adapter_config.json'), 'w') as f:
        f.write('{}')
    save_file({'base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight': torch.zeros(8, 32)},
              os.path.join(ad, 'adapter_model.safetensors'))
    before = _weight(base)
    with pytest.raises(ValueError):
        base.load_full_weights_from_path(ad)
    assert torch.equal(before, _weight(base))


def test_hub_id_is_resolved(base, tmp_path, monkeypatch):
    ck = str(tmp_path / 'ck')
    os.makedirs(ck)
    expected = _checkpoint(ck, seed=3)[KEY]
    seen = []

    def fake_download(model_id_or_path, *a, **k):
        seen.append(model_id_or_path)
        return ck

    monkeypatch.setattr(HubOperation, 'download_model', staticmethod(fake_download))
    assert base.load_full_weights_from_path('org/tiny-ckpt') == 1
    assert seen == ['org/tiny-ckpt']
    assert torch.equal(_weight(base), expected)


def test_wrong_architecture_fails_loud(base, tmp_path):
    ck = str(tmp_path / 'wrong')
    os.makedirs(ck)
    save_file({'totally.bogus.weight': torch.zeros(4, 4)}, os.path.join(ck, 'model.safetensors'))
    before = _weight(base)
    with pytest.raises(FullWeightLoadError):
        base.load_full_weights_from_path(ck)
    assert torch.equal(before, _weight(base)), 'a mismatched checkpoint must not silently no-op or partially apply'


def test_server_resolves_hub_adapter_to_local_dir(tmp_path, monkeypatch):
    """The routing half: a hub adapter id must become a local dir so is_full_checkpoint sees
    adapter_config.json and routes to load_lora, instead of being misclassified as full weights."""
    import asyncio
    from contextlib import asynccontextmanager

    from twinkle_server.sampler import weights as W

    ad = str(tmp_path / 'adapter')
    os.makedirs(ad)
    with open(os.path.join(ad, 'adapter_config.json'), 'w') as f:
        f.write('{}')

    class FakeManager:
        @asynccontextmanager
        async def hold_adapter_uri(self, uri, *, physical_path=None):
            yield uri, False  # hub id arrives unresolved, unmanaged

    monkeypatch.setattr(W, 'create_checkpoint_manager', lambda token: FakeManager())
    monkeypatch.setattr(W.HubOperation, 'download_model', staticmethod(lambda path, **k: ad))

    async def run():
        async with W.hold_sampling_checkpoint('tok', 'org/tiny-adapter') as (path, managed):
            return path, managed

    path, managed = asyncio.run(run())
    assert path == ad
    assert managed is False
    assert W.is_full_checkpoint(path) is False  # adapter dir -> NOT a full checkpoint