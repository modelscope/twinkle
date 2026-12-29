# Copyright (c) ModelScope Contributors. All rights reserved.
import sys

from twinkle import Platform
from twinkle.patch import megatron_clip_chunk as clip


def test_npu_skips_megatron_chunk_patch(monkeypatch):
    monkeypatch.setattr(Platform, 'device_prefix', staticmethod(lambda: 'npu'))
    monkeypatch.setattr(clip, '_PATCHED', False)
    monkeypatch.setitem(sys.modules, 'megatron.core.optimizer', None)
    monkeypatch.setitem(sys.modules, 'transformer_engine.pytorch.optimizers', None)
    clip.patch_megatron_clip_chunk()
    assert not clip._PATCHED
