# Copyright (c) ModelScope Contributors. All rights reserved.
"""H02b T4: `_readable_weight` gathers ZeRO-3 shards (plain tensors carrying ``ds_id``).

The identity lm_head forward skips the unsharding forward, so the reader gathers itself.
FSDP2/EP shards are DTensors (``full_tensor``), but a ZeRO-3 shard is a PLAIN tensor with
``ds_id`` and numel 0 -- a DTensor-only check waves it through empty and the kernel divides by
a zero vocab. The dispatch under test is real; only deepspeed's multi-rank collective
(``GatheredParameters``) is a recording stand-in, the seam the H02 map names (real ZeRO-3 arm
= H05). The stub materialises the shard on entry exactly as the gather does.
"""
from __future__ import annotations

import contextlib

import torch

from twinkle.loss.liger_fused_linear_cross_entropy import _readable_weight


def test_plain_tensor_passes_through_untouched():
    param = torch.randn(2, 3)
    with _readable_weight(param) as weight:
        assert weight is param


def test_zero3_shard_is_gathered_before_the_read_and_released_after(monkeypatch):
    import deepspeed.runtime.zero as zero

    full = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    shard = torch.empty(0)
    shard.ds_id = 7
    events = []

    @contextlib.contextmanager
    def recording_gather(params):
        events.append(('enter', list(params)))
        assert params == [shard]
        shard.data = full  # what the real collective materialises
        try:
            yield params
        finally:
            events.append(('exit', list(params)))

    monkeypatch.setattr(zero, 'GatheredParameters', recording_gather)
    with _readable_weight(shard) as weight:
        assert weight is shard
        assert weight.numel() == 6  # readable INSIDE the gather context
        assert events == [('enter', [shard])]
    assert events == [('enter', [shard]), ('exit', [shard])]


def test_dtensor_shard_reads_through_full_tensor():
    full = torch.ones(2, 2)

    class _DTensorLike:

        def full_tensor(self):
            return full

    with _readable_weight(_DTensorLike()) as weight:
        assert weight is full
