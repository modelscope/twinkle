# Copyright (c) ModelScope Contributors. All rights reserved.

import torch
import pytest

from twinkle.model import lora_merge


class _FakePeftModel(torch.nn.Module):

    def __init__(self, calls):
        super().__init__()
        self.calls = calls

    def merge_adapter(self):
        self.calls.append('merge')

    def unmerge_adapter(self):
        self.calls.append('unmerge')


def test_merged_lora_adapters_unmerges_on_error(monkeypatch):
    monkeypatch.setattr(lora_merge, 'PeftModel', _FakePeftModel)
    calls = []
    model = _FakePeftModel(calls)
    with pytest.raises(RuntimeError, match='boom'):
        with lora_merge.merged_lora_adapters([model]):
            assert calls == ['merge']
            raise RuntimeError('boom')
    assert calls == ['merge', 'unmerge']
