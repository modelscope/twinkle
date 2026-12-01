# Copyright (c) ModelScope Contributors. All rights reserved.
"""F17 rows 20-D-2 (TaskSpec.micro_batchable registry) and 17-D-2 (_record_collated probe columns).

Kills: 20-D-2 -- recipes kept their own whole-batch task lists; the registry declaration is the
single source. Reverse: flip embedding/decision back to micro_batchable=True and the registry
assertions go red.
Kills: 17-D-2 -- the collated probe recorded six hard-coded column names only. Reverse: restore
the hard-coded list and the arbitrary-numeric-column assertion goes red.
"""
import os

import pytest
import torch

from twinkle.processor.base import _record_collated
from twinkle.processor.tasks import TASKS, get_task_spec


def test_whole_batch_tasks_are_exactly_embedding_and_decision():
    not_micro = {name for name, spec in TASKS.items() if not spec.micro_batchable}
    assert not_micro == {'embedding', 'decision'}


@pytest.mark.parametrize('task', ['causal_lm', 'value', 'seq_cls', 'reranker', 'generative_reranker'])
def test_token_level_tasks_stay_micro_batchable(task):
    assert get_task_spec(task).micro_batchable is True


def test_none_means_the_causal_lm_default():
    assert get_task_spec(None) is TASKS['causal_lm']
    assert get_task_spec(None).micro_batchable is True


def test_unknown_task_fails_loudly():
    with pytest.raises(ValueError, match='Unknown task'):
        get_task_spec('bogus')


def test_collated_probe_records_every_convertible_column(tmp_path, monkeypatch):
    monkeypatch.setenv('TWINKLE_COLLATED_PROBE', str(tmp_path))
    inputs = {'input_ids': torch.tensor([[1, 2, 0]]),
              'attention_mask': torch.tensor([[1, 1, 0]]),
              'custom_scores': [1.0, 2.0, 0.0],   # arbitrary name, numeric list
              'raw_ids': [[3, 4]],                # nested list converts too
              'text': ['not numeric']}            # non-numeric: skipped, key still listed
    _record_collated(inputs, 'right')
    files = sorted(tmp_path.glob('collated.*.pt'))
    assert len(files) == 1
    saved = torch.load(files[0], weights_only=True)
    assert 'custom_scores' in saved['tensors']
    torch.testing.assert_close(saved['tensors']['custom_scores'], torch.tensor([1.0, 2.0, 0.0]))
    assert 'raw_ids' in saved['tensors']
    assert 'text' not in saved['tensors']
    assert saved['scalars']['keys']['text'] == 'list'
    assert saved['scalars']['rows'] == 1
    assert saved['scalars']['padding_side'] == 'right'


def test_collated_probe_is_a_noop_without_the_env(tmp_path, monkeypatch):
    monkeypatch.delenv('TWINKLE_COLLATED_PROBE', raising=False)
    _record_collated({'input_ids': torch.tensor([[1]])}, 'left')
    assert list(tmp_path.iterdir()) == []
