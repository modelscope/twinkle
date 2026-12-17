# Copyright (c) ModelScope Contributors. All rights reserved.
from collections.abc import Iterator
from typing import Any

import pytest

from twinkle_agentic.async_rl import StreamingGRPOTrainer


def _facts(
    *,
    final: bool,
    chunk: int = 0,
    step: int = 0,
    rows: int = 2,
    streaming: bool = True,
    scores: list[dict[str, Any]] | None = None,
    lengths: list[int] | None = None,
    episodes: list[str] | None = None,
    versions: list[int] | None = None,
) -> dict[str, Any]:
    lengths = lengths or list(range(10, 10 + rows))
    scores = scores if scores is not None else [{'value': index} for index in range(rows)]
    episodes = episodes or [f'ep-{step}-{chunk}-{index}' for index in range(rows)]
    versions = versions or [step]
    return {
        'num_rows': rows,
        'episode_ids': episodes,
        'prompt_lengths': [4] * rows,
        'response_lengths': lengths,
        'response_length_min': min(lengths),
        'response_length_max': max(lengths),
        'response_length_sum': sum(lengths),
        'policy_versions': versions,
        'truncated': [False] * rows,
        'num_truncated': 0,
        'turns': [1] * rows,
        'version_spans': [0] * rows,
        'scores': scores,
        'streaming': streaming,
        'streaming_final': final if streaming else True,
        'streaming_step': step if streaming else None,
        'streaming_chunk': chunk if streaming else None,
        'streaming_chunk_rows': rows if streaming else None,
        'streaming_chunk_groups': rows if streaming else None,
        'streaming_step_groups': None,
        'streaming_step_rows': sum(range(10, 10 + rows)) if streaming else None,
    }


class _Driver:
    def __init__(self, batches: list[tuple[list[dict[str, Any]], dict[str, Any]]], error: Exception | None = None):
        self.batches = batches
        self.error = error
        self.aborted = 0
        self.committed = 0

    def __iter__(self) -> Iterator[tuple[list[dict[str, Any]], dict[str, Any]]]:
        yield from self.batches
        if self.error is not None:
            raise self.error

    def abort_streaming_step(self) -> None:
        self.aborted += 1

    def commit_streaming_step(self) -> None:
        self.committed += 1


class _Model:
    def __init__(self, *, fail_clip: bool = False):
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.cancel_calls = 0
        self.fail_clip = fail_clip

    def forward_backward(self, **kwargs) -> None:
        self.calls.append(('forward_backward', kwargs))

    def clip_grad_and_step(self, **kwargs) -> None:
        self.calls.append(('clip_grad_and_step', kwargs))
        if self.fail_clip:
            raise RuntimeError('optimizer failed')

    def cancel_streaming_update(self, **kwargs) -> None:
        self.cancel_calls += 1
        self.calls.append(('cancel_streaming_update', kwargs))


def _advantage(rows, facts, optimizer_step):
    assert optimizer_step == int(facts.get('streaming_step') or 0)
    return rows, {'zero_advantage_rows': float(all(row.get('reward', 0) == 0 for row in rows))}


def test_trainer_consumes_chunks_and_yields_one_completed_update():
    batches = [
        ([{'id': 1, 'reward': 1}], _facts(final=False, chunk=0, rows=1, lengths=[10], episodes=['a'])),
        ([{'id': 2, 'reward': 0}], _facts(final=False, chunk=1, rows=2, lengths=[20, 21],
                                          episodes=['b', 'c'], scores=[{'value': 1}, {'value': 2}])),
        ([{'id': 3, 'reward': 2}], _facts(final=True, chunk=2, rows=1, lengths=[30], episodes=['d'],
                                         scores=[{'value': 3}], versions=[0])),
    ]
    driver, model = _Driver(batches), _Model()
    trainer = StreamingGRPOTrainer(
        driver,
        model,
        _advantage,
        micro_batch_size=2,
        max_grad_norm=0.5,
        adapter_name='actor',
    )

    updates = list(trainer)

    assert len(updates) == 1
    update = updates[0]
    assert update.updated is True
    assert update.optimizer_step == 1
    assert update.facts['num_rows'] == 4
    assert update.facts['response_lengths'] == [10, 20, 21, 30]
    assert update.facts['scores'] == [{'value': 0}, {'value': 1}, {'value': 2}, {'value': 3}]
    assert update.facts['streaming_chunks'] == 3
    assert update.facts['streaming_step_rows'] == 4
    assert model.calls == [
        ('forward_backward', {
            'inputs': [{'id': 1, 'reward': 1}],
            'micro_batch_size': 2,
            'adapter_name': 'actor',
            'streaming': True,
            'finalize_gradients': False,
        }),
        ('forward_backward', {
            'inputs': [{'id': 2, 'reward': 0}],
            'micro_batch_size': 2,
            'adapter_name': 'actor',
            'streaming': True,
            'finalize_gradients': False,
        }),
        ('forward_backward', {
            'inputs': [{'id': 3, 'reward': 2}],
            'micro_batch_size': 2,
            'adapter_name': 'actor',
            'streaming': True,
            'finalize_gradients': True,
        }),
        ('clip_grad_and_step', {'max_grad_norm': 0.5, 'adapter_name': 'actor'}),
    ]
    assert driver.aborted == 0
    assert driver.committed == 1
    assert model.cancel_calls == 0


def test_trainer_skips_zero_advantage_batch_without_model_call():
    driver = _Driver([
        ([{'id': 1, 'reward': 0}], _facts(final=True, rows=1, lengths=[10], streaming=False)),
    ])
    model = _Model()
    updates = list(StreamingGRPOTrainer(driver, model, _advantage))
    assert len(updates) == 1
    assert updates[0].updated is False
    assert updates[0].optimizer_step == 0
    assert model.calls == []
    assert driver.committed == 0


def test_trainer_skips_all_zero_chunked_step_after_cancelling_partial_gradients():
    driver = _Driver([
        ([{'id': 1, 'reward': 0}], _facts(final=False, chunk=0, rows=1, lengths=[10])),
        ([{'id': 2, 'reward': 0}], _facts(final=True, chunk=1, rows=1, lengths=[20])),
    ])
    model = _Model()
    updates = list(StreamingGRPOTrainer(driver, model, _advantage))
    assert len(updates) == 1
    assert updates[0].updated is False
    assert updates[0].facts['num_rows'] == 2
    assert model.cancel_calls == 1
    assert [name for name, _ in model.calls] == ['forward_backward', 'cancel_streaming_update']
    assert driver.aborted == 0
    assert driver.committed == 1


def test_trainer_aborts_partial_driver_and_model_on_chunk_failure():
    driver = _Driver([
        ([{'id': 1, 'reward': 1}], _facts(final=False, rows=1, lengths=[10])),
    ], error=RuntimeError('driver failed'))
    model = _Model()
    with pytest.raises(RuntimeError, match='driver failed'):
        list(StreamingGRPOTrainer(driver, model, _advantage))
    assert model.cancel_calls == 1
    assert driver.aborted == 1
    assert driver.committed == 0


def test_trainer_rolls_back_both_transactions_when_optimizer_step_fails():
    driver = _Driver([
        ([{'id': 1, 'reward': 1}], _facts(final=False, chunk=0, rows=1, lengths=[10])),
        ([{'id': 2, 'reward': 1}], _facts(final=True, chunk=1, rows=1, lengths=[20])),
    ])
    model = _Model(fail_clip=True)
    with pytest.raises(RuntimeError, match='optimizer failed'):
        list(StreamingGRPOTrainer(driver, model, _advantage))
    assert model.cancel_calls == 1
    assert driver.aborted == 1
    assert driver.committed == 0


def test_trainer_commits_a_skipped_single_chunk_streaming_target():
    driver = _Driver([
        ([{'id': 1, 'reward': 0}], _facts(final=True, rows=1, lengths=[10])),
    ])
    model = _Model()
    updates = list(StreamingGRPOTrainer(driver, model, _advantage))
    assert updates[0].updated is False
    assert model.calls == []
    assert driver.committed == 1
    assert driver.aborted == 0


def test_trainer_rejects_transaction_overrides_in_forward_kwargs():
    with pytest.raises(ValueError, match='finalize_gradients'):
        StreamingGRPOTrainer(
            _Driver([]),
            _Model(),
            _advantage,
            forward_kwargs={'finalize_gradients': True},
        )
