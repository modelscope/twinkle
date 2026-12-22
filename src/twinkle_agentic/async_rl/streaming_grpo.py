# Copyright (c) ModelScope Contributors. All rights reserved.
"""GRPO update orchestration over a StreamingDriver.

The trainer keeps the chunked optimizer transaction internal: callers receive one
``StreamingUpdate`` per completed optimizer step, never partial chunk state.
"""
from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Any

from twinkle.utils import get_logger

logger = get_logger()

_LIST_FACT_FIELDS = (
    'episode_ids',
    'prompt_lengths',
    'response_lengths',
    'truncated',
    'turns',
    'version_spans',
    'scores',
)


@dataclass(frozen=True)
class StreamingUpdate:
    """One completed GRPO optimizer update."""
    optimizer_step: int
    facts: dict[str, Any]
    advantage: list[dict[str, Any]] = field(default_factory=list)
    updated: bool = True


def _merge_facts(parts: list[dict[str, Any]]) -> dict[str, Any]:
    """Merge chunk facts into one target-step record without retaining trajectories."""
    if len(parts) == 1:
        merged = dict(parts[0])
        merged['num_rows'] = int(merged.get('num_rows') or 0)
        merged['streaming'] = bool(merged.get('streaming', False))
        if merged['streaming']:
            merged['streaming_final'] = True
            merged['streaming_chunks'] = 1
        return merged

    merged = dict(parts[-1])
    for key in _LIST_FACT_FIELDS:
        values: list[Any] = []
        for part in parts:
            values.extend(part.get(key) or [])
        merged[key] = values
    merged['policy_versions'] = sorted(
        {int(version)
         for part in parts
         for version in (part.get('policy_versions') or [])})
    merged['num_rows'] = sum(int(part.get('num_rows') or 0) for part in parts)
    merged['num_truncated'] = sum(int(part.get('num_truncated') or 0) for part in parts)
    lengths = merged['response_lengths']
    merged['response_length_min'] = min(lengths) if lengths else 0
    merged['response_length_max'] = max(lengths) if lengths else 0
    merged['response_length_sum'] = sum(lengths)
    merged['streaming'] = any(bool(part.get('streaming', False)) for part in parts)
    merged['streaming_final'] = True
    merged['streaming_chunks'] = sum(bool(part.get('streaming', False)) for part in parts)
    merged['streaming_step'] = parts[-1].get('streaming_step')
    merged['streaming_step_groups'] = parts[-1].get('streaming_step_groups')
    merged['streaming_step_rows'] = merged['num_rows']
    return merged


class StreamingGRPOTrainer:
    """Consume StreamingDriver chunks and yield only completed optimizer updates.

    ``advantage_fn`` is called once per delivered chunk with
    ``(rows, facts, optimizer_step)`` and must return ``(rows, summary)``.  The
    driver decides whether chunks are used; this trainer reads the facts produced
    by it, forwards the final chunk through one optimizer step, and hides the
    model-side transaction flags from the training loop.

    If ``skip_zero_advantage`` is true, an all-zero advantage batch does not
    update parameters.  In chunked mode this decision is made over the complete
    target step; the accumulated partial gradients are discarded before the
    optimizer step when every chunk is zero.
    """

    def __init__(
        self,
        driver: Any,
        model: Any,
        advantage_fn: Callable[[list[Any], dict[str, Any], int], tuple[list[Any], dict[str, Any]]],
        *,
        micro_batch_size: int | None = None,
        max_grad_norm: float = 1.0,
        optimizer_step: int = 0,
        skip_zero_advantage: bool = True,
        adapter_name: str | None = None,
        forward_kwargs: dict[str, Any] | None = None,
    ):
        if optimizer_step < 0:
            raise ValueError(f'optimizer_step must be non-negative, got {optimizer_step}')
        self.driver = driver
        self.model = model
        self.advantage_fn = advantage_fn
        self.micro_batch_size = micro_batch_size
        self.max_grad_norm = float(max_grad_norm)
        self.optimizer_step = int(optimizer_step)
        self.skip_zero_advantage = bool(skip_zero_advantage)
        self.adapter_name = adapter_name
        self.forward_kwargs = dict(forward_kwargs or {})
        reserved = {'inputs', 'streaming', 'finalize_gradients'}.intersection(self.forward_kwargs)
        if reserved:
            raise ValueError(f'forward_kwargs cannot override transaction fields: {", ".join(sorted(reserved))}.')
        self._consumed = False

    def _model_kwargs(self) -> dict[str, Any]:
        values = dict(self.forward_kwargs)
        if self.micro_batch_size is not None:
            values.setdefault('micro_batch_size', self.micro_batch_size)
        if self.adapter_name is not None:
            values.setdefault('adapter_name', self.adapter_name)
        return values

    def _step_kwargs(self) -> dict[str, Any]:
        values: dict[str, Any] = {'max_grad_norm': self.max_grad_norm}
        if self.adapter_name is not None:
            values['adapter_name'] = self.adapter_name
        return values

    def _cancel_model(self) -> bool:
        cancel = getattr(self.model, 'cancel_streaming_update', None)
        if cancel is None:
            return True
        try:
            if self.adapter_name is None:
                cancel()
            else:
                cancel(adapter_name=self.adapter_name)
            return True
        except Exception as exc:  # cleanup must not hide the original error
            logger.warning('failed to discard incomplete streaming gradients: %s', exc)
            return False

    def _abort_driver(self) -> None:
        abort = getattr(self.driver, 'abort_streaming_step', None)
        if abort is None:
            return
        try:
            abort()
        except Exception as exc:
            logger.warning('failed to return streaming chunks to the driver: %s', exc)

    def _commit_driver(self) -> None:
        commit = getattr(self.driver, 'commit_streaming_step', None)
        if commit is None:
            return
        try:
            commit()
        except Exception as exc:
            # The driver auto-commits a completed target on its next pull, and the optimizer
            # update already succeeded here, so this must not trigger a rollback/replay.
            logger.warning('failed to explicitly commit streaming chunks; driver will auto-commit: %s', exc)

    def __iter__(self) -> Iterator[StreamingUpdate]:
        if self._consumed:
            raise RuntimeError('StreamingGRPOTrainer serves one iteration per instance.')
        self._consumed = True
        pending_facts: list[dict[str, Any]] = []
        pending_advantages: list[dict[str, Any]] = []
        all_zero = True
        driver_open = False
        model_open = False
        try:
            for rows, facts in self.driver:
                streaming = bool(facts.get('streaming', False))
                final = bool(facts.get('streaming_final', True)) if streaming else True
                if streaming:
                    driver_open = True
                rows, summary = self.advantage_fn(rows, facts, self.optimizer_step)
                chunk_zero = bool(summary.get('zero_advantage_rows') == 1.0)
                all_zero = all_zero and chunk_zero
                pending_facts.append(facts)
                pending_advantages.append(summary)

                skip = bool(self.skip_zero_advantage and final and all_zero)
                if streaming:
                    if skip:
                        if model_open and not self._cancel_model():
                            raise RuntimeError('failed to discard partial gradients for a zero-advantage update')
                        model_open = False
                        driver_open = False
                        self._commit_driver()
                        merged = _merge_facts(pending_facts)
                        update = StreamingUpdate(
                            optimizer_step=self.optimizer_step,
                            facts=merged,
                            advantage=pending_advantages,
                            updated=False,
                        )
                        pending_facts.clear()
                        pending_advantages.clear()
                        all_zero = True
                        yield update
                        continue
                    model_open = True
                    self.model.forward_backward(
                        inputs=rows,
                        streaming=True,
                        finalize_gradients=final,
                        **self._model_kwargs(),
                    )
                    if not final:
                        continue
                elif skip:
                    merged = _merge_facts(pending_facts)
                    update = StreamingUpdate(
                        optimizer_step=self.optimizer_step,
                        facts=merged,
                        advantage=pending_advantages,
                        updated=False,
                    )
                    pending_facts.clear()
                    pending_advantages.clear()
                    all_zero = True
                    yield update
                    continue
                else:
                    model_open = True
                    self.model.forward_backward(inputs=rows, **self._model_kwargs())

                self.model.clip_grad_and_step(**self._step_kwargs())
                model_open = False
                if streaming:
                    driver_open = False
                    self._commit_driver()
                self.optimizer_step += 1
                merged = _merge_facts(pending_facts)
                update = StreamingUpdate(
                    optimizer_step=self.optimizer_step,
                    facts=merged,
                    advantage=pending_advantages,
                    updated=True,
                )
                pending_facts.clear()
                pending_advantages.clear()
                all_zero = True
                yield update
        except BaseException:
            if model_open:
                self._cancel_model()
            if driver_open:
                self._abort_driver()
            raise


__all__ = ['StreamingGRPOTrainer', 'StreamingUpdate']
