# Copyright (c) ModelScope Contributors. All rights reserved.
"""Rollout-side speculative-decoding acceptance counters.

vLLM reports drafts/accepts per scheduler step through its stat-logger channel, never on
``RequestOutput``, so this registers a logger there and drains one process-wide accumulator.
Counters are engine-wide because upstream keeps no per-request stats; ``accept_length`` is
therefore ``1 + accepted / verify_steps``.
"""

from __future__ import annotations
import threading
from typing import Any

#: The counters every consumer reads. Kept as plain ints in one dict so a drain is one swap.
_COUNTERS = ('spec_draft_tokens', 'spec_accept_tokens', 'spec_verify_steps')

_lock = threading.Lock()
_totals: dict[str, int] = dict.fromkeys(_COUNTERS, 0)


def record_spec_decoding(spec_stats: Any) -> None:
    """Fold one step's ``SpecDecodingStats`` into the process totals (a no-op for ``None``)."""
    if spec_stats is None:
        return
    drafts = int(getattr(spec_stats, 'num_draft_tokens', 0) or 0)
    accepts = int(getattr(spec_stats, 'num_accepted_tokens', 0) or 0)
    verifies = int(getattr(spec_stats, 'num_drafts', 0) or 0)
    if drafts <= 0 and verifies <= 0:
        return
    with _lock:
        _totals['spec_draft_tokens'] += drafts
        _totals['spec_accept_tokens'] += accepts
        _totals['spec_verify_steps'] += verifies


def spec_decode_metrics(reset: bool = True) -> dict[str, float]:
    """Draft/accept counters since the previous call plus the derived ratios; ``{}`` when empty."""
    with _lock:
        totals = dict(_totals)
        if reset:
            for key in _COUNTERS:
                _totals[key] = 0
    drafts, accepts, verifies = (totals[key] for key in _COUNTERS)
    if drafts <= 0 and verifies <= 0:
        return {}
    metrics: dict[str, float] = dict(totals)
    metrics['spec_accept_rate'] = accepts / drafts if drafts > 0 else 0.0
    # Each verify step also emits its own bonus token.
    metrics['spec_accept_length'] = 1.0 + accepts / verifies if verifies > 0 else 0.0
    return metrics


def reset_spec_decode_metrics() -> None:
    """Drop the accumulated counters (a fresh engine starts from zero)."""
    with _lock:
        for key in _COUNTERS:
            _totals[key] = 0


def spec_decode_stat_logger(vllm_config: Any, engine_index: int = 0) -> Any:
    """Factory for ``AsyncLLM(stat_loggers=...)``; vLLM is imported here so client-only processes stay clean."""
    from vllm.v1.metrics.loggers import StatLoggerBase

    class _SpecDecodeStatLogger(StatLoggerBase):

        def __init__(self, vllm_config: Any, engine_index: int = 0):
            self.vllm_config = vllm_config
            self.engine_index = engine_index

        def record(
            self,
            scheduler_stats: Any | None,
            iteration_stats: Any | None,
            mm_cache_stats: Any | None = None,
            engine_idx: int | None = 0,
        ) -> None:
            record_spec_decoding(getattr(scheduler_stats, 'spec_decoding_stats', None))

        def log_engine_initialized(self) -> None:
            reset_spec_decode_metrics()

    return _SpecDecodeStatLogger(vllm_config, engine_index)
