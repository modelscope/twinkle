# Copyright (c) ModelScope Contributors. All rights reserved.
"""Rollout-side spec-decode counters: what the stat logger folds in, and what a drain returns.

vLLM hands drafts/accepts to the stat-logger channel per scheduler step, never per request, so
these counters are the only in-process signal that a spec rollout is still paying off. The tests
pin the ratio definitions and -- the part that actually bites -- that a drain resets, because a
cumulative read would report a monotonically rising "acceptance" that never falls again.
"""

from __future__ import annotations

from types import SimpleNamespace as NS

import pytest

from twinkle.sampler.vllm_sampler.spec_metrics import (record_spec_decoding, reset_spec_decode_metrics,
                                                       spec_decode_metrics)


@pytest.fixture(autouse=True)
def _clean():
    reset_spec_decode_metrics()
    yield
    reset_spec_decode_metrics()


def _stats(drafts, accepts, verifies):
    return NS(num_draft_tokens=drafts, num_accepted_tokens=accepts, num_drafts=verifies)


def test_nothing_recorded_drains_to_empty():
    assert spec_decode_metrics() == {}


def test_a_step_is_folded_into_the_two_ratios():
    record_spec_decoding(_stats(40, 20, 10))
    metrics = spec_decode_metrics()
    assert metrics['spec_draft_tokens'] == 40
    assert metrics['spec_accept_tokens'] == 20
    assert metrics['spec_verify_steps'] == 10
    assert metrics['spec_accept_rate'] == pytest.approx(0.5)
    # 20 accepted + 10 bonus tokens per 10 verify steps.
    assert metrics['spec_accept_length'] == pytest.approx(3.0)


def test_steps_accumulate_until_a_drain():
    record_spec_decoding(_stats(10, 5, 5))
    record_spec_decoding(_stats(30, 5, 15))
    assert spec_decode_metrics()['spec_accept_rate'] == pytest.approx(10 / 40)


def test_a_drain_resets_the_window():
    record_spec_decoding(_stats(10, 5, 5))
    spec_decode_metrics()
    assert spec_decode_metrics() == {}


def test_a_drain_can_be_read_without_resetting():
    record_spec_decoding(_stats(10, 5, 5))
    assert spec_decode_metrics(reset=False) == spec_decode_metrics(reset=False)


def test_a_none_or_empty_step_changes_nothing():
    """Most steps of a spec run carry no stats (no request ran that step); they must not raise."""
    record_spec_decoding(None)
    record_spec_decoding(_stats(0, 0, 0))
    assert spec_decode_metrics() == {}


def test_the_stat_logger_feeds_the_same_counters():
    """``spec_decode_stat_logger`` is what AsyncLLM calls once per step; wire it to the drain."""
    pytest.importorskip('vllm')
    from twinkle.sampler.vllm_sampler.spec_metrics import spec_decode_stat_logger

    logger = spec_decode_stat_logger(vllm_config=NS(speculative_config=NS(method='mtp')), engine_index=0)
    logger.record(NS(spec_decoding_stats=_stats(8, 4, 4)), iteration_stats=None)
    logger.record(NS(spec_decoding_stats=None), iteration_stats=None)  # a non-spec step
    assert spec_decode_metrics()['spec_draft_tokens'] == 8