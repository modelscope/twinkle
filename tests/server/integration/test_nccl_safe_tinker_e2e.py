# Copyright (c) ModelScope Contributors. All rights reserved.
"""Requires a GPU Ray cluster and a server with queue_config.execution_timeout=30.

Set TWINKLE_TEST_GPU_E2E=1; backend via TWINKLE_TEST_BACKEND.
"""
from __future__ import annotations

import os
import time

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get('TWINKLE_TEST_GPU_E2E', '0') != '1',
    reason='Set TWINKLE_TEST_GPU_E2E=1 to run real GPU E2E tests (requires running server)',
)

BASE_MODEL = 'Qwen/Qwen3.5-4B'
SERVER_URL = os.environ.get('TWINKLE_SERVER_URL', 'http://localhost:9000')
EXECUTION_TIMEOUT = float(os.environ.get('TWINKLE_TEST_EXECUTION_TIMEOUT', '30'))
TIMEOUT = EXECUTION_TIMEOUT + 15
# global_rank= attribution exists only on the Megatron backend (nccl_safe_megatron);
# gate the rank assertion on BACKEND so transformers runs are safe.
BACKEND = os.environ.get('TWINKLE_TEST_BACKEND', 'megatron')


def _init_client():
    os.environ['TINKER_BASE_URL'] = SERVER_URL
    os.environ['TWINKLE_SERVER_TOKEN'] = 'EMPTY_TOKEN'
    from twinkle_client import init_tinker_client
    init_tinker_client()
    from tinker import ServiceClient
    return ServiceClient().create_lora_training_client(base_model=BASE_MODEL, rank=16)


def _make_datum(seq_len=64, completion_len=32, *, bad_logprobs_len=None):
    from tinker import types
    prompt_len = seq_len - completion_len
    input_tokens = list(range(1, seq_len + 1))
    target_tokens = [0] * prompt_len + list(range(100, 100 + completion_len))
    weights = [0] * prompt_len + [1] * completion_len
    n = bad_logprobs_len if bad_logprobs_len is not None else completion_len
    padded_logprobs = [0.0] * prompt_len + np.random.randn(n).astype(np.float32).tolist()
    advantage = float(np.random.randn())
    return types.Datum(
        model_input=types.ModelInput.from_ints(input_tokens),
        loss_fn_inputs={
            'target_tokens': target_tokens,
            'weights': weights,
            'logprobs': types.TensorData.from_numpy(np.array(padded_logprobs, dtype=np.float32)),
            'advantages': types.TensorData.from_numpy(
                np.array([0.0] * prompt_len + [advantage] * completion_len, dtype=np.float32)),
        },
    )


def _assert_recovery_terminal(tc) -> None:
    """Require success on Megatron; Transformers may fail loudly after DDP poisoning."""
    from tinker import types
    from tinker._exceptions import RequestFailedError

    request = tc.forward_backward([_make_datum() for _ in range(4)], 'importance_sampling')
    if BACKEND == 'megatron':
        assert request.result() is not None
        tc.optim_step(types.AdamParams(learning_rate=1e-5)).result()
        return
    try:
        assert request.result(timeout=TIMEOUT) is not None
        tc.optim_step(types.AdamParams(learning_rate=1e-5)).result()
    except RequestFailedError as exc:
        assert exc.category is types.RequestErrorCategory.Server


def test_failure_is_terminal_then_valid_request_succeeds():
    """A malformed request fails loudly (terminal), a subsequent valid one succeeds."""
    from tinker import types
    from tinker._exceptions import RequestFailedError
    tc = _init_client()

    # Deliberately malformed: logprobs length inconsistent with the completion.
    bad = [_make_datum(bad_logprobs_len=5) for _ in range(4)]
    start = time.time()
    with pytest.raises(RequestFailedError) as caught:
        tc.forward_backward(bad, 'importance_sampling').result(timeout=TIMEOUT)
    assert caught.value.category is types.RequestErrorCategory.Server
    assert time.time() - start < TIMEOUT, 'malformed request must fail fast, not hang (NCCL)'

    # Megatron must recover successfully; the Transformers path runs forward/loss/backward
    # separately, so only a terminal state is guaranteed after a mid-iteration failure.
    _assert_recovery_terminal(tc)


def test_partial_rank_failure_is_terminal_then_recovers():
    from tinker import types
    from tinker._exceptions import RequestFailedError
    tc = _init_client()

    batch = [_make_datum() for _ in range(4)]
    batch[0] = _make_datum(bad_logprobs_len=5)
    start = time.time()
    with pytest.raises(RequestFailedError) as caught:
        tc.forward_backward(batch, 'importance_sampling').result(timeout=TIMEOUT)
    assert caught.value.category is types.RequestErrorCategory.Server
    # Megatron attributes the failure to a global rank via nccl_safe_megatron;
    # the transformers backend has no such annotation.
    if BACKEND == 'megatron':
        assert 'global_rank=' in str(caught.value)
    assert time.time() - start < TIMEOUT

    _assert_recovery_terminal(tc)
