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
ADAPTER_NAME = 'loud-failure-test'
# global_rank= attribution exists only on the Megatron backend (nccl_safe_megatron);
# gate the rank assertion on BACKEND so transformers runs are safe.
BACKEND = os.environ.get('TWINKLE_TEST_BACKEND', 'megatron')


def _init_client():
    from peft import LoraConfig
    from twinkle_client import init_twinkle_client
    from twinkle_client.model import MultiLoraTransformersModel

    init_twinkle_client(base_url=SERVER_URL, api_key='EMPTY_TOKEN')
    model = MultiLoraTransformersModel(model_id=f'ms://{BASE_MODEL}')
    model.add_adapter_to_model(
        adapter_name=ADAPTER_NAME,
        config=LoraConfig(r=16, target_modules=['q_proj', 'v_proj']),
        # GA>=2 required: GA=1 syncs DDP every backward, so a mid-iteration failure can
        # poison the reducer; GA=2 accumulates under no_sync, keeping recovery clean.
        gradient_accumulation_steps=2,
    )
    model.set_loss('GRPOLoss', init_args={'epsilon': 0.2})
    model.set_optimizer('Adam', lr=1e-5)
    model.set_template('Qwen3_5Template')
    model.set_processor('InputProcessor', padding_side='right')
    return model


def _make_inputs(batch_size=4, seq_len=64, completion_len=32, *, bad_old_logps_len=None):
    prompt_len = seq_len - completion_len
    features, old_logps, advantages = [], [], []
    for _ in range(batch_size):
        features.append({
            'input_ids': list(range(1, seq_len + 1)),
            'labels': [-100] * prompt_len + list(range(100, 100 + completion_len)),
            'attention_mask': [1] * seq_len,
            'position_ids': list(range(seq_len)),
        })
        n = bad_old_logps_len if bad_old_logps_len is not None else completion_len
        old_logps.append(np.random.randn(n).tolist())
        advantages.append(float(np.random.randn()))
    return features, old_logps, advantages


def test_failure_is_terminal_then_valid_request_succeeds():
    """A malformed request fails loudly, a subsequent valid one succeeds."""
    model = _init_client()

    bad_features, bad_old_logps, bad_adv = _make_inputs(bad_old_logps_len=5)
    start = time.time()
    with pytest.raises(Exception) as caught:
        model.forward_backward(
            inputs=bad_features, adapter_name=ADAPTER_NAME, old_logps=bad_old_logps, advantages=bad_adv)
    message = str(caught.value)
    # The failure must be loud and descriptive (not a silent zero-loss success):
    # the deliberate old_logps/completion length mismatch surfaces on both backends.
    assert 'mismatch' in message, message
    # Megatron additionally attributes the failure to a global rank via nccl_safe_megatron.
    if BACKEND == 'megatron':
        assert 'global_rank=' in message, message
    assert time.time() - start < TIMEOUT, 'malformed request must fail fast, not hang (NCCL)'

    good_features, good_old_logps, good_adv = _make_inputs()
    result = model.forward_backward(
        inputs=good_features, adapter_name=ADAPTER_NAME, old_logps=good_old_logps, advantages=good_adv)
    assert result is not None
