# Copyright (c) ModelScope Contributors. All rights reserved.
import importlib.util
import socket

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torch.nn.functional as F

from twinkle.kernel.ops.fused_linear_selective_log_softmax import (chunked_fused_linear_selective_log_softmax,
                                                                   fused_linear_selective_log_softmax)
from twinkle.kernel.ops.fused_linear_selective_log_softmax.functional import _should_use_npu_fused_kernel

try:
    import torch_npu  # noqa: F401
    _NPU_OK = torch.npu.is_available()
except (ImportError, RuntimeError):
    _NPU_OK = False


def _tolerances(dtype):
    return (1.6e-2, 1e-2) if dtype == torch.bfloat16 else (1e-4, 1e-5)


def _native(x, weight, targets, temperature, return_entropy):
    logits = F.linear(x, weight).div(temperature).float()
    logsumexp = torch.logsumexp(logits, dim=-1)
    logps = torch.gather(logits, -1, targets.unsqueeze(-1)).squeeze(-1) - logsumexp
    if not return_entropy:
        return logps
    entropies = logsumexp - (logits.softmax(-1) * logits).sum(-1)
    return logps, entropies


def _check_forward_backward(device, dtype, return_entropy, shape=(17, 12, 5000), seed=2026):
    rows, hidden, vocab = shape
    torch.manual_seed(seed)
    if device == 'npu':
        torch.npu.manual_seed(seed)
    x = torch.randn(rows, hidden, device=device, dtype=dtype, requires_grad=True)
    weight = torch.randn(vocab, hidden, device=device, dtype=dtype, requires_grad=True)
    targets = torch.randint(0, vocab, (rows, ), device=device)
    actual = fused_linear_selective_log_softmax(x, weight, targets, 1.7, return_entropy)
    expected = _native(x, weight, targets, 1.7, return_entropy)
    actual_outputs = actual if return_entropy else (actual, )
    expected_outputs = expected if return_entropy else (expected, )
    rtol, atol = _tolerances(dtype)
    for actual_output, expected_output in zip(actual_outputs, expected_outputs):
        assert actual_output.dtype == torch.float32
        torch.testing.assert_close(actual_output, expected_output, rtol=rtol, atol=atol)
    output_grads = [torch.randn_like(output) for output in actual_outputs]
    actual_grads = torch.autograd.grad(actual, (x, weight), output_grads)
    expected_grads = torch.autograd.grad(expected, (x, weight), output_grads)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads):
        torch.testing.assert_close(actual_grad, expected_grad, rtol=rtol, atol=atol)


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
@pytest.mark.parametrize('return_entropy', [False, True])
def test_reference_matches_native(dtype, return_entropy):
    _check_forward_backward('cpu', dtype, return_entropy)


@pytest.mark.parametrize(
    ('device_type', 'dtype', 'triton_available', 'expected'),
    [
        ('npu', torch.bfloat16, True, True),
        ('npu', torch.bfloat16, False, False),
        ('npu', torch.float32, True, False),
        ('cpu', torch.bfloat16, True, False),
    ],
)
def test_npu_fused_kernel_requires_triton(monkeypatch, device_type, dtype, triton_available, expected):
    def fake_find_spec(name):
        assert name == 'triton'
        return object() if triton_available else None

    monkeypatch.setattr(importlib.util, 'find_spec', fake_find_spec)

    assert _should_use_npu_fused_kernel(device_type, dtype) is expected


@pytest.mark.skipif(not _NPU_OK, reason='torch_npu unavailable')
def test_npu_bf16_without_triton_falls_back_to_reference(monkeypatch):
    monkeypatch.setattr(importlib.util, 'find_spec', lambda name: None)

    _check_forward_backward('npu', torch.bfloat16, True, shape=(8, 16, 97))


@pytest.mark.skipif(not _NPU_OK, reason='torch_npu unavailable')
@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
@pytest.mark.parametrize('return_entropy', [False, True])
@pytest.mark.parametrize('shape', [(1, 8, 31), (37, 24, 257), (17, 12, 5000)])
def test_npu_matches_native(shape, dtype, return_entropy):
    _check_forward_backward('npu', dtype, return_entropy, shape)


@pytest.mark.skipif(not _NPU_OK, reason='torch_npu unavailable')
def test_npu_entropy_only_backward():
    x = torch.randn(8, 16, device='npu', dtype=torch.bfloat16, requires_grad=True)
    weight = torch.randn(97, 16, device='npu', dtype=torch.bfloat16, requires_grad=True)
    targets = torch.randint(0, 97, (8, ), device='npu')
    _, entropies = fused_linear_selective_log_softmax(x, weight, targets, return_entropy=True)
    _, expected = _native(x, weight, targets, 1.0, True)
    grad = torch.randn_like(entropies)
    actual = torch.autograd.grad(entropies, (x, weight), grad)
    wanted = torch.autograd.grad(expected, (x, weight), grad)
    for actual_grad, expected_grad in zip(actual, wanted):
        torch.testing.assert_close(actual_grad, expected_grad, rtol=1.6e-2, atol=1e-2)


@pytest.mark.skipif(not _NPU_OK, reason='torch_npu unavailable')
def test_npu_mixed_precision_matches_native():
    x = torch.randn(8, 16, device='npu', dtype=torch.float32, requires_grad=True)
    weight = torch.randn(97, 16, device='npu', dtype=torch.bfloat16, requires_grad=True)
    targets = torch.randint(0, 97, (8, ), device='npu')
    actual = fused_linear_selective_log_softmax(x, weight, targets, return_entropy=True)
    expected = _native(x.to(torch.bfloat16), weight, targets, 1.0, True)
    output_grads = [torch.randn_like(output) for output in actual]
    for actual_output, expected_output in zip(actual, expected):
        torch.testing.assert_close(actual_output, expected_output, rtol=1.6e-2, atol=1e-2)
    actual_grads = torch.autograd.grad(actual, (x, weight), output_grads)
    expected_grads = torch.autograd.grad(expected, (x, weight), output_grads)
    assert actual_grads[0].dtype == torch.float32
    for actual_grad, expected_grad in zip(actual_grads, expected_grads):
        torch.testing.assert_close(actual_grad, expected_grad, rtol=1.6e-2, atol=1e-2)


@pytest.mark.skipif(not _NPU_OK, reason='torch_npu unavailable')
def test_npu_frozen_weight_skips_weight_gradient():
    x = torch.randn(8, 16, device='npu', dtype=torch.bfloat16, requires_grad=True)
    weight = torch.randn(97, 16, device='npu', dtype=torch.bfloat16)
    targets = torch.randint(0, 97, (8, ), device='npu')
    logps = fused_linear_selective_log_softmax(x, weight, targets)
    expected = _native(x, weight, targets, 1.0, False)
    grad = torch.randn_like(logps)
    grad_x, = torch.autograd.grad(logps, x, grad)
    expected_grad_x, = torch.autograd.grad(expected, x, grad)

    torch.testing.assert_close(logps, expected, rtol=1.6e-2, atol=1e-2)
    torch.testing.assert_close(grad_x, expected_grad_x, rtol=1.6e-2, atol=1e-2)


@pytest.mark.skipif(not _NPU_OK, reason='torch_npu unavailable')
def test_npu_repeated_backward_is_rejected():
    x = torch.randn(4, 8, device='npu', dtype=torch.bfloat16, requires_grad=True)
    weight = torch.randn(31, 8, device='npu', dtype=torch.bfloat16)
    targets = torch.randint(0, 31, (4, ), device='npu')
    logps = fused_linear_selective_log_softmax(x, weight, targets)
    torch.autograd.grad(logps.sum(), x, retain_graph=True)
    with pytest.raises(RuntimeError, match='repeated backward'):
        torch.autograd.grad(logps.sum(), x)


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_real_vocab_matches_native(dtype):
    # Qwen-family vocabulary size: exercises the full [rows, 151936] logits workspace
    # and the row * V address arithmetic of the Ascend kernels.
    _check_forward_backward('cpu', dtype, False, shape=(64, 2048, 151936))


@pytest.mark.skipif(not _NPU_OK, reason='torch_npu unavailable')
@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
@pytest.mark.parametrize('return_entropy', [False, True])
def test_npu_real_vocab_matches_native(dtype, return_entropy):
    _check_forward_backward('npu', dtype, return_entropy, shape=(128, 2048, 151936))


@pytest.mark.skipif(not _NPU_OK, reason='torch_npu unavailable')
def test_npu_real_vocab_entropy_backward_normalizes_probabilities():
    # Regression coverage for the large-logit entropy path. Reusing the forward
    # row sum avoids an unnormalized exp(logits - lse) approximation in backward.
    _check_forward_backward('npu', torch.bfloat16, True, shape=(256, 2048, 151936), seed=20261117)


def test_float_targets_are_rejected():
    x = torch.randn(4, 8)
    weight = torch.randn(31, 8)
    targets = torch.randint(0, 31, (4, )).float()
    with pytest.raises(ValueError, match='integer'):
        fused_linear_selective_log_softmax(x, weight, targets)


def test_int32_targets_are_accepted():
    x = torch.randn(4, 8)
    weight = torch.randn(31, 8)
    targets = torch.randint(0, 31, (4, ), dtype=torch.int32)
    logps = fused_linear_selective_log_softmax(x, weight, targets)
    expected = _native(x, weight, targets.long(), 1.0, False)
    torch.testing.assert_close(logps, expected, rtol=1e-4, atol=1e-5)


@pytest.mark.skipif(not _NPU_OK, reason='torch_npu unavailable')
def test_npu_out_of_range_targets_are_rejected():
    x = torch.randn(4, 8, device='npu', dtype=torch.bfloat16)
    weight = torch.randn(31, 8, device='npu', dtype=torch.bfloat16)
    targets = torch.tensor([0, 1, 2, 31], device='npu')
    with pytest.raises(IndexError, match='vocabulary'):
        fused_linear_selective_log_softmax(x, weight, targets)


@pytest.mark.parametrize('kwargs', [
    {
        'temperature': 0
    },
    {
        'temperature': float('inf')
    },
    {
        'dtype': torch.float16
    },
])
def test_invalid_inputs_are_rejected(kwargs):
    dtype = kwargs.pop('dtype', torch.float32)
    x = torch.randn(4, 8, dtype=dtype)
    weight = torch.randn(31, 8, dtype=dtype)
    targets = torch.randint(0, 31, (4, ))
    with pytest.raises(ValueError):
        fused_linear_selective_log_softmax(x, weight, targets, **kwargs)


def test_invalid_shapes_are_rejected():
    x = torch.randn(4, 8)
    weight = torch.randn(31, 8)
    with pytest.raises(ValueError, match='targets'):
        fused_linear_selective_log_softmax(x, weight, torch.randint(0, 31, (3, )))
    with pytest.raises(ValueError, match='hidden'):
        fused_linear_selective_log_softmax(x, torch.randn(31, 7), torch.randint(0, 31, (4, )))


def _chunked_native(x, weight, targets, temperature, return_entropy, bias=None, vocab_size=None):
    logits = F.linear(x, weight, bias).div(temperature).float()
    if vocab_size is not None and vocab_size < logits.shape[-1]:
        logits = logits[..., :vocab_size]
    logsumexp = torch.logsumexp(logits, dim=-1)
    logps = torch.gather(logits, -1, targets.unsqueeze(-1)).squeeze(-1) - logsumexp
    if not return_entropy:
        return logps
    return logps, logsumexp - (logits.softmax(-1) * logits).sum(-1)


@pytest.mark.parametrize('use_bias', [False, True])
@pytest.mark.parametrize('temperature', [0.7, 1.7])
@pytest.mark.parametrize('return_entropy', [False, True])
@pytest.mark.parametrize('pad', [0, 2])
def test_chunked_matches_dense_fp32(use_bias, temperature, return_entropy, pad):
    torch.manual_seed(2027)
    rows, hidden, vocab = 17, 12, 31
    padded_vocab = vocab + pad
    x = torch.randn(rows, hidden, requires_grad=True)
    weight = torch.randn(padded_vocab, hidden, requires_grad=True)
    bias = torch.randn(padded_vocab, requires_grad=True) if use_bias else None
    targets = torch.randint(0, vocab, (rows, ))
    x_ref = x.detach().clone().requires_grad_(True)
    weight_ref = weight.detach().clone().requires_grad_(True)
    bias_ref = bias.detach().clone().requires_grad_(True) if use_bias else None

    actual = chunked_fused_linear_selective_log_softmax(
        x, weight, targets, temperature, return_entropy, bias=bias, chunk_rows=4, vocab_size=vocab)
    expected = _chunked_native(
        x_ref, weight_ref, targets, temperature, return_entropy, bias=bias_ref, vocab_size=vocab)
    actual_outputs = actual if return_entropy else (actual, )
    expected_outputs = expected if return_entropy else (expected, )
    for actual_output, expected_output in zip(actual_outputs, expected_outputs):
        assert actual_output.dtype == torch.float32
        torch.testing.assert_close(actual_output, expected_output, rtol=1e-4, atol=1e-5)

    output_grads = [torch.randn_like(output) for output in actual_outputs]
    actual_params = [x, weight] + ([bias] if use_bias else [])
    expected_params = [x_ref, weight_ref] + ([bias_ref] if use_bias else [])
    for actual_grad, expected_grad in zip(
            torch.autograd.grad(actual, actual_params, output_grads),
            torch.autograd.grad(expected, expected_params, output_grads)):
        torch.testing.assert_close(actual_grad, expected_grad, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize('chunk_rows', [5, 16])
def test_chunked_bf16_within_bf16_rounding(chunk_rows):
    torch.manual_seed(2028)
    rows, hidden, vocab = 23, 12, 41
    x = torch.randn(rows, hidden, dtype=torch.bfloat16, requires_grad=True)
    weight = torch.randn(vocab, hidden, dtype=torch.bfloat16, requires_grad=True)
    targets = torch.randint(0, vocab, (rows, ))
    x_ref = x.detach().clone().requires_grad_(True)
    weight_ref = weight.detach().clone().requires_grad_(True)

    actual = chunked_fused_linear_selective_log_softmax(
        x, weight, targets, 1.3, True, chunk_rows=chunk_rows)
    expected = _chunked_native(x_ref, weight_ref, targets, 1.3, True)
    rtol, atol = _tolerances(torch.bfloat16)
    for actual_output, expected_output in zip(actual, expected):
        torch.testing.assert_close(actual_output, expected_output, rtol=rtol, atol=atol)

    output_grads = [torch.randn_like(output) for output in actual]
    for actual_grad, expected_grad in zip(
            torch.autograd.grad(actual, (x, weight), output_grads),
            torch.autograd.grad(expected, (x_ref, weight_ref), output_grads)):
        scale = expected_grad.abs().max().clamp_min(1e-3)
        assert (actual_grad.float() - expected_grad.float()).abs().max() <= 2e-2 * scale + 2e-2


def test_fused_log_probs_from_head_matches_dense_token_logps_and_masks_minus_100():
    from twinkle.model.fused_log_probs import fused_log_probs_from_head
    from twinkle.utils.torch_utils import token_logps_from_logits

    torch.manual_seed(2029)
    hidden = torch.randn(2, 5, 8, requires_grad=True)
    head = nn.Linear(8, 13, bias=True)
    labels = torch.tensor([[1, -100, 2, 3, -100], [4, 5, -100, 6, 7]])
    hidden_ref = hidden.detach().clone().requires_grad_(True)
    head_ref = nn.Linear(8, 13, bias=True)
    head_ref.load_state_dict(head.state_dict())

    logits = head_ref(hidden_ref)
    expected_logps, expected_entropies = token_logps_from_logits(
        logits, labels, temperature=1.3, return_entropy=True)
    actual_logps, actual_entropies = fused_log_probs_from_head(
        hidden, labels, head, temperature=1.3, return_entropy=True)
    torch.testing.assert_close(actual_logps, expected_logps, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(actual_entropies, expected_entropies, rtol=1e-4, atol=1e-5)

    grad_logps = torch.randn_like(actual_logps)
    grad_entropies = torch.randn_like(actual_entropies)
    actual_grads = torch.autograd.grad((actual_logps, actual_entropies),
                                       (hidden, head.weight, head.bias), (grad_logps, grad_entropies))
    expected_grads = torch.autograd.grad((expected_logps, expected_entropies),
                                         (hidden_ref, head_ref.weight, head_ref.bias),
                                         (grad_logps, grad_entropies))
    for actual_grad, expected_grad in zip(actual_grads, expected_grads):
        torch.testing.assert_close(actual_grad, expected_grad, rtol=1e-4, atol=1e-5)


def _chunked_tp_worker(rank, world_size, port):
    dist.init_process_group(
        'gloo', init_method=f'tcp://127.0.0.1:{port}', rank=rank, world_size=world_size)
    try:
        torch.manual_seed(2030)
        rows, hidden, vocab, padded_vocab = 7, 8, 10, 12
        shard = padded_vocab // world_size
        x = torch.randn(rows, hidden)
        full_weight = torch.randn(padded_vocab, hidden)
        full_bias = torch.randn(padded_vocab)
        targets = torch.randint(0, vocab, (rows, ))
        x_actual = x.clone().requires_grad_(True)
        weight_actual = full_weight[rank * shard:(rank + 1) * shard].clone().requires_grad_(True)
        bias_actual = full_bias[rank * shard:(rank + 1) * shard].clone().requires_grad_(True)
        actual = chunked_fused_linear_selective_log_softmax(
            x_actual,
            weight_actual,
            targets,
            temperature=1.3,
            return_entropy=True,
            bias=bias_actual,
            chunk_rows=2,
            tp_group=dist.group.WORLD,
            vocab_size=vocab)
        x_ref = x.clone().requires_grad_(True)
        weight_ref = full_weight.clone().requires_grad_(True)
        bias_ref = full_bias.clone().requires_grad_(True)
        expected = _chunked_native(
            x_ref, weight_ref, targets, 1.3, True, bias=bias_ref, vocab_size=vocab)
        for actual_output, expected_output in zip(actual, expected):
            torch.testing.assert_close(actual_output, expected_output, rtol=1e-4, atol=1e-5)
        generator = torch.Generator().manual_seed(7)
        output_grads = [torch.randn(output.shape, generator=generator) for output in actual]
        actual_grads = torch.autograd.grad(actual, (x_actual, weight_actual, bias_actual), output_grads)
        expected_grads = torch.autograd.grad(expected, (x_ref, weight_ref, bias_ref), output_grads)
        torch.testing.assert_close(actual_grads[0], expected_grads[0], rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(
            actual_grads[1], expected_grads[1][rank * shard:(rank + 1) * shard], rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(
            actual_grads[2], expected_grads[2][rank * shard:(rank + 1) * shard], rtol=1e-4, atol=1e-5)
    finally:
        dist.destroy_process_group()


def test_chunked_matches_dense_on_gloo_tp2():
    if not dist.is_available():
        pytest.skip('torch.distributed unavailable')
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    mp.spawn(_chunked_tp_worker, args=(2, port), nprocs=2, join=True)
