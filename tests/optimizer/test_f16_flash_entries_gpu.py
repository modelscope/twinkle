# Copyright (c) ModelScope Contributors. All rights reserved.
"""F16(c) / T12-1: the three FlashAttention entries record a hand-computed bound on REAL kernels.

U4_report.md T12-1 (其余): the tracker wrapped only softmax/sdpa/dense; varlen / FA3 / zigzag were
unrecorded. The H02b round added ``_flash_attn_varlen_func`` / ``_flash_attn_forward`` to
``_FLASH_ENTRIES``. This file exercises the REAL installed FA2 (2.8.3) CUDA kernels -- not the
fake-module surface the CPU sibling test uses -- and measures what the installed build actually
exports:

  * ``flash_attn_func`` (dense) and ``flash_attn.flash_attn_interface._flash_attn_forward`` exist
    and record ``max||q|| * max||k|| * scale`` (hand-computed, independent of the kernel output).
  * ``_flash_attn_varlen_func`` is an FA3 name; FA2 exports ``flash_attn_varlen_func`` /
    ``_flash_attn_varlen_forward`` instead, which are NOT in ``_FLASH_ENTRIES`` -> the real FA2
    varlen path records nothing (registered product gap, xfail).
  * FA3 (``flash_attn_interface``) is not installed here -> the FA3-only entry is BLOCKED, measured
    by ``importlib.util.find_spec``.
"""
import importlib.util
import math

import pytest
import torch

pytest.importorskip('flash_attn')

import flash_attn  # noqa: E402
import flash_attn.flash_attn_interface as fi  # noqa: E402

from twinkle.module.optimizer.muon.max_logits_tracker import MaxLogitsTracker  # noqa: E402

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
FA3_PRESENT = importlib.util.find_spec('flash_attn_interface') is not None


def _qkv(device, head_dim=8):
    # ||q|| = 3*sqrt(8), ||k|| = 4*sqrt(8) -> max||q||*max||k|| = 96 exactly.
    q = torch.full((1, 8, 2, head_dim), 3.0, device=device, dtype=torch.float16)
    k = torch.full((1, 8, 2, head_dim), 4.0, device=device, dtype=torch.float16)
    v = torch.zeros((1, 8, 2, head_dim), device=device, dtype=torch.float16)
    return q, k, v


@pytest.fixture(scope='module', autouse=True)
def installed():
    MaxLogitsTracker.install()
    MaxLogitsTracker.consume()
    yield
    MaxLogitsTracker.consume()


@requires_cuda
@pytest.mark.accel(1)
def test_dense_flash_attn_func_records_hand_computed_bound():
    q, k, v = _qkv(torch.device('cuda', 0))
    scale = 0.5
    MaxLogitsTracker.consume()
    out = flash_attn.flash_attn_func(q, k, v, softmax_scale=scale)
    assert out.shape == q.shape
    bound = MaxLogitsTracker.consume()
    assert bound is not None, 'dense flash entry recorded nothing'
    assert float(bound) == pytest.approx(96.0 * scale, rel=1e-3)


@requires_cuda
@pytest.mark.accel(1)
def test_flash_attn_forward_records_hand_computed_bound():
    q, k, v = _qkv(torch.device('cuda', 0))
    scale = 0.5
    MaxLogitsTracker.consume()
    out = fi._flash_attn_forward(q, k, v, 0.0, softmax_scale=scale, causal=False,
                                 window_size_left=-1, window_size_right=-1, softcap=0.0,
                                 alibi_slopes=None, return_softmax=False)
    assert out[0].shape == q.shape
    bound = MaxLogitsTracker.consume()
    assert bound is not None, '_flash_attn_forward recorded nothing'
    assert float(bound) == pytest.approx(96.0 * scale, rel=1e-3)


@requires_cuda
@pytest.mark.accel(1)
@pytest.mark.xfail(reason='product gap: FA2 varlen entries (flash_attn_varlen_func / '
                   '_flash_attn_varlen_forward) are not in MaxLogitsTracker._FLASH_ENTRIES; '
                   'the wrapped _flash_attn_varlen_func is an FA3-only name', strict=False)
def test_fa2_public_varlen_records_bound():
    device = torch.device('cuda', 0)
    q = torch.full((16, 2, 8), 3.0, device=device, dtype=torch.float16)
    k = torch.full((16, 2, 8), 4.0, device=device, dtype=torch.float16)
    v = torch.zeros((16, 2, 8), device=device, dtype=torch.float16)
    cu = torch.tensor([0, 8, 16], device=device, dtype=torch.int32)
    MaxLogitsTracker.consume()
    flash_attn.flash_attn_varlen_func(q, k, v, cu, cu, 8, 8, softmax_scale=0.5)
    bound = MaxLogitsTracker.consume()
    assert bound is not None, 'FA2 varlen/packed path recorded nothing -- QK-Clip cannot trigger'


@requires_cuda
@pytest.mark.accel(1)
@pytest.mark.xfail(reason='product gap: a shared re-export is wrapped in only ONE namespace '
                   '(the original is marked _max_logits_wrapped, so the second module is skipped); '
                   'a caller holding flash_attn.flash_attn_interface.flash_attn_func records nothing',
                   strict=False)
def test_shared_reexport_wrapped_in_both_namespaces():
    q, k, v = _qkv(torch.device('cuda', 0))
    MaxLogitsTracker.consume()
    fi.flash_attn_func(q, k, v, softmax_scale=0.5)
    assert MaxLogitsTracker.consume() is not None, 'interface-namespace dense call recorded nothing'


@pytest.mark.accel(1)
@pytest.mark.skipif(not FA3_PRESENT,
                    reason='BLOCKED: FA3 (flash_attn_interface) not installed; '
                    'find_spec("flash_attn_interface") is None -- the _flash_attn_varlen_func '
                    'entry cannot be exercised on the installed FA2 build')
def test_fa3_varlen_entry_is_wrapped():
    import flash_attn_interface as fa3
    assert hasattr(fa3, '_flash_attn_varlen_func')
    MaxLogitsTracker._install_flash_attn()
    assert getattr(fa3._flash_attn_varlen_func, '_max_logits_wrapped', False)
