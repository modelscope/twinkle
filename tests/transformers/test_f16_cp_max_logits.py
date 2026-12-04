# Copyright (c) ModelScope Contributors. All rights reserved.
"""F16(c) / T12-1: the CP (zigzag ring) path's max-logit collection, on real NCCL ranks.

U4_report.md T12-1 (其余) asks for ``test_cp_paths_record_max_logits`` (accel 2). The transformers
SP/CP strategy routes CP attention (``rp_world_size > 1``) through
``zigzag_ring_flash_attn_varlen_func`` (strategy/sequence_parallel/__init__.py:287), whose FA2
backend resolves ``_flash_attn_varlen_forward`` (zigzag_ring_attn.py:154-156) -- an entry NOT in
``MaxLogitsTracker._FLASH_ENTRIES``. Measured consequence on the installed FA2 build:

  * the CP forward records a bound (``_flash_attn_varlen_forward`` is a tracked entry);
  * with a measurement in hand, ``MuonClip.step`` does not raise the no-measurement warning.

The FA3 CP backend would hit the wrapped ``_flash_attn_forward`` (keyword scale), but FA3 is not
installed here (find_spec None) -> that variant is BLOCKED, not measured.
"""
import logging

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

pytest.importorskip('flash_attn')

from twinkle.module.optimizer.muon.max_logits_tracker import MaxLogitsTracker  # noqa: E402
from twinkle.module.optimizer.muon.muon_clip import MuonClip  # noqa: E402
from twinkle.model.transformers.strategy.sequence_parallel.zigzag_ring_attn import (  # noqa: E402
    zigzag_ring_flash_attn_varlen_func,
)

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
requires_nccl = pytest.mark.skipif(not dist.is_nccl_available(), reason='requires NCCL')


def _cp_forward(rank, world_size, init_file, record):
    try:
        torch.cuda.set_device(rank)
        device = torch.device('cuda', rank)
        dist.init_process_group(backend='nccl', init_method=f'file://{init_file}',
                                rank=rank, world_size=world_size)
        MaxLogitsTracker.install()
        MaxLogitsTracker.consume()
        # One global sequence of 32 tokens, zigzag-split across the CP ranks (local 16).
        local = 32 // world_size
        q = torch.full((local, 2, 8), 3.0, device=device, dtype=torch.float16)
        k = torch.full((local, 2, 8), 4.0, device=device, dtype=torch.float16)
        v = torch.zeros((local, 2, 8), device=device, dtype=torch.float16)
        cu = torch.tensor([0, 32], device=device, dtype=torch.int32)
        out = zigzag_ring_flash_attn_varlen_func(
            q, k, v, cu_seqlens=cu, max_seqlen=32, softmax_scale=0.5, causal=True,
            group=dist.group.WORLD, backend='flash_attention_2')
        assert out.numel() == q.numel()
        bound = MaxLogitsTracker.consume()
        record['bound'] = None if bound is None else float(bound)
        if record.get('check_warning'):
            # ``consume()`` above DRAINS the tracker, and ``MuonClip.step`` consumes it again.
            # Stepping here would see no measurement and warn for a reason the contract does not
            # cover. Run the CP forward once more so the step is judged on a freshly recorded
            # bound -- which is exactly the path this test claims to exercise.
            zigzag_ring_flash_attn_varlen_func(
                q, k, v, cu_seqlens=cu, max_seqlen=32, softmax_scale=0.5, causal=True,
                group=dist.group.WORLD, backend='flash_attention_2')
            param = torch.nn.Parameter(torch.randn(4, 4, device=device))
            param.grad = torch.randn(4, 4, device=device)
            opt = MuonClip([{'params': [param], 'is_qk': True}], lr=1e-4)
            records = []

            class _Capture(logging.Handler):
                def emit(self, record):
                    records.append(record.getMessage())

            handler = _Capture()
            twinkle_logger = logging.getLogger('twinkle')  # propagate=False: attach by name
            twinkle_logger.addHandler(handler)
            try:
                opt.step()
            finally:
                twinkle_logger.removeHandler(handler)
            record['warned'] = opt._warned_no_measurement
            record['warn_msg'] = any('no attention logit was recorded' in m for m in records)
        dist.barrier()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


@requires_cuda
@requires_nccl
@pytest.mark.accel(2)
def test_cp_paths_record_max_logits(tmp_path):
    if torch.cuda.device_count() < 2:
        pytest.skip('requires 2 CUDA devices')
    world_size = 2
    manager = mp.Manager()
    record = manager.dict()
    init_file = str(tmp_path / 'f16c-cp2-init')
    mp.spawn(_cp_worker_record, args=(world_size, init_file, record), nprocs=world_size, join=True)
    assert record.get('bound') is not None, 'CP zigzag forward recorded no max-logit on any rank'


def _cp_worker_record(rank, world_size, init_file, record):
    local = {}
    _cp_forward(rank, world_size, init_file, local)
    if local.get('bound') is not None:
        record['bound'] = local['bound']


@requires_cuda
@requires_nccl
@pytest.mark.accel(2)
def test_muon_clip_does_not_warn_once_the_cp_path_records(tmp_path):
    """The other half of the contract: the no-measurement warning belongs to an unrecorded path
    only. Reverse: drop ``_flash_attn_varlen_forward`` from ``_FLASH_ENTRIES`` -> the warning
    returns and this fails."""
    if torch.cuda.device_count() < 2:
        pytest.skip('requires 2 CUDA devices')
    world_size = 2
    manager = mp.Manager()
    record = manager.dict()
    init_file = str(tmp_path / 'f16c-cp2-warn-init')
    mp.spawn(_cp_worker_warn, args=(world_size, init_file, record), nprocs=world_size, join=True)
    assert record.get('warned') is not True, 'MuonClip warned of a missing measurement although the CP path recorded'
    assert record.get('warn_msg') is not True


def _cp_worker_warn(rank, world_size, init_file, record):
    local = {'check_warning': True}
    _cp_forward(rank, world_size, init_file, local)
    if rank == 0:
        record['warned'] = local.get('warned')
        record['warn_msg'] = local.get('warn_msg')
