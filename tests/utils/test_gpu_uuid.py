# Copyright (c) ModelScope Contributors. All rights reserved.
"""Without vllm, GPU.get_vllm_device_uuid falls back to the torch CUDA UUID plus the 'GPU-' prefix,
so both colocate IPC peers derive the same device id."""
from __future__ import annotations

import sys
from types import SimpleNamespace

import torch

from twinkle.utils.platforms.gpu import GPU


def test_gpu_missing_vllm_uses_the_torch_cuda_uuid_with_the_gpu_prefix(monkeypatch):
    monkeypatch.setitem(sys.modules, 'vllm', None)
    monkeypatch.setitem(sys.modules, 'vllm.platforms', None)
    seen = []

    def properties(device_id):
        seen.append(device_id)
        return SimpleNamespace(uuid='0f1e2d3c-4b5a-6978-8796-a5b4c3d2e1f0')

    monkeypatch.setattr(torch.cuda, 'get_device_properties', properties)
    assert GPU.get_vllm_device_uuid(0) == 'GPU-0f1e2d3c-4b5a-6978-8796-a5b4c3d2e1f0'
    assert seen == [0]


import pytest  # noqa: E402


def _cuda_ipc_consumer(ref, expected, out):
    import torch
    rebuilt = ref.rebuild()
    out.put(rebuilt.device.type == 'cuda' and torch.equal(rebuilt.cpu(), expected))


@pytest.mark.accel(1)
def test_cuda_ipc_real_handle_roundtrip_and_release():
    # C7 (#545): a real CUDA IPC handle exports a row in the producer and rebuilds it in a SEPARATE
    # consumer process on the matching-UUID device (IPC handles cannot be reopened in the producer).
    # Oracle = the original known tensor values (hand-built arange), compared in the consumer.
    import torch.multiprocessing as mp

    from twinkle.utils.ipc import cuda_ipc_supported, export_cuda_ipc_rows, release_cuda_ipc_rows
    if not cuda_ipc_supported():
        pytest.skip('CUDA IPC unsupported on this platform')
    row = torch.arange(24, dtype=torch.bfloat16, device='cuda').reshape(4, 6) * 0.5
    refs = export_cuda_ipc_rows([row])
    assert len(refs) == 1 and refs[0].row_key
    expected = row.cpu()

    ctx = mp.get_context('spawn')
    out = ctx.Queue()
    p = ctx.Process(target=_cuda_ipc_consumer, args=(refs[0], expected, out))
    p.start()
    ok = out.get(timeout=120)
    p.join(timeout=120)
    release_cuda_ipc_rows([refs[0].row_key])
    assert p.exitcode == 0, f'consumer failed exitcode={p.exitcode}'
    assert ok, 'rebuilt IPC tensor diverged from the original known values'


def test_cuda_ipc_ref_rebuild_rejects_foreign_uuid():
    from twinkle.utils.ipc import CudaIpcRef
    ref = CudaIpcRef((lambda *a: None, (0, 1, 2, 3, 4, 5, 0)), 'GPU-foreign-uuid-not-present')
    with pytest.raises(RuntimeError, match='cannot see'):
        ref.rebuild()


def test_cuda_ipc_ref_rejects_malformed_handle():
    from twinkle.utils.ipc import CudaIpcRef
    with pytest.raises(ValueError, match='tuple'):
        CudaIpcRef('not-a-tuple', 'GPU-x').rebuild()
