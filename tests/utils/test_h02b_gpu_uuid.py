# Copyright (c) ModelScope Contributors. All rights reserved.
"""H02b T50: GPU.get_vllm_device_uuid falls back to the torch CUDA UUID without vllm.

A SGLang-only deployment has no vllm, but the colocate IPC rendezvous still needs a device id
both peers derive identically: torch reports the same CUDA UUID vllm does, minus the 'GPU-'
prefix. The XPU/NPU twins are covered by test_platform_capabilities / test_npu_ipc_support;
the GPU one was not. vllm's import is blocked exactly as those tests do; the device-properties
read is a recorder (no card touched).
"""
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
