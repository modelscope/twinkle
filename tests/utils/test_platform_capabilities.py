# Copyright (c) ModelScope Contributors. All rights reserved.
import hashlib
import os
import sys

import pytest

from types import SimpleNamespace

from twinkle.checkpoint_engine import (CheckpointEngineManager, HCCLCheckpointEngine, NCCLCheckpointEngine,
                                       XCCLCheckpointEngine)
from twinkle.utils.platforms import GPU, HCCL_SOCKET_ENV_KEYS, Metax, MPS, NPU, Platform, XPU, hccl_socket_env_scope
from twinkle.utils.platforms import xpu


def test_gpu_uses_base_defaults():
    # Ray autodetects CUDA devices and NCCL carries a bound device id fine,
    # so GPU must not override either capability.
    assert GPU.requires_unbound_default_pg() is False
    assert GPU.requires_unbound_pg_for_subgroups() is False
    assert GPU.ray_resources() == {}
    assert GPU.bootstrap() is None


def test_npu_determinism_sets_valid_hccl_value(monkeypatch):
    monkeypatch.delenv('HCCL_DETERMINISTIC', raising=False)
    monkeypatch.delenv('ASCEND_LAUNCH_BLOCKING', raising=False)

    NPU.apply_determinism()

    assert os.environ['HCCL_DETERMINISTIC'] == 'true'
    assert os.environ['ASCEND_LAUNCH_BLOCKING'] == '1'


def test_npu_overrides_device_capability_hooks():
    """NPU device-capability hooks live on the platform, not in components."""
    assert NPU.requires_gloo_subgroups() is True
    assert NPU.synthesizes_causal_mask() is True
    assert NPU.packs_padded_cu_seqlens() is True
    # GPU keeps CUDA defaults for the same hooks.
    assert GPU.requires_gloo_subgroups() is False
    assert GPU.synthesizes_causal_mask() is False
    assert GPU.packs_padded_cu_seqlens() is False


def test_npu_overrides_c_class_workarounds():
    """The C-class NPU workarounds (dtype walk, mcore flags, object-collective
    group) also route through platform hooks; base defaults keep GPU behaviour."""
    assert NPU.aligns_param_dtype_to_base() is True
    assert GPU.aligns_param_dtype_to_base() is False
    # resolve_object_collective_group must respect the FSDP guard.
    fsdp_mesh = SimpleNamespace(has_dim=lambda dim: dim == 'fsdp')
    assert NPU.resolve_object_collective_group(fsdp_mesh) is None
    assert GPU.resolve_object_collective_group(SimpleNamespace()) is None


class _RecordingConfig:

    def __init__(self):
        self.use_flash_attn = False


def test_configure_model_config_default_noop(monkeypatch):
    """GPU must not touch a Megatron ModelConfig; NPU cannot be exercised without
    MindSpeed, so only the default side is asserted here."""
    config = _RecordingConfig()
    GPU.configure_model_config(config)
    assert config.use_flash_attn is False


def test_device_module_dispatch():
    """The torch.<x> namespace used by the Torch API chain comes from the platform."""
    import torch

    # GPU.device_module() is availability-gated: torch.cuda on a CUDA host, None otherwise
    # (the CPU-tier run must not require a visible device).
    if torch.cuda.is_available():
        assert GPU.device_module() is torch.cuda
    else:
        assert GPU.device_module() is None
    assert GPU.supports_device_ipc() is True
    # NPU cannot be probed on this host (npu-smi absent); pin that the hooks are
    # explicit overrides so the delegating implementations cannot be lost silently.
    for capability in ('device_module', 'supports_device_ipc', 'ensure_ipc_reducer', 'apply_determinism'):
        assert capability in NPU.__dict__, f'NPU must override {capability} explicitly'
    # CPU-only fakes cannot be constructed here; None is the base default.
    assert MPS.device_module() is None


@pytest.mark.parametrize('platform_cls', [NPU, XPU])
def test_accelerators_require_unbound_default_pg(platform_cls):
    assert platform_cls.requires_unbound_default_pg() is True


def test_only_xpu_guards_subgroup_creation():
    """The pre-``new_group`` guard is XPU-only: NPU clears the binding once after
    ``init_process_group``, and answering ``True`` here would change NPU behaviour."""
    assert XPU.requires_unbound_pg_for_subgroups() is True
    assert NPU.requires_unbound_pg_for_subgroups() is False


def test_xpu_overrides_capabilities_explicitly():
    """XPU subclasses GPU for implementation reuse, not behavioural equality: any differing
    capability must appear in ``XPU.__dict__`` (inheriting the NCCL engine deadlocks weight sync
    on BKCL)."""
    assert issubclass(XPU, GPU), 'XPU is expected to reuse the cuda-alike GPU implementation'
    for capability in ('bootstrap', 'requires_unbound_default_pg', 'requires_unbound_pg_for_subgroups',
                       'ray_resources', 'checkpoint_engine', 'supports_device_ipc'):
        assert capability in XPU.__dict__, f'XPU must override {capability} explicitly'
    # Inheriting GPU's True routes weight sync through CUDA IPC, which XPU's copy_kernel rejects
    # across cards; the shared-memory fallback depends on this staying False.
    assert XPU.supports_device_ipc() is False


def _block_vllm_import(monkeypatch):
    # None in sys.modules makes `from vllm.platforms import ...` raise ImportError,
    # exactly as an absent package would (SGLang-only deployment).
    monkeypatch.setitem(sys.modules, 'vllm', None)
    monkeypatch.setitem(sys.modules, 'vllm.platforms', None)


def _hide_torch_device_uuid(monkeypatch):
    """Make the torch lookup fail so the fallback chain under test is actually reached.

    ``get_vllm_device_uuid`` asks torch first on purpose: ``torch.cuda`` honors
    ``CUDA_VISIBLE_DEVICES``, while ``xpu-smi`` numbers cards physically and would map every
    single-card worker's local index to physical card 0. On a host where that torch lookup
    succeeds it returns before the vllm / xpu-smi branches these tests exercise.
    """
    try:
        import torch
    except ImportError:
        return

    def unavailable(device_id):
        raise RuntimeError('no device')

    monkeypatch.setattr(torch.cuda, 'get_device_properties', unavailable)


def test_xpu_missing_vllm_prefers_bus_id(monkeypatch):
    """Without vllm the xpu-smi fallback chain must run, Bus-Id first."""
    _block_vllm_import(monkeypatch)
    _hide_torch_device_uuid(monkeypatch)
    monkeypatch.setattr(xpu, '_get_xpu_bus_id_from_xpu_smi', lambda device_id: '0000:3b:00.0')
    monkeypatch.setattr(xpu, '_get_xpu_uuid_from_xpu_smi', lambda device_id: 'XPU-smi-uuid')

    assert XPU.get_vllm_device_uuid(0) == '0000:3b:00.0'


def test_xpu_missing_vllm_falls_back_to_uuid_then_hash(monkeypatch):
    _block_vllm_import(monkeypatch)
    _hide_torch_device_uuid(monkeypatch)
    monkeypatch.setattr(xpu, '_get_xpu_bus_id_from_xpu_smi', lambda device_id: None)
    monkeypatch.setattr(xpu, '_get_xpu_uuid_from_xpu_smi', lambda device_id: 'XPU-smi-uuid')
    assert XPU.get_vllm_device_uuid(0) == 'XPU-smi-uuid'

    monkeypatch.setattr(xpu, '_get_xpu_uuid_from_xpu_smi', lambda device_id: None)
    monkeypatch.setattr(xpu.socket, 'gethostname', lambda: 'node-x')
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '2')
    expected = hashlib.sha1(b'node-x:2:0').hexdigest()[:16]
    assert XPU.get_vllm_device_uuid(0) == expected


def test_xpu_vllm_not_implemented_keeps_existing_fallback(monkeypatch):
    def unsupported(*args):
        raise NotImplementedError

    monkeypatch.setitem(sys.modules, 'vllm.platforms', SimpleNamespace(
        current_platform=SimpleNamespace(get_device_uuid=unsupported)))
    _hide_torch_device_uuid(monkeypatch)
    monkeypatch.setattr(xpu, '_get_xpu_bus_id_from_xpu_smi', lambda device_id: '0000:3b:00.0')

    assert XPU.get_vllm_device_uuid(0) == '0000:3b:00.0'


def test_xpu_vllm_uuid_passes_through(monkeypatch):
    _hide_torch_device_uuid(monkeypatch)
    monkeypatch.setitem(sys.modules, 'vllm.platforms', SimpleNamespace(
        current_platform=SimpleNamespace(get_device_uuid=lambda device_id: f'XPU-vllm-{device_id}')))

    assert XPU.get_vllm_device_uuid(2) == 'XPU-vllm-2'


def test_xpu_torch_uuid_precedes_vllm_and_xpu_smi(monkeypatch):
    """torch wins on purpose: it follows CUDA_VISIBLE_DEVICES, vllm and xpu-smi need not."""
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(
        cuda=SimpleNamespace(get_device_properties=lambda device_id: SimpleNamespace(uuid='GPU-torch-uuid'))))
    monkeypatch.setitem(sys.modules, 'vllm.platforms', SimpleNamespace(
        current_platform=SimpleNamespace(get_device_uuid=lambda device_id: 'XPU-vllm')))
    monkeypatch.setattr(xpu, '_get_xpu_bus_id_from_xpu_smi', lambda device_id: '0000:3b:00.0')

    assert XPU.get_vllm_device_uuid(0) == 'torch-uuid'


def test_metax_keeps_gpu_behaviour():
    """Metax (MACA) is CUDA-compatible at the torch level, so it inherits GPU wholesale including
    the NCCL checkpoint engine; the only Metax-specific override is the vLLM patch hook."""
    assert issubclass(Metax, GPU)
    assert Metax.requires_unbound_default_pg() is False
    assert Metax.requires_unbound_pg_for_subgroups() is False
    assert Metax.ray_resources() == {}
    assert Metax.checkpoint_engine() == (NCCLCheckpointEngine, {})
    assert 'ensure_vllm_patch' in Metax.__dict__


def test_checkpoint_engine_per_platform():
    assert GPU.checkpoint_engine() == (NCCLCheckpointEngine, {})
    assert XPU.checkpoint_engine() == (XCCLCheckpointEngine, {})
    # NPU reuses its HCCL communicator across sync steps; the option lives
    # with the platform so driver and worker cannot disagree about it.
    assert NPU.checkpoint_engine() == (HCCLCheckpointEngine, {'rebuild_group': False})


def test_platform_without_checkpoint_engine_raises():
    with pytest.raises(NotImplementedError):
        MPS.checkpoint_engine()


def test_manager_and_worker_agree_on_engine():
    """Driver-side and worker-side engine selection must resolve to the same class on every
    platform, not always to the GPU/NCCL engine."""
    assert CheckpointEngineManager.decide_backend_engine() is Platform.get_platform().checkpoint_engine()[0]


def test_hccl_socket_env_scope_applies_the_layout_then_restores_the_environment(monkeypatch):
    """HCCL reads its socket layout when it builds a communicator, so the layout must stay applied
    until one collective has run and must not survive the group."""
    for key in HCCL_SOCKET_ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    layout = dict(zip(HCCL_SOCKET_ENV_KEYS, ('23456', '41000-41511', '51000-51511'), strict=True))
    with hccl_socket_env_scope(dict(layout, UNRELATED='x')):
        assert {key: os.environ[key] for key in HCCL_SOCKET_ENV_KEYS} == layout
        # Only the layout keys are touched, and a stale value does not get merged in.
        assert 'UNRELATED' not in os.environ
    assert all(key not in os.environ for key in HCCL_SOCKET_ENV_KEYS)


def test_ipc_logits_gate_and_handle_validation(monkeypatch):
    from twinkle import Platform
    from twinkle.utils import ipc

    def platform(prefix, support):
        return SimpleNamespace(device_prefix=lambda: prefix, supports_device_ipc=lambda: support)

    for prefix, support, expected in (('cuda', True, True), ('cuda', False, False), ('npu', True, False),
                                      ('mps', True, False)):
        monkeypatch.setattr(Platform, 'get_platform', staticmethod(lambda p=prefix, s=support: platform(p, s)))
        assert ipc.cuda_ipc_supported() is expected

    monkeypatch.setattr(Platform, 'get_platform', staticmethod(lambda: platform('npu', True)))
    with pytest.raises(RuntimeError, match='CUDA IPC'):
        ipc.export_cuda_ipc_rows([])
    with pytest.raises(ValueError, match='CUDA IPC handle'):
        ipc.CudaIpcRef((None, ()), 'uuid').rebuild()


def test_cuda_ipc_rebuild_and_batch_release(monkeypatch):
    import torch

    from twinkle.checkpoint_engine import ipc_handle
    from twinkle.utils import ipc

    released = []

    class _Owner:
        release_ipc_rows = SimpleNamespace(remote=released.append)

    monkeypatch.setattr(torch.cuda, 'device_count', lambda: 1)
    monkeypatch.setattr(torch.cuda, 'get_device_properties', lambda index: SimpleNamespace(uuid='gpu-uuid'))
    monkeypatch.setattr(ipc_handle, 'rebuild_ipc', lambda handle, target: torch.ones(2, 3))
    owner = _Owner()
    refs = [
        ipc.CudaIpcRef((lambda *args: None, [None] * 6 + [0]), 'gpu-uuid', row_key=f'row-{i}', owner=owner)
        for i in range(2)
    ]
    for ref in refs:
        assert ref.rebuild().shape == (2, 3)
    assert released == []
    ipc.release_cuda_ipc_refs(refs)
    assert released == [['row-0', 'row-1']]


def test_materialize_transport_kwargs_converts_rows_and_keeps_metadata(monkeypatch):
    import numpy as np
    import torch

    from twinkle.utils.ipc import CudaIpcRef, materialize_transport_kwargs

    monkeypatch.setattr(CudaIpcRef, 'rebuild', lambda self: torch.ones(2, 3))
    meta = np.array(['a', 'b'])
    kwargs = {
        'teacher_logits': [np.arange(6, dtype=np.float16).reshape(2, 3), CudaIpcRef((None, ()), 'cpu')],
        'topk': 2,
        'meta': meta,
    }
    prepared = materialize_transport_kwargs(kwargs, {'logits': torch.zeros(1, 2, 3)}, [])
    assert [type(row) for row in prepared['teacher_logits']] == [torch.Tensor, torch.Tensor]
    assert prepared['teacher_logits'][0].dtype == torch.float16
    assert prepared['teacher_logits'][1].shape == (2, 3)
    assert prepared['topk'] == 2
    assert prepared['meta'] is meta


def test_materialize_transport_kwargs_releases_refs_on_failure(monkeypatch):
    import torch

    from twinkle.utils.ipc import CudaIpcRef, materialize_transport_kwargs

    released = []

    class _Owner:
        release_ipc_rows = SimpleNamespace(remote=released.append)

    def fail(self):
        raise RuntimeError('rebuild failed')

    monkeypatch.setattr(CudaIpcRef, 'rebuild', fail)
    owner = _Owner()
    kwargs = {
        'teacher_logits': [
            CudaIpcRef((None, ()), 'cpu', row_key='row-0', owner=owner),
            CudaIpcRef((None, ()), 'cpu', row_key='row-1', owner=owner),
        ]
    }
    with pytest.raises(RuntimeError, match='rebuild failed'):
        materialize_transport_kwargs(kwargs, {'logits': torch.zeros(1, 2, 3)}, [])
    assert released == [['row-0', 'row-1']]


def test_hccl_socket_env_scope_restores_an_existing_layout(monkeypatch):
    monkeypatch.setenv('HCCL_IF_BASE_PORT', '11111')
    layout = dict(zip(HCCL_SOCKET_ENV_KEYS, ('22222', '42000-42511', '52000-52511'), strict=True))
    with hccl_socket_env_scope(layout):
        assert os.environ['HCCL_IF_BASE_PORT'] == '22222'
    assert os.environ['HCCL_IF_BASE_PORT'] == '11111'


def test_vocab_parallel_row_transport_materialization_and_release(monkeypatch):
    import torch

    from twinkle.checkpoint_engine import ipc_handle
    from twinkle.utils import ipc
    from twinkle.utils.vocab_parallel import VocabParallelRow

    released = []

    class _Owner:
        release_ipc_rows = SimpleNamespace(remote=released.append)

    monkeypatch.setattr(torch.cuda, 'device_count', lambda: 1)
    monkeypatch.setattr(torch.cuda, 'get_device_properties', lambda index: SimpleNamespace(uuid='gpu-uuid'))
    monkeypatch.setattr(ipc_handle, 'rebuild_ipc', lambda handle, target: torch.ones(2, 3))
    owner = _Owner()
    refs = [
        ipc.CudaIpcRef((lambda *args: None, [None] * 6 + [0]), 'gpu-uuid', row_key=f'row-{i}', owner=owner)
        for i in range(2)
    ]
    row = VocabParallelRow(refs)
    prepared = ipc.materialize_transport_kwargs({'teacher_logits': [row]}, {'logits': torch.zeros(1)})
    assert prepared['teacher_logits'][0] is row
    assert released == []
    tensor = ipc.materialize_transport_value(row)
    assert tensor.shape == (2, 6)
    assert released == [['row-0', 'row-1']]
