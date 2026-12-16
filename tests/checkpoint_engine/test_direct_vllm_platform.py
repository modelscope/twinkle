# Copyright (c) ModelScope Contributors. All rights reserved.
import asyncio
import pickle
import sys
import threading
import uuid
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from twinkle.checkpoint_engine.mixin import CheckpointEngineMixin
from twinkle.utils import Platform
from twinkle.utils.framework import Torch


@pytest.mark.parametrize('prefix', ['cuda', 'npu'])
def test_direct_identity_uses_the_platform_device_without_cuda_probes(monkeypatch, prefix):
    monkeypatch.setattr(Platform, 'get_platform', lambda: NS(
        device_prefix=lambda: prefix, device_module=lambda: object()))
    monkeypatch.setattr(Torch, 'get_current_device', lambda: 3)
    identity = Mock(return_value='physical-device-13')
    monkeypatch.setattr(Platform, 'get_vllm_device_uuid', identity)
    monkeypatch.setattr(torch.cuda, 'is_available', Mock(side_effect=AssertionError('CUDA probe')))
    monkeypatch.setattr(torch.cuda, 'current_device', Mock(side_effect=AssertionError('CUDA probe')))

    assert CheckpointEngineMixin.direct_weight_sync_device.__wrapped__(NS()) == 'physical-device-13'
    identity.assert_called_once_with(3)


@pytest.mark.parametrize('prefix,module', [('cuda', None), ('npu', None), ('xpu', object())])
def test_direct_identity_keeps_unavailable_or_other_platforms_on_existing_transport(monkeypatch, prefix, module):
    monkeypatch.setattr(Platform, 'get_platform', lambda: NS(
        device_prefix=lambda: prefix, device_module=lambda: module))
    assert CheckpointEngineMixin.direct_weight_sync_device.__wrapped__(NS()) is None


def test_npu_trainer_identity_and_vllm_metadata_are_serializable_and_match(monkeypatch):
    from twinkle.sampler.vllm_sampler.vllm_worker_extension import TwinkleWorkerExtension
    from twinkle.utils.platforms.npu import NPU, _resolve_ascend_physical_device_id

    class NativeUUID:
        def __init__(self, physical_id):
            self.physical_id = physical_id

        def __str__(self):
            return f'physical-npu-{self.physical_id}'

        def __reduce__(self):
            raise TypeError("cannot pickle 'torch_npu._C._CUuuid' object")

    monkeypatch.setitem(sys.modules, 'vllm.platforms', NS(current_platform=NS(
        get_device_uuid=lambda device_id: NativeUUID(_resolve_ascend_physical_device_id(device_id)))))
    monkeypatch.setattr(Platform, 'get_platform', lambda: NS(
        device_prefix=lambda: 'npu', device_module=lambda: object()))
    monkeypatch.setattr(Platform, 'get_vllm_device_uuid', NPU.get_vllm_device_uuid)
    monkeypatch.setattr(Torch, 'get_current_device', lambda: 0)
    monkeypatch.setenv('ASCEND_RT_VISIBLE_DEVICES', '13')
    trainer = CheckpointEngineMixin.direct_weight_sync_device.__wrapped__(NS())

    monkeypatch.setenv('ASCEND_RT_VISIBLE_DEVICES', '6,8,9,13')
    worker = NS(device=NS(index=3))
    metadata = TwinkleWorkerExtension.weight_sync_metadata(worker)

    assert metadata['device_uuid'] == trainer == 'physical-npu-13'
    assert pickle.loads(pickle.dumps(metadata)) == metadata
    assert TwinkleWorkerExtension.weight_sync_metadata(worker) is metadata


@pytest.mark.parametrize('prefix', ['cuda', 'npu'])
def test_sender_binds_its_thread_to_the_actual_accelerator(monkeypatch, prefix):
    from twinkle.sampler.vllm_sampler import weight_transfer

    events = []
    device = NS(type=prefix, index=2)
    monkeypatch.setattr(torch, 'device', lambda kind, index: device if (kind, index) == (prefix, 2) else None)
    monkeypatch.setattr(Platform, 'device_prefix', lambda: prefix)
    monkeypatch.setattr(Torch, 'get_current_device', lambda: 2)
    monkeypatch.setattr(Torch, 'set_device', lambda value: events.append(('bind', value, threading.get_ident())))
    monkeypatch.setattr(torch.cuda, 'current_device', Mock(side_effect=AssertionError('CUDA probe')))

    class Sender:
        async def update_weights(self, weights, **kwargs):
            events.append(('send', kwargs, threading.get_ident()))
            assert list(weights) == [('weight', 'tensor')]

    monkeypatch.setattr(weight_transfer, 'VLLMWeightSender', Sender)
    actor = NS(direct_weight_sync_device=lambda: 'device-13',
               _get_weight_generator=lambda **kwargs: iter([('weight', 'tensor')]))
    CheckpointEngineMixin.send_weights_to_vllm(
        actor, [{'device_uuid': 'device-13', 'endpoint': 'ipc:///paired.sock'}], auth_key='key')

    assert [event[0] for event in events] == ['bind', 'send']
    assert events[0][1] is device
    assert events[1][1]['device'] is device
    assert events[1][1]['zmq_handle'] == 'ipc:///paired.sock'
    assert events[1][1]['auth_key'] == 'key'
    assert events[1][1]['direct_large_tensors'] is True
    assert events[0][2] == events[1][2] != threading.get_ident()


@pytest.mark.parametrize('device_ipc', [False, True])
def test_receiver_uses_the_platform_ipc_capability(monkeypatch, device_ipc):
    from twinkle.sampler.vllm_sampler.vllm_worker_extension import TwinkleWorkerExtension

    monkeypatch.setattr(Platform, 'get_platform', lambda: NS(supports_device_ipc=lambda: device_ipc))
    receive = Mock()
    worker = NS(weight_sync_metadata=lambda: {'device_uuid': 'npu13'}, update_weights_from_ipc=receive)
    TwinkleWorkerExtension.update_weights_direct(
        worker, [{'device_uuid': 'npu6', 'endpoint': 'wrong'}, {'device_uuid': 'npu13', 'endpoint': 'paired'}],
        auth_key='key', base_sync_done=True, peft_config={'r': 8})
    receive.assert_called_once_with(
        peft_config={'r': 8}, zmq_handle='paired', auth_key='key',
        base_sync_done=True, independent=True, use_shm=not device_ipc)


def test_direct_shm_fallback_transfers_multiple_buckets_and_publications(monkeypatch):
    """Exercise the NPU fallback wire protocol with real ZMQ/SHM on a CPU runner."""
    from twinkle.sampler.vllm_sampler import vllm_worker_extension as extension
    from twinkle.sampler.vllm_sampler.weight_transfer import VLLMWeightSender

    monkeypatch.setenv('TWINKLE_VLLM_IPC_TIMEOUT_S', '5')
    monkeypatch.setattr(Platform, 'get_platform', lambda platform=None: NS(
        device_prefix=lambda: 'npu', supports_device_ipc=lambda: False))
    monkeypatch.setattr(Platform, 'get_vllm_device_uuid', lambda *args: 'physical-device')
    monkeypatch.setattr(Torch, 'synchronize', lambda *args: None)
    monkeypatch.setattr(Torch, 'ipc_collect', lambda: None)
    monkeypatch.setattr('twinkle.patch.vllm_weight_loader.patch_lora_weight_loader', lambda: None)
    # Darwin limits POSIX SHM names to 31 bytes, below the production UUID length.
    tag = uuid.uuid4().hex[:8]
    monkeypatch.setattr(uuid, 'uuid4', lambda: NS(hex=tag))

    from twinkle.checkpoint_engine import zmq_auth
    recv_message = zmq_auth.recv_auth_pyobj

    def receive_aligned(socket, key):
        message = recv_message(socket, key)
        for entry in message.get('bucket_meta', []):
            assert entry['offset'] % entry['dtype'].itemsize == 0
        return message

    monkeypatch.setattr(zmq_auth, 'recv_auth_pyobj', receive_aligned)

    class Receiver(extension.TwinkleWorkerExtension):
        def _load_weights(self, weights, **kwargs):
            self.loaded.update((name, tensor.clone()) for name, tensor in weights)

    worker = object.__new__(Receiver)
    worker.device = torch.device('cpu')
    worker.rank = worker.local_rank = 0
    worker.model_runner = NS(model=torch.nn.Module(), parallel_config=NS(tensor_parallel_size=2))
    sender = VLLMWeightSender()
    for step in range(2):
        endpoint = f'ipc:///tmp/twinkle-direct-test-{tag}-{step}.sock'
        target = {'device_uuid': 'physical-device', 'endpoint': endpoint}
        worker._weight_sync_target = target
        worker.loaded = {}
        errors = []
        weights = {'large': torch.full((300_000,), step + 1, dtype=torch.float32),
                   'scale': torch.tensor([1.0 + step]),
                   'small': torch.arange(7) + step}

        def receive():
            try:
                worker.update_weights_direct([target], auth_key='key')
            except BaseException as error:
                errors.append(error)

        thread = threading.Thread(target=receive, daemon=True)
        thread.start()
        try:
            asyncio.run(sender.update_weights(
                weights, bucket_size_mb=1, zmq_handle=endpoint, auth_key='key',
                device=torch.device('cpu'), direct_large_tensors=True))
        finally:
            thread.join(timeout=10)
        assert not thread.is_alive(), 'Direct receiver failed to complete'
        assert not errors, errors
        assert worker.loaded.keys() == weights.keys()
        for name, expected in weights.items():
            assert torch.equal(worker.loaded[name], expected)


def test_internal_dp_receives_every_bucket_and_checks_every_core(monkeypatch):
    from twinkle.sampler.vllm_sampler.vllm_worker_extension import TwinkleWorkerExtension
    from twinkle.sampler.vllm_sampler.weight_transfer import VLLMWeightSender, validate_weight_receipts

    monkeypatch.setattr(Platform, 'get_vllm_device_uuid', lambda _: 'cpu')
    monkeypatch.setattr(Torch, 'synchronize', lambda *args: None)
    monkeypatch.setattr(Torch, 'ipc_collect', lambda: None)
    monkeypatch.setattr('twinkle.patch.vllm_weight_loader.patch_lora_weight_loader', lambda: None)
    monkeypatch.setenv('TWINKLE_VLLM_IPC_TIMEOUT_S', '5')
    tag = uuid.uuid4().hex[:8]
    monkeypatch.setattr(uuid, 'uuid4', lambda: NS(hex=tag))

    class Receiver(TwinkleWorkerExtension):
        def _load_weights(self, weights, **kwargs):
            self.loaded.update(dict(weights))

    workers = []
    for dp in range(2):
        parallel = NS(tensor_parallel_size=1, pipeline_parallel_size=1, data_parallel_index=dp, data_parallel_size=2)
        worker = object.__new__(Receiver)
        worker.rank = worker.local_rank = 0
        worker.device = torch.device('cpu')
        worker.model_runner = worker.vllm_config = NS(parallel_config=parallel)
        worker.loaded = {}
        workers.append(worker)

    class Core:
        async def call_utility_all_async(self, op, method, timeout, args, kwargs):
            replies = await asyncio.gather(*(asyncio.to_thread(getattr(w, method), **kwargs) for w in workers))
            validate_weight_receipts(replies, parallel, 2)
            with pytest.raises(RuntimeError, match='Incomplete weight publication'):
                validate_weight_receipts(replies[:1], parallel, 2)
            return [[reply] for reply in replies]

    sender = VLLMWeightSender(NS(vllm_config=workers[0].vllm_config, engine_core=Core()))
    weights = {'adapter_A': torch.arange(300_000, dtype=torch.float32), 'adapter_B': torch.arange(3)}
    asyncio.run(sender.update_weights(weights, peft_config={'r': 2}, base_sync_done=True, bucket_size_mb=1))
    for worker in workers:
        assert worker.loaded.keys() == weights.keys()
        for name, tensor in weights.items():
            torch.testing.assert_close(worker.loaded[name], tensor)


@pytest.mark.parametrize('model_type', ['deepseek_v4', 'other'])
def test_wrapped_expert_loader_preserves_unhandled_checkpoint_names(monkeypatch, model_type):
    from twinkle.sampler.vllm_sampler.vllm_worker_extension import TwinkleWorkerExtension

    class WrappedMoE:
        pass

    monkeypatch.setitem(sys.modules, 'vllm.lora.layers.fused_moe', NS(FusedMoEWithLoRA=WrappedMoE))
    wrapped = WrappedMoE()
    load = Mock(return_value=[])
    wrapped.base_layer = NS(load_weights=load, routed_experts=NS(lora_base_layer_prefix='base_layer.'))
    model = NS(config=NS(model_type=model_type), named_modules=lambda: [('model.layers.0.mlp.experts', wrapped)])
    worker = NS(model_runner=NS(model=model))
    weights = [(f'layers.0.ffn.experts.7.w{n}.weight', torch.tensor(n)) for n in (1, 2, 3)]
    other_layer = ('layers.1.ffn.experts.7.w1.weight', torch.tensor(4))
    remaining = TwinkleWorkerExtension._load_lora_wrapped_moe_experts(worker, [*weights, other_layer])
    if model_type == 'deepseek_v4':
        assert remaining == [other_layer]
        load.assert_called_once_with([(f'7.{proj}.weight', tensor)
                                      for proj, (_, tensor) in zip(('gate_proj', 'down_proj', 'up_proj'), weights)])
    else:
        assert remaining == [*weights, other_layer]
        load.assert_not_called()
    assert wrapped.base_layer.routed_experts.lora_base_layer_prefix == 'base_layer.'


def test_dsa_forward_refs_follow_installed_lora_wrappers():
    from twinkle.sampler.vllm_sampler.vllm_worker_extension import TwinkleWorkerExtension

    class Adapter(torch.nn.Module):
        def __init__(self, base):
            super().__init__()
            self.base_layer = base

        def forward(self, x):
            return self.base_layer(x) + x.sum(dim=-1, keepdim=True)

    class BF16CV:
        # The two BF16 paths in Ascend CVLinearWrapper.matmul().
        def __init__(self, linear):
            self.linear = linear
            self._has_communication = False

        def matmul(self, x):
            if self._has_communication:
                return self.linear.forward(x)
            return self.linear.quant_method.apply(self.linear, x, None)

    original = torch.nn.Identity()
    wrapped = Adapter(original)
    plain_cv = BF16CV(original)
    impl = NS(wq_a=original, cv_wq_a=BF16CV(original), wkv=original, cv_wkv=plain_cv)
    attention = NS(wq_a=wrapped, wkv=original, dsa_attn=NS(dsa_attn=NS(impl=impl)))
    model = NS(config=NS(model_type='deepseek_v4'), named_modules=lambda: [('model.layers.0.self_attn', attention)])
    TwinkleWorkerExtension.monkey_patch_model(NS(model_runner=NS(model=model)))
    x = torch.tensor([[1., 2.]], dtype=torch.bfloat16)
    torch.testing.assert_close(impl.cv_wq_a.matmul(x), x + 3)
    torch.testing.assert_close(impl.wq_a(x), x + 3)
    assert plain_cv.linear is original and not plain_cv._has_communication


def test_v028_per_core_rpc_keeps_every_dp_reply():
    from twinkle.sampler.vllm_sampler.weight_transfer import validate_weight_receipts, weight_worker_rpc

    class Core:
        core_engines = (b'engine0', b'engine1')

        async def _call_utility_async(self, op, method, timeout, args, kwargs, *, engine):
            assert (op, method, kwargs) == ('collective_rpc', 'update_weights_direct', {'auth_key': 'key'})
            return [{'dp': self.core_engines.index(engine), 'rank': rank, 'count': 5} for rank in range(2)]

    parallel = NS(tensor_parallel_size=2, pipeline_parallel_size=1, data_parallel_size=2)
    engine = NS(vllm_config=NS(parallel_config=parallel), engine_core=Core())
    replies = asyncio.run(weight_worker_rpc(engine, 'update_weights_direct', auth_key='key'))
    validate_weight_receipts(replies, parallel, 5)
    for count in (0, None, 4):
        with pytest.raises(RuntimeError, match='Incomplete weight publication'):
            validate_weight_receipts([{**reply, 'count': count} for reply in replies], parallel, 5)


def test_direct_adapter_refresh_requires_all_worker_receipts():
    from unittest.mock import AsyncMock
    from twinkle.sampler.vllm_sampler.vllm_sampler import vLLMSampler

    sampler = object.__new__(vLLMSampler)
    sampler._run_in_loop = asyncio.run
    replies = [{'rank': 0, 'dp': 0, 'count': 4}]
    parallel = NS(tensor_parallel_size=2, pipeline_parallel_size=1, data_parallel_size=1)
    engine = NS(collective_rpc=AsyncMock(return_value=replies), vllm_config=NS(parallel_config=parallel))
    sampler.engine = NS(engine=engine, refresh_synced_lora=AsyncMock())
    with pytest.raises(RuntimeError, match='Incomplete weight publication'):
        sampler.receive_weights_direct([], base_sync_done=True, peft_config={'r': 2})
    sampler.engine.refresh_synced_lora.assert_not_awaited()
    replies.append({'rank': 1, 'dp': 0, 'count': 4})
    sampler.receive_weights_direct([], base_sync_done=True, peft_config={'r': 2})
    sampler.engine.refresh_synced_lora.assert_awaited_once()
