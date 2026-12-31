# Copyright (c) ModelScope Contributors. All rights reserved.

import asyncio
import os
import threading
import time
import uuid
import weakref
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch

from twinkle.utils import Platform


def test_owned_direct_ipc_mapping_survives_queued_loader_reads(monkeypatch):
    """Quantized/owned loaders must finish reads before dropping foreign IPC mappings."""
    from twinkle.sampler.vllm_sampler import vllm_worker_extension as extension

    events, references = [], []
    metadata = iter(['bucket', {'bucket_meta': [
        {'name': 'weight', 'shape': (4,), 'dtype': torch.float32, 'handle': 'large'}], 'is_last': True}])

    class Socket:
        def connect(self, endpoint):
            pass

        def send(self, data):
            events.append('ack')

        def close(self):
            pass

    class Receiver(extension.TwinkleWorkerExtension):
        def _load_weights(self, weights, **kwargs):
            events.append('load')
            references.append(weakref.ref(weights[0][1]))

    def rebuild(handle, device):
        return torch.empty(16, dtype=torch.uint8) if handle == 'bucket' else torch.ones(4)

    def synchronize(device):
        if 'load' in events:
            assert references[-1]() is not None, 'IPC mapping released before device reads completed'
            events.append('load_finished')

    worker = object.__new__(Receiver)
    worker.device = torch.device('cpu')
    worker.rank = worker.local_rank = 0
    worker.model_runner = NS(parallel_config=NS(tensor_parallel_size=2))
    worker._quant_reload_state = object()  # Preserve the owned-loading path.
    worker._zmq_ctx = NS(socket=lambda *args: Socket())
    monkeypatch.setattr(extension, '_rebuild_ipc', rebuild)
    monkeypatch.setattr(extension, 'configure_zmq_socket', lambda *args, **kwargs: None)
    monkeypatch.setattr('twinkle.checkpoint_engine.zmq_auth.recv_auth_pyobj', lambda *args, **kwargs: next(metadata))
    monkeypatch.setattr(extension.Platform, 'get_platform', lambda: NS(ensure_ipc_reducer=lambda: None))
    monkeypatch.setattr(extension.Torch, 'synchronize', synchronize)
    monkeypatch.setattr(extension.Torch, 'ipc_collect', lambda: None)
    monkeypatch.setattr('twinkle.patch.vllm_weight_loader.patch_lora_weight_loader', lambda: None)
    worker.update_weights_from_ipc(zmq_handle='ipc:///unused', independent=True)
    assert events.index('load_finished') > events.index('load')
    assert references[-1]() is None


def receive(rank, rendezvous, endpoints, directory, independent=False, device_type='cuda'):
    import torch.distributed as dist
    import vllm.distributed

    from twinkle.sampler.vllm_sampler.vllm_worker_extension import TwinkleWorkerExtension

    os.environ['LOCAL_RANK'] = str(rank)
    os.environ['TWINKLE_VLLM_IPC_TIMEOUT_S'] = '30'
    Platform.get_platform().device_module().set_device(rank)
    dist.init_process_group('gloo', init_method=rendezvous, rank=rank, world_size=2)
    vllm.distributed.get_tp_group = lambda: NS(cpu_group=dist.group.WORLD, ranks=[0, 1])

    class Receiver(TwinkleWorkerExtension):
        def _load_weights(self, weights, **kwargs):
            time.sleep(0.005)  # Catch ACK-before-load races when the sender reuses a bucket.
            for name, tensor in weights:
                self.loaded[name] = tensor.detach().clone()

    worker = Receiver()
    worker.rank = worker.local_rank = rank
    worker.device = torch.device(device_type, rank)
    worker.model_runner = NS(model=torch.nn.Module(), parallel_config=NS(tensor_parallel_size=2))
    device_ipc = Platform.get_platform().supports_device_ipc()
    pointers = []
    try:
        for step, endpoint in enumerate(endpoints):
            worker.loaded = {}
            if independent:
                worker._weight_sync_target = {
                    'device_uuid': Platform.get_vllm_device_uuid(rank), 'endpoint': endpoint[rank]}
                worker.update_weights_direct([worker._weight_sync_target], auth_key='test-key')
            else:
                worker.update_weights_from_ipc(
                    zmq_handle=endpoint, auth_key='test-key', use_shm=not device_ipc)
            torch.save({name: tensor.cpu() for name, tensor in worker.loaded.items()},
                       Path(directory) / f'rank{rank}-step{step}.pt')
            pointers.append(worker._twinkle_ipc_buffer.data_ptr() if device_ipc else None)
        torch.save(pointers, Path(directory) / f'pointers{rank}.pt')
    finally:
        worker._twinkle_ipc_buffer = None
        dist.destroy_process_group()


@pytest.mark.parametrize('independent', [False, True])
@pytest.mark.accel(2)
def test_direct_authenticated_multi_bucket_transfer_and_reused_buffer(tmp_path, monkeypatch, independent):
    import torch.multiprocessing as mp

    from twinkle.sampler.vllm_sampler.weight_transfer import VLLMWeightSender

    platform = Platform.get_platform()
    device_type = platform.device_prefix()
    if device_type not in ('cuda', 'npu'):
        pytest.skip('Direct vLLM transfer requires CUDA or NPU')
    if device_type == 'npu' and not independent:
        pytest.skip('Ascend uses the per-device direct path, without cross-device IPC mapping')
    monkeypatch.setenv('TWINKLE_VLLM_IPC_TIMEOUT_S', '30')
    platform.device_module().set_device(0)
    weights = [
        ('large', torch.randn(1024, 1024, dtype=torch.bfloat16, device=device_type)),
        ('transposed', torch.randn(64, 128, device=device_type).T),
        ('small', torch.randn(17, device=device_type, dtype=torch.float16)),
    ]
    tag = uuid.uuid4().hex
    endpoints = [
        [f'ipc:///tmp/twinkle-test-{tag}-{step}-{rank}.sock' for rank in range(2)]
        if independent else f'ipc:///tmp/twinkle-test-{tag}-{step}.sock' for step in range(3)]
    context = mp.get_context('spawn')
    workers = [context.Process(target=receive, args=(
        rank, 'file://' + str(tmp_path / 'gloo'), endpoints, str(tmp_path), independent, device_type)) for rank in range(2)]
    for child in workers:
        child.start()
    send_errors = []

    def send(rank):
        try:
            platform.device_module().set_device(rank)
            sender = VLLMWeightSender()
            for step, endpoint in enumerate(endpoints):
                payload = [(name, tensor.to(device_type + ':' + str(rank))) for name, tensor in weights] if step < 2 else []
                if step == 0:
                    payload = [(name, tensor.cpu()) for name, tensor in weights]
                asyncio.run(sender.update_weights(
                    payload, bucket_size_mb=1,
                    zmq_handle=endpoint[rank] if independent else endpoint,
                    auth_key='test-key', device=torch.device(device_type, rank),
                    direct_large_tensors=independent))
        except BaseException as exc:
            send_errors.append(exc)

    try:
        senders = [threading.Thread(target=send, args=(rank,)) for rank in range(2 if independent else 1)]
        for sender in senders:
            sender.start()
        for sender in senders:
            sender.join(timeout=90)
            assert not sender.is_alive(), 'Sender failed to complete'
        if send_errors:
            raise send_errors[0]
        for child in workers:
            child.join(timeout=60)
            assert child.exitcode == 0
        for rank in range(2):
            for step in range(2):
                loaded = torch.load(tmp_path / f'rank{rank}-step{step}.pt', weights_only=True)
                assert set(loaded) == {name for name, _ in weights}
                for name, expected in weights:
                    assert torch.equal(loaded[name], expected.cpu()), (rank, step, name)
            assert torch.load(tmp_path / f'rank{rank}-step2.pt', weights_only=True) == {}
            pointers = torch.load(tmp_path / f'pointers{rank}.pt', weights_only=True)
            assert len(set(pointers)) == 1, 'IPC mappings must be reused across publications'
    finally:
        for child in workers:
            if child.is_alive():
                child.terminate()
                child.join(timeout=10)


def _drive_chunked_receive(monkeypatch, *, oom_assembly):
    """Drive the real ``_receive_weights_from_ipc`` chunked path on one CUDA worker;
    ``oom_assembly=True`` makes only the full-tensor GPU assembly allocation raise
    OutOfMemoryError while the small IPC bucket still maps."""
    from twinkle.sampler.vllm_sampler import vllm_worker_extension as extension
    dev = torch.device('cuda', 0)
    src = torch.arange(256, dtype=torch.float32, device=dev)
    total = src.numel() * src.element_size()
    half = total // 2
    bucket = src.view(torch.uint8).clone()
    meta = iter(['bucket', {'bucket_meta': [
        {'name': 'w', 'dtype': torch.float32, 'shape': (256,), 'offset': 0,
         'nbytes': half, 'chunk_offset': 0, 'total_nbytes': total},
        {'name': 'w', 'dtype': torch.float32, 'shape': (256,), 'offset': half,
         'nbytes': total - half, 'chunk_offset': half, 'total_nbytes': total}], 'is_last': True}])
    loaded, devices = {}, []

    class Receiver(extension.TwinkleWorkerExtension):
        def _load_weights(self, weights, **kwargs):
            for name, t in weights:
                devices.append(t.device.type)
                loaded[name] = t.detach().to('cpu', copy=True)

    class Socket:
        def connect(self, e):
            pass

        def send(self, d):
            pass

        def close(self):
            pass

    worker = object.__new__(Receiver)
    worker.device = dev
    worker.rank = worker.local_rank = 0
    worker.model_runner = NS(model=torch.nn.Module(), parallel_config=NS(tensor_parallel_size=1))
    worker._zmq_ctx = NS(socket=lambda *a: Socket())
    monkeypatch.setattr(extension, '_rebuild_ipc', lambda h, d: bucket)
    monkeypatch.setattr(extension, '_ipc_handle_signature', lambda h: 'sig')
    monkeypatch.setattr(extension, 'configure_zmq_socket', lambda *a, **k: None)
    monkeypatch.setattr('twinkle.checkpoint_engine.zmq_auth.recv_auth_pyobj', lambda *a, **k: next(meta))
    monkeypatch.setattr(extension.Platform, 'get_platform', lambda: NS(ensure_ipc_reducer=lambda: None))
    monkeypatch.setattr(extension.Torch, 'synchronize', lambda d: None)
    monkeypatch.setattr(extension.Torch, 'ipc_collect', lambda: None)
    monkeypatch.setattr('twinkle.patch.vllm_weight_loader.patch_lora_weight_loader', lambda: None)
    if oom_assembly:
        real_empty = torch.empty

        def oom_empty(size, *a, **k):
            dev_arg = k.get('device')
            if dev_arg is not None and torch.device(dev_arg).type == 'cuda' and size == total:
                raise torch.OutOfMemoryError(
                    'CUDA out of memory. Tried to allocate %.2f GiB.' % (total / 2**30))
            return real_empty(size, *a, **k)

        monkeypatch.setattr(extension.torch, 'empty', oom_empty)
    worker.update_weights_from_ipc(zmq_handle='ipc:///unused', independent=True)
    return loaded, devices, src


@pytest.mark.accel(1)
def test_chunked_assembly_oom_falls_back_to_cpu(monkeypatch):
    """Low-headroom chunked sync assembles on CPU instead of crashing the engine."""
    if not torch.cuda.is_available():
        pytest.skip('CUDA headroom gate')
    loaded, devices, src = _drive_chunked_receive(monkeypatch, oom_assembly=True)
    assert torch.equal(loaded['w'], src.cpu())
    assert devices == ['cpu']


@pytest.mark.accel(1)
def test_chunked_assembly_stays_gpu_when_headroom_ok(monkeypatch):
    """Normal-headroom chunked sync keeps the GPU assembly (no always-CPU perf regression)."""
    if not torch.cuda.is_available():
        pytest.skip('CUDA headroom gate')
    loaded, devices, src = _drive_chunked_receive(monkeypatch, oom_assembly=False)
    assert torch.equal(loaded['w'], src.cpu())
    assert devices == ['cuda']


class _CpuPlatform:
    """Minimal platform for exercising the sender's SHM path on a CPU-only host."""

    @staticmethod
    def device_prefix():
        return 'cuda'

    @staticmethod
    def supports_device_ipc():
        return False

    @staticmethod
    def get_vllm_device_uuid(device_id=0):
        return 'cpu-test-gpu'


def _patch_cpu_sender_platform(monkeypatch):
    monkeypatch.setattr(Platform, 'get_platform', lambda *args, **kwargs: _CpuPlatform())


def _spawn_silent_rep_peer(endpoint):
    """A REP peer that connects, consumes one request and never replies, like a worker that died mid-sync."""
    import zmq

    handshake_seen, stop = threading.Event(), threading.Event()

    def peer():
        ctx = zmq.Context()
        socket = ctx.socket(zmq.REP)
        socket.setsockopt(zmq.LINGER, 0)
        socket.setsockopt(zmq.RCVTIMEO, 5000)
        socket.connect(endpoint)
        try:
            socket.recv()
            handshake_seen.set()
            stop.wait(10)
        except zmq.error.Again:
            pass
        finally:
            socket.close()
            ctx.term()

    thread = threading.Thread(target=peer, daemon=True)
    thread.start()
    return thread, handshake_seen, stop


def test_worker_failure_aborts_sender_before_ipc_timeout(monkeypatch):
    """An in-process worker error (e.g. OOM in _load_weights) must surface promptly, not as an IPC timeout."""
    from twinkle.sampler.vllm_sampler.weight_transfer import VLLMWeightSender

    monkeypatch.setenv('TWINKLE_VLLM_IPC_TIMEOUT_S', '30')
    _patch_cpu_sender_platform(monkeypatch)
    endpoint = f'ipc:///tmp/twinkle-test-{uuid.uuid4().hex}.sock'
    thread, handshake_seen, stop = _spawn_silent_rep_peer(endpoint)

    class FailingEngine:
        """Fails like the vLLM worker task (EngineCore OOM) after the sender is waiting on the reply."""

        async def collective_rpc(self, method, kwargs=None):
            await asyncio.to_thread(handshake_seen.wait, 5)
            raise RuntimeError(f'Call to collective_rpc method failed: CUDA out of memory ({method})')

    sender = VLLMWeightSender(engine=FailingEngine())
    started = time.monotonic()
    try:
        with pytest.raises(RuntimeError, match='CUDA out of memory'):
            asyncio.run(sender.update_weights(
                {'w': torch.zeros(8, dtype=torch.float32)},
                zmq_handle=endpoint,
                device=torch.device('cpu'),
                bucket_size_mb=1,
            ))
        elapsed = time.monotonic() - started
        assert elapsed < 10, f'the worker error did not abort the 30s IPC wait (took {elapsed:.1f}s)'
    finally:
        stop.set()
        thread.join(5)
    assert not os.path.exists(endpoint[len('ipc://'):]), 'the IPC endpoint leaked on the failure exit'


def test_sender_without_worker_still_reports_ipc_timeout(monkeypatch):
    """The direct (engine-less) sender keeps its bounded wait and the original timeout error."""
    from twinkle.sampler.vllm_sampler.weight_transfer import VLLMWeightSender

    monkeypatch.setenv('TWINKLE_VLLM_IPC_TIMEOUT_S', '1')
    _patch_cpu_sender_platform(monkeypatch)
    endpoint = f'ipc:///tmp/twinkle-test-{uuid.uuid4().hex}.sock'
    thread, _handshake_seen, stop = _spawn_silent_rep_peer(endpoint)
    sender = VLLMWeightSender(engine=None)
    try:
        with pytest.raises(RuntimeError, match='IPC timeout'):
            asyncio.run(sender.update_weights(
                {'w': torch.zeros(8, dtype=torch.float32)},
                zmq_handle=endpoint,
                device=torch.device('cpu'),
                bucket_size_mb=1,
            ))
    finally:
        stop.set()
        thread.join(5)
    assert not os.path.exists(endpoint[len('ipc://'):]), 'the IPC endpoint leaked on the timeout exit'
