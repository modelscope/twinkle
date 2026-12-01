# Copyright (c) ModelScope Contributors. All rights reserved.
"""F17 row Q06-1 (CPU part): DeltaCollectEngine reconstructed through the REAL decoder, and the
shared-memory rebuild primitive across two processes.

Kills: Q06-1 -- the collect engine had zero tests; test_delta_rollout replaced the whole cuda_ipc
module with a fake. Reverse: corrupt the published positions/values and the hand-computed
reconstruction equality goes red.
Oracle: hand-built seed tensors and changed positions; expected values computed by hand.
Owed sub-cases (registered, not skipped silently): BucketedWeightSender two-process ipc:// round
and rebuild_ipc need a CUDA device; TestMegatronDeltaSegments needs the megatron trainer harness.
"""
import asyncio
from multiprocessing import Process, Queue

import torch

from twinkle.checkpoint_engine.delta.protocol.decode import decode_delta_wire
from twinkle.checkpoint_engine.delta.transport.collect_engine import DeltaCollectEngine
from twinkle.sampler.vllm_sampler.delta.cuda_ipc import create_shared_memory, rebuild_shared_memory


class CpuCollect(DeltaCollectEngine):

    @property
    def _wire_device(self):
        return 'cpu'


class _TrainingEngine:
    """The trainer-side delta contract: a seed generator and a per-shard delta generator."""

    def __init__(self, deltas):
        self.deltas = deltas
        self.primed = 0

    def get_per_tensor_param(self):
        def gen():
            yield 'a', torch.arange(8, dtype=torch.bfloat16)
            yield 'b', torch.ones(4, 2, dtype=torch.bfloat16)
        return gen(), None

    def prime_delta_snapshots(self):
        self.primed += 1

    def get_per_tensor_param_delta_shard(self):
        def gen():
            for name, shape, idx in self.deltas:
                idx_t = torch.tensor(idx, dtype=torch.int64)
                val = torch.full((len(idx),), 2.0, dtype=torch.bfloat16)
                yield [(name, shape)], 'bfloat16', torch.tensor([len(idx)]), idx_t, val, None
        return gen(), None


def _reconstruct(seed, encoding, patches):
    out = {name: tensor.clone() for name, tensor in seed.items()}
    for patch in patches:
        flat = out[patch.name].reshape(-1)
        if encoding == 'dense':
            out[patch.name] = patch.values.to(patch.dtype).view(patch.shape).clone()
        else:
            positions = patch.positions.view(torch.int32).to(torch.int64)
            flat.index_copy_(0, positions, patch.values.to(patch.dtype))
    return out


def test_collect_engine_seed_then_delta_reconstructs_the_trained_values():
    engine = CpuCollect(bucket_size=64 << 20)
    engine.is_master = True
    trainer = _TrainingEngine([('a', (8,), [1, 3]), ('b', (4, 2), [0, 7, 5])])

    metrics = asyncio.run(engine.send_weights(trainer))
    seed_stream = engine.take_flushes()
    assert seed_stream and seed_stream[-1][1] is True
    seed = {}
    for named, _ in seed_stream:
        encoding, patches = decode_delta_wire(named)
        assert encoding == 'dense'
        for patch in patches:
            seed[patch.name] = patch.values.to(patch.dtype).view(patch.shape)
    torch.testing.assert_close(seed['a'], torch.arange(8, dtype=torch.bfloat16))
    torch.testing.assert_close(seed['b'], torch.ones(4, 2, dtype=torch.bfloat16))

    metrics = asyncio.run(engine.send_weights(trainer))
    assert metrics['checkpoint_engine/changed_elems'] == 5.0
    delta_stream = engine.take_flushes()
    assert delta_stream and delta_stream[-1][1] is True
    rebuilt = dict(seed)
    for named, _ in delta_stream:
        encoding, patches = decode_delta_wire(named)
        assert encoding == 'indices'
        rebuilt = _reconstruct(rebuilt, encoding, patches)
    expected_a = torch.arange(8, dtype=torch.bfloat16)
    expected_a[1] = 2.0
    expected_a[3] = 2.0
    expected_b = torch.ones(4, 2, dtype=torch.bfloat16).reshape(-1)
    expected_b[[0, 7, 5]] = 2.0
    torch.testing.assert_close(rebuilt['a'], expected_a)
    torch.testing.assert_close(rebuilt['b'], expected_b.view(4, 2))
    assert engine.take_flushes() == []  # consumed once


def test_shared_memory_rebuild_crosses_processes_with_values_intact():
    name = 'f17_q061_shm'
    payload = torch.arange(16, dtype=torch.float32) * 3.0
    size = payload.numel() * payload.element_size()
    shm = create_shared_memory(size, name)
    try:
        view = torch.frombuffer(shm.buf[:size], dtype=torch.float32)
        view.copy_(payload)
        del view  # release the exported buffer before closing

        def child(q):
            tensor, child_shm = rebuild_shared_memory(name, size, dtype=torch.float32)
            values = tensor.tolist()
            del tensor
            child_shm.close()
            q.put(values)

        q = Queue()
        proc = Process(target=child, args=(q,))
        proc.start()
        got = q.get(timeout=60)
        proc.join(timeout=60)
        assert proc.exitcode == 0
        assert got == payload.tolist()
    finally:
        shm.close()
        shm.unlink()
