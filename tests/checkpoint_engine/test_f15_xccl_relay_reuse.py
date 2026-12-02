# Copyright (c) ModelScope Contributors. All rights reserved.
"""F15 / T08-1: XCCLCheckpointEngine relay reuse across TWO sync rounds (CPU, Gloo, TCPStore).

U4 T08-1 spec: spawn two processes in the degenerate relay state (same host, same local device
index -> rank 1 excluded, members=[0], pg=None), construct the real ``_RelayPG`` over a real
``TCPStore``, and run round1 -> finalize(rebuild_group=False) -> round2. The tensor received in
round 2 must equal the sender's values (independent arithmetic oracle), and the relay must NOT be
closed by ``finalize`` -- under ``rebuild_group=False`` the channel IS the relay (``_pg``).

The XCCL device group itself needs Kunlunxin hardware; the degenerate relay (``len(members)==1``
-> ``pg=None`` in ``_init_xccl_pg``) is exactly the socket path, so no device backend is required.
A real Gloo process group over the same store provides the cross-rank round barriers.

Reverse: restore the pre-fix ``finalize`` that unconditionally closes the relay while keeping
``_pg`` -> round 2 broadcasts on a closed relay and errors on BOTH ranks. The patch is applied
in-process inside each child, emits a runtime-only marker (pid + time.time_ns()) from INSIDE the
patched function, and is restored in ``finally``.
"""
from __future__ import annotations

import multiprocessing as mp
import os
import socket
import time
import traceback
from datetime import timedelta

import torch
import torch.distributed as dist

from twinkle.checkpoint_engine.nccl_checkpoint_engine import MasterMetadata
from twinkle.checkpoint_engine.xpu_checkpoint_engine import XCCLCheckpointEngine
from twinkle.comm.backends.xccl import XCCLCommunicator, _RelayPG

_WORLD = 2
_N = 16


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(('', 0))
        return s.getsockname()[1]


def _expected(round_idx: int) -> torch.Tensor:
    # Independent oracle: plain arithmetic, nothing from the product under test.
    return torch.arange(_N, dtype=torch.float32) * (round_idx + 1) - 0.5


def _child(rank: int, store_port: int, reverse: bool, q: mp.Queue) -> None:
    engine = None
    relay = None
    orig_finalize = None
    token = None
    try:
        os.environ.setdefault('GLOO_SOCKET_IFNAME', 'lo')
        torch.set_num_threads(1)
        store = dist.TCPStore('127.0.0.1', store_port, _WORLD, is_master=(rank == 0),
                              wait_for_workers=True)
        # Real Gloo group over the same store: cross-rank barriers between the sync rounds.
        dist.init_process_group('gloo', store=dist.PrefixStore('f15_gloo', store),
                                rank=rank, world_size=_WORLD)

        engine = XCCLCheckpointEngine(bucket_size=4096, group_name='f15', rebuild_group=False)
        engine.rank = rank
        engine.world_size = _WORLD
        # Degenerate relay shape per XCCLCommunicator._init_xccl_pg: same (host, dev0) collision ->
        # members=[0], excluded=[1], pg=None (len(members) == 1).
        relay = _RelayPG(rank, _WORLD, [0], [1], None, torch.device('cpu'))
        relay.setup_sockets(store, 'f15')
        # ab9c67d0 moved the relay out of the engine into the XCCL communicator: the engine now holds
        # one `_comm`, and `_pg`/`_relay`/`_store` live on it. Same degenerate wiring, new owner.
        comm = XCCLCommunicator(rank, _WORLD, torch.device('cpu'), store, 'f15', timedelta(seconds=60))
        comm._relay = relay
        comm._pg = relay
        engine._comm = comm
        engine._group_initialized = True

        if reverse:
            orig_finalize = XCCLCheckpointEngine.finalize

            def _old_finalize(self):
                nonlocal token
                token = f'F15_REV_MARK pid={os.getpid()} ns={time.time_ns()}'
                print(token, flush=True)
                # Pre-fix behaviour: close the relay unconditionally, keep _pg under reuse.
                if self._comm is not None and self._comm._relay is not None:
                    self._comm._relay.close()
                    self._comm._relay = None
                # base.CheckpointEngine.finalize is now abstract (raises NotImplementedError), so the
                # reverse calls the REAL subclass finalize: with rebuild_group=False it returns early,
                # which is exactly the pre-fix shape -- relay closed, channel object kept.
                orig_finalize(self)

            XCCLCheckpointEngine.finalize = _old_finalize

        def one_round(round_idx: int):
            t = _expected(round_idx) if rank == 0 else torch.zeros(_N, dtype=torch.float32)
            # real engine boundary -> _comm.broadcast -> _pg.broadcast -> relay.broadcast
            engine._broadcast_bucket(t)
            dist.barrier()
            assert torch.equal(t, _expected(round_idx)), (
                f'rank{rank} round{round_idx + 1}: tensor not conserved: {t.tolist()}')

        # Round 1
        one_round(0)
        engine.finalize()
        if reverse:
            assert engine._comm._pg is relay  # the bug: _pg still points at the CLOSED relay
            assert relay._sock is None and not relay._conns
        else:
            # Oracle: the relay (the reused channel) is NOT closed by finalize.
            assert engine._comm._relay is relay and engine._comm._pg is relay
            assert engine._comm._store is store
            assert (relay._conns if rank == 0 else relay._sock is not None), 'relay sockets closed'
            # The reuse fast path must keep the very same channel object.
            engine.init_process_group(rank, _WORLD, MasterMetadata(zmq_ip='', zmq_port=0))
            assert engine._comm._pg is relay

        # Round 2
        if reverse:
            try:
                one_round(1)
            except Exception as e:  # noqa: BLE001 - the expected closed-relay failure
                q.put(('ok', rank, f'{type(e).__name__}: {e}', token))
            else:
                q.put(('bad', rank, 'round2 unexpectedly succeeded on a closed relay', token))
        else:
            one_round(1)
            assert engine._comm._relay is relay, 'relay dropped after the second round'
            q.put(('ok', rank, 'two rounds conserved; relay open', token))
    except Exception:  # noqa: BLE001 - report the full trace to the parent
        q.put(('err', rank, traceback.format_exc(), token))
    finally:
        if orig_finalize is not None:
            XCCLCheckpointEngine.finalize = orig_finalize
        try:
            if engine is not None:
                engine.close()  # real close(): rebuild_group=True teardown closes the relay
        except Exception:  # noqa: BLE001
            pass
        if dist.is_initialized():
            dist.destroy_process_group()


def _run_two_ranks(reverse: bool):
    ctx = mp.get_context('spawn')
    q = ctx.Queue()
    port = _free_port()
    procs = [ctx.Process(target=_child, args=(r, port, reverse, q)) for r in range(_WORLD)]
    for p in procs:
        p.start()
    results = []
    try:
        for _ in range(_WORLD):
            results.append(q.get(timeout=120))
        for p in procs:
            p.join(timeout=30)
    finally:
        for p in procs:
            if p.is_alive():
                p.terminate()
                p.join(timeout=10)
    assert len(results) == _WORLD, results
    for status, rank, detail, token in results:
        assert status == 'ok', f'rank{rank}: {detail}'
    return results


def test_relay_reuse_two_rounds_tensor_conserved_and_pg_open():
    results = _run_two_ranks(reverse=False)
    assert all('two rounds conserved' in d for _, _, d, _ in results)


def test_reverse_unconditional_close_breaks_round_two():
    results = _run_two_ranks(reverse=True)
    # Both ranks must fail on the closed relay, and each patched finalize emitted its marker.
    for status, rank, detail, token in results:
        assert token and token.startswith('F15_REV_MARK pid='), (rank, token)
        assert detail and not detail.startswith('round2 unexpectedly'), (rank, detail)
