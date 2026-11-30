# Copyright (c) ModelScope Contributors. All rights reserved.
"""H02b T41: the IPC REP socket is closed on EVERY exit of _receive_weights_from_ipc.

A leaked open socket makes a later GC of the cached context block forever in
``__del__ -> destroy -> term()``. Both exit legs are driven with REAL zmq over inproc (no peer
for the timeout leg; a real authenticated REQ peer for the empty-sync leg) -- no socket mocks.
The recording context only observes which sockets the production code creates.
"""
from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest
import torch
import zmq

from twinkle.checkpoint_engine.zmq_auth import send_auth_pyobj
from twinkle.sampler.vllm_sampler.vllm_worker_extension import TwinkleWorkerExtension


class _RecordingContext(zmq.Context):

    def __init__(self):
        super().__init__()
        # zmq's sugar mixin routes unknown attribute writes into setsockopt; bypass it.
        object.__setattr__(self, 'created', [])

    def socket(self, socket_type, *args, **kwargs):
        sock = super().socket(socket_type, *args, **kwargs)
        self.created.append(sock)
        return sock


def _worker(ctx):
    worker = object.__new__(TwinkleWorkerExtension)
    worker.device = torch.device('cpu')
    worker.rank = 0
    worker.model_runner = SimpleNamespace(parallel_config=SimpleNamespace(tensor_parallel_size=1))
    worker._zmq_ctx = ctx
    return worker


def _rep_sockets(ctx):
    return [s for s in ctx.created if s.socket_type == zmq.REP]


def test_receive_timeout_closes_the_rep_socket(monkeypatch):
    monkeypatch.setenv('TWINKLE_VLLM_IPC_TIMEOUT_S', '1')
    ctx = _RecordingContext()
    try:
        worker = _worker(ctx)
        with pytest.raises(RuntimeError, match='timeout'):
            worker._receive_weights_from_ipc(
                peft_config=None, base_sync_done=False, use_shm=True,
                zmq_handle='inproc://h02b-no-peer', auth_key='h02b-key', independent=True)
        reps = _rep_sockets(ctx)
        assert len(reps) == 1
        assert reps[0].closed, 'the REP socket leaked on the timeout exit'
    finally:
        ctx.destroy(linger=0)


def test_empty_sync_return_closes_the_rep_socket(monkeypatch):
    monkeypatch.setenv('TWINKLE_VLLM_IPC_TIMEOUT_S', '5')
    ctx = _RecordingContext()
    endpoint = 'inproc://h02b-empty-sync'
    key = 'h02b-key'
    peer_errors = []

    def peer():
        try:
            req = ctx.socket(zmq.REQ)
            req.bind(endpoint)
            send_auth_pyobj(req, {'empty': True}, key)
            assert req.recv() == b''  # the ready ack before the close
            req.close()
        except BaseException as exc:  # surfaced on the main thread below
            peer_errors.append(exc)

    thread = threading.Thread(target=peer, daemon=True)
    thread.start()
    try:
        worker = _worker(ctx)
        worker._receive_weights_from_ipc(
            peft_config=None, base_sync_done=False, use_shm=True,
            zmq_handle=endpoint, auth_key=key, independent=True)
        thread.join(10)
        assert not thread.is_alive() and not peer_errors, peer_errors
        reps = _rep_sockets(ctx)
        assert len(reps) == 1
        assert reps[0].closed, 'the REP socket leaked on the empty-sync return'
    finally:
        ctx.destroy(linger=0)
