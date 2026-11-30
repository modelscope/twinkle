# Copyright (c) ModelScope Contributors. All rights reserved.
# Adapted from https://github.com/volcengine/verl/blob/main/verl/checkpoint_engine/base.py
import os
import threading
import uuid
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait
from contextlib import contextmanager
from dataclasses import replace as _replace
from time import perf_counter
from typing import Any, Dict, List, Literal, Optional

from twinkle import Platform, get_logger, remote_class, remote_function
from .base import CheckpointEngine
from .delta import DeltaSyncConfig, resolve_delta_engine_cls
from .mixin import CheckpointEngineMixin
from .zmq_auth import generate_auth_key

logger = get_logger()

CheckpointEngineMode = Literal['auto', 'naive', 'colocate', 'standalone']
_VALID_MODES = {'auto', 'naive', 'colocate', 'standalone'}

#: Default ``rpc_timeout`` of the ``full`` backend: one hour covers a multi-terabyte weight set
#: over a slow link, while a peer stuck inside the sync collective still fails the driver's call.
FULL_SYNC_RPC_TIMEOUT = 3600.0


def _wait(result: Any) -> Any:
    """The value of a lazily collected call (its handle is called), or the value itself."""
    return result() if callable(result) else result


def _together(*calls) -> List[Any]:
    """Run the calls side by side and wait for all of them.

    Rendezvous pairs (a process-group init whose master blocks until every peer connects, a send
    and its receive) must not run one after the other.

    A failure is raised as soon as one call has failed, without waiting for the others: the survivor
    of a broken rendezvous blocks forever inside the collective, so waiting for every call to end
    first turned a diagnosable one-sided error into an unbounded hang with nothing on the console.
    The blocked sibling is left behind deliberately -- its actor is torn down by the caller.
    """
    pool = ThreadPoolExecutor(len(calls))
    futures = [pool.submit(lambda call=call: _wait(call())) for call in calls]
    done, _not_done = wait(futures, return_when=FIRST_EXCEPTION)
    for future in done:
        exception = future.exception()
        if exception is not None:
            pool.shutdown(wait=False, cancel_futures=True)
            raise exception
    pool.shutdown(wait=False)
    return [future.result() for future in futures]


@remote_class(execute='first', max_concurrency=3)
class CheckpointEngineManager:
    """Weight synchronization manager for local and Ray deployments; one per model/sampler pair.

    ``mode`` selects one of three synchronization paths:

    * ``naive`` streams a local model's weight generator directly into a local sampler.
    * ``colocate`` connects Ray model and sampler actors sharing GPUs through CUDA IPC.
    * ``standalone`` connects disaggregated Ray actors through NCCL/HCCL.

    ``auto`` uses ``naive`` only when both endpoints share the caller's direct-stream execution
    context; otherwise it uses ``standalone``. ``colocate`` remains an explicit allocation choice.

    The manager owns the policy version: every completed :meth:`sync_weights` adds one, and
    :meth:`version` reads it without waiting for a sync in progress. Built with a ``remote_group``
    it is a single actor every process shares (the training loop syncs, the streaming driver reads
    the version); syncs and :meth:`warm` run one at a time.

    The receivers are the sampler's current replicas. A standalone sync holds their generation
    (``pause_generation``) for the transfer and releases it after, so running requests continue on
    the new weights; when the replica set changed since the last sync the transport is rebuilt for
    the new set. New replicas get the current weights from :meth:`warm` before they serve.

    Architecture (following verl's CheckpointEngineManager):

        Trainer GPU(s)                          Rollout GPU(s)
        ┌──────────────────┐                    ┌──────────────────┐
        │ TransformersModel│                    │   vLLMSampler    │
        │  (Ray actors)    │                    │  (Ray actors)    │
        │        │         │                    │        │         │
        │        ▼         │                    │        ▼         │
        │ CheckpointEngine │ NCCL/HCCL/CUDA IPC │ CheckpointEngine │
        │  send_weights()  │ ─────────────────► │ receive_weights()│
        │                  │                    │        │         │
        │                  │                    │        ▼         │
        │                  │                    │ VLLMEngine       │
        │                  │                    │  update_weights()│
        └──────────────────┘                    └──────────────────┘

    Usage:
        >>> manager = CheckpointEngineManager(model=model, sampler=sampler)
        >>> manager.sync_weights()  # Call after each training step

    With colocated Ray actors the sync also moves the device between the two roles, in the order
    the training loop needs: the sampler's weights are woken (``sleep_level`` > 0), written, the
    trainer offloads (``offload_kwargs`` go to ``model.offload_to_cpu``), and the sampler's KV cache
    is woken, ready to generate. The training loop does the other half after it takes a batch:
    ``sampler.sleep(level)`` and ``model.reload_to_gpu()``.
    """

    def __init__(
        self,
        model: 'CheckpointEngineMixin',
        sampler: 'CheckpointEngineMixin',
        platform: Optional[str] = None,
        mode: CheckpointEngineMode = 'auto',
        sync_backend: Literal['full', 'delta_sharded'] = 'full',
        delta_config: Optional[DeltaSyncConfig] = None,
        channel: str = 'default',
        sleep_level: int = 0,
        offload_kwargs: Optional[Dict[str, Any]] = None,
        rpc_timeout: Optional[float] = None,
    ) -> None:
        """
        Args:
            model: The weight sender (a training model).
            sampler: The weight receiver (a sampler, or a reference model for :meth:`sync_ema`).
            platform: The device platform; picks the transport.
            mode: ``auto`` / ``naive`` / ``colocate`` / ``standalone``, see the class docstring.
            sync_backend: ``full`` sends every weight; ``delta_sharded`` sends only changed ones.
            delta_config: Settings of ``delta_sharded``.
            channel: Name of this manager's transport channel, separating managers that share actors.
            sleep_level: Colocate only: the level the training loop sleeps the sampler at; 0 means it
                never sleeps, so the sync wakes nothing.
            offload_kwargs: Colocate only: keyword arguments of ``model.offload_to_cpu`` after a sync.
            rpc_timeout: Bound in seconds on every RPC of a sync entry (:meth:`sync_weights`,
                :meth:`warm`, :meth:`sync_ema`, :meth:`close`), so a peer stuck inside a collective
                raises here instead of blocking the driver forever. ``None`` takes the backend's own
                default: ``delta_config.timeout_seconds`` for ``delta_sharded`` and
                :data:`FULL_SYNC_RPC_TIMEOUT` for ``full``. A full transfer scales with the model
                size, so a multi-terabyte weight set on a slow link may need a larger bound.
        """
        self.model = model
        self.sampler = sampler
        self.requested_mode = mode
        model_capabilities = model.checkpoint_transfer_capabilities()
        sampler_capabilities = sampler.checkpoint_transfer_capabilities()
        self.mode = self._resolve_mode(mode, model_capabilities, sampler_capabilities)
        if platform is None and self.mode != 'naive':
            endpoints = (model_capabilities, sampler_capabilities)
            capabilities = [_wait(item)
                            for endpoint in endpoints
                            for item in (endpoint if isinstance(endpoint, list) else [endpoint])]
            devices = {item['device_type'] for item in capabilities}
            if len(devices) != 1:
                raise ValueError(f'Checkpoint endpoints require one compatible device platform, got {sorted(devices)}.')
            platform = devices.pop()
        self.backend_cls = self.decide_backend_engine(platform, self.mode)
        if sync_backend not in ('full', 'delta_sharded'):
            raise ValueError(f'Unknown weight sync backend: {sync_backend}')
        if rpc_timeout is not None and not 0 < rpc_timeout < float('inf'):
            raise ValueError(f'checkpoint rpc_timeout must be finite and positive, got {rpc_timeout!r}')
        if sync_backend == 'delta_sharded' and self.mode != 'standalone':
            raise ValueError('delta_sharded requires standalone trainer and rollout actors')
        self.sync_backend = sync_backend
        self.delta_config = delta_config or DeltaSyncConfig()
        self.rpc_timeout = rpc_timeout
        if self.rpc_timeout is None:
            # Every backend gets a bound: an unbounded full sync turns a peer stuck in a collective
            # into a driver that never returns from the sync entry.
            self.rpc_timeout = (self.delta_config.timeout_seconds
                                if sync_backend == 'delta_sharded' else FULL_SYNC_RPC_TIMEOUT)
        self.delta_engine_cls = None
        self._delta_platform = None
        if sync_backend == 'delta_sharded':
            # Fail at construction, not mid-sync, when the platform has no delta transport.
            self._delta_platform = Platform.get_platform(platform).__name__
            # SGLang samplers receive in process (sglang's own update channel is the
            # transport), so the trainer collects the flush stream instead of broadcasting it.
            # Probed on the CLASS, not the instance: a unittest.mock.Mock sampler answers
            # hasattr on every name, and a flipped probe would route the wire lane into the
            # collect orchestration.
            self._delta_collect = hasattr(type(self.sampler), 'receive_delta_flushes')
            if self._delta_collect:
                if self._delta_platform != 'GPU':
                    raise ValueError('delta_sharded on an SGLang sampler is CUDA-only: the collect '
                                     'engine gathers the flush stream on the trainer GPUs.')
                self.delta_config = _replace(self.delta_config, transport='collect')
            else:
                self.delta_engine_cls = resolve_delta_engine_cls(self._delta_platform)
        self._delta_replica_count = None
        self._delta_round = 0
        self._delta_failed = False
        self.last_delta_metrics = None
        self._sync_lock = threading.RLock()
        self._version = 0
        if not isinstance(channel, str) or not channel:
            raise ValueError(f'checkpoint channel must be a non-empty string, got {channel!r}.')
        self.channel = channel
        self.sleep_level = int(sleep_level)
        self.offload_kwargs = dict(offload_kwargs or {})
        self.backend = None if self.mode == 'naive' else self.backend_cls.backend_name
        # Signs the engine's control frames. Generated here and delivered to both sides through the
        # Ray control path, so a peer that guessed the endpoint path still cannot inject frames.
        self._auth_key = generate_auth_key()
        # The receiver replicas the open channel was built for; None when no channel is open.
        self._members = None

        if self.mode != 'naive':
            try:
                with self._rpc_timeouts():
                    self._members = self._activate_checkpoint_channel()
            except BaseException:
                try:
                    self._close_checkpoint_channel()
                except Exception:
                    logger.warning('Failed to fully close checkpoint channel %s after initialization failure.',
                                   channel, exc_info=True)
                raise

        # LoRA sync state: tracks whether the first full sync has been done.
        # After the first sync, only LoRA adapter weights are transferred.
        self.base_sync_done: bool = False
        self._merge_and_sync = True
        # Cached peft_config dict for LoRA-only sync.
        # Fetched lazily from the model on first LoRA sync.
        self._peft_config: dict | None = None
        self._model_keys: Optional[List[str]] = None

    @staticmethod
    def _resolve_mode(
        mode: CheckpointEngineMode,
        model_capabilities: Any,
        sampler_capabilities: Any,
    ) -> Literal['naive', 'colocate', 'standalone']:
        if mode not in _VALID_MODES:
            valid = ', '.join(sorted(_VALID_MODES))
            raise ValueError(f'Unknown checkpoint engine mode {mode!r}; expected one of: {valid}.')

        senders = model_capabilities if isinstance(model_capabilities, list) else [model_capabilities]
        receivers = sampler_capabilities if isinstance(sampler_capabilities, list) else [sampler_capabilities]
        if not senders or not receivers:
            raise ValueError('Checkpoint synchronization requires at least one sender and receiver.')
        # A lazy-collected capability answers with the plain dict ONLY when the call ran in
        # THIS process; a remote endpoint answers with a pending handle. That shape -- chosen
        # entirely by the infra transport, never by an identity embedded in the declaration --
        # is the co-execution test: direct streaming needs both roles as local objects here,
        # each declaring its half of the capability.
        direct = (len(senders) == len(receivers) == 1
                  and isinstance(senders[0], dict) and isinstance(receivers[0], dict)
                  and bool(senders[0].get('direct_stream')) and bool(receivers[0].get('direct_stream')))
        if mode == 'auto':
            return 'naive' if direct else 'standalone'
        if mode == 'naive' and not direct:
            raise ValueError("mode='naive' requires a shared direct-stream execution context.")
        return mode

    @staticmethod
    def decide_backend_engine(
        platform: Optional[str] = None,
        mode: Literal['naive', 'colocate', 'standalone'] = 'standalone',
    ) -> Optional['CheckpointEngine']:
        if mode == 'naive':
            return None

        if mode == 'colocate':
            from twinkle.checkpoint_engine import IPCCheckpointEngine
            return IPCCheckpointEngine
        if mode != 'standalone':
            raise ValueError(f'Cannot select a backend for unresolved mode {mode!r}.')
        # The platform decides its own engine; a literal 'GPU' would mask NPU/XPU
        # because ``Platform.get_platform('GPU')`` always resolves to the NVIDIA
        # platform, so the driver would build an NCCL topology while the workers
        # instantiate the HCCL/XCCL engine.
        return Platform.get_platform(platform).checkpoint_engine()[0]

    # ── Channel ──────────────────────────────────────────────────────────────

    def _activate_checkpoint_channel(self, receiver: Any = None, channel: Optional[str] = None) -> tuple:
        """Select the channel on both sides; returns the ids of the receiver replicas it reached."""
        receiver = self.sampler if receiver is None else receiver
        channel = channel or self.channel
        self.model.activate_checkpoint_engine(self.backend, channel, auth_key=self._auth_key)
        members = receiver.activate_checkpoint_engine(self.backend, channel, auth_key=self._auth_key)
        return tuple(members if isinstance(members, list) else [members])

    def _close_checkpoint_channel(self, receiver: Any = None, channel: Optional[str] = None) -> None:
        receiver = self.sampler if receiver is None else receiver
        channel = channel or self.channel
        # NCCL comm teardown is a rendezvous: dropping the model rank0 PG runs
        # ProcessGroupNCCL::~ProcessGroupNCCL -> abort() -> waitForFutureOrTimeout, which blocks
        # until the receiver peers abort too. Resetting the model first and the receiver only in
        # the finally deadlocks -- the model waits for peers that are never told to reset (the
        # receiver call cannot run until the blocked model call returns). Dispatch both sides
        # side by side, like the init/send/receive rendezvous in _transfer.
        _together(
            lambda: self.model.reset_checkpoint_engine(channel, self.backend),
            lambda: receiver.reset_checkpoint_engine(channel, self.backend))

    @remote_function(collect='first', lazy_collect=False)
    def close(self) -> None:
        """Tear down this manager's channel; the next sync rebuilds it."""
        with self._sync_lock, self._rpc_timeouts():
            if self.mode == 'naive' or self._members is None:
                return
            try:
                self._close_checkpoint_channel()
            finally:
                self._members = None
                self.base_sync_done = False

    # ── Version ──────────────────────────────────────────────────────────────

    @remote_function(collect='first', lazy_collect=False)
    def state_dict(self) -> Dict[str, Any]:
        """Return the manager's JSON-compatible logical state."""
        return {
            'format': 'twinkle.checkpoint-engine-manager.v1',
            'version': self._version,
        }

    @remote_function(collect='first', lazy_collect=False)
    def load_state_dict(self, state: Optional[Dict[str, Any]]) -> None:
        """Restore the logical version; a new transport still performs its first full sync."""
        if state is None:
            return
        if not isinstance(state, dict) or state.get('format') != 'twinkle.checkpoint-engine-manager.v1':
            raise ValueError('unsupported CheckpointEngineManager component state')
        version = state.get('version')
        if isinstance(version, bool) or not isinstance(version, int) or version < 0:
            raise ValueError('CheckpointEngineManager state version must be a non-negative integer')
        with self._sync_lock:
            self._version = version

    @remote_function(collect='first', lazy_collect=False)
    def version(self) -> int:
        """How many syncs have completed; read without waiting for one in progress."""
        return self._version

    # ── Sync ─────────────────────────────────────────────────────────────────

    @remote_function(collect='first', lazy_collect=False)
    def sync_weights(self, merge_and_sync=True):
        """Push the model's current weights to every sampler replica, then advance the version.

        Args:
            merge_and_sync (bool, optional): Whether to merge and sync the weights.
                - If True: LoRA weights are merged into the base model, then the
                combined weights are synchronized to the sampler on every call.
                - If False: On the first call, base model weights are synced to the
                sampler. On subsequent calls, only the LoRA adapter weights are
                synced incrementally.
                Defaults to True.
        """
        with self._sync_lock, self._rpc_timeouts():
            self._merge_and_sync = merge_and_sync
            if self.sync_backend == 'delta_sharded':
                # The delta session holds and releases generation itself (begin/publish).
                self._sync_delta_weights(merge_and_sync)
            elif self.mode == 'colocate':
                self._sync_colocate(merge_and_sync)
            else:
                self.sampler.pause_generation()
                try:
                    if self.mode == 'naive':
                        self._sync_weights_naive(merge_and_sync)
                    else:
                        self._sync_channel(merge_and_sync)
                finally:
                    self.sampler.resume_generation()
            self._version += 1

    def _wake_sampler(self, tags: List[str]) -> None:
        if self.sleep_level > 0:
            self.sampler.wake_up(tags=tags)

    def _sync_colocate(self, merge_and_sync):
        """Weights in, trainer out, KV cache in: the sampler is ready to generate when this returns."""
        # Backward's freed blocks are still reserved by the trainer's allocator. The
        # sampler is another process: return those blocks before it restores its weights.
        _wait(self.model.empty_cache())
        self._wake_sampler(['weights'])
        if not self._sync_weights_direct_vllm(merge_and_sync):
            self._sync_channel(merge_and_sync)
        self.model.offload_to_cpu(**self.offload_kwargs)
        self._wake_sampler(['kv_cache'])

    def _abandon_channel(self) -> None:
        """Mark the channel unusable and reset the peers without waiting for them.

        Failure path only. A rendezvous one side never reached leaves the other blocked inside a
        collective, and a Ray call to a blocked actor never returns, so a synchronous teardown here
        would swallow the original error forever. It would also re-enter this actor through Ray
        (:meth:`close` is a remote method) and wait on ``_sync_lock``, which the failing
        :meth:`sync_weights` already holds. The reset is therefore dispatched on a daemon thread: it
        lands when the peer can serve it and dies with the process when it cannot. Clearing
        ``_members`` is what makes the next sync rebuild rather than reuse the broken transport.
        """
        self._members = None
        self.base_sync_done = False

        def reset():
            try:
                self._close_checkpoint_channel()
            except Exception:
                logger.warning('Failed to reset checkpoint channel %s after a sync failure.', self.channel,
                               exc_info=True)

        threading.Thread(target=reset, name='checkpoint-channel-reset', daemon=True).start()

    def _sync_channel(self, merge_and_sync):
        """Checkpoint-engine sync over the manager's channel, rebuilt when the replicas changed."""
        try:
            members = self._activate_checkpoint_channel()
            if members != self._members:
                if self._members is not None:
                    logger.info('Sampler replicas changed (%s -> %s); rebuilding checkpoint channel %s.',
                                len(self._members), len(members), self.channel)
                    self._close_checkpoint_channel()
                    members = self._activate_checkpoint_channel()
                self._members = members
                self.base_sync_done = False
            self._transfer(self.sampler, len(self._members), merge_and_sync, self.base_sync_done)
        except BaseException:
            # A failed sync can leave the transport half-torn -- a NCCL group in error state, a
            # dead socket. Abandon it rather than closing it synchronously, so the original error
            # reaches the driver and the next attempt rebuilds instead of reusing the broken one.
            self._abandon_channel()
            raise
        if not self.base_sync_done:
            self.base_sync_done = True
            if not merge_and_sync:
                logger.info('Base model sync completed, subsequent syncs will be LoRA-only')

    def _transfer(self, receiver, receiver_count: int, merge_and_sync: bool, base_sync_done: bool) -> None:
        """One checkpoint-engine round from the model to ``receiver``'s ``receiver_count`` replicas."""
        model_world_size = self.model.device_mesh.world_size
        model_metadata = self.model.prepare_checkpoint_engine([True] + [False] * (model_world_size - 1))
        receiver.prepare_checkpoint_engine(False)
        model_kwargs, sampler_kwargs = self.backend_cls.build_topology(
            model_world_size,
            receiver_count,
            [model_metadata],
        )
        # The TCPStore server (model rank 0) blocks until all clients (sampler ranks) connect.
        _together(lambda: self.model.init_checkpoint_process_group(**model_kwargs),
                  lambda: receiver.init_checkpoint_process_group(**sampler_kwargs))

        peft_config = self._adapter_config(base_sync_done, merge_and_sync)

        self._ensure_model_keys()
        _together(
            lambda: self.model.send_weights(
                base_sync_done=base_sync_done, merge_and_sync=merge_and_sync, model_keys=self._model_keys),
            lambda: receiver.receive_weights(base_sync_done=base_sync_done, peft_config=peft_config))

        self.model.finalize_checkpoint_engine()
        receiver.finalize_checkpoint_engine()

    def _sync_weights_direct_vllm(self, merge_and_sync):
        """Colocated trainer bucket -> vLLM TP workers, for both full and LoRA-only syncs.

        CUDA and NPU share this path; other sampler backends retain the checkpoint-engine
        protocol. Physical UUIDs, rather than inferred rank strides, pair each receiver
        with its trainer device. NPU uses SHM buckets if device IPC is unavailable.
        """
        if (os.environ.get('TWINKLE_DISABLE_DIRECT_VLLM_SYNC', '0') == '1'
                or not hasattr(self.sampler, 'direct_weight_sync_metadata')
                or not hasattr(self.model, 'direct_weight_sync_device')):
            return False
        replicas = self.sampler.direct_weight_sync_metadata()
        if not isinstance(replicas, list) or not replicas or any(target is None for target in replicas):
            return False
        targets = [target for replica in replicas for target in (replica if isinstance(replica, list) else [replica])]
        devices = self.model.direct_weight_sync_device()
        receiver_devices = [target['device_uuid'] for target in targets]
        if len(set(receiver_devices)) != len(receiver_devices):
            raise ValueError('Direct vLLM receivers must have unique physical device UUIDs.')
        if any(devices.count(device) != 1 for device in receiver_devices):
            raise ValueError('Each direct vLLM receiver must share exactly one trainer device.')
        peft_config = self._adapter_config(self.base_sync_done, merge_and_sync)
        self._ensure_model_keys()
        _together(
            lambda: self.model.send_weights_to_vllm(
                targets, channel=self.channel, auth_key=self._auth_key,
                base_sync_done=self.base_sync_done, merge_and_sync=merge_and_sync,
                peft_config=peft_config, model_keys=self._model_keys),
            lambda: self.sampler.receive_weights_direct(
                targets, auth_key=self._auth_key, base_sync_done=self.base_sync_done,
                peft_config=peft_config))
        if not self.base_sync_done:
            self.base_sync_done = True
            if not merge_and_sync:
                logger.info('Base model sync completed, subsequent syncs will be LoRA-only')
        logger.info('Direct colocated weight sync completed: %s vLLM workers (per-device trainer -> worker IPC).',
                    len(targets))
        return True

    @staticmethod
    def _is_colocated(replicas: Any, devices: Any) -> bool:
        """True when every new replica worker shares exactly one trainer GPU (lend colocation).

        ``replicas`` is the per-replica metadata from ``direct_weight_sync_metadata`` (each
        replica a list of TP-worker targets, or a single target); ``devices`` is the trainer's
        per-rank GPU UUIDs. A flex replica on a distinct GPU returns False (NCCL is correct);
        a colocated replica on a trainer GPU returns True (NCCL would duplicate the device).
        """
        if not isinstance(replicas, list) or not replicas or any(t is None for t in replicas):
            return False
        targets = [t for r in replicas for t in (r if isinstance(r, list) else [r])]
        if not devices:
            return False
        receiver_devices = [t['device_uuid'] for t in targets]
        if len(set(receiver_devices)) != len(receiver_devices):
            return False
        return bool(receiver_devices) and all(devices.count(d) == 1 for d in receiver_devices)

    def _warm_colocated_ipc(self, sub: Any, channel: str) -> bool:
        """Warm colocated new replicas via direct IPC; return False to use checkpoint-engine sync.

        Lend grows sampler replicas onto the trainer's GPUs while the trainer is offloaded
        (defect118). The NCCL checkpoint PG would assign trainer rank 0 and the new replica
        rank 1 to the same CUDA device -> "Duplicate GPU detected" -> actor death. Direct IPC
        pairs by device UUID and streams weights bucket-by-bucket, so it handles same-GPU and
        an offloaded model (CPU -> GPU per bucket). Reclaim retires the lent replicas before
        the next sync_weights, so the main NCCL channel never sees a colocated replica.
        """
        if not hasattr(sub, 'direct_weight_sync_metadata') or not hasattr(self.model, 'direct_weight_sync_device'):
            return False
        replicas = sub.direct_weight_sync_metadata()
        devices = self.model.direct_weight_sync_device()
        if not self._is_colocated(replicas, devices):
            # A partly colocated replica set cannot go through NCCL either: the checkpoint group
            # would place a new worker on the trainer rank's CUDA device ("Duplicate GPU detected")
            # and kill the actor. Refuse here with the reason, instead of letting it die there.
            targets = [t for r in (replicas if isinstance(replicas, list) else [])
                       for t in (r if isinstance(r, list) else [r])]
            shared = sorted({t['device_uuid'] for t in targets if t is not None and t['device_uuid'] in devices})
            if shared:
                raise ValueError(
                    f'The new sampler replicas mix layouts: {len(shared)} of their GPU(s) are also trainer '
                    f'GPUs ({shared}), the rest are not. NCCL cannot carry a worker that shares a device with '
                    'the trainer rank, and direct IPC needs every worker on a trainer GPU. Grow the sampler '
                    'through colocated (lend) GPUs or through distinct (flex) GPUs in separate steps.')
            return False
        targets = [t for r in replicas for t in (r if isinstance(r, list) else [r])]
        self._ensure_model_keys()
        if not self._merge_and_sync and self.base_sync_done:
            steps = (False, True)
        else:
            # A merged publication after training must include the learned adapters.
            steps = (self.base_sync_done and self._merge_and_sync,)
        for base_sync_done in steps:
            peft_config = self._adapter_config(base_sync_done, self._merge_and_sync)
            _together(
                lambda b=base_sync_done, p=peft_config: self.model.send_weights_to_vllm(
                    targets, channel=channel, auth_key=self._auth_key,
                    base_sync_done=b, merge_and_sync=self._merge_and_sync,
                    peft_config=p, model_keys=self._model_keys),
                lambda b=base_sync_done, p=peft_config: sub.receive_weights_direct(
                    targets, auth_key=self._auth_key, base_sync_done=b, peft_config=p))
        logger.info('Warm via direct colocated IPC: %s new vLLM workers (defect118).', len(targets))
        return True

    # ── New replicas ─────────────────────────────────────────────────────────

    @remote_function(collect='first', lazy_collect=False)
    def prepare_for_lending(self) -> None:
        """Prepare merged publication while the trainer still owns its devices."""
        with self._sync_lock, self._rpc_timeouts():
            prepare = getattr(self.model, 'prepare_for_lending', None)
            if self._merge_and_sync and prepare is not None:
                prepare()

    @remote_function(collect='first', lazy_collect=False)
    def restore_after_lending(self) -> None:
        """Undo publication preparation after the trainer has reloaded its parameters."""
        with self._sync_lock, self._rpc_timeouts():
            restore = getattr(self.model, 'restore_after_lending', None)
            if restore is not None:
                restore()

    @remote_function(collect='first', lazy_collect=False)
    def warm(self, sub) -> None:
        """Load the current weights into new sampler replicas before they take requests.

        ``sub`` is a handle holding only the new replicas (``add_workers`` passes it to its
        ``warmup``). The transfer runs on a channel of its own, closed afterwards; the next
        :meth:`sync_weights` rebuilds the main channel for the grown replica set.

        Colocated new replicas (adaptive lend onto the trainer's GPUs) take the direct IPC
        path: NCCL cannot place the trainer rank 0 and a new replica on the same CUDA device
        ("Duplicate GPU detected", defect118). Flex growth on distinct GPUs keeps NCCL.
        """
        if self.mode != 'standalone' or self.sync_backend != 'full':
            raise NotImplementedError(
                f'warm needs mode="standalone" with sync_backend="full" (got mode={self.mode!r}, '
                f'sync_backend={self.sync_backend!r}): colocated replicas share the trainer\'s devices '
                'and the delta session has a fixed replica set.')
        with self._sync_lock, self._rpc_timeouts(sub):
            channel = f'{self.channel}-warm-{uuid.uuid4().hex[:8]}'
            if self._warm_colocated_ipc(sub, channel):
                return
            try:
                count = len(self._activate_checkpoint_channel(sub, channel))
                # A merged publication must include learned adapters, not just the initial base.
                base_sync_done = self.base_sync_done and self._merge_and_sync
                self._transfer(sub, count, self._merge_and_sync, base_sync_done)
                # LoRA-only syncs need the base first, then the current adapter on top of it.
                if not self._merge_and_sync and self.base_sync_done:
                    self._transfer(sub, count, self._merge_and_sync, True)
            finally:
                self._close_checkpoint_channel(sub, channel)

    # ── Delta ────────────────────────────────────────────────────────────────

    def _prepare_delta_transport(self):
        if getattr(self, '_delta_collect', False):
            capabilities = self.sampler.validate_delta_sampler(self.delta_config)
            replicas = capabilities if isinstance(capabilities, list) else [capabilities]
            # No wire endpoint: the flush stream travels through the manager itself, so the only
            # trainer-side preparation is the collect engine (built inside prepare_delta_sync).
            self.model.prepare_delta_sync(self.delta_config)
            return None, len(replicas)
        capabilities = self.sampler.validate_delta_sampler(self.delta_config)
        replicas = capabilities if isinstance(capabilities, list) else [capabilities]
        if self._delta_platform == 'NPU':
            return self._prepare_delta_transport_npu(replicas)
        workers = self.sampler.delta_sampler_metadata()
        if len(workers) != sum(replica['tp'] for replica in replicas):
            raise ValueError('delta topology does not include every rollout TP worker')
        devices = {(worker['node_ip'], worker['device_uuid']) for worker in workers}
        if len(devices) != len(workers):
            raise ValueError('delta checkpoint receivers must occupy distinct rollout GPUs')
        metadata = self.model.prepare_delta_sync(self.delta_config)
        return dict(metadata, world_size=len(workers) + 1, rollout_workers=workers), len(replicas)

    def _prepare_delta_transport_npu(self, replicas):
        """NPU rendezvous: workers join the trainer's HCCL group themselves, so there is no worker list.

        Group rank 0 is the trainer; rollout workers follow replica-major, TP-minor, so the world size is
        every replica's TP size plus the trainer.
        """
        metadata = self.model.prepare_delta_sync(self.delta_config)
        for replica in replicas:
            if replica['device'] != metadata['device']:
                raise ValueError(f"delta device mismatch: trainer is {metadata['device']!r}, "
                                 f"rollout worker is {replica['device']!r}")
        ranks = [replica.get('replica_rank') for replica in replicas]
        if sorted(ranks, key=lambda rank: (rank is None, rank)) != list(range(len(replicas))):
            raise ValueError(f'delta replica ranks {ranks} must be exactly 0..{len(replicas) - 1} without duplicates')
        world_size = sum(replica['tp'] for replica in replicas) + 1
        return dict(metadata, world_size=world_size), len(replicas)

    def _sync_delta_weights(self, merge_and_sync):
        if not merge_and_sync:
            raise ValueError('delta_sharded does not support LoRA synchronization')
        if self._delta_failed:
            raise RuntimeError('delta session failed; restart the entire training/rollout job before full seed')
        started = perf_counter()
        seed = self._delta_replica_count is None
        if seed:
            endpoint, replica_count = self._prepare_delta_transport()
        try:
            self.sampler.begin_delta_sync()
            if getattr(self, '_delta_collect', False):
                # Collect-then-forward: the trainer gathers the flush stream on rank 0 and hands
                # it back; the sampler then forwards each flush into its TP workers through
                # sglang's own update channel. The halves are strictly ordered (the stream must
                # exist before it can be applied), unlike the wire lane's overlapping pair.
                if seed:
                    self._delta_replica_count = replica_count
                sends = _wait(self.model.send_delta_weights())
                sends = [send for send in (sends if isinstance(sends, list) else [sends])
                         if isinstance(send, dict)]
                # Rank 0's engine is the only collector, but every rank's result carries the
                # key (an empty stream is a legitimate zero-change round, not a failure).
                flushes = next((send['flushes'] for send in sends if 'flushes' in send), None)
                if flushes is None:
                    raise RuntimeError('the delta collect engine returned no flush stream: the '
                                       "trainer side did not gather rank 0's flushes")
                metrics = [{k: v for k, v in send.items() if k != 'flushes'} for send in sends]
                worker_metrics = _wait(self.sampler.receive_delta_flushes(flushes))
            else:
                if seed:
                    _together(lambda: self.model.init_delta_transport(endpoint),
                              lambda: self.sampler.init_delta_sampler_transport(endpoint))
                    self._delta_replica_count = replica_count
                metrics, worker_metrics = _together(self.model.send_delta_weights, self.sampler.receive_delta_weights)
            results = worker_metrics if isinstance(worker_metrics, list) else [worker_metrics]
            if len(results) != self._delta_replica_count or any(
                    result['changed'] != results[0]['changed'] for result in results):
                raise ValueError('delta rollout replicas disagree about update completion')
            self.sampler.publish_delta_sampler()
            self._delta_round += 1
            self.base_sync_done = True
            self.last_delta_metrics = {'trainers': metrics, 'workers': worker_metrics,
                                       'total_seconds': perf_counter() - started, 'seed': seed}
        except Exception:
            self._delta_failed = True
            try:
                self.sampler.fail_delta_sampler()
            except Exception:
                logger.exception('Could not pause failed delta sampler; restart rollout actors before serving')
            raise

    @remote_function(collect='first', lazy_collect=False)
    def close_sync_session(self):
        """Release delta snapshots and communicators; keep rollout paused until a new full seed."""
        with self._sync_lock, self._rpc_timeouts():
            if self.sync_backend == 'delta_sharded':
                self._close_delta_session()

    @contextmanager
    def _rpc_timeouts(self, *others: Any):
        """Bound every ``ray.get`` of a sync entry on both proxies (and ``others``) for its duration.

        A peer stuck inside a collective (alive, so Ray raises no actor error) otherwise blocks
        the driver forever inside ``_sync_lock``, and every later sync queues behind it. The
        bound is written on the proxies' RPC attribute only: the dispatch layer resolves actor
        creation from its own attribute, so this cannot cut a creation short. The proxies are
        this manager's own and the entry holds ``_sync_lock``, so no other sync runs under the
        narrowed bound.
        """
        if self.rpc_timeout is None or self.mode == 'naive':
            yield
            return
        missing = object()
        previous = [(actor, getattr(actor, '_ray_get_timeout', missing)) for actor in (self.model, self.sampler, *others)]
        try:
            for actor, _ in previous:
                actor._ray_get_timeout = self.rpc_timeout
            yield
        finally:
            for actor, timeout in previous:
                if timeout is missing:
                    object.__delattr__(actor, '_ray_get_timeout')
                else:
                    actor._ray_get_timeout = timeout

    def _close_delta_session(self):
        errors = []
        close_methods = (self.sampler.close_delta_sampler, self.model.close_delta_trainer)
        for close in close_methods:
            try:
                close()
            except Exception as error:
                errors.append(error)
        if errors:
            self._delta_failed = True
            raise RuntimeError('delta cleanup failed; restart the affected actors') from errors[0]
        self._delta_replica_count = None
        self._delta_round = 0
        # Cleanup cannot make an unknown partially updated model safe for a new session.
        self.base_sync_done = False

    # ── Shared helpers ───────────────────────────────────────────────────────

    def _adapter_config(self, base_sync_done: bool, merge_and_sync: bool) -> Optional[Dict[str, Any]]:
        """The cached PEFT config for a LoRA-only sync; None for a full transfer.

        ``base_sync_done`` is a parameter, not ``self.base_sync_done``: :meth:`warm` stages a
        new replica's base first (False) and only then the adapter (True), so the two can
        differ within one manager.
        """
        if not base_sync_done or merge_and_sync:
            return None
        if self._peft_config is None:
            self._peft_config = self.model.get_peft_config_dict()
        return self._peft_config

    def _ensure_model_keys(self):
        if self._model_keys is not None:
            return

        if hasattr(self.sampler, 'get_state_keys'):
            self._model_keys = self.sampler.get_state_keys()

        if self._model_keys is None:
            self._model_keys = []

        # vLLM may have grouped params - use word boundaries to avoid substring matches
        import re
        _STACKED_MAPPINGS = [
            (re.compile(r'\bqkv_proj\b'), ('q_proj', 'k_proj', 'v_proj', 'q', 'k', 'v')),
            (re.compile(r'\bgate_up_proj\b'), ('gate_proj', 'up_proj')),
            (re.compile(r'\bin_proj_qkvz\b'), ('in_proj_qkv', 'in_proj_z')),
            (re.compile(r'\bin_proj_ba\b'), ('in_proj_b', 'in_proj_a')),
            (re.compile(r'\blanguage_model\.model\b'), ('model.language_model', )),
            (re.compile(r'^visual\.'), ('model.visual.', )),
        ]

        def _expand_keys(keys):
            result = set(keys)
            for key in keys:
                for pattern, individuals in _STACKED_MAPPINGS:
                    if pattern.search(key):
                        for ind in individuals:
                            result.add(pattern.sub(ind, key))
            return result

        # Two passes for chain expansion (e.g., language_model.model + qkv_proj)
        expanded = _expand_keys(self._model_keys)
        expanded = _expand_keys(expanded)
        self._model_keys = list(expanded)

    def _sync_weights_naive(self, merge_and_sync):
        """Stream model weights directly into a local sampler."""
        peft_config = self._adapter_config(self.base_sync_done, merge_and_sync)

        self._ensure_model_keys()
        weights = self.model._get_weight_generator(
            base_sync_done=self.base_sync_done,
            merge_and_sync=merge_and_sync,
            model_keys=self._model_keys,
        )
        self.sampler.receive_weights(
            weights=weights,
            base_sync_done=self.base_sync_done,
            peft_config=peft_config,
        )

        if not self.base_sync_done:
            self.base_sync_done = True
            if not merge_and_sync:
                logger.info('Base model sync completed, subsequent syncs will be LoRA-only')

    # ── Paired EMA sync (policy → reference) ────────────────────────────────

    @remote_function(collect='first', lazy_collect=False)
    def sync_ema(self, alpha: float):
        """Synchronize reference weights as an EMA of policy weights.

        Each policy rank k and reference rank k form an independent 2-rank NCCL group:
        policy sends its LOCAL shard parameters, reference receives and applies
        ``param.mul_(alpha).add_(received, alpha=1-alpha)``.  Peak memory per rank is two engine
        buckets -- the engine allocates its staging buffers before the send/receive roles split,
        so the unused direction's buffer is paid for too (configurable, default 2x3 GB),
        independent of model size.

        Requires policy and reference to have the SAME parallel_spec (identical sharding),
        so local parameter names and shapes match one-to-one across the pair. ``sampler`` is the
        reference model here.

        Args:
            alpha: EMA decay factor.  ``ref = alpha * ref + (1 - alpha) * policy``.
                   Closer to 1 means slower tracking.
        """
        with self._sync_lock, self._rpc_timeouts():
            if self.mode == 'naive':
                self._sync_ema_naive(alpha)
                return

            self._members = self._activate_checkpoint_channel()
            world_size = self.model.device_mesh.world_size
            ref_world_size = self.sampler.device_mesh.world_size
            if world_size != ref_world_size:
                raise ValueError(
                    f'Paired EMA requires policy and reference to have the same world_size '
                    f'(policy={world_size}, reference={ref_world_size}); use the same parallel_spec.')

            # Phase 1: all policy ranks prepare as master (each gets a unique TCPStore port).
            all_metadata = self.model.prepare_ema_sender()
            if not isinstance(all_metadata, list):
                all_metadata = [all_metadata]
            # Reference ranks prepare as non-master (allocate receive buffers).
            # Scalar False: dispatch='slice' broadcasts it identically to every rank.
            self.sampler.prepare_checkpoint_engine(False)

            # Phase 2: init paired 2-rank groups (policy rank k = NCCL rank 0, ref rank k = rank 1).
            _together(
                lambda: self.model.init_checkpoint_process_group(
                    rank=[0] * world_size, world_size=[2] * world_size, master_metadata=all_metadata),
                lambda: self.sampler.init_checkpoint_process_group(
                    rank=[1] * world_size, world_size=[2] * world_size, master_metadata=all_metadata))

            # Phase 3: concurrent send (local shard) / receive+EMA.
            _together(lambda: self.model.send_weights(local=True), lambda: self.sampler.receive_weights_ema(alpha))

            # Phase 4: finalize.
            self.model.finalize_checkpoint_engine()
            self.sampler.finalize_checkpoint_engine()

    def _sync_ema_naive(self, alpha: float):
        """In-process EMA: blend policy's live local parameters into the reference's live ones.

        The policy is read in the reference's key space (``_get_local_ema_source_state``): a PEFT policy
        arrives with its adapters folded and canonical names, so ``ref_state[name]`` is always found.
        """
        import torch
        policy_state = dict(self.model._get_local_ema_source_state())
        ref_state = dict(self.sampler._get_local_state_dict())
        with torch.no_grad():
            for name, policy_param in policy_state.items():
                CheckpointEngineMixin.blend_ema(ref_state[name], policy_param.data, alpha)
