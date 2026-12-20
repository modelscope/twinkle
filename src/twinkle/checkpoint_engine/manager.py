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

CheckpointEngineTransport = Literal['auto', 'local', 'ipc', 'channel']
_VALID_TRANSPORTS = {'auto', 'local', 'ipc', 'channel'}

#: Default ``rpc_timeout`` of the ``full`` backend: one hour covers a multi-terabyte weight set
#: over a slow link, while a peer stuck inside the sync collective still fails the driver's call.
FULL_SYNC_RPC_TIMEOUT = 3600.0


def _close_timeout() -> float:
    """Bound (seconds) on the channel-teardown reset wait; ``TWINKLE_CKPT_CLOSE_TIMEOUT_S`` overrides.

    Teardown is best-effort: a peer stuck in a collective must not block the driver forever, so the
    reset wait is capped well below the sync RPC budget and a timeout abandons rather than hangs.
    """
    env = os.environ.get('TWINKLE_CKPT_CLOSE_TIMEOUT_S')
    if env:
        value = float(env)
        if value <= 0:
            raise ValueError(f'TWINKLE_CKPT_CLOSE_TIMEOUT_S must be > 0, got {value}')
        return value
    return 120.0


def _wait(result: Any) -> Any:
    """The value of a lazily collected call (its handle is called), or the value itself."""
    return result() if callable(result) else result


def _together(*calls) -> List[Any]:
    """Run the calls side by side and wait for all of them; raise as soon as one fails.

    Rendezvous pairs (process-group init, send/receive) must not run one after the other. A
    blocked sibling is left behind deliberately -- its actor is torn down by the caller.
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

    ``transport`` names how the weights travel: ``local`` streams a local model's weight generator
    directly into a local sampler in the same process; ``ipc`` hands weights to a sampler that shares
    the trainer's GPUs through CUDA IPC (a device-direct hand-off when the sampler offers one, else
    the IPC channel); ``channel`` sends them over the platform's channel engine (NCCL on GPU, HCCL
    on NPU, XCCL on XPU) to actors on separate devices. ``auto`` picks ``local`` when both endpoints
    share the caller's direct-stream execution context, otherwise ``channel``.

    Every completed :meth:`sync_weights` advances the policy version; :meth:`version` reads it
    without waiting for a sync in progress. Syncs and :meth:`warm` run one at a time. A sync over a
    channel pauses sampler generation for the transfer and rebuilds the transport when the replica
    set changed; new replicas get the current weights from :meth:`warm` before they serve.

    The manager only moves weights. Whether the trainer is offloaded between syncs, and whether
    the sampler sleeps, belong to the training loop that calls :meth:`sync_weights`: it wakes the
    sampler's weights and reloads the trainer before the call, and offloads the trainer and wakes
    the sampler's KV cache after it.
    """

    def __init__(
        self,
        model: 'CheckpointEngineMixin',
        sampler: 'CheckpointEngineMixin',
        platform: Optional[str] = None,
        transport: CheckpointEngineTransport = 'auto',
        sync_backend: Literal['full', 'delta_sharded'] = 'full',
        delta_config: Optional[DeltaSyncConfig] = None,
        channel: str = 'default',
        rpc_timeout: Optional[float] = None,
    ) -> None:
        """
        Args:
            model: The weight sender (a training model).
            sampler: The weight receiver (a sampler, or a reference model for :meth:`sync_ema`).
            platform: The device platform; picks the channel engine.
            transport: ``auto`` / ``local`` / ``ipc`` / ``channel``, see the class docstring.
            sync_backend: ``full`` sends every weight; ``delta_sharded`` sends only changed ones.
            delta_config: Settings of ``delta_sharded``.
            channel: Name of this manager's transport channel, separating managers that share actors.
            rpc_timeout: Bound in seconds on every RPC of a sync entry (:meth:`sync_weights`,
                :meth:`warm`, :meth:`sync_ema`, :meth:`close`), so a peer stuck inside a collective
                raises here instead of blocking the driver forever. ``None`` takes the backend's
                default: ``delta_config.timeout_seconds`` for ``delta_sharded`` and
                :data:`FULL_SYNC_RPC_TIMEOUT` for ``full``.
        """
        self.model = model
        self.sampler = sampler
        self.requested_transport = transport
        model_capabilities = model.checkpoint_transfer_capabilities()
        sampler_capabilities = sampler.checkpoint_transfer_capabilities()
        self.transport = self._resolve_transport(transport, model_capabilities, sampler_capabilities)
        if platform is None and self.transport != 'local':
            endpoints = (model_capabilities, sampler_capabilities)
            capabilities = [
                _wait(item) for endpoint in endpoints
                for item in (endpoint if isinstance(endpoint, list) else [endpoint])
            ]
            devices = {item['device_type'] for item in capabilities}
            if len(devices) != 1:
                raise ValueError(f'Checkpoint endpoints require one compatible device platform, got {sorted(devices)}.')
            platform = devices.pop()
        self.backend_cls = self.decide_backend_engine(platform, self.transport)
        if sync_backend not in ('full', 'delta_sharded'):
            raise ValueError(f'Unknown weight sync backend: {sync_backend}')
        if rpc_timeout is not None and not 0 < rpc_timeout < float('inf'):
            raise ValueError(f'checkpoint rpc_timeout must be finite and positive, got {rpc_timeout!r}')
        if sync_backend == 'delta_sharded' and self.transport != 'channel':
            raise ValueError('delta_sharded needs the channel transport (actors on separate devices), got transport=%r'
                             % self.transport)
        self.sync_backend = sync_backend
        self.delta_config = delta_config or DeltaSyncConfig()
        self.rpc_timeout = rpc_timeout
        if self.rpc_timeout is None:
            # Every backend gets a bound: an unbounded full sync turns a peer stuck in a collective
            # into a driver that never returns from the sync entry.
            self.rpc_timeout = (
                self.delta_config.timeout_seconds if sync_backend == 'delta_sharded' else FULL_SYNC_RPC_TIMEOUT)
        self.delta_engine_cls = None
        self._delta_platform = None
        if sync_backend == 'delta_sharded':
            # Fail at construction, not mid-sync, when the platform has no delta transport.
            self._delta_platform = Platform.get_platform(platform).__name__
            # SGLang samplers receive in process, so the trainer collects the flush stream.
            # Probe the CLASS, not the instance: a Mock sampler answers hasattr on every name.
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
        self.backend = None if self.transport == 'local' else self.backend_cls.backend_name
        # Signs the engine's control frames. Generated here and delivered to both sides through the
        # Ray control path, so a peer that guessed the endpoint path still cannot inject frames.
        self._auth_key = generate_auth_key()
        # The receiver replicas the open channel was built for; None when no channel is open.
        self._members = None

        if self.transport != 'local':
            try:
                with self._rpc_timeouts():
                    self._members = self._activate_checkpoint_channel()
            except BaseException:
                try:
                    self._close_checkpoint_channel()
                except Exception:
                    logger.warning(
                        'Failed to fully close checkpoint channel %s after initialization failure.',
                        channel,
                        exc_info=True)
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
    def _resolve_transport(
        transport: CheckpointEngineTransport,
        model_capabilities: Any,
        sampler_capabilities: Any,
    ) -> Literal['local', 'ipc', 'channel']:
        if transport not in _VALID_TRANSPORTS:
            valid = ', '.join(sorted(_VALID_TRANSPORTS))
            raise ValueError(f'Unknown checkpoint engine transport {transport!r}; expected one of: {valid}.')

        senders = model_capabilities if isinstance(model_capabilities, list) else [model_capabilities]
        receivers = sampler_capabilities if isinstance(sampler_capabilities, list) else [sampler_capabilities]
        if not senders or not receivers:
            raise ValueError('Checkpoint synchronization requires at least one sender and receiver.')
        # A plain dict means the capability call ran in THIS process; a remote endpoint answers
        # with a pending handle. Direct streaming needs both roles local, each declaring direct_stream.
        direct = (
            len(senders) == len(receivers) == 1 and isinstance(senders[0], dict) and isinstance(receivers[0], dict)
            and bool(senders[0].get('direct_stream')) and bool(receivers[0].get('direct_stream')))
        if transport == 'auto':
            return 'local' if direct else 'channel'
        if transport == 'local' and not direct:
            raise ValueError("transport='local' requires a shared direct-stream execution context.")
        return transport

    @staticmethod
    def decide_backend_engine(
        platform: Optional[str] = None,
        transport: Literal['local', 'ipc', 'channel'] = 'channel',
    ) -> Optional['CheckpointEngine']:
        if transport == 'local':
            return None

        if transport == 'ipc':
            from twinkle.checkpoint_engine import IPCCheckpointEngine
            return IPCCheckpointEngine
        if transport != 'channel':
            raise ValueError(f'Cannot select a backend for unresolved transport {transport!r}.')
        # Let the platform pick its own engine: a literal 'GPU' always resolves to NVIDIA and
        # would mask NPU/XPU, mismatching the driver's topology and the workers' engine.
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
        # NCCL comm teardown is a rendezvous: resetting the model first deadlocks waiting for
        # peers never told to reset, so dispatch both sides side by side. Bound the wait: a peer
        # stuck inside a collective (e.g. a failed comm init left it in NCCL's bootstrap) must not
        # block the driver's teardown forever -- on timeout, abandon the reset and let the original
        # training exception propagate so the process exits non-zero instead of hanging silently.
        calls = (
            lambda: self.model.reset_checkpoint_engine(channel, self.backend),
            lambda: receiver.reset_checkpoint_engine(channel, self.backend),
        )
        timeout = _close_timeout()
        # Daemon workers: a peer stuck inside a collective must not block the driver's teardown nor
        # its exit. The bounded wait returns (or raises) on the calling thread; any worker still
        # blocked on a dead peer is a daemon and dies with the process instead of joining at exit.
        lock = threading.Lock()
        errors: List[BaseException] = []
        pending = set(range(len(calls)))
        done = threading.Event()

        def worker(index: int, call) -> None:
            try:
                _wait(call())
            except BaseException as error:  # noqa: BLE001 - surfaced on the calling thread below
                with lock:
                    errors.append(error)
                    abandoned = done.is_set()
                if abandoned:
                    # The calling thread has stopped waiting: nobody re-raises this one any more.
                    logger.warning('checkpoint channel %s close: a reset raised after the wait was abandoned: %s',
                                   channel, error)
            finally:
                with lock:
                    pending.discard(index)
                    if not pending:
                        done.set()

        for index, call in enumerate(calls):
            threading.Thread(target=worker, args=(index, call), name=f'ckpt-close-{index}', daemon=True).start()
        finished = done.wait(timeout)
        if errors:
            raise errors[0]
        if not finished:
            logger.warning(
                'checkpoint channel %s close: %d peer reset(s) did not finish within %.0fs; '
                'abandoning teardown so the driver does not block on a stuck peer.', channel, len(pending), timeout)

    @remote_function(collect='first', lazy_collect=False)
    def close(self) -> None:
        """Tear down this manager's channel; the next sync rebuilds it."""
        with self._sync_lock, self._rpc_timeouts():
            if self.transport == 'local' or self._members is None:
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
            elif self.transport == 'local':
                self._sync_weights_naive(merge_and_sync)
            else:
                self.sampler.pause_generation()
                try:
                    if not self._sync_weights_direct_vllm(merge_and_sync):
                        self._sync_channel(merge_and_sync)
                finally:
                    self.sampler.resume_generation()
            self._version += 1

    def _abandon_channel(self) -> None:
        """Mark the channel unusable and reset the peers on a daemon thread, without waiting.

        Failure path only: a synchronous teardown would block on a peer stuck inside a collective
        and re-enter this actor waiting on ``_sync_lock``, which the failing sync already holds.
        Clearing ``_members`` makes the next sync rebuild rather than reuse the broken transport.
        """
        self._members = None
        self.base_sync_done = False

        def reset():
            try:
                self._close_checkpoint_channel()
            except Exception:
                logger.warning(
                    'Failed to reset checkpoint channel %s after a sync failure.', self.channel, exc_info=True)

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
            # A failed sync can leave the transport half-torn; abandon it so the original error
            # reaches the driver and the next attempt rebuilds instead of reusing it.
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
        protocol. Receivers are paired with trainer devices by physical UUID. NPU uses SHM
        buckets if device IPC is unavailable.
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
        if not any(device in devices for device in receiver_devices):
            # Disjoint devices: nothing to hand over device-to-device, the channel carries it.
            return False
        if any(devices.count(device) != 1 for device in receiver_devices):
            raise ValueError('Each direct vLLM receiver must share exactly one trainer device.')
        peft_config = self._adapter_config(self.base_sync_done, merge_and_sync)
        self._ensure_model_keys()
        _together(
            lambda: self.model.send_weights_to_vllm(
                targets,
                channel=self.channel,
                auth_key=self._auth_key,
                base_sync_done=self.base_sync_done,
                merge_and_sync=merge_and_sync,
                peft_config=peft_config,
                model_keys=self._model_keys), lambda: self.sampler.receive_weights_direct(
                    targets, auth_key=self._auth_key, base_sync_done=self.base_sync_done, peft_config=peft_config))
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
        per-rank GPU UUIDs. A replica on a distinct GPU returns False (NCCL is correct).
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

        NCCL cannot place a new replica on the trainer's CUDA device ("Duplicate GPU detected");
        direct IPC pairs by device UUID and handles an offloaded model (CPU -> GPU per bucket).
        """
        if not hasattr(sub, 'direct_weight_sync_metadata') or not hasattr(self.model, 'direct_weight_sync_device'):
            return False
        replicas = sub.direct_weight_sync_metadata()
        devices = self.model.direct_weight_sync_device()
        if not self._is_colocated(replicas, devices):
            # A partly colocated replica set cannot go through NCCL either ("Duplicate GPU
            # detected"); refuse here with the reason instead of letting the actor die there.
            targets = [
                t for r in (replicas if isinstance(replicas, list) else []) for t in (r if isinstance(r, list) else [r])
            ]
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
            steps = (self.base_sync_done and self._merge_and_sync, )
        for base_sync_done in steps:
            peft_config = self._adapter_config(base_sync_done, self._merge_and_sync)
            _together(
                lambda b=base_sync_done, p=peft_config: self.model.send_weights_to_vllm(
                    targets,
                    channel=channel,
                    auth_key=self._auth_key,
                    base_sync_done=b,
                    merge_and_sync=self._merge_and_sync,
                    peft_config=p,
                    model_keys=self._model_keys),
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
        :meth:`sync_weights` rebuilds the main channel for the grown replica set. Colocated new
        replicas take the direct IPC path (NCCL cannot share a CUDA device with the trainer);
        flex growth on distinct GPUs keeps NCCL.
        """
        if self.transport != 'channel' or self.sync_backend != 'full':
            raise NotImplementedError(
                f'warm needs the channel transport with sync_backend="full" (got transport={self.transport!r}, '
                f'sync_backend={self.sync_backend!r}): replicas sharing the trainer\'s devices are '
                'warmed through ipc, and the delta session has a fixed replica set.')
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
                # Collect-then-forward, strictly ordered: the trainer gathers the flush stream
                # on rank 0; the sampler forwards it into its TP workers via sglang's channel.
                if seed:
                    self._delta_replica_count = replica_count
                sends = _wait(self.model.send_delta_weights())
                sends = [send for send in (sends if isinstance(sends, list) else [sends]) if isinstance(send, dict)]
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
            if len(results) != self._delta_replica_count or any(result['changed'] != results[0]['changed']
                                                                for result in results):
                raise ValueError('delta rollout replicas disagree about update completion')
            self.sampler.publish_delta_sampler()
            self._delta_round += 1
            self.base_sync_done = True
            self.last_delta_metrics = {
                'trainers': metrics,
                'workers': worker_metrics,
                'total_seconds': perf_counter() - started,
                'seed': seed
            }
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

        A peer stuck inside a collective otherwise blocks the driver forever inside ``_sync_lock``.
        The bound is written on the proxies' RPC attribute only, so actor creation is unaffected;
        the entry holds ``_sync_lock``, so no other sync runs under the narrowed bound.
        """
        if self.rpc_timeout is None or self.transport == 'local':
            yield
            return
        missing = object()
        previous = [(actor, getattr(actor, '_ray_get_timeout', missing))
                    for actor in (self.model, self.sampler, *others)]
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
        new replica's base first (False) and only then the adapter (True).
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

        Each policy rank k and reference rank k form an independent 2-rank NCCL group: policy
        sends its local shard parameters, reference applies ``ref = alpha*ref + (1-alpha)*policy``.
        Requires policy and reference to have the SAME parallel_spec (identical sharding), so
        local parameter names and shapes match one-to-one; ``sampler`` is the reference model.
        Peak memory per rank is two engine buckets (configurable, default 2x3 GB).

        Args:
            alpha: EMA decay factor.  ``ref = alpha * ref + (1 - alpha) * policy``.
                   Closer to 1 means slower tracking.
        """
        with self._sync_lock, self._rpc_timeouts():
            if self.transport == 'local':
                self._sync_ema_naive(alpha)
                return

            self._members = self._activate_checkpoint_channel()
            world_size = self.model.device_mesh.world_size
            ref_world_size = self.sampler.device_mesh.world_size
            if world_size != ref_world_size:
                raise ValueError(f'Paired EMA requires policy and reference to have the same world_size '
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

        The policy is read in the reference's key space (``_get_local_ema_source_state``), with
        PEFT adapters folded and canonical names, so ``ref_state[name]`` is always found.
        """
        import torch
        policy_state = dict(self.model._get_local_ema_source_state())
        ref_state = dict(self.sampler._get_local_state_dict())
        with torch.no_grad():
            for name, policy_param in policy_state.items():
                CheckpointEngineMixin.blend_ema(ref_state[name], policy_param.data, alpha)
