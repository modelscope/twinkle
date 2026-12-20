# Copyright (c) ModelScope Contributors. All rights reserved.
"""The ``delta_sharded`` sync session of :class:`CheckpointEngineManager`, as a mixin.

Also holds the parallel-rendezvous helpers (``_together`` / ``_wait``) that the manager's full-sync
paths share with the delta session, so neither module imports the other for them.
"""
from __future__ import annotations

from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait
from time import perf_counter
from typing import Any, List

from twinkle import get_logger, remote_function

logger = get_logger()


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


class DeltaSessionMixin:
    """The delta session half of :class:`CheckpointEngineManager` (mixed in as ``CheckpointEngineManager``).

    Runs on the manager's state: ``sampler`` and ``model`` proxies, ``delta_config``, ``_delta_collect``,
    ``_delta_platform``, ``_delta_replica_count``, ``_delta_round``, ``_delta_failed``, ``last_delta_metrics``,
    ``base_sync_done``, the ``_sync_lock`` and the :meth:`_rpc_timeouts` bound, all owned by the manager.
    """

    def _prepare_delta_transport(self):
        capabilities = self.sampler.validate_delta_sampler(self.delta_config)
        replicas = capabilities if isinstance(capabilities, list) else [capabilities]
        if getattr(self, '_delta_collect', False):
            # No wire endpoint: the flush stream travels through the manager itself, so the only
            # trainer-side preparation is the collect engine (built inside prepare_delta_sync).
            self.model.prepare_delta_sync(self.delta_config)
            return None, len(replicas)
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
