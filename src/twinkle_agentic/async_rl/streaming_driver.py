# Copyright (c) ModelScope Contributors. All rights reserved.
"""Streaming driver: keeps episodes running and hands the trainer whole groups, batch by batch.

One driver per run: rows become ``num_generations`` episodes, scored by ORMs/PRMs; ``__next__``
yields ``(rows, facts)`` -- rows exactly as they travel (references under ray, never opened)
plus light row-aligned facts and scores. Admission runs a bounded window ahead of trained
batches; only policy versions determine staleness. All waiting goes through completion
callbacks on one event queue.
"""
from __future__ import annotations

import copy
import math
import queue
import random
import threading
import time
import uuid
from collections import Counter, deque
from concurrent.futures import Future
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence

from twinkle import remote_class, remote_function
from twinkle.data_format import user_data_get
from twinkle.utils import get_logger
from twinkle.utils.probe import append_probe
from twinkle_agentic.rollout.multi_turn import EpisodeError, RolloutStatus

logger = get_logger()

__all__ = ['StreamingDriver', 'PRM_SEGMENT_TURNS']

#: The ``RolloutStatus.extra`` key recording each PRM segment's end: the episode's ``turns`` when the
#: segment closed, one per column of ``prm_rewards``.
PRM_SEGMENT_TURNS = 'prm_segment_turns'

_BASELINE = 'baseline'


def _nonnegative_component_state_int(
    state: dict[str, Any],
    key: str,
    *,
    default: int | None,
) -> int | None:
    value = state.get(key)
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f'StreamingDriver state field {key!r} must be a non-negative integer')
    return value


def _record_driver_probe(event: str, episode_id: str = '', **fields: Any) -> None:
    """Append one driver event per call when ``TWINKLE_DRIVER_PROBE`` names a directory.

    The driver's seam event log: admission rounds, queue completions, score submissions and
    arrivals, group readiness and batch hand-off, with monotonic ``t`` stamps.
    """
    import os
    append_probe('TWINKLE_DRIVER_PROBE', f'driver.{os.getpid()}.jsonl', {
        't': time.monotonic(),
        'event': event,
        'episode_id': episode_id,
        **fields
    })


def _is_episode_error(exc: BaseException) -> bool:
    return isinstance(exc, EpisodeError) or isinstance(getattr(exc, 'cause', None), EpisodeError)


def _role_of(traj: Any) -> str:
    """A trajectory's role: the top-level field first, the legacy ``user_data`` spelling second."""
    role = traj.get('role')
    if role is None:
        role = user_data_get(traj.get('user_data'), 'role')
    return str(role or '')


def _sample_facts(samples: Sequence[RolloutStatus], scores: Sequence[dict[str, Any]],
                  version_spans: Sequence[int]) -> dict[str, Any]:
    """The delivery facts of one batch, off the light sample records -- never the trajectories.

    Rows are never opened (references under ray); score columns arrive row-aligned in ``scores``.
    """
    prompt_lengths: list[int] = []
    response_lengths: list[int] = []
    for sample in samples:
        tokens = sample.token_lengths
        # None means the episode never produced an encoded frame (an empty prompt); a delivered
        # batch is finished, so the lengths are final.
        prompt_lengths.append(tokens[0] if tokens else 0)
        response_lengths.append(tokens[1] if tokens else 0)
    truncated = [bool(sample.truncated) for sample in samples]
    return {
        'num_rows': len(samples),
        'episode_ids': [sample.episode_id for sample in samples],
        'prompt_lengths': prompt_lengths,
        'response_lengths': response_lengths,
        'response_length_min': min(response_lengths) if response_lengths else 0,
        'response_length_max': max(response_lengths) if response_lengths else 0,
        'response_length_sum': sum(response_lengths),
        'policy_versions': sorted({sample.policy_version
                                   for sample in samples}),
        'truncated': truncated,
        'num_truncated': sum(truncated),
        'turns': [sample.turns for sample in samples],
        'version_spans': list(version_spans),
        'scores': list(scores),
    }


@dataclass
class _Group:
    """One prompt row's episodes: the current attempt's members and the baseline episodes it waits for."""
    key: str
    row: Any
    attempt: int = 0
    #: The current attempt's member trajectories, aligned with ``members`` (a lost one is redone from here).
    source: list[Any] = field(default_factory=list)
    members: list[_Episode] = field(default_factory=list)
    baselines: list[_Episode] = field(default_factory=list)
    #: Members of the current attempt that will not produce a sample (failed, stopped, dropped).
    missing: int = 0


@dataclass
class _Episode:
    episode_id: str
    group: _Group
    role: str
    version: int
    traj: Any = None
    sample: RolloutStatus | None = None
    done: bool = False
    #: Set once the episode has no further work: scored (``finished``) or given up (``lost``).
    finished: bool = False
    lost: bool = False
    orm: list[Any] | None = None
    orm_pending: int = 0
    prm: list[list[Any]] | None = None
    prm_turns: list[int] = field(default_factory=list)
    prm_pending: int = 0
    #: The PRM segment the episode waits for before its next step (only with ``on_step``).
    held: int | None = None
    #: The episode's training rows as the last step returned them (one, or one per collected
    #: segment); an unfinished episode holds none.
    deliver: list[Any] = field(default_factory=list)
    #: The trajectory this episode was submitted with, kept so a no-slot retry can resubmit the same
    #: member slot without touching group_attempt or the quality-regeneration budget.
    submit_traj: Any = None
    #: No-slot retry state (scheduling delay, not failure): when to retry next, the wall-clock deadline
    #: after which the group is dropped, and how many no-slot returns this member has accumulated.
    no_slot_retry_at: float | None = None
    no_slot_deadline: float | None = None
    no_slot_attempts: int = 0
    #: Whether this episode currently contributes 1 to ``_inflight``; lets ``_drop_group``
    #: decrement exactly the episodes still counted (a no-slot waiter is not decremented twice).
    counted_inflight: bool = False


@remote_class(execute='first', max_concurrency=8)
class StreamingDriver:
    """Stream episodes through ``rollout`` and hand out scored groups; iterate it for training batches.

    Args:
        dataloader: yields batches of prompt rows (trajectories); read for ``num_epochs`` passes.
        rollout: the :class:`~twinkle_agentic.rollout.MultiTurnRollout` whose ``step`` advances an episode.
        batch_size: rows (trajectories) per batch; a multiple of ``num_generations``.
        num_generations: episodes per prompt row (one group).
        num_epochs: passes over the dataloader (a fraction still reads a whole pass; bound it with
            ``max_steps``).
        max_steps: batches to hand out before stopping (``None``: until the data ends).
        max_staleness: how many policy versions a handed-out group may lag behind.
        sync_interval: batches the trainer trains between two weight syncs.
        checkpoint_manager: its ``version()`` is the policy version; without one the version is the
            number of batches handed out divided by ``sync_interval`` and only paces admission (at
            most ``(max_staleness + 1) * sync_interval * batch_size`` rows ahead), nothing is dropped
            as stale.
        orms: outcome scorers, ``scorer([traj]) -> [score]``, run on every finished episode.
        orm_names: each ORM's name in the handed-out ``facts['scores']`` rows' ``rewards.orm``
            column; ``None`` names them by position (``orm_0`` ...).
        prms: process scorers, run on the trajectory so far at every closed segment.
        prm_names: each PRM's name in the handed-out ``prm_segments['scores']``; ``None`` names
            them by position (``prm_0`` ...).
        prm_segment: ``prm_segment(sample, traj) -> bool``, whether the step just finished closes a
            PRM segment (default: every step; the last step always does). ``traj`` is the
            trajectory as the driver holds it (a stashed reference under ray; content-based
            segmentation resolves it at its own cost).
        on_step: ``on_step(sample, prm_scores) -> bool``, called with a closed segment's scores;
            ``False`` stops the episode (it is dropped like a failed one).
        on_sample: ``on_sample(sample) -> Optional[bool]``, called on every scored episode;
            ``False`` drops it.
        on_group: ``on_group(row, samples, attempt) -> list[traj]``, called on every complete group:
            an empty list accepts it; returned non-baseline trajectories replace the group (offered
            to ``on_group`` again while replacing is allowed); baselines
            (``user_data.role='baseline'``) run and their ORM rows attach to the group's samples
            (``RolloutStatus.baseline``). ``user_data.sampling_params`` overrides the sampling.
        max_group_regenerations: how many times a group may be replaced (by ``on_group`` or to make
            up for missing members) before it is accepted as is, or dropped if incomplete.
        cluster_adapter: rebalances replicas after each version change (``adjust``), lends the
            trainer's devices while it waits for a batch (``lend``) and takes them back before the
            batch is handed out (``reclaim``).
        streaming: hand complete-group chunks as soon as they are ready and bind them into one
            target optimizer step. ``facts['streaming_final']`` marks the last chunk; only then
            does ``handed`` advance.
    """

    #: Stop after this many episode failures in a row.
    MAX_CONSECUTIVE_FAILURES = 32
    #: ... or when more than ``MAX_FAILURE_RATE`` of the last ``FAILURE_WINDOW`` episodes failed.
    FAILURE_WINDOW = 256
    MAX_FAILURE_RATE = 0.5
    #: One ``adjust`` call still running past this many seconds is reported as stuck: it hung
    #: inside the adapter holding its lock, so rebalancing is down until the call returns.
    ADJUST_STUCK_TIMEOUT = 300.0
    #: Bound concurrent stop calls while allowing other episodes to close during a slow stop.
    CLOSE_STOP_WORKERS = 8
    #: No-slot retry backoff: exponential from BASE to MAX delay plus uniform jitter, so groups
    #: hitting a full pool at once do not retry in lockstep.
    NO_SLOT_BASE_DELAY = 0.5
    NO_SLOT_MAX_DELAY = 15.0
    NO_SLOT_JITTER = 0.5
    #: Seconds a delivery waits without filling up before the driver reports where the rows are
    #: (a resume replays exactly batch_size rows; a short stream can leave a delivery short forever).
    STALL_REPORT_INTERVAL = 300.0

    def __init__(self,
                 dataloader: Any,
                 rollout: Any,
                 *,
                 batch_size: int,
                 num_generations: int = 1,
                 num_epochs: float = 1.0,
                 max_steps: int | None = None,
                 max_staleness: int = 0,
                 sync_interval: int = 1,
                 checkpoint_manager: Any = None,
                 orms: Sequence[Any] = (),
                 orm_names: Sequence[str] | None = None,
                 prms: Sequence[Any] = (),
                 prm_names: Sequence[str] | None = None,
                 prm_segment: Callable[[RolloutStatus, Any], bool] | None = None,
                 on_step: Callable[[RolloutStatus, list[Any]], bool] | None = None,
                 on_sample: Callable[[RolloutStatus], bool | None] | None = None,
                 on_group: Callable[[Any, list[RolloutStatus], int], list[Any]] | None = None,
                 max_group_regenerations: int = 0,
                 cluster_adapter: Any = None,
                 max_no_slot_wait: float = 1800.0,
                 streaming: bool = False):
        if num_generations < 1 or batch_size < 1 or batch_size % num_generations:
            raise ValueError(f'batch_size ({batch_size}) must be a positive multiple of num_generations '
                             f'({num_generations}): a batch holds whole groups.')
        if num_epochs <= 0:
            raise ValueError(f'num_epochs must be > 0, got {num_epochs}.')
        if max_staleness < 0 or sync_interval < 1:
            raise ValueError(f'max_staleness must be >= 0 and sync_interval >= 1, got {max_staleness} / '
                             f'{sync_interval}.')
        if on_step is not None and not prms:
            raise ValueError('on_step reads PRM scores; pass prms= or drop on_step.')
        self.orms = list(orms)
        self.orm_names = list(orm_names) if orm_names is not None else [f'orm_{i}' for i in range(len(self.orms))]
        if len(self.orm_names) != len(self.orms):
            raise ValueError(f'orm_names ({len(self.orm_names)}) must name every ORM ({len(self.orms)}).')
        self.prms = list(prms)
        self.prm_names = list(prm_names) if prm_names is not None else [f'prm_{i}' for i in range(len(self.prms))]
        if len(self.prm_names) != len(self.prms):
            raise ValueError(f'prm_names ({len(self.prm_names)}) must name every PRM ({len(self.prms)}).')
        self.dataloader = dataloader
        self.rollout = rollout
        self.batch_size = batch_size
        self.num_generations = num_generations
        self.num_epochs = num_epochs
        self.max_steps = max_steps
        self.max_staleness = max_staleness
        self.sync_interval = sync_interval
        self.checkpoint_manager = checkpoint_manager
        self.prm_segment = prm_segment
        self.on_step = on_step
        self.on_sample = on_sample
        self.on_group = on_group
        self.max_group_regenerations = max_group_regenerations
        self.cluster_adapter = cluster_adapter
        self.streaming = bool(streaming)
        #: Wall-clock ceiling of environment silence before a no-slot member's group is dropped;
        #: scheduling delay never spends max_group_regenerations or increments group_attempt.
        self.max_no_slot_wait = max_no_slot_wait

        self._lock = threading.Condition()
        self._close_lock = threading.Lock()
        self._close_future: Future | None = None
        self._close_waiting_on = ''
        self._closing_episodes: dict[str, _Episode] = {}
        self._pending: dict[Any, tuple[str, _Episode]] = {}
        self._events: queue.Queue[tuple[Any, ...]] = queue.Queue()
        self._ready: deque = deque()
        #: Groups of the delivery the trainer has not acknowledged; a mid-batch checkpoint must
        #: still replay them or the rest of the batch's optimizer steps would be silently skipped.
        self._unacked: list[_Group] = []
        #: Rows of the replayed, unacknowledged delivery the trainer had already trained when the
        #: checkpoint was taken; the next delivery hands out the rest only.
        self._replay_skip_rows: int = 0
        self._stale_groups: deque[_Group] = deque()
        self._ready_rows = 0
        #: Groups already handed out in the current streaming target step, in delivery order.
        self._streaming_groups: list[_Group] = []
        self._streaming_step_rows = 0
        self._streaming_chunks = 0
        self._streaming_version: int | None = None
        self._streaming_complete = False
        self._thread: threading.Thread | None = None
        self._closed = False
        self._exhausted = False
        self._error: BaseException | None = None
        self._rows: Iterator[Any] | None = None
        self._pending_rows: deque[Any] = deque()
        self._prompt_seq = 0
        self._skip_prompts = 0
        self._start_epoch = 0
        self._loader_resumed = False
        self._groups: dict[str, _Group] = {}
        #: Member rows admitted and not dropped (baselines excluded): what the version bound caps.
        self._live = 0
        self._inflight = 0
        #: When the environment last took a step of this driver; a no-slot member is dropped only
        #: once nothing has been served for max_no_slot_wait.
        self._env_served_at: float | None = None
        self._handed = 0
        self._consumed_batches = 0
        self._version = 0
        self._base_version = 0
        #: Set by load_state_dict so the first _start keeps the original admission epoch.
        self._resume_base_version: int | None = None
        self._failures: deque = deque(maxlen=self.FAILURE_WINDOW)
        self._consecutive_failures = 0
        self._counters: dict[str, int] = {
            'admitted': 0,
            'dropped_stale': 0,
            'dropped_sample': 0,
            'dropped_group': 0,
            'episode_errors': 0,
            'stopped': 0,
            'regenerated': 0,
            'no_slot': 0,
            'no_slot_dropped': 0,
            'resumed_queries': 0,
        }
        self._adjusting = False
        #: monotonic stamps: when the running ``adjust`` started, and when its being stuck was last reported.
        self._adjust_started = 0.0
        self._adjust_reported = 0.0
        self._wait_time = 0.0
        #: the last batch's wait share spent joining the lend thread and reclaiming (excluded from
        #: ``_idle_ratio`` so the machinery's own cost never reads as a sampler bottleneck)
        self._reclaim_cost = 0.0
        #: the lend->reclaim cycle now in flight (the thread, until the reclaim in ``_next_batch``'s
        #: finally completes): while it runs the adapter's lock is legitimately held
        self._lending = None
        self._returned_at: float | None = None
        self._idle_ratio = 0.0
        self._iter_started = False

    # ------------------------------------------------------------------ iteration

    @remote_function(execute='first', collect='first', lazy_collect=False, stash=(0, ))
    def __iter__(self):
        """Iterate the driver once: ``(rows, facts)`` per batch, delivered together."""
        if self._iter_started:
            raise RuntimeError('StreamingDriver serves ONE iteration per run; a second one would re-read '
                               'the dataloader from an unrelated position. Wrap the single iterator instead.')
        self._iter_started = True
        return self._batches()

    def _batches(self) -> Iterator[list[Any]]:
        while True:
            batch = self._next_batch()
            if batch is None:
                return
            yield batch

    def _next_batch(self) -> tuple | None:
        """Wait for ``batch_size`` rows of complete, fresh groups; ``None`` once nothing more will come.

        A delivery is ``(rows, facts)``: rows exactly as they travel (never opened here) plus
        light per-batch facts built in the same locked section.
        """
        self._start()
        if self.streaming:
            return self._next_streaming_chunk()
        started = time.monotonic()
        waited = 0.0
        if self._returned_at is not None:
            busy = started - self._returned_at
            # only the sampler-caused wait counts: the machinery's own reclaim is not a reason to lend
            waited = max(self._wait_time - self._reclaim_cost, 0.0)
            self._idle_ratio = waited / max(waited + busy, 1e-9)
        # the trainer may have synced just before asking: judge staleness against that version
        version = self._read_version()
        with self._lock:
            if self._closed:
                return None
            self._version = max(self._version, version)
            # The next pull acknowledges the last delivery, even if the trainer skipped its update.
            self._consumed_batches = self._handed
            self._unacked = []
            short = self._ready_rows < self.batch_size
        # the trainer waits from here on: its devices may be lent until the batch is ready
        lending = None
        if self.cluster_adapter is not None and short:
            lending = threading.Thread(target=self._lend, args=(waited, ), name='twinkle-cluster-lend', daemon=True)
        #: Mirrors ``lending`` until the reclaim completes; published under the lock before the
        #: thread starts so ``close`` drains the cycle before the lifecycle release kills the actor.
        with self._lock:
            self._lending = lending
        if lending is not None:
            try:
                lending.start()
            except BaseException:
                with self._lock:
                    self._lending = None
                    self._lock.notify_all()
                raise
        try:
            with self._lock:
                if not self._wait_for_batch():
                    return None
        finally:
            if self.cluster_adapter is not None:
                settle = time.monotonic()
                try:
                    if lending is not None:
                        lending.join()
                    self.cluster_adapter.reclaim()
                finally:
                    # clear even when reclaim raises: reclaim's own finally restores the trainer,
                    # and a stuck mirror would make close wait on a cycle that already settled.
                    self._reclaim_cost = time.monotonic() - settle
                    with self._lock:
                        self._lending = None
                        self._lock.notify_all()
        # ONE locked section: collect the batch and build its facts; rows are never opened and
        # nothing scales with tokens, so collecting and counting move together.
        with self._lock:
            # A policy sync during reclaim can invalidate the batch we waited for.
            # Wait for its replacement before consuming a training step.
            if not self._wait_for_batch():
                return None
            if self.checkpoint_manager is not None:
                # Backstop: after _drop_stale every ready member is within max_staleness, so a
                # group's own span cannot exceed it; a violation means a member slipped through.
                for members in self._ready:
                    versions = [episode.version for episode in members]
                    if versions and max(versions) - min(versions) > self.max_staleness:
                        raise RuntimeError(f'ready group spans {max(versions) - min(versions)} policy versions '
                                           f'({min(versions)}..{max(versions)}), more than max_staleness='
                                           f'{self.max_staleness}; per-member staleness left an over-age member.')
            trajs: list[Any] = []
            samples: list[RolloutStatus] = []
            scores: list[dict[str, Any]] = []
            version_spans: list[int] = []
            unacked: dict[str, _Group] = {}
            while len(trajs) < self.batch_size and self._ready:
                for episode in self._ready.popleft():
                    unacked[episode.group.key] = episode.group
                    episode.sample.version_span = self._version - episode.sample.policy_version
                    score = self._score_update(episode)
                    lengths = (episode.sample.extra or {}).get('row_token_lengths')
                    if len(episode.deliver) == 1 or not lengths:
                        # The identity path: one row carries the episode's own facts verbatim.
                        row_samples = [episode.sample] * len(episode.deliver)
                    else:
                        if len(lengths) != len(episode.deliver):
                            raise RuntimeError(
                                f'episode {episode.sample.episode_id!r}: {len(episode.deliver)} delivered rows '
                                f'but {len(lengths)} row lengths on its status.')
                        # A collected episode's rows carry their own length facts: the episode
                        # totals would repeat on every row and weigh the metrics by row count.
                        extra = {
                            key: value
                            for key, value in (episode.sample.extra or {}).items() if key != 'row_token_lengths'
                        }
                        row_samples = [
                            replace(
                                episode.sample,
                                token_lengths=tuple(map(int, pair)),
                                extra=dict(extra, segment_index=index)) for index, pair in enumerate(lengths)
                        ]
                    for row, row_sample in zip(episode.deliver, row_samples):
                        trajs.append(row)
                        samples.append(row_sample)
                        scores.append(score)
                        version_spans.append(row_sample.version_span)
            self._ready_rows -= len(trajs)
            self._handed += 1
            self._unacked = list(unacked.values())
            replay_trained_offset = 0
            if self._replay_skip_rows:
                # A checkpoint inside this delivery: trained rows are not handed out again; every
                # column is cut by the same offset so the facts stay row-aligned.
                skip, self._replay_skip_rows = self._replay_skip_rows, 0
                if skip >= len(trajs):
                    raise RuntimeError(f'StreamingDriver replay_skip_rows={skip} exceeds the {len(trajs)} rows of the '
                                       'replayed delivery; the checkpoint does not match this driver.')
                # Cut at the whole-group boundary at or below the trained row count: advantage and
                # DP lanes need complete groups; the trainer skips trained rows via replay_trained_offset.
                group_skip = (skip // self.num_generations) * self.num_generations
                replay_trained_offset = skip - group_skip
                trajs, samples, scores = trajs[group_skip:], samples[group_skip:], scores[group_skip:]
                version_spans = version_spans[group_skip:]
            self._lock.notify_all()
        self._returned_at = time.monotonic()
        self._wait_time = self._returned_at - started
        _record_driver_probe('batch_handed', rows=len(trajs), handed=self._handed, waited=self._wait_time)
        facts = _sample_facts(samples, scores, version_spans)
        if replay_trained_offset:
            facts['replay_trained_offset'] = replay_trained_offset
        return trajs, facts

    def _next_streaming_chunk(self) -> tuple | None:
        """Hand one complete-group chunk of the current target optimizer step."""
        started = time.monotonic()
        waited = 0.0
        if self._returned_at is not None:
            busy = started - self._returned_at
            waited = max(self._wait_time - self._reclaim_cost, 0.0)
            self._idle_ratio = waited / max(waited + busy, 1e-9)
        version = self._read_version()
        with self._lock:
            if self._closed:
                return None
            if self._streaming_complete:
                self._commit_streaming_step_locked()
            if self._streaming_groups and self._streaming_version is not None and version != self._streaming_version:
                raise RuntimeError('policy version changed during a streaming optimizer step; '
                                   'publish weights only after streaming_final=True.')
            self._version = max(self._version, version)
            if not self._streaming_groups:
                # Pulling the first chunk of a new target acknowledges the previous target.
                self._consumed_batches = self._handed
                self._unacked = []
                self._streaming_chunks = 0
                self._streaming_step_rows = 0
                self._streaming_version = self._version
            if self.max_steps is not None and self._handed >= self.max_steps:
                return None
            self._drop_stale()
            self._admit()
            self._retry_no_slot_due()
            ready_now = self._streaming_chunk_ready()
            self._lock.notify_all()
        lending = None
        if self.cluster_adapter is not None and not ready_now:
            lending = threading.Thread(target=self._lend, args=(waited, ), name='twinkle-cluster-lend', daemon=True)
        with self._lock:
            self._lending = lending
        if lending is not None:
            try:
                lending.start()
            except BaseException:
                with self._lock:
                    self._lending = None
                    self._lock.notify_all()
                raise
        try:
            with self._lock:
                if not self._wait_for_streaming_chunk():
                    return None
        finally:
            if self.cluster_adapter is not None:
                settle = time.monotonic()
                try:
                    if lending is not None:
                        lending.join()
                    self.cluster_adapter.reclaim()
                finally:
                    self._reclaim_cost = time.monotonic() - settle
                    with self._lock:
                        self._lending = None
                        self._lock.notify_all()

        with self._lock:
            # A policy sync can invalidate ready groups while this call waited.
            if not self._wait_for_streaming_chunk():
                return None
            if self.checkpoint_manager is not None:
                for members in self._ready:
                    versions = [episode.version for episode in members]
                    if versions and max(versions) - min(versions) > self.max_staleness:
                        raise RuntimeError(f'ready group spans {max(versions) - min(versions)} policy versions '
                                           f'({min(versions)}..{max(versions)}), more than max_staleness='
                                           f'{self.max_staleness}; per-member staleness left an over-age member.')
            target_groups = self.batch_size // self.num_generations
            remaining = target_groups - len(self._streaming_groups)
            chunk_floor = max(1, (target_groups + 3) // 4)
            ready_groups = len(self._ready)
            if ready_groups >= remaining:
                chunk_capacity = remaining
            else:
                chunk_capacity = max(1, min(ready_groups, remaining - min(chunk_floor, remaining - 1)))
            chunk_groups = []
            trajs: list[Any] = []
            samples: list[RolloutStatus] = []
            scores: list[dict[str, Any]] = []
            version_spans: list[int] = []
            while len(chunk_groups) < chunk_capacity and self._ready:
                members = self._ready.popleft()
                group = members[0].group
                chunk_groups.append(group)
                self._streaming_groups.append(group)
                self._unacked = list(self._streaming_groups)
                for episode in members:
                    episode.sample.version_span = self._version - episode.sample.policy_version
                    score = self._score_update(episode)
                    lengths = (episode.sample.extra or {}).get('row_token_lengths')
                    if len(episode.deliver) == 1 or not lengths:
                        row_samples = [episode.sample] * len(episode.deliver)
                    else:
                        if len(lengths) != len(episode.deliver):
                            raise RuntimeError(
                                f'episode {episode.sample.episode_id!r}: {len(episode.deliver)} delivered rows '
                                f'but {len(lengths)} row lengths on its status.')
                        extra = {
                            key: value
                            for key, value in (episode.sample.extra or {}).items() if key != 'row_token_lengths'
                        }
                        row_samples = [
                            replace(
                                episode.sample,
                                token_lengths=tuple(map(int, pair)),
                                extra=dict(extra, segment_index=index),
                            ) for index, pair in enumerate(lengths)
                        ]
                    for row, row_sample in zip(episode.deliver, row_samples):
                        trajs.append(row)
                        samples.append(row_sample)
                        scores.append(score)
                        version_spans.append(row_sample.version_span)
            self._ready_rows -= len(trajs)
            self._streaming_step_rows += len(trajs)
            final = len(self._streaming_groups) == target_groups
            step_index = self._handed
            chunk_index = self._streaming_chunks
            self._streaming_chunks += 1
            step_rows = self._streaming_step_rows
            if final:
                self._handed += 1
                self._streaming_complete = True
            self._lock.notify_all()
        self._returned_at = time.monotonic()
        self._wait_time = self._returned_at - started
        _record_driver_probe(
            'batch_handed',
            rows=len(trajs),
            handed=self._handed,
            waited=self._wait_time,
            streaming=True,
            final=final,
            chunk=chunk_index,
        )
        facts = _sample_facts(samples, scores, version_spans)
        facts.update(
            streaming=True,
            streaming_final=final,
            streaming_step=step_index,
            streaming_chunk=chunk_index,
            streaming_chunk_rows=len(trajs),
            streaming_chunk_groups=len(chunk_groups),
            streaming_step_groups=target_groups,
            streaming_step_rows=step_rows,
        )
        return trajs, facts

    def _streaming_chunk_ready(self) -> bool:
        """Whether enough complete groups are ready to release the next streaming chunk."""
        target_groups = self.batch_size // self.num_generations
        remaining = target_groups - len(self._streaming_groups)
        chunk_floor = max(1, (target_groups + 3) // 4)
        return len(self._ready) >= min(remaining, chunk_floor)

    @remote_function(execute='first', collect='first', lazy_collect=False)
    def abort_streaming_step(self) -> None:
        """Return uncommitted streaming chunks to the ready queue after the model discards their gradients."""
        with self._lock:
            if not self._streaming_groups:
                return
            if self._streaming_complete:
                self._handed = max(0, self._handed - 1)
            for group in reversed(self._streaming_groups):
                members = list(group.members)
                self._ready.appendleft(members)
                self._ready_rows += sum(len(episode.deliver) for episode in members)
            self._streaming_groups = []
            self._streaming_complete = False
            self._streaming_version = None
            self._streaming_chunks = 0
            self._streaming_step_rows = 0
            self._unacked = []
            self._lock.notify_all()

    @remote_function(execute='first', collect='first', lazy_collect=False)
    def commit_streaming_step(self) -> None:
        """Acknowledge a completed streaming optimizer step after the model update succeeds."""
        with self._lock:
            self._commit_streaming_step_locked()

    def _commit_streaming_step_locked(self) -> None:
        if not self._streaming_complete:
            return
        self._streaming_complete = False
        self._streaming_groups = []
        self._streaming_version = None
        self._consumed_batches = self._handed
        self._unacked = []
        self._lock.notify_all()

    def _wait_for_streaming_chunk(self) -> bool:
        wait_started = time.monotonic()
        last_report = wait_started
        target_groups = self.batch_size // self.num_generations
        chunk_floor = max(1, (target_groups + 3) // 4)
        while not self._closed:
            if self._error is not None:
                raise self._error
            if self.max_steps is not None and self._handed >= self.max_steps and not self._streaming_groups:
                return False
            self._drop_stale()
            remaining = target_groups - len(self._streaming_groups)
            if len(self._ready) >= min(remaining, chunk_floor):
                return True
            if self._exhausted and self._inflight == 0 and not self._groups:
                if len(self._ready) + len(self._streaming_groups) >= target_groups:
                    return True
                if self._streaming_groups:
                    raise RuntimeError('stream ended before the streaming target step completed; '
                                       'discard its deferred gradients before starting another optimizer step')
                logger.warning(
                    f'stream ended without a complete streaming target of '
                    f'{self.batch_size // self.num_generations} groups; {self._progress_snapshot(slots=True)}')
                return False
            self._lock.wait(0.5)
            now = time.monotonic()
            if now - last_report >= self.STALL_REPORT_INTERVAL:
                last_report = now
                logger.warning(f'streaming delivery has waited {now - wait_started:.0f}s for a chunk: '
                               f'{self._progress_snapshot(slots=True)}')
        return False

    def _wait_for_batch(self) -> bool:
        """Wait under the condition lock, rechecking staleness before delivery."""
        wait_started = time.monotonic()
        last_report = wait_started
        while not self._closed:
            if self._error is not None:
                raise self._error
            if self.max_steps is not None and self._handed >= self.max_steps:
                return False
            self._drop_stale()
            if self._ready_rows >= self.batch_size:
                return True
            if self._exhausted and self._inflight == 0 and not self._groups:
                logger.warning(f'stream ended with {self._ready_rows} ready rows, below the batch size '
                               f'{self.batch_size}; they are not delivered. {self._progress_snapshot(slots=True)}')
                return False
            self._lock.wait(0.5)
            now = time.monotonic()
            if now - last_report >= self.STALL_REPORT_INTERVAL:
                last_report = now
                logger.warning(f'delivery has waited {now - wait_started:.0f}s for its batch: '
                               f'{self._progress_snapshot(slots=True)}')
        return False

    def _score_update(self, episode: _Episode) -> dict[str, Any]:
        """One row's light score entry, off the private bookkeeping -- never written onto the row.

        Mirrors the row's column contract (``rewards.orm`` / ``rewards.baseline``, ``prm_segments``)
        but rides the delivery facts; scores meet the row again inside the advantage worker.
        A missing verdict stays ``None`` (never a silent 0), an unparseable one keeps its nan.
        """
        sample = episode.sample
        rewards: dict[str, Any] = {
            'orm': {
                name: (None if value is None else float(value))
                for name, value in zip(self.orm_names, episode.orm or ())
            },
        }
        if sample.baseline is not None:
            rows = sample.baseline if (sample.baseline and isinstance(sample.baseline[0], (list, tuple))) \
                else [sample.baseline]
            if len(rows) != 1:
                raise RuntimeError(f'episode {episode.episode_id} carries {len(rows)} baseline rows; the named '
                                   'baseline column carries one. Return a single baseline per group.')
            rewards['baseline'] = {
                name: (None if value is None else float(value))
                for name, value in zip(self.orm_names, rows[0])
            }
        score: dict[str, Any] = {'rewards': rewards}
        if episode.prm is not None:
            score['prm_segments'] = {
                'end_turns': [int(turns) for turns in episode.prm_turns],
                'scores': {
                    name: [(None if value is None else float(value)) for value in column]
                    for name, column in zip(self.prm_names, episode.prm)
                },
            }
        return score

    def _drop_stale(self) -> None:
        """Retire over-age members of ready groups, per member (under the lock).

        Without a checkpoint manager nothing is stale. An over-age member is lost back into its
        group's ``missing`` for ``_settle`` to regenerate exactly those slots; fresh members are kept.
        """
        if self.checkpoint_manager is None:
            return
        kept = deque()
        for members in self._ready:
            stale = [episode for episode in members if self._version - episode.version > self.max_staleness]
            if not stale:
                kept.append(members)
                continue
            group = members[0].group
            self._ready_rows -= sum(len(episode.deliver) for episode in members)
            self._groups[group.key] = group
            for episode in stale:
                episode.lost = True
                episode.counted_inflight = False
                group.missing += 1
                self._live -= 1
                self._counters['dropped_stale'] += 1
            # A policy change noticed by the trainer can trigger regeneration.
            # Only the background thread submits and records its new futures.
            self._stale_groups.append(group)
        self._ready = kept

    def _progress_snapshot(self, slots: bool = False) -> dict[str, Any]:
        """Where the rows of the pending delivery are (under the lock).

        ``slots`` is O(open groups), so only stall reports ask for it; ``stats()`` stays O(1).
        """
        snapshot = dict(
            self._counters,
            version=self._version,
            handed=self._handed,
            inflight=self._inflight,
            live=self._live,
            open_groups=len(self._groups),
            ready_rows=self._ready_rows,
            streaming_chunks=self._streaming_chunks,
            streaming_groups=len(self._streaming_groups),
            streaming_step_rows=self._streaming_step_rows,
            served_ago=(None if self._env_served_at is None else round(time.monotonic() - self._env_served_at, 1)),
            train_idle_ratio=self._idle_ratio)
        if slots:
            snapshot['waiting_slot'] = sum(1 for group in self._groups.values()
                                           for episode in group.members + group.baselines
                                           if episode.no_slot_retry_at is not None)
        return snapshot

    @remote_function(execute='first', collect='first', lazy_collect=False)
    def stats(self) -> dict[str, Any]:
        """Counters of the run so far (small; for logging)."""
        with self._lock:
            return self._progress_snapshot()

    @remote_function(execute='first', collect='first', lazy_collect=False)
    def state_dict(self, trained_rows: int = 0) -> dict[str, Any]:
        """Return the driver state persisted in the model's ``component_states``.

        Only original query rows are persisted; after a crash every saved query replays from its
        opening turn. ``trained_rows`` counts already-trained rows of the current delivery; only
        a count of ``batch_size`` or more (the delivery trained in full) drops its queries.
        """
        with self._lock:
            if self.streaming and self._streaming_complete:
                raise RuntimeError('cannot save StreamingDriver state before committing the completed streaming '
                                   'optimizer step; call commit_streaming_step() first.')
            if self.streaming and self._streaming_groups:
                raise RuntimeError('cannot save StreamingDriver state in the middle of a streaming optimizer step; '
                                   'save after streaming_final=True and commit_streaming_step().')
            groups = self._snapshot_groups()
            loader_state = self._loader_state()
            # Without an unacknowledged delivery the caller's count is a step offset, not rows
            # held here; it must neither reduce the count nor skip rows of the next delivery.
            unacked = bool(self._unacked)
            trained = int(trained_rows) if unacked else 0
            # `handed` is what the restored driver counts: a replayed delivery is handed out
            # again, so it is excluded; a batch-tail checkpoint keeps it.
            replayed = unacked and trained < self.batch_size
            state = {
                'format': 'twinkle.streaming-driver.v1',
                'handed': self._handed - int(replayed),
                'prompts_drawn': self._prompt_seq,
                'policy_version': self._version,
                'base_version': self._base_version,
                'consumed_batches': self._consumed_batches,
                'live': self._live,
                'active_live': self._live_for_groups(groups),
                # The unacknowledged delivery is in `queries` for replay; a mid-delivery checkpoint
                # replays from the first untrained row, a batch-tail checkpoint drops its queries.
                'replay_skip_rows': trained,
                'unacked_keys': [group.key for group in self._unacked],
                'unacked_live': self._live_for_groups(self._unacked),
                'loader_state': loader_state,
                'pending_rows': list(self._pending_rows),
                'queries': [{
                    'key': group.key,
                    'row': group.row,
                } for group in groups],
            }
            return state

    @staticmethod
    def _live_for_groups(groups: Sequence[_Group]) -> int:
        """Member rows currently represented by persisted queries."""
        return sum(1 for group in groups for episode in group.members if episode.role != _BASELINE and not episode.lost)

    def _snapshot_groups(self) -> list[_Group]:
        """Collect the queries a resume must replay: active, ready, and the unacknowledged delivery."""
        by_key: dict[str, _Group] = {}
        for group in self._groups.values():
            by_key[group.key] = group
        for members in self._ready:
            if members:
                by_key[members[0].group.key] = members[0].group
        for group in self._unacked:
            by_key[group.key] = group
        return sorted(by_key.values(), key=lambda group: int(group.key))

    def _loader_state(self) -> Any:
        getter = getattr(self.dataloader, 'state_dict', None) or getattr(self.dataloader, 'get_state', None)
        return copy.deepcopy(getter()) if callable(getter) else None

    @remote_function(execute='first', collect='first', lazy_collect=False)
    def load_state_dict(self, state: dict[str, Any] | None) -> None:
        """Restore queries previously returned by :meth:`state_dict`.

        Load the model checkpoint first. Restored groups are submitted as fresh attempts from
        their original rows; the replayed unacknowledged delivery is handed out from the first
        row the checkpoint did not cover (a batch-tail checkpoint skips it entirely).
        """
        if state is None:
            return
        if state.get('format') != 'twinkle.streaming-driver.v1':
            raise ValueError('unsupported StreamingDriver component state')
        queries = list(state.get('queries') or ())
        with self._lock:
            if self._thread is not None or self._iter_started:
                raise RuntimeError('load_state_dict() must run before the driver starts')
            if self._groups:
                raise RuntimeError('load_state_dict() requires a fresh driver')

            observed_version = self._read_version()
            self._version = max(int(state.get('policy_version') or 0), observed_version)
            self._handed = int(state.get('handed') or 0)
            self._consumed_batches = _nonnegative_component_state_int(state, 'consumed_batches', default=0)
            self._replay_skip_rows = _nonnegative_component_state_int(state, 'replay_skip_rows', default=0)
            self._prompt_seq = int(state.get('prompts_drawn') or 0)
            unacked = {str(key) for key in (state.get('unacked_keys') or ())}
            replayed = self._replay_skip_rows < self.batch_size
            if not replayed:
                # A batch-tail checkpoint: the delivery was trained in full. Its queries are not
                # replayed, so no generation is spent on rows the trainer must never see again.
                self._replay_skip_rows = 0
            self._exhausted = self.max_steps is not None and self._handed >= self.max_steps
            saved_live = _nonnegative_component_state_int(state, 'live', default=None)
            active_live = _nonnegative_component_state_int(state, 'active_live', default=None)
            if not replayed and unacked and active_live is not None:
                # The dropped delivery's rows are not recreated by _start_attempt() below.
                active_live = max(0, active_live - _nonnegative_component_state_int(state, 'unacked_live', default=0))
            if active_live is not None and saved_live is not None and active_live > saved_live:
                raise ValueError(f'StreamingDriver active_live={active_live} exceeds live={saved_live}')
            # Successful history is cumulative. The active part is recreated by _start_attempt()
            # below, so restore only the history first to avoid double counting the queries.
            self._live = max(0, (saved_live or 0) - (active_live or 0))
            base_version = _nonnegative_component_state_int(state, 'base_version', default=None)
            self._base_version = self._version
            self._resume_base_version = base_version
            pending_rows = state.get('pending_rows') or ()
            if not isinstance(pending_rows, (list, tuple)):
                raise ValueError('StreamingDriver pending_rows must be a list or tuple')
            self._pending_rows = deque(pending_rows)

            seen = set()
            for query in queries:
                key = str(query.get('key') or '')
                if not key or key in seen:
                    raise ValueError(f'invalid or duplicate StreamingDriver query key {key!r}')
                seen.add(key)
                if not replayed and key in unacked:
                    continue
                row = query.get('row')
                group = _Group(key=key, row=row)
                self._groups[key] = group
                if not self._exhausted:
                    # _live is derived from the restored queries; persisting it would double count.
                    self._start_attempt(group, [copy.deepcopy(row) for _ in range(self.num_generations)])
                    self._counters['resumed_queries'] += 1
                    logger.info(
                        'restored rollout query %s at policy version %s',
                        key,
                        self._version,
                    )

            loader_state = state.get('loader_state')
            loader = (
                getattr(self.dataloader, 'load_state_dict', None) or getattr(self.dataloader, 'load_state', None)
                or getattr(self.dataloader, 'set_state', None))
            if loader_state is not None:
                if not callable(loader):
                    raise ValueError('component state has a dataloader snapshot, but the dataloader cannot load it')
                loader(loader_state)
                position = self._loader_state() or loader_state
                if isinstance(position, dict):
                    self._start_epoch = int(position.get('epoch') or 0)
                self._loader_resumed = True
            else:
                if isinstance(self.dataloader, Sequence):
                    # A list has no cursor but a stable read order: skip the consumed rows. An
                    # arbitrary iterable can reorder on replay, so refusing is safer.
                    self._skip_prompts = self._prompt_seq + len(self._pending_rows)
                else:
                    raise ValueError(
                        'the checkpoint carries no dataloader snapshot and this dataloader '
                        f'({type(self.dataloader).__name__}) has no state_dict / get_state, so the resume '
                        'position cannot be restored. Use a dataloader with a state interface (twinkle DataLoader).')

    @remote_function(execute='first', collect='first', lazy_collect=False)
    def close(self, timeout: float = 30.0) -> dict:
        """Wait up to timeout seconds for cleanup; retry close to confirm settlement.

        Returns the terminal statistics once cleanup settles.

        Raises:
            TimeoutError: Cleanup did not settle before the deadline.
            BaseExceptionGroup: One or more rollout episodes failed to close.
        """
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError('close timeout must be finite and positive')
        deadline = time.monotonic() + timeout
        with self._close_lock:
            drain = self._close_future
            if drain is None or (drain.done() and drain.exception() is not None):
                self._closed = True
                self._close_waiting_on = 'driver thread'
                drain = self._close_future = Future()
                # The worker keeps ownership if the caller times out or is interrupted.
                threading.Thread(
                    target=self._drain_on_close, args=(drain, ), name='twinkle-streaming-close', daemon=True).start()
        try:
            drain.result(timeout=max(0.0, deadline - time.monotonic()))
        except TimeoutError:
            if drain.done():
                drain.result()
            else:
                raise TimeoutError(f'StreamingDriver.close timed out waiting for {self._close_waiting_on}') from None
        return self.stats()

    def _drain_on_close(self, drain: Future) -> None:
        try:
            self._close_rollouts()
        except BaseException as error:
            drain.set_exception(error)
        else:
            drain.set_result(None)

    def _close_rollouts(self) -> None:
        with self._lock:
            self._lock.notify_all()
        if self._thread is not None:
            self._thread.join()
        # Drain any in-flight lend/reclaim before declaring cleanup settled: the lifecycle release
        # kills this actor right after close, and a truncated reclaim leaves the trainer offloaded.
        self._close_waiting_on = 'in-flight lend/reclaim'
        with self._lock:
            while self._lending is not None:
                self._lock.wait(0.5)

        self._drain_episode_calls()
        with self._lock:
            self._groups.clear()
            self._ready.clear()
            self._unacked = []
            self._streaming_groups = []
            self._streaming_complete = False
            self._streaming_version = None
            self._streaming_chunks = 0
            self._streaming_step_rows = 0
            self._stale_groups.clear()
            self._ready_rows = self._live = self._inflight = 0
        while not self._events.empty():
            self._events.get_nowait()

    def _drain_episode_calls(self) -> None:
        episodes = self._closing_episodes
        episodes.update((episode.episode_id, episode) for group in self._groups.values()
                        for episode in group.members + group.baselines if not episode.done)
        # A dropped group can still have a pending call that owns its session.
        episodes.update(
            (episode.episode_id, episode) for kind, episode in self._pending.values() if kind in ('step', 'stop'))
        pending_by_episode = Counter(episode.episode_id for _, episode in self._pending.values())
        requests: queue.SimpleQueue[_Episode | None] = queue.SimpleQueue()
        completions: queue.SimpleQueue = queue.SimpleQueue()

        def stop_episodes() -> None:
            for episode in iter(requests.get, None):
                try:
                    future = self.rollout.stop(episode.traj or episode.submit_traj or {}, episode_id=episode.episode_id)
                    if future is not None:
                        future.result()
                except BaseException as error:
                    completions.put(('stop', episode, error))
                else:
                    completions.put(('stop', episode, None))

        workers = 0
        for _ in range(min(len(episodes), self.CLOSE_STOP_WORKERS)):
            try:
                threading.Thread(target=stop_episodes, name='twinkle-streaming-stop', daemon=True).start()
            except RuntimeError:
                if not workers:
                    raise
                break
            workers += 1

        stopping = set()
        errors = []

        def enqueue_stop(episode_id: str) -> None:
            episode = episodes.get(episode_id)
            if episode is None or pending_by_episode[episode_id]:
                return
            if episode.done:
                del episodes[episode_id]
            else:
                stopping.add(episode_id)
                requests.put(episode)

        try:
            for future in self._pending:
                future.add_done_callback(lambda finished: completions.put(('call', finished, None)))
            for episode_id in tuple(episodes):
                enqueue_stop(episode_id)
            while self._pending or stopping:
                with self._lock:
                    terminal = self._error
                if terminal is not None:
                    # The driver thread died, so the backend owning these in-flight calls has
                    # already failed (its adapter is fenced) and they can never settle. Waiting
                    # for them only burns the close deadline and hides the original failure.
                    self._pending.clear()
                    raise terminal
                if self._pending:
                    kind, episode = next(iter(self._pending.values()))
                    self._close_waiting_on = f'{kind} for episode {episode.episode_id}'
                else:
                    self._close_waiting_on = f'stop for episode {next(iter(stopping))}'
                action, item, error = completions.get()
                if action == 'stop':
                    episode_id = item.episode_id
                    stopping.remove(episode_id)
                    if error is None:
                        item.done = True
                        del episodes[episode_id]
                    else:
                        error.add_note(f'Stopping rollout episode {episode_id}')
                        errors.append(error)
                    continue
                kind, episode = self._pending.pop(item)
                try:
                    result = item.result()
                except Exception:
                    # Retry stop after a failed call has settled.
                    pass
                else:
                    if kind == 'stop':
                        episode.done = True
                    elif kind == 'step':
                        rows, sample = result
                        episode.done = sample.done
                        if rows:
                            episode.traj = rows[0]
                pending_by_episode[episode.episode_id] -= 1
                enqueue_stop(episode.episode_id)
        finally:
            for _ in range(workers):
                requests.put(None)

        # Failed stops remain owned for the next close attempt.
        if errors:
            raise BaseExceptionGroup('could not close rollout episodes', errors)

    # ------------------------------------------------------------------ background loop

    def _start(self) -> None:
        with self._lock:
            if self._closed or self._thread is not None:
                return
            self._version = max(self._version, self._read_version())
            # the bound counts versions from here: a manager synced before the run starts above 0
            if self._resume_base_version is None:
                self._base_version = self._version
            else:
                self._base_version = min(self._resume_base_version, self._version)
                self._resume_base_version = None
            self._thread = threading.Thread(target=self._run, name='twinkle-streaming-driver', daemon=True)
            self._thread.start()

    def _run(self) -> None:
        try:
            # _next_batch also advances self._version, so version changes are tracked here on their own
            adjusted = self._version
            while True:
                version = self._read_version()
                with self._lock:
                    if self._closed:
                        return
                    self._version = max(self._version, version)
                    while self._stale_groups:
                        self._settle(self._stale_groups.popleft())
                    self._admit()
                    self._retry_no_slot_due()
                    self._lock.notify_all()
                _record_driver_probe(
                    'admit', live=self._live, capacity=self._capacity(), qsize=self._events.qsize(), version=version)
                if version != adjusted:
                    adjusted = version
                    self._maybe_adjust()
                try:
                    event = self._events.get(timeout=0.1)
                except queue.Empty:
                    continue
                _record_driver_probe('event_dequeued', event[1].episode_id, kind=event[0])
                while event is not None:
                    self._handle(*event)
                    try:
                        event = self._events.get_nowait()
                    except queue.Empty:
                        event = None
        except BaseException as exc:  # noqa
            _record_driver_probe('run_stopped', error=f'{type(exc).__name__}: {exc}')
            logger.error(f'StreamingDriver stopped: {type(exc).__name__}: {exc}')
            with self._lock:
                self._error = exc
                self._lock.notify_all()

    def _read_version(self) -> int:
        if self.checkpoint_manager is not None:
            return int(self.checkpoint_manager.version())
        return self._handed // self.sync_interval

    def _maybe_adjust(self) -> None:
        """Hand ``adjust`` to a thread of its own; skipped while the previous one still runs.

        A call running past ``ADJUST_STUCK_TIMEOUT`` is only reported (it holds the adapter's
        lock); one queued behind an in-flight lend->reclaim cycle is not reported.
        """
        if self.cluster_adapter is None:
            return
        if self._adjusting:
            if self._lending is not None:
                return  # a lend->reclaim cycle legitimately holds the adapter lock: queueing is not stuck
            now = time.monotonic()
            stuck = now - self._adjust_started
            if stuck >= self.ADJUST_STUCK_TIMEOUT and now - self._adjust_reported >= self.ADJUST_STUCK_TIMEOUT:
                self._adjust_reported = now
                logger.warning(f'cluster adapter adjust has been running for {stuck:.0f}s '
                               '(a large weight warm takes this long too and a stuck RPC looks '
                               'the same); rebalancing is paused until it returns')
            return
        self._adjusting = True
        self._adjust_started = time.monotonic()

        def _adjust():
            try:
                self.cluster_adapter.adjust()
            except Exception as exc:  # noqa: BLE001 -- rebalancing is an optimisation, never fatal
                logger.warning(f'cluster adapter adjust failed: {type(exc).__name__}: {exc}')
            finally:
                self._adjusting = False

        threading.Thread(target=_adjust, name='twinkle-cluster-adjust', daemon=True).start()

    def _lend(self, waited: float) -> None:
        """Run ``lend`` while the trainer waits; ``reclaim`` joins this thread before undoing it."""
        try:
            self.cluster_adapter.lend(self._idle_ratio, waited=waited)
        except Exception as exc:  # noqa: BLE001 -- lending is an optimisation, never fatal
            logger.warning(f'cluster adapter lend failed: {type(exc).__name__}: {exc}')

    # ------------------------------------------------------------------ admission

    def _capacity(self) -> int:
        synced_batches = (self._version - self._base_version) * self.sync_interval
        ahead_batches = (self.max_staleness + 1) * self.sync_interval
        return (max(synced_batches, self._consumed_batches) + ahead_batches) * self.batch_size

    def _admit(self) -> None:
        """Open groups within the version window and remaining-batch budget (under the lock)."""
        remaining_groups = None
        if self.max_steps is not None and self._handed >= self.max_steps:
            self._exhausted = True
        elif self.max_steps is not None:
            # Each successful episode delivers at least one row, including when segments are collected.
            remaining_groups = (self.max_steps - self._handed) * (self.batch_size // self.num_generations)
        while not self._closed and not self._exhausted and self._live + self.num_generations <= self._capacity():
            # A group with missing members keeps its reservation until the group itself is dropped.
            if (remaining_groups is not None
                    and len(self._ready) + len(self._groups) + len(self._streaming_groups) >= remaining_groups):
                return
            row = self._next_row()
            if self._closed:
                return
            if row is None:
                self._exhausted = True
                return
            key = str(self._prompt_seq)
            self._prompt_seq += 1
            group = _Group(key=key, row=row)
            self._groups[key] = group
            self._start_attempt(group, [copy.deepcopy(row) for _ in range(self.num_generations)])

    def _next_row(self) -> Any:
        if self._rows is None:
            self._rows = self._iter_rows()
        return next(self._rows, None)

    def _iter_rows(self) -> Iterator[Any]:
        while self._pending_rows:
            yield self._pending_rows.popleft()
        for epoch in range(self._start_epoch, max(1, math.ceil(self.num_epochs))):
            set_epoch = getattr(self.dataloader, 'set_epoch', None)
            if set_epoch is not None and (not self._loader_resumed or epoch != self._start_epoch):
                set_epoch(epoch)
            for batch in self.dataloader:
                if isinstance(batch, (list, tuple)):
                    rows = batch
                else:
                    rows = (batch, )
                self._pending_rows.extend(rows)
                while self._pending_rows:
                    if self._skip_prompts:
                        self._pending_rows.popleft()
                        self._skip_prompts -= 1
                        continue
                    yield self._pending_rows.popleft()

    def _start_attempt(self, group: _Group, trajectories: list[Any]) -> None:
        """Submit one attempt's trajectories: the non-baseline ones replace the members (under the lock)."""
        members = [traj for traj in trajectories if _role_of(traj) != _BASELINE]
        baselines = [traj for traj in trajectories if _role_of(traj) == _BASELINE]
        if members:
            group.source = members
            group.members = []
            group.missing = 0
            self._live += len(members)
            self._counters['admitted'] += len(members)
        group.baselines = []
        for index, traj in enumerate(members):
            # Positional sample identity: the rollout derives a per-request seed from (group_key,
            # sample_index); a constant seed would collapse the group's samples and zero its advantage.
            traj['sample_index'] = index
            group.members.append(self._submit(group, traj, ''))
        for traj in baselines:
            group.baselines.append(self._submit(group, traj, _BASELINE))

    def _submit(self, group: _Group, traj: Any, role: str) -> _Episode:
        episode = _Episode(episode_id=uuid.uuid4().hex, group=group, role=role, version=self._version)
        # The identity travels on top of the trajectory: episode / group / role / the admission
        # version. The rollout reads the episode id to route its steps back to this episode.
        traj = dict(traj)
        traj.update(
            episode_id=episode.episode_id,
            group_key=group.key,
            role=role,
            policy_version=episode.version,
            group_attempt=group.attempt)
        episode.submit_traj = traj
        self._inflight += 1
        episode.counted_inflight = True
        self._step(episode, traj)
        return episode

    def _step(self, episode: _Episode, traj: Any) -> None:
        # session_wait=0: the admission loop never blocks on a full session pool -- a no-slot status
        # comes back along the return channel and the member is retried later (see _no_slot).
        future = self.rollout.step(traj, episode_id=episode.episode_id, session_wait=0)
        _record_driver_probe('step_submitted', episode.episode_id)

        self._track(future, 'step', episode)

    def _track(self, future, kind, episode, index=None):
        self._pending[future] = (kind, episode)

        def done(result):
            if self._closed:
                return
            if kind == 'step':
                _record_driver_probe('step_future_done', episode.episode_id)
            self._events.put((kind, episode, index, result))

        future.add_done_callback(done)

    def _stop(self, episode, trajectory):
        future = self.rollout.stop(trajectory, episode_id=episode.episode_id)
        if future is not None:
            self._track(future, 'stop', episode)

    # ------------------------------------------------------------------ completions

    def _handle(self, kind: str, episode: _Episode, index: int | None, future: Any) -> None:
        _record_driver_probe('handle', episode.episode_id, kind=kind)
        exc = future.exception()
        with self._lock:
            if self._closed:
                return
            if kind == 'stop' and exc is not None:
                raise exc
            self._pending.pop(future, None)
            if kind == 'stop':
                return
            if episode.lost:
                if kind == 'step' and exc is None and not future.result()[1].done:
                    # dropped while this step ran: release its rollout state now
                    self._stop(episode, future.result()[0][0])
                return
            if exc is not None and not (kind == 'step' and _is_episode_error(exc)):
                raise exc
            if kind == 'step':
                if exc is not None:
                    self._fail(episode, exc)
                else:
                    rows, sample = future.result()
                    if sample.no_slot:
                        # Short-circuit BEFORE _on_step: a no-slot return must not write traj/sample/done,
                        # score a PRM segment or advance the turn; it is a scheduling delay, handled by retry.
                        self._no_slot(episode)
                    else:
                        # The environment took this step, so a member still waiting for a slot is
                        # queued behind the load above, not starved (see _retry_no_slot_due).
                        self._env_served_at = time.monotonic()
                        self._on_step(episode, rows, sample)
            elif kind == 'orm':
                episode.orm[index] = future.result()[0]
                episode.orm_pending -= 1
                self._maybe_finish(episode)
            else:
                segment, scorer = index
                episode.prm[scorer][segment] = future.result()[0]
                episode.prm_pending -= 1
                if episode.held == segment and not any(episode.prm[k][segment] is _PENDING
                                                       for k in range(len(self.prms))):
                    self._release(episode, segment)
                self._maybe_finish(episode)
            self._lock.notify_all()

    def _on_step(self, episode: _Episode, trajs: Any, sample: RolloutStatus) -> None:
        episode.traj = trajs[0]
        episode.sample = sample
        episode.done = bool(sample.done)
        if episode.done:
            episode.deliver = list(trajs)
        if self.prms and episode.role != _BASELINE and (episode.done or self.prm_segment is None
                                                        or self.prm_segment(sample, trajs[0])):
            segment = self._score_prm(episode)
            if self.on_step is not None and not episode.done:
                episode.held = segment
                return
        if episode.done:
            self._consecutive_failures = 0
            self._failures.append(False)
            self._score_orm(episode)
        else:
            self._step(episode, trajs[0])

    def _score_prm(self, episode: _Episode) -> int:
        if episode.prm is None:
            episode.prm = [[] for _ in self.prms]
        segment = len(episode.prm_turns)
        episode.prm_turns.append(int(episode.sample.turns))
        for scorer, prm in enumerate(self.prms):
            episode.prm[scorer].append(_PENDING)
            episode.prm_pending += 1
            future = prm([episode.traj])
            self._track(future, 'prm', episode, (segment, scorer))
        _record_driver_probe('score_submitted', episode.episode_id, kind='prm', segment=segment)
        return segment

    def _release(self, episode: _Episode, segment: int) -> None:
        """A held episode's segment scores are in: ask ``on_step`` whether it goes on."""
        episode.held = None
        if self.on_step(episode.sample, [column[segment] for column in episode.prm]):
            self._step(episode, episode.traj)
            return
        self._counters['stopped'] += 1
        self._stop(episode, episode.traj)
        self._lose(episode)

    def _score_orm(self, episode: _Episode) -> None:
        episode.orm = [_PENDING] * len(self.orms)
        episode.orm_pending = len(self.orms)
        for index, orm in enumerate(self.orms):
            future = orm([episode.traj])
            self._track(future, 'orm', episode, index)
        _record_driver_probe('score_submitted', episode.episode_id, kind='orm')
        self._maybe_finish(episode)

    def _fail(self, episode: _Episode, exc: BaseException) -> None:
        self._counters['episode_errors'] += 1
        self._consecutive_failures += 1
        self._failures.append(True)
        logger.warning(f'episode {episode.episode_id} skipped: {exc}')
        if self._consecutive_failures >= self.MAX_CONSECUTIVE_FAILURES or (
                len(self._failures) == self.FAILURE_WINDOW
                and sum(self._failures) > self.MAX_FAILURE_RATE * self.FAILURE_WINDOW):
            raise RuntimeError(f'too many episodes fail ({self._consecutive_failures} in a row, '
                               f'{sum(self._failures)} of the last {len(self._failures)}); last: {exc}') from exc
        self._lose(episode)

    def _lose(self, episode: _Episode) -> None:
        """An episode that will produce no sample: its group is short one member (under the lock)."""
        episode.lost = True
        self._inflight -= 1
        episode.counted_inflight = False
        group = episode.group
        if episode.role == _BASELINE:
            self._drop_group(group)
            return
        group.missing += 1
        self._live -= 1
        self._settle(group)

    def _no_slot(self, episode: _Episode) -> None:
        """A step found no free session permit (under the lock): retry this member later, not a failure.

        Only ``_inflight`` moves; ``missing``/``_live``/``group_attempt`` stay put, so the group
        keeps waiting until the retry succeeds or the deadline drops it.
        """
        self._inflight -= 1
        episode.counted_inflight = False
        self._counters['no_slot'] += 1
        now = time.monotonic()
        if episode.no_slot_deadline is None:
            episode.no_slot_deadline = now + self.max_no_slot_wait
        episode.no_slot_attempts += 1
        delay = min(self.NO_SLOT_BASE_DELAY * (2**(episode.no_slot_attempts - 1)), self.NO_SLOT_MAX_DELAY)
        episode.no_slot_retry_at = now + delay + random.uniform(0, self.NO_SLOT_JITTER)

    def _retry_no_slot_due(self) -> None:
        """Resubmit members whose no-slot backoff has elapsed (under the lock, called from ``_run``).

        Each retry replaces only its own slot at the same group attempt; the carried attempt
        count and deadline keep the backoff and ceiling monotonic.
        """
        now = time.monotonic()
        for group in list(self._groups.values()):
            if group.key not in self._groups:
                continue
            for slots in (group.members, group.baselines):
                for index, episode in enumerate(slots):
                    if episode.no_slot_retry_at is None or episode.no_slot_retry_at > now:
                        continue
                    # Drop only when the member waited its ceiling AND the environment served nothing
                    # of this driver's for as long; a busy pool keeps the member queued.
                    if (episode.no_slot_deadline is not None and now > episode.no_slot_deadline
                            and (self._env_served_at is None or now - self._env_served_at > self.max_no_slot_wait)):
                        self._counters['no_slot_dropped'] += 1
                        logger.warning(f'group {group.key} dropped: member {episode.episode_id} got no session '
                                       f'slot in {self.max_no_slot_wait:.0f}s while the environment served '
                                       f'nothing of this driver for as long ({episode.no_slot_attempts} '
                                       f'no-slot retries)')
                        self._drop_group(group)
                        break
                    episode.no_slot_retry_at = None
                    fresh = self._submit(group, copy.deepcopy(episode.submit_traj), episode.role)
                    fresh.no_slot_attempts = episode.no_slot_attempts
                    fresh.no_slot_deadline = episode.no_slot_deadline
                    slots[index] = fresh
                if group.key not in self._groups:
                    break

    def _maybe_finish(self, episode: _Episode) -> None:
        if not episode.done or episode.finished or episode.lost or episode.orm_pending or episode.prm_pending:
            return
        # The trajectory stays exactly as it travels (a reference under ray); the driver never
        # opens it -- scores and identity live on the sample and the delivery facts.
        sample = episode.sample
        sample.prompt_id = episode.group.key
        sample.group_key = episode.group.key
        sample.episode_id = episode.episode_id
        sample.role = episode.role
        sample.policy_version = episode.version
        sample.orm_reward = list(episode.orm)
        if episode.prm is not None:
            sample.prm_rewards = [list(column) for column in episode.prm]
            sample.extra = dict(sample.extra or {}, **{PRM_SEGMENT_TURNS: list(episode.prm_turns)})
        if episode.role != _BASELINE and self.on_sample is not None and self.on_sample(sample) is False:
            self._counters['dropped_sample'] += 1
            self._lose(episode)
            return
        episode.finished = True
        self._inflight -= 1
        episode.counted_inflight = False
        self._settle(episode.group)

    # ------------------------------------------------------------------ groups

    def _settle(self, group: _Group) -> None:
        """Act on a group whose current attempt has no work left (under the lock)."""
        if group.key not in self._groups:
            return
        if any(not (e.finished or e.lost) for e in group.members + group.baselines):
            return
        if group.missing:
            if group.attempt >= self.max_group_regenerations:
                self._drop_group(group)
                return
            group.attempt += 1
            self._counters['regenerated'] += 1
            # the lost members are redone from their trajectories; the scored ones stay
            self._live += group.missing
            self._counters['admitted'] += group.missing
            group.missing = 0
            for index, episode in enumerate(group.members):
                if episode.lost:
                    group.members[index] = self._submit(group, copy.deepcopy(group.source[index]), '')
            return
        if group.baselines:
            rows = [list(e.sample.orm_reward) for e in group.baselines]
            for episode in group.members:
                episode.sample.baseline = rows[0] if len(rows) == 1 else rows
            self._accept(group)
            return
        if self.on_group is not None:
            # the verdict reads the samples (light, local: the scores are already stamped on
            # them); the trajectories themselves are references under ray and never opened here.
            trajectories = list(self.on_group(group.row, [e.sample for e in group.members], group.attempt) or [])
            regenerate = [t for t in trajectories if _role_of(t) != _BASELINE]
            if regenerate and len(regenerate) != self.num_generations:
                raise ValueError(f'on_group returned {len(regenerate)} trajectories to replace a group of '
                                 f'{self.num_generations}; a group is always num_generations rows.')
            if regenerate and group.attempt < self.max_group_regenerations:
                # baselines returned alongside wait: the replaced group is offered to on_group again
                self._live -= len(group.members)
                self._counters['regenerated'] += 1
                group.attempt += 1
                self._start_attempt(group, regenerate)
                return
            baselines = [t for t in trajectories if _role_of(t) == _BASELINE]
            if baselines:
                self._start_attempt(group, baselines)
                return
        self._accept(group)

    def _accept(self, group: _Group) -> None:
        del self._groups[group.key]
        self._ready.append(list(group.members))
        self._ready_rows += sum(len(episode.deliver) for episode in group.members)
        self._lock.notify_all()
        _record_driver_probe(
            'group_ready',
            group.members[0].episode_id if group.members else '',
            group=group.key,
            ready_rows=self._ready_rows)

    def _drop_group(self, group: _Group) -> None:
        """Give the group up: its counted rows leave the bound, its unfinished episodes stop (under the lock)."""
        if self._groups.pop(group.key, None) is None:
            return
        self._counters['dropped_group'] += 1
        # Not logged per group: a run that drops many groups would flood the log with identical
        # lines. ``dropped_group`` rides every snapshot instead (stats() and the stall reports).
        for episode in group.members + group.baselines:
            if episode.lost:
                continue
            episode.lost = True
            if episode.role != _BASELINE:
                self._live -= 1
            if episode.counted_inflight:
                self._inflight -= 1
                episode.counted_inflight = False
                if episode.held is not None:
                    # waiting for its PRM scores, no step in flight; a stepping one is stopped when it returns
                    self._stop(episode, episode.traj)


#: Placeholder for a score whose Future has not completed yet.
_PENDING = object()
