# Copyright (c) ModelScope Contributors. All rights reserved.
"""Per-request routing for ``enable_continous_work`` methods, and the replica membership it reads.

A component class with a continuous method is a *pool*: replicas live in the ``WorkerRegistry``
(state WARMING / ACTIVE / DRAINING). Each handle keeps a cached :class:`_PoolView`; a replica
being removed answers :class:`WorkerDraining` and the caller resubmits elsewhere, so correctness
never depends on how fresh the cache is.
"""
import functools
import inspect
import os
import threading
import time
import uuid
import weakref
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Tuple

from twinkle.utils import Platform, get_logger

logger = get_logger()


class WorkerDraining(RuntimeError):
    """Raised by a replica that is leaving its pool; the caller resubmits the request to another one."""


def _get_workers(workers, execute):
    if not workers:
        return []
    if execute == 'first':
        return [workers[0]]
    elif execute == 'all':
        return workers
    elif execute == 'peer':
        return workers[Platform.get_peer_index(len(workers))]
    else:
        raise ValueError(f'Unsupported execute method: {execute}')


# Affinity survives completed calls, but idle sessions must not accumulate forever.
_CW_SESSION_IDLE_TIMEOUT = 30 * 60
# Limit bindings per pool view; overflow evicts the least recently used session.
_CW_SESSION_CACHE_SIZE = 10_000
# How long a process trusts its cached membership before re-reading the registry.
_POOL_TTL = 1.0
# How many times a FAILED PART is resubmitted after its replica drained or died: the budget
# is shared by the whole call (every part draws from these 8, not 8 per part).
_CW_MAX_RETRIES = 8

# Prefix of the awaitable companion generated for a continuous-work method; the companion is
# what the caller actually invokes on the worker (see _make_worker_async_companion).
_WORKER_ASYNC_PREFIX = '_twinkle_async_'

_CREATE_LOCK = threading.Lock()

# Generation-waiting threads park on a future and hold no engine resource, so the ceiling tracks
# the in-flight request count, not the actor's admission concurrency; threads spawn lazily.
_WORKER_WAIT_THREADS_FLOOR = 256


def worker_id_of(actor) -> str:
    return actor._actor_id.hex()


def _worker_executor(self, ):
    """Threads for running a blocking worker method off the actor's event loop.

    The floor is decoupled from ``max_concurrency``: a waiting thread holds no engine resource.
    ``TWINKLE_ACTOR_MAX_CONCURRENCY`` raises the floor; ``TWINKLE_ACTOR_WORKER_THREADS`` overrides
    both. A private executor, so nothing else running on the loop changes behaviour.
    """
    executor = getattr(self, '_twinkle_worker_executor', None)
    if executor is not None:
        return executor
    with _CREATE_LOCK:
        executor = getattr(self, '_twinkle_worker_executor', None)
        if executor is None:
            n = int(os.environ.get('TWINKLE_ACTOR_WORKER_THREADS') or 0) or max(
                int(os.environ.get('TWINKLE_ACTOR_MAX_CONCURRENCY') or 0), _WORKER_WAIT_THREADS_FLOOR)
            executor = ThreadPoolExecutor(max_workers=n, thread_name_prefix='twinkle-worker')
            self._twinkle_worker_executor = executor
        return executor


def _make_worker_async_companion(func, wrapper):
    """Wrap a blocking worker method so the actor can run several of them at once.

    On an asyncio actor a blocking method holds the single event loop for its whole duration;
    handing the body to a thread leaves the loop free to accept the next call.
    """
    import asyncio

    @functools.wraps(func)
    async def companion(self, *args, **kwargs):
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(_worker_executor(self), functools.partial(wrapper, self, *args, **kwargs))

    # Pin __signature__ (it outranks __wrapped__ in inspect.signature) so Ray sees the var-args
    # form; the pin must declare ``self`` because Ray's extract_signature drops the first parameter.
    companion.__signature__ = inspect.Signature(parameters=[
        inspect.Parameter('self', inspect.Parameter.POSITIONAL_OR_KEYWORD),
        inspect.Parameter('args', inspect.Parameter.VAR_POSITIONAL),
        inspect.Parameter('kwargs', inspect.Parameter.VAR_KEYWORD),
    ])
    # Drop __wrapped__ here: Ray walks it back to the original method's signature and would
    # refuse the injected _dispatch_context; the caller-side wrapper keeps its own chain.
    if hasattr(companion, '__wrapped__'):
        del companion.__wrapped__
    companion.__name__ = _WORKER_ASYNC_PREFIX + func.__name__
    return companion


# Local mode: one thread pool per component instance for continuous + lazy_collect methods;
# keyed by id with a finalizer so the component carries no unpicklable attribute.
_LOCAL_EXECUTORS: Dict[int, ThreadPoolExecutor] = {}


def _local_executor(self) -> ThreadPoolExecutor:
    key = id(self)
    executor = _LOCAL_EXECUTORS.get(key)
    if executor is not None:
        return executor
    with _CREATE_LOCK:
        executor = _LOCAL_EXECUTORS.get(key)
        if executor is None:
            size = getattr(self, '_max_concurrency', None) or 1
            executor = ThreadPoolExecutor(max_workers=size, thread_name_prefix=f'twinkle-{type(self).__name__}')
            _LOCAL_EXECUTORS[key] = executor
            weakref.finalize(self, _drop_local_executor, key)
        return executor


def _drop_local_executor(key):
    executor = _LOCAL_EXECUTORS.pop(key, None)
    if executor is not None:
        executor.shutdown(wait=False)


def _cw_plan(n_workers: int, load: List[int], batch_len: int) -> List[List[int]]:
    """Assign each request to the worker holding the fewest, updating ``load``.

    Least-loaded-first, one request at a time, so a call of one request goes to
    one worker instead of being padded up to the worker count, and a call of many
    spreads out.
    """
    per_worker: List[List[int]] = [[] for _ in range(n_workers)]
    for idx in range(batch_len):
        target = min(range(n_workers), key=lambda w: load[w])
        per_worker[target].append(idx)
        load[target] += 1
    return per_worker


def _cw_batch_len(args, kwargs) -> Optional[int]:
    """Length of the request list, i.e. the first list argument's length.

    Same convention as ``dispatch='slice'``: list arguments are the batch and
    everything else is broadcast. Returns None when there is no list to split,
    which is a single request.
    """
    for arg in list(args) + list(kwargs.values()):
        if isinstance(arg, list):
            return len(arg)
    return None


def _cw_sub_args(args, kwargs, indices: List[int], batch_len: int):
    """The arguments for one worker: list arguments indexed, the rest as-is."""

    def pick(arg):
        if isinstance(arg, list) and len(arg) == batch_len:
            return [arg[i] for i in indices]
        return arg

    return tuple(pick(a) for a in args), {k: pick(v) for k, v in kwargs.items()}


def _resolve_sticky_key(sticky_key, func, args, kwargs):
    """Resolve the declared ``sticky_key`` against one bound call to ``func``.

    A string is a ``param.field.path``: the first segment names the parameter (matched against the
    keyword names first, then the positional slots of ``func``'s signature), the rest walk dict keys or
    object attributes (no eval). A callable receives the bound ``args``/``kwargs``. Returns ``None``
    when the path is absent, so the wrapper can treat it as "no key on this call".
    """
    if sticky_key is None:
        return None
    if callable(sticky_key):
        return sticky_key(args, kwargs)
    parts = str(sticky_key).split('.')
    param_name, path = parts[0], parts[1:]
    if param_name in kwargs:
        value = kwargs[param_name]
    else:
        import inspect
        try:
            parameters = list(inspect.signature(func).parameters)
        except (TypeError, ValueError):
            return None
        if parameters and parameters[0] == 'self':
            # func is the unbound class-body function; the wrapper's args exclude self.
            parameters = parameters[1:]
        if param_name not in parameters:
            return None
        position = parameters.index(param_name)
        if position >= len(args):
            return None
        value = args[position]
    for segment in path:
        if isinstance(value, dict):
            if segment not in value:
                return None
            value = value[segment]
        else:
            value = getattr(value, segment, None)
            if value is None:
                return None
    return value


class _PoolView:
    """This process's view of one pool: cached ACTIVE members, local load and sticky bindings.

    ``key`` names the pool in the registry; a view without a key is a fixed actor set (a sub-handle
    holding only new replicas during warmup) and never refreshes.
    """

    def __init__(self, key: Optional[str], actors=()):
        self.key = key
        self.lock = threading.Lock()
        self.members: Dict[str, Any] = {worker_id_of(actor): actor for actor in actors}
        self.load: Dict[str, int] = {}
        self.bindings: 'OrderedDict[Any, list]' = OrderedDict()
        self.refreshed = 0.0 if key is not None else float('inf')

    def refresh(self, force: bool = False):
        if self.key is None:
            return
        now = time.monotonic()
        if not force and now - self.refreshed < _POOL_TTL:
            return
        from ._ray import RayHelper
        members = RayHelper.pool_get(self.key)
        with self.lock:
            self.members = {
                worker_id: member['actor']
                for worker_id, member in members.items() if member['state'] == 'ACTIVE'
            }
            self.refreshed = now

    def actors(self) -> List[Any]:
        self.refresh()
        with self.lock:
            return list(self.members.values())

    def evict(self, worker_id: str, *, dead: bool = False):
        """Forget a replica that answered draining or died, so the next pick avoids it.

        ``dead`` (a RayActorError) also removes it from the registry pool: a dead replica never
        comes back. A draining replica stays -- its removal is the remove_workers flow's to make.
        The registry call runs outside the lock: it is a ray call, and holding the lock across it
        blocks every other pool operation until it returns.
        """
        with self.lock:
            self.members.pop(worker_id, None)
            for key in [key for key, binding in self.bindings.items() if binding[0] == worker_id]:
                self.bindings.pop(key)
            if self.key is not None:
                self.refreshed = 0.0
        if dead and self.key is not None:
            from ._ray import RayHelper

            RayHelper.pool_remove(self.key, [worker_id])
            # A refresh that ran meanwhile may have read the replica back; the next one must not.
            with self.lock:
                self.refreshed = 0.0

    def assign(self, count: int, sticky_value=None) -> List[Tuple[str, Any, List[int]]]:
        """Split ``count`` requests over members: the sticky owner if bound, else least loaded first."""
        self.refresh()
        now = time.monotonic()
        with self.lock:
            if not self.members:
                raise RuntimeError(f'No active worker in pool {self.key!r}.')
            while self.bindings:
                oldest = next(iter(self.bindings.values()))
                if now - oldest[1] < _CW_SESSION_IDLE_TIMEOUT:
                    break
                self.bindings.popitem(last=False)
            worker_ids = list(self.members)
            if sticky_value is not None:
                binding = self.bindings.get(sticky_value)
                target = binding[0] if binding is not None and binding[0] in self.members else None
                if target is None:
                    target = min(worker_ids, key=lambda w: self.load.get(w, 0))
                self.bindings[sticky_value] = [target, now]
                self.bindings.move_to_end(sticky_value)
                while len(self.bindings) > _CW_SESSION_CACHE_SIZE:
                    self.bindings.popitem(last=False)
                plan = [list(range(count)) if worker_id == target else [] for worker_id in worker_ids]
            else:
                plan = _cw_plan(len(worker_ids), [self.load.get(w, 0) for w in worker_ids], count)
            assigned = []
            for worker_id, indices in zip(worker_ids, plan):
                if indices:
                    self.load[worker_id] = self.load.get(worker_id, 0) + len(indices)
                    assigned.append((worker_id, self.members[worker_id], indices))
            return assigned

    def release(self, worker_id: str, count: int):
        with self.lock:
            left = self.load.get(worker_id, 0) - count
            if left > 0:
                self.load[worker_id] = left
            else:
                self.load.pop(worker_id, None)

    def least_loaded(self, k: int) -> List[str]:
        self.refresh(force=True)
        with self.lock:
            return sorted(self.members, key=lambda w: self.load.get(w, 0))[:k]


_POOL_VIEWS: Dict[str, _PoolView] = {}


def _pool_view(handle) -> _PoolView:
    """The view a handle routes through: its registry pool, or the fixed actor set it holds.

    Warmup sub-handle views (``_pool_key=None``) accumulate one per add_workers call and are
    never dropped -- a bounded, known leak.
    """
    key = handle.__dict__.get('_pool_key')
    if key is None:
        key = 'fixed:' + ','.join(worker_id_of(actor) for actor in handle._actors)
        fixed = True
    else:
        fixed = False
    view = _POOL_VIEWS.get(key)
    if view is None:
        with _CREATE_LOCK:
            view = _POOL_VIEWS.get(key)
            if view is None:
                view = _PoolView(None if fixed else key, handle._actors if fixed else ())
                _POOL_VIEWS[key] = view
    return view


# Resubmissions run here, never on Ray's completion-callback thread: refreshing the view reads the
# registry, which blocks.
_RETRY_EXECUTOR: Optional[ThreadPoolExecutor] = None


def _retry_executor() -> ThreadPoolExecutor:
    global _RETRY_EXECUTOR
    if _RETRY_EXECUTOR is None:
        with _CREATE_LOCK:
            if _RETRY_EXECUTOR is None:
                _RETRY_EXECUTOR = ThreadPoolExecutor(max_workers=4, thread_name_prefix='twinkle-cw-retry')
    return _RETRY_EXECUTOR


def _is_retryable(exc: BaseException) -> bool:
    import ray
    if isinstance(exc, (WorkerDraining, ray.exceptions.RayActorError)):
        return True
    return isinstance(getattr(exc, 'cause', None), WorkerDraining)


class _ContinuousCall:
    """One continuous-work call in flight: its parts on the chosen replicas and the caller's Future.

    Each part completes through ``ObjectRef.future()``; a part whose replica drained or died is
    resubmitted elsewhere with the same request indices. The Future resolves to the per-request
    results in the caller's order (a list for a list call, the single result otherwise).
    """

    def __init__(self, view: _PoolView, func_name: str, args, kwargs, batch_len: Optional[int], sticky_value):
        self.view = view
        self.remote_name = _WORKER_ASYNC_PREFIX + func_name
        self.func_name = func_name
        self.args = args
        self.kwargs = kwargs
        self.batch_len = batch_len
        self.sticky_value = sticky_value
        self.call_id = uuid.uuid4().hex
        self.future: Future = Future()
        self.results: List[Any] = [None] * (batch_len or 1)
        self.pending = 0
        self.retries = 0
        self.lock = threading.Lock()
        # Anchors for stashed payload refs: keep them alive until a downstream consumer retrieves
        # them, even after this call's bookkeeping drops its local references.
        self._anchors: List[Any] = []

    def start(self):
        count = self.batch_len if self.batch_len is not None else 1
        if count == 0:
            self.future.set_result([])
            return self.future
        self._submit(list(range(count)))
        return self.future

    def _submit(self, indices: List[int], replacing: bool = False):
        """Send ``indices`` out; ``replacing`` marks a resubmission that takes over one pending part."""
        try:
            assigned = self.view.assign(len(indices), self.sticky_value)
        except BaseException as exc:  # noqa
            self._fail(exc)
            return
        with self.lock:
            self.pending += len(assigned) - (1 if replacing else 0)
        for worker_id, actor, local in assigned:
            part = [indices[i] for i in local]
            if self.batch_len is None:
                sub_args, sub_kwargs = self.args, dict(self.kwargs)
            else:
                sub_args, sub_kwargs = _cw_sub_args(self.args, self.kwargs, part, self.batch_len)
            sub_kwargs['_dispatch_context'] = self.call_id
            try:
                ref = getattr(actor, self.remote_name).remote(*sub_args, **sub_kwargs)
            except BaseException as exc:  # noqa
                self._on_part(worker_id, part, None, exc)
                continue
            ref.future().add_done_callback(functools.partial(self._on_ref, worker_id, part))

    def _on_ref(self, worker_id, part, ref_future):
        exc = ref_future.exception()
        self._on_part(worker_id, part, None if exc is not None else ref_future.result(), exc)

    def _on_part(self, worker_id, part, value, exc):
        self.view.release(worker_id, len(part))
        if exc is not None and _is_retryable(exc):
            # Check-and-increment under one lock: concurrent failure callbacks must not both
            # read the pre-increment count and slip past the retry cap together.
            with self.lock:
                if self.retries >= _CW_MAX_RETRIES:
                    retry = False
                else:
                    self.retries += 1
                    retry = True
            if retry:
                # This runs as a future callback, the thread that also delivers this process's ray
                # replies: a ray call that waits here, or a lock held across one, stops every later ray
                # call in the process until it times out. Evict and resubmit on a worker thread.
                try:
                    _retry_executor().submit(self._replace, worker_id, part, exc)
                except BaseException as bookkeeping_exc:  # noqa
                    self._bookkeeping_failed(exc, bookkeeping_exc)
                return
        if exc is not None:
            self._fail(exc)
            return
        # Anchor stashed payload refs so they survive this process releasing its local references
        # before a downstream consumer retrieves them.
        from ._ray.ray_helper import RayHelper

        anchor = RayHelper.anchor_refs(value)
        if anchor is not None:
            self._anchors.append(anchor)
        if self.batch_len is None:
            self.results[0] = value
        else:
            if not isinstance(value, (list, tuple)) or len(value) != len(part):
                self._fail(
                    TypeError(f'{self.func_name}: enable_continous_work needs one result per request, but a worker '
                              f'given {len(part)} request(s) returned {type(value).__name__} of length '
                              f'{len(value) if isinstance(value, (list, tuple)) else "n/a"}.'))
                return
            for local_index, original_index in enumerate(part):
                self.results[original_index] = value[local_index]
        with self.lock:
            self.pending -= 1
            if self.pending == 0 and not self.future.done():
                self.future.set_result(self.results[0] if self.batch_len is None else self.results)

    def _replace(self, worker_id, part, exc) -> None:
        """Forget the replica that failed ``part``, then resubmit ``part`` elsewhere."""
        import ray

        try:
            self.view.evict(worker_id, dead=isinstance(exc, ray.exceptions.RayActorError))
            self._submit(part, True)
        except BaseException as bookkeeping_exc:  # noqa
            self._bookkeeping_failed(exc, bookkeeping_exc)

    def _bookkeeping_failed(self, exc, bookkeeping_exc) -> None:
        # Eviction/resubmission bookkeeping must never leave the caller's Future unresolved: a registry
        # timeout here would otherwise swallow the replica error and hang the caller.
        logger.error(f'{self.func_name}: retry bookkeeping failed '
                     f'({type(bookkeeping_exc).__name__}: {bookkeeping_exc}); failing the call')
        self._fail(exc)

    def _fail(self, exc):
        with self.lock:
            if self.future.done():
                return
            self.future.set_exception(exc)
