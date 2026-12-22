# Copyright (c) ModelScope Contributors. All rights reserved.
import functools
import inspect
import numpy as np
import os
import sys
import threading
import types
import uuid
from concurrent.futures import Future
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, TypeVar, Union

from twinkle.notifier import notify_exception
from twinkle.utils import DeviceGroup, DeviceMesh, Platform, check_unsafe, get_logger
from .continuous_work import (_WORKER_ASYNC_PREFIX, WorkerDraining, _ContinuousCall, _cw_batch_len, _get_workers,
                              _local_executor, _make_worker_async_companion, _pool_view, _resolve_sticky_key,
                              worker_id_of)
from .worker_mixin import mount_worker_mixin

logger = get_logger()

T1 = TypeVar('T1', bound=object)
_PROCESS_OWNER = uuid.uuid4().hex


def _owner_identity():
    return os.getpid(), sys.modules[__name__]._PROCESS_OWNER


def _infra():
    """The ``twinkle.infra`` module object, for reading its process-level globals at call time."""
    return sys.modules['twinkle.infra']


def _capture_caller() -> Optional[str]:
    """Return ``file:line`` of the first frame outside this module, or ``None``."""
    f = sys._getframe(1)
    while f and f.f_code.co_filename == __file__:
        f = f.f_back
    return f'{f.f_code.co_filename}:{f.f_lineno}' if f else None


def _tag_exc(exc: BaseException, caller: Optional[str]) -> None:
    """Stamp driver-caller location onto exc for both traceback and str(exc)."""
    if not caller:
        return
    try:
        marker = f'[twinkle] driver caller: {caller}'
        if marker not in (getattr(exc, '__notes__', None) or []):
            exc.add_note(marker)
        if not getattr(exc, '_twinkle_caller_augmented', False):
            prefix = f'[twinkle driver caller: {caller}] '
            exc.args = (prefix + str(exc.args[0]), *exc.args[1:]) if exc.args else (prefix.rstrip(), )
            exc._twinkle_caller_augmented = True
    except Exception:  # noqa
        pass


def _collect_func(method: Union[Literal['none', 'flatten', 'mean', 'first', 'last_pp_first', 'tensor_dict',
                                        'dp_flatten'], Callable],
                  result: List[Any],
                  device_mesh: DeviceMesh = None):
    """Collect results

    Args:
        method:
            none: Return as is.
            flatten: Flat the nested results.
            mean: Average the results.
            first: Only return the first result.
            tensor_dict: Merge per-worker output dicts, stacking tensors (deduplicated by data rank).
            dp_flatten: Deduplicate per-worker lists by data rank, then flatten in input order.
        result: The results returned by workers.
        device_mesh: The device_mesh, needed by `last_pp_first`
    Returns:
        The collected results.
    """
    if callable(method):
        return method(result, device_mesh=device_mesh)
    if not result:
        return result

    if isinstance(result[0], tuple) and method != 'none':
        output = []
        # if each result of a worker is a tuple
        for i in range(len(result[0])):
            # handle each element in a tuple
            _single_result = [r[i] for r in result]
            output.append(_collect_func(method, _single_result, device_mesh=device_mesh))
        return output
    if method == 'none':
        # As-is: a single worker's tuple stays a tuple (never a positional list) -- the return
        # type must not drift between local and ray deployments.
        if isinstance(result, list) and len(result) == 1:
            # unwrap the result
            return result[0]
        else:
            return result
    elif method == 'flatten':
        # flatten
        flatten = [item for sublist in result for item in sublist]
        if isinstance(result[0], np.ndarray):
            return np.array(flatten)
        return type(result[0])(flatten)
    elif method == 'mean':
        if isinstance(result[0], dict):
            output = {}
            for key in result[0]:
                vals = [r[key] for r in result if key in r]
                try:
                    output[key] = np.mean(vals)
                except (TypeError, ValueError):
                    output[key] = vals
            return output
        return np.mean(result)
    elif method == 'first':
        return result[0]
    elif method == 'last_pp_first':
        # Return the first result from the last PP stage workers.
        # Falls back to result[0] when PP = 1 (all workers are the last stage).
        assert device_mesh is not None
        last_pp = [r for i, r in enumerate(result) if i in device_mesh.get_pp_last_ranks()]
        return last_pp[0] if last_pp else result[0]
    elif method == 'tensor_dict':
        from .collectors import tensor_dict
        return tensor_dict(result, device_mesh=device_mesh)
    elif method == 'dp_flatten':
        from .collectors import dp_flatten
        return dp_flatten(result, device_mesh=device_mesh)
    else:
        raise ValueError(f'Unsupported collect method: {method}')


def _dispatch_args(workers, dispatch, execute, device_mesh: Optional[DeviceMesh], args, kwargs):
    if not workers:
        return []
    if execute == 'first':
        return [(workers[0], args, kwargs)]
    if dispatch == 'all':
        return [(worker, args, kwargs) for worker in workers]
    length = len(workers)
    if callable(dispatch):
        result = []
        for index, worker in enumerate(workers):
            sliced_args, sliced_kwargs = dispatch(length, index, args, kwargs, device_mesh=device_mesh)
            result.append((worker, sliced_args, sliced_kwargs))
        return result
    if dispatch not in ('slice', 'slice_dp'):
        raise ValueError(f'Unsupported dispatch method: {dispatch}')

    from ._ray.ray_helper import LazyCollect, RayHelper
    if dispatch == 'slice_dp':
        if device_mesh is None:
            raise ValueError('slice_dp dispatch requires a device_mesh.')
        stride = max(1, device_mesh.world_size // length)
        if stride * length != device_mesh.world_size:
            raise ValueError(f'{length} workers cannot tile mesh world_size={device_mesh.world_size}.')

    def slices(size):
        if dispatch == 'slice_dp':
            return [
                device_mesh.get_slice(size, device_mesh.get_data_rank_from_global_rank(index * stride))
                for index in range(length)
            ]
        count, remainder = divmod(size, length)
        return [
            slice(index * count + min(index, remainder), (index + 1) * count + min(index + 1, remainder))
            for index in range(length)
        ]

    def checked(parts, what):
        """Refuse a plan that hands some worker no element: a collective on the workers would hang."""
        empty = [
            index for index, part in enumerate(parts)
            if isinstance(part, slice) and part.stop is not None and part.start is not None and part.stop
            - part.start <= 0
        ]
        if empty:
            raise ValueError(f'{dispatch} dispatch over {length} workers leaves worker(s) {empty} with no '
                             f'{what}: the batch has fewer elements than workers. Use fewer workers, or a '
                             'dispatch that replicates the input.')
        return parts

    def split(value):
        import torch
        if RayHelper._is_handle(value):
            value = (
                value if isinstance(value, LazyCollect) else LazyCollect([value], 'none', _collect_func, device_mesh))
            kind, structure = value._project('structure').result()
            if kind == 'sequence' or (dispatch == 'slice_dp' and kind == 'tensor'):
                return value.split(checked(slices(structure), 'element'))
            if kind == 'mapping' and dispatch == 'slice_dp':
                value = {key: value[key] for key in structure}
            else:
                return [value] * length
        if isinstance(value, list) or (dispatch == 'slice_dp' and isinstance(value, torch.Tensor) and value.dim() > 0):
            return [value[part] for part in checked(slices(len(value)), 'element')]
        if dispatch == 'slice_dp' and isinstance(value, dict):
            columns = {key: split(item) for key, item in value.items()}
            return [{key: column[index] for key, column in columns.items()} for index in range(length)]
        return [value] * length

    arg_parts = [split(value) for value in args]
    kwarg_parts = {key: split(value) for key, value in kwargs.items()}
    return [(worker, tuple(parts[index] for parts in arg_parts), {
        key: parts[index]
        for key, parts in kwarg_parts.items()
    }) for index, worker in enumerate(workers)]


def _get_device_mesh_param_name(init_method) -> str:
    """Try to get the device_mesh param name"""
    sig = inspect.signature(init_method)
    for param in sig.parameters.values():
        ann = param.annotation
        if ann != inspect.Parameter.empty:
            if hasattr(ann, '__name__') and ann.__name__ == 'DeviceMesh':
                return param.name
            if 'DeviceMesh' in str(ann):
                return param.name
    return ''


def _get_device_mesh_param(args, kwargs):
    """Try to get the device_mesh param instance"""
    for arg in (list(args) + list(kwargs.values())):
        if isinstance(arg, DeviceMesh):
            return arg
    return None


def _remote_iterator(cls):
    """The iterator of a remote ``cls`` as two pairs of methods, built once per class.

    ``(actor __iter__, actor __next__, driver __iter__, driver __next__)``. The contract is read
    off the user-declared ``__iter__`` once and recorded as ``__iter_origin__``. The actor pair
    keeps the iterator on the instance (Ray cannot ship a generator) and answers
    ``(batch, stopped)``; the driver pair wraps it with the declared contract so iteration dispatches.
    """
    pair = cls.__dict__.get('__iter_remote__')
    if pair is not None:
        return pair
    import ray

    if not hasattr(cls, '__iter_origin__'):
        cls.__iter_origin__ = cls.__iter__
    origin = cls.__iter_origin__
    iter_stash = getattr(origin, '_stash', None)

    def __iter__(_self, _dispatch_context=None):
        if os.environ.get('WORKER_NAME'):
            # This is a worker, iter keeps in the class, pass nothing to driver
            _iter = _self.__iter_origin__()
            assert _iter is not _self
            _self._iter = _iter
        else:
            # This is executed in driver
            return _self.__iter_origin__()

    def __next__(_self, _dispatch_context=None):
        # Use _self._iter to get the next data
        # Only one driver can use this at one time
        try:
            # Return a tuple, get the second output in the driver to stop the for loop
            value = next(_self._iter)
        except StopIteration:
            return [], True
        if iter_stash is not None and iter_stash is not False:
            # The stash declared on ``__iter__`` applies to each yielded batch;
            # ``True`` stashes the whole (bare-list) batch element-wise.
            value = _stash_channels(value, iter_stash)
        return value, False

    def driver(method, **contract):
        return remote_function(dispatch=origin._dispatch, execute=origin._execute, **contract)(method)

    pair = (__iter__, ray.method(num_returns=2)(__next__), driver(__iter__, collect='none'),
            driver(__next__, collect=origin._collect, lazy_collect=origin._lazy_collect))
    cls.__iter_remote__ = pair
    return pair


def _pinned_copy(body, params: List[inspect.Parameter]):
    """``body`` as a second function object that differs only by ``__signature__ = params``."""
    pinned = types.FunctionType(body.__code__, body.__globals__, body.__name__, body.__defaults__, body.__closure__)
    pinned.__dict__.update(body.__dict__)
    pinned.__qualname__ = body.__qualname__
    pinned.__doc__ = body.__doc__
    pinned.__annotations__ = body.__annotations__
    pinned.__kwdefaults__ = body.__kwdefaults__
    pinned.__signature__ = inspect.Signature(parameters=params)
    return pinned


def _is_pool_class(cls) -> bool:
    """A class with a continuous-work method is a pool: its replicas are tracked in the registry."""
    return any(
        getattr(getattr(cls, name, None), '_enable_continous_work', False) for name in dir(cls)
        if not name.startswith('__') or name == '__call__')


def remote_class(execute: Literal['first', 'peer', 'all'] = 'all', max_concurrency: Optional[int] = None):
    """Patch each class used in remote clusters with this decorator.

    Args:
        execute: which workers the class runs on.
        max_concurrency: Ray actor concurrency: how many of this class's methods one worker may
            run at once. ``None`` leaves Ray's default of 1, under which concurrent calls queue.
            Only set it for a class whose methods tolerate running side by side: interleaving
            NCCL collectives on one rank deadlocks. A constructor call may override it with a
            ``max_concurrency=`` keyword (never passed to the component); in local mode it sizes
            the thread pool that runs the continuous lazy methods. ``call_timeout=`` on
            construction bounds actor creation and calls that declare no method-level timeout.
            ``remote_group`` accepts a named group or a shared DeviceGroup view of initialized devices.
    """

    def decorator(cls):
        pool_class = _is_pool_class(cls)
        if pool_class:
            # Replica lifecycle (health / add_workers / remove_workers / pressure) lives in infra.
            mount_worker_mixin(cls)
        cls._twinkle_pool = pool_class
        _install_handle_pickle(cls)
        # Give every continuous-work method its awaitable form on the class, so Ray has
        # something to await instead of a call sitting on the actor's event loop.
        for _name in dir(cls):
            _attr = getattr(cls, _name, None)
            _companion = getattr(_attr, '_worker_async_companion', None)
            if _companion is not None:
                setattr(cls, _WORKER_ASYNC_PREFIX + _name, _companion)
        # Get device mesh parameter name
        device_mesh_name = _get_device_mesh_param_name(cls.__init__)
        init_method = cls.__init__
        # Lifecycle entries are DECLARED by the class-level ``_lifecycle`` (default ('close',));
        # re-decorating composes: an already-wrapped method unwraps to its component body first.
        lifecycle_methods = {}
        for name in getattr(cls, '_lifecycle', ('close', )):
            method = getattr(cls, name, None)
            if getattr(method, '_twinkle_owned_close', False):
                method = method._component_close
            lifecycle_methods[name] = method

        def new_init(self, *args, **kwargs):
            _caller = _capture_caller()
            _ctx = f'{cls.__name__}.__init__'
            if _caller:
                _ctx = f'{_ctx} <- {_caller}'
            try:
                _infra()._maybe_load_worker_notifier()
                _new_init_body(self, _caller, *args, **kwargs)
            except BaseException as _e:
                try:
                    _release_workers(self)
                except BaseException:
                    logger.exception('Component-construction rollback is incomplete.')
                _tag_exc(_e, _caller)
                notify_exception(_infra()._notifier, _ctx, _e, _infra()._name)
                raise

        # Only a class with its own __init__ (a plain function) is metadata-copyable: wraps on
        # object.__init__'s slot wrapper dies in Ray's tracing injector.
        if inspect.isfunction(init_method):
            new_init = functools.wraps(init_method)(new_init)

        def _new_init_body(self, _caller, *args, **kwargs):
            infra = _infra()
            concurrency = kwargs.pop('max_concurrency', None) or max_concurrency
            self._ray_get_timeout = kwargs.pop('call_timeout', None)
            # Creation and RPC resolve separately: the creation bound is fixed here; a sync entry
            # may narrow ``_ray_get_timeout`` for its duration without touching actor creation.
            self._creation_timeout = self._ray_get_timeout
            if infra._mode == 'local':
                # Local mode never dispatches: drop remote_group so the component constructor
                # does not receive an unknown keyword.
                kwargs.pop('remote_group', None)
                # instance_id is infra bookkeeping for ray actor names; local mode drops it so
                # the component constructor does not receive it.
                kwargs.pop('instance_id', None)
                self._max_concurrency = concurrency
                # Get the actual device_mesh
                device_mesh = _get_device_mesh_param(args, kwargs)
                if device_mesh_name and infra._device_group is not None:
                    if device_mesh is None:
                        # Local mode can safely assign the default device mesh
                        device_mesh = infra._device_mesh
                        kwargs[device_mesh_name] = infra._device_mesh
                    assert len(infra._device_group) == 1  # only one device group is allowed
                    infra._device_group[0]._device_mesh[self.__class__.__name__] = device_mesh
                    init_method(self, *args, **kwargs)
                else:
                    if device_mesh is not None:
                        logger.warning(f'{cls.__name__} was given a device_mesh but it is being DROPPED: twinkle '
                                       'holds no device group, so call twinkle.initialize(...) before '
                                       'constructing it. Training will otherwise run with device_mesh=None '
                                       '(single-rank loss normalisation and no metric aggregation).')
                    args = [arg for arg in args if not isinstance(arg, DeviceMesh)]
                    kwargs = {key: value for key, value in kwargs.items() if not isinstance(value, DeviceMesh)}
                    init_method(self, *args, **kwargs)
            elif infra._mode == 'ray':
                from ._ray import RayHelper

                # Disambiguate the same class created twice in one device group; the caller line
                # is resolved in new_init so it points at user code, not the wrapper.
                _cf, _, _cl = (_caller or f'{__file__}:0').rpartition(':')
                caller_file = _cf.replace(os.sep, '_').replace('.', '_')
                caller_line = _cl
                # Pass an instance_id is recommended
                instance_id = kwargs.pop('instance_id', '') + f'{caller_file}_{caller_line}'
                remote_group = kwargs.get('remote_group')
                if os.environ.get('WORKER_NAME') is None and remote_group is None:
                    logger.info(f'⚠️ Using local initialization of class: {cls}, please make sure the class '
                                'does not need remote execution.')
                # If cannot trust_remote_code, no callable and type can be used.
                check_unsafe(*args, **kwargs)

                device_mesh = _get_device_mesh_param(args, kwargs)
                if device_mesh_name:
                    if execute == 'first':
                        # Manually create a device_mesh because there is only one worker
                        device_mesh = DeviceMesh.from_sizes(dp_size=1)
                        kwargs[device_mesh_name] = device_mesh

                    if remote_group:
                        if device_mesh is None:
                            if infra._device_mesh is not None:
                                device_mesh = infra._device_mesh
                                kwargs[device_mesh_name] = device_mesh
                            else:
                                raise ValueError('Set device_mesh=DeviceMesh(...) to enable ray.')

                    if infra._device_group and remote_group:
                        # usually this happens in driver because worker does not has a valid _device_group
                        # this is used to print the device_group info, so pass the worker is ok
                        group_name = remote_group if isinstance(remote_group, str) else remote_group.name
                        device_group = next((dg for dg in infra._device_group if dg.name == group_name), None)
                        if device_group is not None:
                            device_group._device_mesh[self.__class__.__name__] = device_mesh

                if (not remote_group) or os.environ.get('CLUSTER_NAME') == remote_group:
                    # not remote_group: Ray mode with a local component; CLUSTER_NAME match: a
                    # normal worker's init. Per-process torch setup is isolated in _torch_setup.
                    from . import _torch_setup
                    _torch_setup.apply_in_worker(infra._extra_torch_kwargs)
                    if not device_mesh_name:
                        # pop the device_mesh
                        args = [arg for arg in args if not isinstance(arg, DeviceMesh)]
                        kwargs = {key: value for key, value in kwargs.items() if not isinstance(value, DeviceMesh)}
                    kwargs.pop('remote_group', None)  # component does not need this
                    self._max_concurrency = concurrency
                    init_method(self, *args, **kwargs)
                else:
                    if hasattr(cls, '__iter__'):
                        # Only the driver pair ever sits on the class, which every live handle shares:
                        # swapping it while workers start breaks other handles mid-iteration. On a
                        # replica the same wrapper runs the actor body, and Ray reads num_returns off it.
                        cls.__iter__, cls.__next__ = _remote_iterator(cls)[2:]

                    # Create remote workers
                    # Remove potential duplicate keys from kwargs before passing
                    kwargs_for_workers = kwargs.copy()
                    kwargs_for_workers.pop('instance_id', None)
                    kwargs_for_workers.pop('remote_group', None)
                    # create_workers takes extra_torch_kwargs explicitly, so strip it from the forwarded
                    # component kwargs to avoid a duplicate-keyword collision.
                    kwargs_for_workers.pop('extra_torch_kwargs', None)

                    _actors = RayHelper.create_workers(
                        cls,
                        remote_group,
                        execute,
                        instance_id=instance_id,
                        extra_torch_kwargs=infra._extra_torch_kwargs,
                        max_concurrency=concurrency,
                        creation_timeout=self._creation_timeout,
                        *args,
                        **kwargs_for_workers)
                    self._actors = _actors
                    self._actor_owner = _owner_identity()
                    self._max_concurrency = concurrency
                    if pool_class:
                        _register_pool(self, cls, remote_group, execute, instance_id, args, kwargs_for_workers,
                                       infra._extra_torch_kwargs, device_mesh_name)
                    for arg in (list(args) + list(kwargs.values())):
                        # keeps the device_mesh in the handler
                        if isinstance(arg, DeviceMesh):
                            self.device_mesh = arg
                            break

                self.remote_group = remote_group
                self._instance_id = instance_id
            else:
                raise ValueError(f'Unsupported mode: {infra._mode}')

        def perf_on(self, *, profiler_spec=None):
            from twinkle.perf import Perf
            self._profiler = Perf.enable_process(profiler_spec=profiler_spec)

        def perf_step(self):
            from twinkle.perf import Perf
            Perf.step_process(getattr(self, '_profiler', None))

        def perf_dump(self):
            from twinkle.perf import Perf
            return Perf.dump_process(getattr(self, '_profiler', None))

        def perf_off(self):
            from twinkle.perf import Perf
            Perf.disable_process(getattr(self, '_profiler', None))
            self._profiler = None

        def _owned_workers(self):
            owner = _owner_identity()
            actors = list(self.__dict__.get('_actors', ())) if self.__dict__.get('_actor_owner') == owner else []
            if self.__dict__.get('_pool_actor_owner') == owner:
                actors.extend(actor for actor in self.__dict__.get('_owned_pool_actors', ()) if actor not in actors)
            return actors

        def _release_workers(self):
            from ._ray import RayHelper
            actors = _owned_workers(self)
            try:
                RayHelper.release_workers(actors)
            finally:
                for field, owner_field in (('_actors', '_actor_owner'), ('_owned_pool_actors', '_pool_actor_owner')):
                    if self.__dict__.get(owner_field) == _owner_identity():
                        self.__dict__[field][:] = [
                            actor for actor in self.__dict__[field] if actor in RayHelper._created_actors
                        ]

        def owned_lifecycle(method):

            def close(self, *args, **kwargs):
                """Run component teardown and release only replicas owned by this process."""
                if '_actors' not in self.__dict__:
                    return method(self, *args, **kwargs) if method is not None else None
                actors = _owned_workers(self)
                if not actors:
                    _release_workers(self)
                    return
                try:
                    if method is not None:
                        import copy
                        handle = copy.copy(self)
                        handle._actors = actors
                        handle._pool_key = None
                        result = method(handle, *args, **kwargs)
                        from ._ray.ray_helper import LazyCollect
                        if isinstance(result, (Future, LazyCollect)):
                            return result.result()
                        return result
                finally:
                    primary_error = sys.exc_info()[0]
                    try:
                        _release_workers(self)
                    except BaseException:
                        if primary_error is None:
                            raise
                        logger.exception('Worker cleanup failed while preserving the component teardown error.')

            close._twinkle_owned_close = True
            close._component_close = method
            return close

        if not hasattr(cls, 'perf_on'):
            cls.perf_on = remote_function(dispatch='all', execute=execute, collect='none', lazy_collect=False)(perf_on)
        if not hasattr(cls, 'perf_step'):
            cls.perf_step = remote_function(dispatch='all', execute=execute, collect='none')(perf_step)
        if not hasattr(cls, 'perf_dump'):
            cls.perf_dump = remote_function(
                dispatch='all', execute=execute, collect='none', lazy_collect=False)(
                    perf_dump)
        if not hasattr(cls, 'perf_off'):
            cls.perf_off = remote_function(
                dispatch='all', execute=execute, collect='none', lazy_collect=False)(
                    perf_off)
        for name, method in lifecycle_methods.items():
            if method is None and name != 'close':
                continue
            if method is not None and not hasattr(method, '_dispatch'):
                method = remote_function(dispatch='all', execute=execute, collect='none', lazy_collect=False)(method)
            setattr(cls, name, owned_lifecycle(method))

        def _twinkle_ready(self):
            return None

        cls._twinkle_ready = _twinkle_ready
        cls.__init__ = new_init
        return cls

    return decorator


def _register_pool(handle, cls, group, execute, instance_id, args, kwargs, torch_kwargs, device_mesh_name):
    """List a new pool's replicas ACTIVE in the registry and keep what ``add_workers`` needs to grow it."""
    from ._ray import RayHelper
    handle._worker_factory = (cls, tuple(args), dict(kwargs), torch_kwargs, device_mesh_name)
    handle._pool_key = f'{group}-{cls.__name__}-{instance_id}-{uuid.uuid4().hex[:8]}'
    placements = list(RayHelper.group_info(group)['placements'])
    slots = list(range(len(placements)))
    if execute == 'first':
        slots = slots[:1]
    elif execute == 'peer':
        slots = slots[Platform.get_peer_index(len(slots))]
    RayHelper.pool_put(
        handle._pool_key, {
            worker_id_of(actor): {
                'actor': actor,
                'state': 'ACTIVE',
                'group': group,
                'slot': slot,
                'ranks': tuple(placements[slot].get('ranks', ()))
            }
            for actor, slot in zip(handle._actors, slots)
        })


def _install_handle_pickle(cls) -> None:
    """Make a caller-side handle picklable when it is passed to another remote component.

    Drops only the process-local bookkeeping (``_pending_lock`` and unread refs), which
    ``_track_unread`` recreates on the next non-sync call. A class that defines its own pickle
    protocol keeps it.
    """
    if '__getstate__' in cls.__dict__ or '__reduce__' in cls.__dict__:
        return

    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop('_pending_lock', None)
        state.pop('_pending_refs', None)
        state.pop('_pending_deferred', None)
        state.pop('_pending_dependencies', None)
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)

    cls.__getstate__ = __getstate__
    cls.__setstate__ = __setstate__


def _track_unread(handle, refs, lazy, *, deferred: bool = False) -> None:
    """Remember a non-sync call's references until the caller reads its handle.

    ``deferred`` marks the references of an ``offload_blocking`` call. Its body is allowed to block
    for as long as the caller keeps working (a weight receive waits on the sender), so the next call
    on the handle must not wait for it; such references are kept apart and only checked for a
    failure that already happened (see ``_raise_pending_failures``).
    """
    import ray

    refs = [ref for ref in refs if isinstance(ref, ray.ObjectRef)]
    if not refs:
        return
    if getattr(handle, '_pending_lock', None) is None:
        handle._pending_lock = threading.Lock()
        handle._pending_refs = []
        handle._pending_deferred = []
    lock, watched = handle._pending_lock, frozenset(refs)
    name = '_pending_deferred' if deferred else '_pending_refs'
    with lock:
        getattr(handle, name).extend(refs)

    def _read() -> None:
        with lock:
            tracked = getattr(handle, name)
            tracked[:] = [ref for ref in tracked if ref not in watched]

    lazy._on_read = _read


def _track_deferred_dependency(handle, refs, lazy) -> None:
    """Remember deferred-call refs as dependencies for the next call on this handle.

    The next call passes these refs (without waiting in the driver) as a hidden argument;
    Ray resolves them before running any worker body, so a failed predecessor fails every
    rank's next call without executing optimizer or collective work.
    """
    import ray

    refs = [ref for ref in refs if isinstance(ref, ray.ObjectRef)]
    if not refs:
        return
    if getattr(handle, '_pending_lock', None) is None:
        handle._pending_lock = threading.Lock()
        handle._pending_refs = []
        handle._pending_deferred = []
        handle._pending_dependencies = []
    lock, watched = handle._pending_lock, frozenset(refs)
    with lock:
        deps = getattr(handle, '_pending_dependencies', None)
        if deps is None:
            deps = handle._pending_dependencies = []
        deps.extend(refs)

    def _read() -> None:
        with lock:
            tracked = getattr(handle, '_pending_dependencies', None)
            if tracked is not None:
                tracked[:] = [ref for ref in tracked if ref not in watched]
        if previous is not None:
            previous()

    previous = getattr(lazy, '_on_read', None)
    lazy._on_read = _read


def _peek_pending_dependencies(handle):
    if getattr(handle, '_pending_lock', None) is None:
        return None
    with handle._pending_lock:
        deps = getattr(handle, '_pending_dependencies', None)
        return list(deps) if deps else None


def _await_dependencies(dependencies) -> None:
    """Wait for deferred predecessors one at a time so a failure beats a stranded peer."""
    import ray

    pending = list(dependencies)
    while pending:
        ready, pending = ray.wait(pending, num_returns=1, fetch_local=False)
        ray.get(ready)


def _clear_pending_dependencies(handle, refs) -> None:
    if getattr(handle, '_pending_lock', None) is None:
        return
    watched = frozenset(refs)
    with handle._pending_lock:
        deps = getattr(handle, '_pending_dependencies', None)
        if deps is not None:
            deps[:] = [ref for ref in deps if ref not in watched]


def _settle_ready_dependencies(handle) -> None:
    """Drop already-finished deferred dependencies; surface failures at the next call."""
    import ray

    lock = getattr(handle, '_pending_lock', None)
    if lock is None:
        return
    with lock:
        deps = getattr(handle, '_pending_dependencies', None)
        snapshot = list(deps) if deps else []
    if not snapshot:
        return
    ready, _ = ray.wait(snapshot, num_returns=len(snapshot), timeout=0, fetch_local=False)
    if not ready:
        return
    try:
        ray.get(ready)
    except BaseException:
        # A failed rank can strand its collective peers forever; dropping only the ready refs
        # would hand those stranded refs to the next call's worker wait and poison the handle.
        _clear_pending_dependencies(handle, snapshot)
        raise
    _clear_pending_dependencies(handle, ready)


def _raise_pending_failures(handle) -> None:
    """Raise the failure of an earlier non-sync call whose result nobody read.

    Before the next call on the same handle, unread references are settled here so a worker's
    exception surfaces at the caller. The wait must BLOCK, not poll with ``timeout=0`` (the
    failure may happen after the poll), and references are settled ONE AT A TIME: a rank that
    raised inside a collective strands its peers, so waiting for all at once blocks forever.
    ``offload_blocking`` references are never waited for -- only ones already finished are
    collected, so a failed receive still raises while a running one stays for the next call.
    """
    import ray

    _settle_ready_dependencies(handle)
    if not getattr(handle, '_pending_refs', None) and not getattr(handle, '_pending_deferred', None):
        return
    # Take the list under the lock and wait outside it: the wait is unbounded and other readers
    # must not queue behind it; what they appended meanwhile is written back afterwards.
    with handle._pending_lock:
        pending, handle._pending_refs = handle._pending_refs, []
    try:
        while pending:
            ready, pending = ray.wait(pending, num_returns=1, timeout=None, fetch_local=False)
            ray.get(ready)
    except BaseException:
        # The remaining references belong to ranks stranded by this failure (a collective whose
        # peer raised never completes); keeping them would block every later call on the handle.
        pending = []
        raise
    finally:
        with handle._pending_lock:
            handle._pending_refs[:0] = pending
    deferred = list(getattr(handle, '_pending_deferred', None) or [])
    if not deferred:
        return
    ready, running = ray.wait(deferred, num_returns=len(deferred), timeout=0, fetch_local=False)
    try:
        if ready:
            ray.get(ready)
    finally:
        # Every ready reference leaves the ledger, whether it was collected or one raised:
        # a failed one has been reported and must not raise again at every later call.
        if ready:
            with handle._pending_lock:
                handle._pending_deferred[:] = [ref for ref in handle._pending_deferred if ref in running]


def _stash_value(value: Any) -> Any:
    """Lift ``value`` to an ObjectRef inside a remote worker; pass it through in the driver.

    A value that already is a reference (a payload this worker only forwards) stays as it is.
    """
    if not os.environ.get('WORKER_NAME'):
        return value
    import ray

    if isinstance(value, ray.ObjectRef):
        return value
    return ray.put(value)


def _stash_channel(value: Any) -> Any:
    """One declared channel of a stashed return value, lifted at its birthplace in the worker.

    A list channel is stashed element-wise so per-sample hand-off (``process[index]``) works
    without dragging the payloads along; anything else is stashed whole.
    """
    if isinstance(value, list):
        return [_stash_value(item) for item in value]
    return _stash_value(value)


def _stash_channels(result: Any, channels: Union[bool, Sequence[Union[int, str]]]) -> Any:
    """Lift a remote return value's declared ``stash`` channels to ObjectRefs, in the worker.

    The caller's collect materialises the light half while the stashed channels ride through as
    references the next remote call dereferences at its worker. ``True`` lifts the whole return
    value as one channel (a bare list element-wise, an existing ref untouched). A tuple channel
    is addressed by position and must exist; a dict channel is a key that may be absent and is
    skipped when it is.
    """
    if channels is True:
        return _stash_channel(result)
    if isinstance(channels, bool):
        raise TypeError(f'stash {channels!r} is not a usable channel declaration')
    if isinstance(result, tuple):
        lifted = list(result)
        for channel in channels:
            if isinstance(channel, bool) or not isinstance(channel, int):
                # bool is an int subclass: True must never address tuple position 1.
                raise TypeError(f'stash channel {channel!r} does not address a tuple return value')
            lifted[channel] = _stash_channel(lifted[channel])
        return tuple(lifted)
    if isinstance(result, dict):
        for channel in channels:
            if channel not in result:
                continue
            result[channel] = _stash_channel(result[channel])
        return result
    raise TypeError(f'stash requires a tuple or dict return value, got {type(result).__name__}')


def _record_return_probe(func_name: str, call_id=None) -> None:
    """Append one record when a worker method finishes its whole return path, stash included.

    Recording here separates an actor that never finished returning from a finished return
    whose future the caller never saw resolve.
    """
    import os
    root = os.environ.get('TWINKLE_DISPATCH_PROBE')
    if not root:
        return
    import json
    import time
    os.makedirs(root, exist_ok=True)
    path = os.path.join(root, f'dispatch.{os.getpid()}.jsonl')
    with open(path, 'a', encoding='utf-8') as handle:
        handle.write(
            json.dumps({
                't': time.monotonic(),
                'event': 'worker_returned',
                'func': func_name,
                'call_id': call_id or uuid.uuid4().hex,
                'instance': os.environ.get('WORKER_NAME')
            }) + '\n')


def remote_function(dispatch: Union[Literal['slice', 'all', 'slice_dp'], Callable] = 'slice',
                    execute: Literal['first', 'peer', 'all'] = 'all',
                    collect: Union[Literal['none', 'flatten', 'mean', 'first', 'last_pp_first', 'tensor_dict',
                                           'dp_flatten'], Callable] = 'none',
                    sync: bool = False,
                    lazy_collect: Optional[bool] = None,
                    timeout: Optional[float] = None,
                    enable_continous_work: bool = False,
                    sticky_key: Optional[Union[str, Callable]] = None,
                    stash: Optional[Union[bool, Sequence[Union[int, str]]]] = None,
                    offload_blocking: bool = False,
                    defer_unread: Union[bool, Callable[..., bool]] = False):
    """Patch each method called from remote(which class should be decorated with `remote_class`) with this decorator.

    Args:
        dispatch: How to dispatch the arguments.
            'slice': load balance
            'all': all processes do the same thing
            'slice_dp': Slice the input by data ranks in device_mesh
            Callable: A callable that handles the dispatching
        execute: How to execute
            'first': Only first worker
            'peer': Only peer workers
            'all': All processes
        collect: How to collect the results.
            'none': Return as-is
            'flatten': Return a flattened list
            'mean': Return the mean value of all processes
            'first': Return the first worker's result but executed in each process, usually
                works for scenarios of all-gather (e.g., get length).
            'tensor_dict': Merge per-worker output dicts (model forward outputs).
            'dp_flatten': Deduplicate per-worker lists by data rank, then flatten.
            Callable: A callable that handles the collection
        sync: If True, use synchronous execution (execute_all_sync) instead of async: the caller
            waits for every rank AND the return values materialise in the calling process. Reserve
            it for one-off calls whose result the caller reads right away (save / resume /
            add_adapter). Do not use it to order the ranks (actors run calls in submission order)
            and not on the training path: a large return would land in the driver.
        lazy_collect: Do lazy collect, this boolean value decides whether this function needs lazy collect. If setting to None, it will follow the global setting.
        timeout: Timeout in seconds for ray.get() when collecting results. The decorator's
            explicitly declared value takes priority; the instance attribute ``_ray_get_timeout``
            is the fallback for methods that declare none (``timeout if timeout is not None
            else instance``).
        enable_continous_work: Route each request to one replica instead of slicing the batch over
            all of them: a list argument is split request by request onto the least loaded replicas
            (results come back in the caller's order), a call without a list is one request. A
            draining or dead replica has the request resubmitted elsewhere. Without
            ``lazy_collect=True`` the call returns the results; with it, a
            ``concurrent.futures.Future`` -- in local mode too, on the instance's thread pool
            (sized by ``max_concurrency``). Requires the class to be declared with
            ``max_concurrency`` above 1. Resubmission is at-least-once: the method must tolerate
            being called twice on the same request.
        sticky_key: Pin calls sharing a key to one replica (session affinity): a ``param.field.path``
            string read off the bound arguments, or a callable taking ``(args, kwargs)``. The binding
            lives in the caller's process (LRU, idle expiry); a vanished replica is rebound.
        stash: Return-value channels that stay references through the caller's collect -- the
            standard mechanism for a mixed (light + heavy) multi-part return whose light half the
            caller must read. Tuple channels are addressed by position (must exist), dict channels
            by key (skipped when absent); a list channel is lifted element-wise, anything else
            whole. ``True`` lifts the whole return value as one such channel -- the declaration
            for a bare-list payload (e.g. a trajectory batch) that must ride element-wise. ``False``
            and ``None`` stash nothing. The caller's collect then materialises only the rest of the
            container, and the next remote call dereferences the stashed references at its worker.
            Local mode has no remote path, so the natural value passes through untouched. Declared
            on ``__iter__``, it applies to every batch ``__next__`` yields.
        offload_blocking: Run the worker body in the instance's thread pool instead of the actor's
            event loop, for a sync method that blocks for a long time (a weight receive waiting on
            a transport). A blocking body on the default concurrency-group loop makes every other
            call in the group queue behind it. The caller routes to the method's awaitable
            companion (``_WORKER_ASYNC_PREFIX``), which offloads the body to ``_worker_executor``
            and awaits it. Only the ray remote path is rerouted: local mode calls the plain sync
            method unchanged.
        defer_unread: Return without waiting for this call's result and do not poll it before the
            next call. Instead the next call carries these refs as hidden dependencies resolved by
            Ray before any worker body runs, so a failed predecessor still blocks every rank's next
            step without a driver-side round trip. A callable takes ``(args, kwargs)`` and selects
            the behavior per call.
    """ # noqa
    if sticky_key is not None and not enable_continous_work:
        raise ValueError('remote_function(sticky_key=...) requires enable_continous_work=True.')
    if stash is not None and stash is not False and stash is not True:
        if isinstance(stash, (int, str, bool)) or not isinstance(stash, (list, tuple)):
            raise TypeError(f'stash {stash!r} must be True/False/None or a sequence of int/str channels')
        for channel in stash:
            if isinstance(channel, bool) or not isinstance(channel, (int, str)):
                raise TypeError(f'stash channel {channel!r} must be an int position or a str key')
    continuous_lazy = enable_continous_work and lazy_collect is True

    def decorator(func: Callable[..., T1]) -> Callable[..., T1]:

        def _run_here(self, args, kwargs, dispatch_context):
            """The method body in this process: a Ray worker, or a component built without a remote group."""
            from ._ray import RayHelper
            if RayHelper.has_ref(args, kwargs):
                resolve_timeout = timeout if timeout is not None else getattr(self, '_ray_get_timeout', None)
                args, kwargs = RayHelper.do_get_and_collect(args, kwargs, timeout=resolve_timeout)
            if enable_continous_work and getattr(self, '_twinkle_draining', False):
                raise WorkerDraining(f'{func.__name__}: this replica is leaving its pool.')
            try:
                result = func(self, *args, **kwargs)
            except Exception as exc:
                if enable_continous_work and getattr(self, '_twinkle_draining', False):
                    raise WorkerDraining(f'{func.__name__}: this replica left its pool mid-request.') from exc
                raise
            if enable_continous_work and getattr(self, '_twinkle_draining', False):
                raise WorkerDraining(f'{func.__name__}: this replica left its pool mid-request.')
            if isinstance(result, Future):
                # A worker method may hand back a plain Future (an engine-side async submission);
                # waiting here makes the caller's reference come ready only when the work finishes.
                result = result.result()
            if stash is not None and stash is not False and func.__name__ != '__iter__':
                # Partial collect: lift the declared heavy channels to refs at the birthplace.
                # __iter__ is exempt: its stash applies per yielded value in the __next__ wrapper.
                result = _stash_channels(result, stash)
            _record_return_probe(func.__name__, dispatch_context)
            return result

        def _call_replicas(self, args, kwargs):
            """Caller side of a ray handle: pick replicas, send, and collect (or hand back the handle)."""
            from ._ray.ray_helper import LazyCollect, RayHelper
            infra = _infra()
            _rgt = timeout if timeout is not None else getattr(self, '_ray_get_timeout', None)
            # A rollout must not wait forever when a sampler actor dies without settling its ref.
            if enable_continous_work and _rgt is None and not offload_blocking:
                _rgt = float(os.environ.get('TWINKLE_CONTINUOUS_CALL_TIMEOUT_S', 3600))
            pool = getattr(type(self), '_twinkle_pool', False)
            if enable_continous_work:
                assert not sync, (f'{func.__name__}: enable_continous_work cannot be used with sync=True, '
                                  'which exists for collectives that must run in lock step.')
                call = _ContinuousCall(
                    _pool_view(self), func.__name__, args, kwargs, _cw_batch_len(args, kwargs),
                    _resolve_sticky_key(sticky_key, func, args, kwargs))
                future = call.start()
                if lazy_collect is True:
                    return future
                try:
                    return future.result(timeout=_rgt)
                except TimeoutError as exc:
                    # Only a real wait expiry is a timeout of this call: a callee-raised
                    # TimeoutError re-raises untouched; GetTimeoutError subclasses TimeoutError.
                    if future.done():
                        raise
                    import ray
                    raise ray.exceptions.GetTimeoutError(f'{func.__name__}: no result within {_rgt}s') from exc

            execute_method = RayHelper.execute_all_async if not sync else functools.partial(
                RayHelper.execute_all_sync, timeout=_rgt)
            workers = _pool_view(self).actors() if pool else list(self._actors)
            workers = _get_workers(workers, execute)
            if not workers:
                return []
            # A rank that failed in an earlier call nobody collected raises here, before more work
            # is submitted on top of it.
            _raise_pending_failures(self)
            # Replicas of a pool are independent engines: a data-parallel slice is a plain slice.
            _dispatch = 'slice' if pool and dispatch == 'slice_dp' else dispatch
            _mesh = None if pool else getattr(self, 'device_mesh', None)
            call_id = uuid.uuid4().hex
            pending_dependencies = _peek_pending_dependencies(self)
            _workers_and_args = []
            for worker, shard_args, shard_kwargs in _dispatch_args(workers, _dispatch, execute, _mesh, args, kwargs):
                call_kwargs = dict(shard_kwargs, _dispatch_context=call_id)
                if pending_dependencies:
                    call_kwargs['_twinkle_dependency'] = list(pending_dependencies)
                _workers_and_args.append((worker, shard_args, call_kwargs))
            # offload_blocking: call the awaitable companion so the blocking body runs in a
            # worker thread instead of monopolizing the actor's default event loop.
            _method_name = (_WORKER_ASYNC_PREFIX + func.__name__) if offload_blocking else func.__name__
            result = execute_method(_method_name, _workers_and_args)
            # This is a result future, call it to get the actual result
            result_func = LazyCollect(result, collect, _collect_func, _mesh, timeout=_rgt)
            if func.__name__ == '__iter__':
                # __iter__ stores the iterator on the replica and __next__ reads it back there;
                # waiting here ensures the first __next__ cannot arrive before the iterator exists.
                import ray
                for _res in result:
                    ray.get(_res, timeout=_rgt)
                return self

            if func.__name__ == '__len__':
                # Get the first result and ignore the `lazy_collect`
                import ray
                return ray.get(result[0], timeout=_rgt)

            if func.__name__ == '__next__':
                import ray
                for _res in result:
                    # raise when any worker raises StopIteration
                    stop = ray.get(_res[1], timeout=_rgt)
                    if stop:
                        raise StopIteration()
                result_func._futures = [_res[0] for _res in result]

            _local_lazy_collect = infra._lazy_collect if lazy_collect is None else lazy_collect
            if _local_lazy_collect:
                if not sync:
                    defer_this = defer_unread(*args, **kwargs) if callable(defer_unread) else defer_unread
                    if defer_this:
                        _track_deferred_dependency(self, result, result_func)
                    else:
                        _track_unread(self, result, result_func, deferred=offload_blocking)
                    if pending_dependencies:
                        previous = getattr(result_func, '_on_read', None)

                        def _clear_read(previous=previous, deps=pending_dependencies):
                            _clear_pending_dependencies(self, deps)
                            if previous is not None:
                                previous()

                        result_func._on_read = _clear_read
                elif pending_dependencies:
                    _clear_pending_dependencies(self, pending_dependencies)
                return result_func
            try:
                return result_func()
            finally:
                if pending_dependencies:
                    _clear_pending_dependencies(self, pending_dependencies)

        @functools.wraps(func)
        def _call_impl(self, *args, **kwargs) -> T1:
            infra = _infra()
            _ctx = f'{type(self).__name__}.{func.__name__}'
            # Only capture caller on driver side; worker frames are Ray internals
            _caller = _capture_caller() if hasattr(self, '_actors') else None
            if _caller:
                _ctx = f'{_ctx} <- {_caller}'
            try:
                dispatch_context = kwargs.pop('_dispatch_context', None)
                # Resolved before the worker body runs; popping avoids leaking it to the method.
                dependencies = kwargs.pop('_twinkle_dependency', None)
                if dependencies:
                    _await_dependencies(dependencies)
                if infra._mode == 'local':
                    # The same entry the ray path runs: Future resolution, the drain check and
                    # stash apply here too (stash is a no-op outside a worker).
                    if continuous_lazy:
                        return _local_executor(self).submit(_run_here, self, args, kwargs, None)
                    return _run_here(self, args, kwargs, None)
                elif infra._mode == 'ray':
                    check_unsafe(*args, **kwargs)
                    if hasattr(self, '_actors'):
                        return _call_replicas(self, args, kwargs)
                    if continuous_lazy:
                        # A component built in this process (no remote group) keeps the Future contract.
                        return _local_executor(self).submit(_run_here, self, args, kwargs, dispatch_context)
                    return _run_here(self, args, kwargs, dispatch_context)
                else:
                    raise NotImplementedError(f'Unsupported mode {infra._mode}')
            except StopIteration:
                raise
            except Exception as _e:
                _tag_exc(_e, _caller)
                notify_exception(infra._notifier, _ctx, _e, infra._name)
                raise

        @functools.wraps(func)
        def wrapper(self, *args, **kwargs) -> T1:
            if hasattr(self, '_actors'):
                from twinkle.perf import default_recorder
                with default_recorder.span(func.__qualname__):
                    return _call_impl(self, *args, **kwargs)
            return _call_impl(self, *args, **kwargs)

        # Ray validates against inspect.unwrap(method)'s signature: end the __wrapped__ chain on a
        # pinned copy of the body declaring _dispatch_context (metadata only; popped before the body).
        _body = inspect.unwrap(func)
        _params = list(inspect.signature(_body).parameters.values())
        _hidden = [
            name for name in ('_dispatch_context', '_twinkle_dependency') if not any(_p.name == name for _p in _params)
        ]
        if _hidden:
            _at = next((_i for _i, _p in enumerate(_params) if _p.kind is inspect.Parameter.VAR_KEYWORD), len(_params))
            for offset, name in enumerate(_hidden):
                _params.insert(_at + offset, inspect.Parameter(name, inspect.Parameter.KEYWORD_ONLY, default=None))
            _link = wrapper
            while getattr(_link, '__wrapped__', None) is not _body:
                _link = _link.__wrapped__
            _link.__wrapped__ = _pinned_copy(_body, _params)

        # ``self`` must be declared: Ray's extract_signature drops the first parameter, so a pin
        # without it loses ``args`` and refuses every positional argument.
        wrapper.__signature__ = inspect.Signature(parameters=[
            inspect.Parameter('self', inspect.Parameter.POSITIONAL_OR_KEYWORD),
            inspect.Parameter('args', inspect.Parameter.VAR_POSITIONAL),
            inspect.Parameter('kwargs', inspect.Parameter.VAR_KEYWORD),
        ])

        def _worker_entry(self, *args, **kwargs):
            # What the awaitable companion runs on the replica: always the body, never a Future.
            dispatch_context = kwargs.pop('_dispatch_context', None)
            dependencies = kwargs.pop('_twinkle_dependency', None)
            if dependencies:
                _await_dependencies(dependencies)
            try:
                return _run_here(self, args, kwargs, dispatch_context)
            except WorkerDraining:
                raise
            except Exception as _e:
                infra = _infra()
                notify_exception(infra._notifier, f'{type(self).__name__}.{func.__name__}', _e, infra._name)
                raise

        wrapper._execute = execute
        wrapper._collect = collect
        wrapper._dispatch = dispatch
        wrapper._lazy_collect = lazy_collect
        wrapper._sync = sync
        wrapper._enable_continous_work = enable_continous_work
        wrapper._sticky_key = sticky_key
        wrapper._stash = stash
        wrapper._defer_unread = defer_unread
        if enable_continous_work or offload_blocking:
            # Attached to the class by remote_class under _WORKER_ASYNC_PREFIX; continuous_work
            # and offload_blocking route calls to it so the body runs off the actor's event loop.
            wrapper._worker_async_companion = _make_worker_async_companion(func, _worker_entry)
        return wrapper

    return decorator
