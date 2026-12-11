# Copyright (c) ModelScope Contributors. All rights reserved.
"""Blocking-backend-call boundary and per-replica admission gate; a pure callable wrapper
over an already-bound ``fn`` that never holds a backend reference."""
from __future__ import annotations

import asyncio
import contextlib
import functools
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from ray.exceptions import GetTimeoutError, RayTaskError
from torch.distributed import DistBackendError
from twinkle_server.exceptions import BackendBusyError, DistributedTrainingError
from typing import Any

from .types import checkpoint_execution

# Backend execution has the same deadline semantics for asyncio and Ray waits.
BACKEND_TIMEOUT_EXCEPTIONS = (TimeoutError, GetTimeoutError)


class BackendGate:
    """Owns the two executors, the admission lock, and the poison event.

    Constructed in the deployment's synchronous constructor; on Python 3.10+
    asyncio.Lock/Event bind to the running loop lazily, so this is safe outside a loop.
    """

    def __init__(self,
                 *,
                 enable_admission_gate: bool = False,
                 on_distributed_failure: Callable[[], None] | None = None) -> None:
        self._executor = ThreadPoolExecutor(thread_name_prefix='twinkle-backend')
        self._probe_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='twinkle-backend-probe')
        self._admission: asyncio.Lock | None = asyncio.Lock() if enable_admission_gate else None
        self._poisoned = asyncio.Event()
        self._on_distributed_failure = on_distributed_failure

    async def _acquire(self, gate: asyncio.Lock) -> None:
        if self._poisoned.is_set():
            raise BackendBusyError('This replica cannot accept model calls while its backend state is uncertain.')
        if not gate.locked():
            await gate.acquire()
        else:
            acquire_task = asyncio.create_task(gate.acquire())
            poison_task = asyncio.create_task(self._poisoned.wait())
            try:
                done, _ = await asyncio.wait((acquire_task, poison_task), return_when=asyncio.FIRST_COMPLETED)
            except asyncio.CancelledError:
                acquire_task.cancel()
                poison_task.cancel()
                await asyncio.gather(acquire_task, poison_task, return_exceptions=True)
                if acquire_task.done() and not acquire_task.cancelled() and acquire_task.result():
                    gate.release()
                raise
            if poison_task in done and self._poisoned.is_set():
                if acquire_task.done() and not acquire_task.cancelled() and acquire_task.result():
                    gate.release()
                else:
                    acquire_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await acquire_task
                raise BackendBusyError('This replica cannot accept model calls while its backend state is uncertain.')
            poison_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await poison_task
            await acquire_task
        if self._poisoned.is_set():
            gate.release()
            raise BackendBusyError('This replica cannot accept model calls while its backend state is uncertain.')

    async def call(self,
                   fn: Callable[..., Any],
                   /,
                   *args: Any,
                   admit: bool = True,
                   wait_on_cancel: bool = False,
                   fence_on_error: bool = False,
                   **kwargs: Any) -> Any:
        """Run one backend call outside the event loop.

        Model calls serialize through the admission gate; a timeout while the thread is
        still running poisons the gate so waiters fail immediately. Health probes bypass
        the gate on a reserved thread; sampler deployments disable the gate because their
        backend owns request concurrency.
        """
        loop = asyncio.get_running_loop()
        gate = self._admission if admit else None
        checkpoint = checkpoint_execution.get() if gate is not None else None
        if gate is not None:
            await self._acquire(gate)

        executor = self._executor if admit else self._probe_executor
        try:
            concurrent_future = executor.submit(functools.partial(fn, *args, **kwargs))
        except Exception:
            if gate is not None and gate.locked():
                gate.release()
            raise

        if gate is not None:

            def release_gate(completed) -> None:
                error = None if completed.cancelled() else completed.exception()
                cause = error.cause if isinstance(error, RayTaskError) else error
                distributed_failure = isinstance(cause, (DistBackendError, DistributedTrainingError))

                def release() -> None:
                    if checkpoint is not None and (distributed_failure or checkpoint.backend_unsafe or
                                                   (error is not None and
                                                    (fence_on_error or isinstance(error, GetTimeoutError)))):
                        # A failed apply can leave ranks on different weights.
                        checkpoint.backend_unsafe = True
                    if distributed_failure or (checkpoint is not None and checkpoint.backend_unsafe):
                        self._poisoned.set()
                    else:
                        self._poisoned.clear()
                    # Fence before waking another caller. The owner can then retire the
                    # replica even if all Ray actors still answer liveness probes.
                    if distributed_failure and self._on_distributed_failure is not None:
                        self._on_distributed_failure()
                    if gate.locked():
                        gate.release()

                with contextlib.suppress(RuntimeError):
                    loop.call_soon_threadsafe(release)

            concurrent_future.add_done_callback(release_gate)

        execution = asyncio.wrap_future(concurrent_future, loop=loop)
        try:
            return await (asyncio.shield(execution) if wait_on_cancel else execution)
        except GetTimeoutError:
            if checkpoint is not None:
                checkpoint.backend_unsafe = True
            raise
        except asyncio.CancelledError:
            dispatched = not concurrent_future.cancel()
            running = dispatched and concurrent_future.running()
            if checkpoint is not None:
                checkpoint.backend_unsafe |= running or (dispatched and fence_on_error)
            if gate is not None and (running or (checkpoint is not None and checkpoint.backend_unsafe)):
                self._poisoned.set()
            if wait_on_cancel:
                while not execution.done():
                    try:
                        await asyncio.shield(execution)
                    except asyncio.CancelledError:
                        continue
                    except Exception:
                        break
                if not execution.cancelled():
                    execution.exception()
            raise

    def shutdown(self) -> None:
        # Do not wait on threads that may be leaked on a timed-out backend call.
        self._executor.shutdown(wait=False, cancel_futures=True)
        self._probe_executor.shutdown(wait=False, cancel_futures=True)
