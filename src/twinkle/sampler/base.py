# Copyright (c) ModelScope Contributors. All rights reserved.
import asyncio
import queue
import threading
from abc import ABC, abstractmethod
from concurrent.futures import Future
from contextlib import contextmanager
from peft import PeftConfig
from typing import Any, List, Optional, Type, Union

import twinkle
from twinkle import get_logger, remote_function
from twinkle.data_format import (InputFeature, PoolingParams, PoolingResponse, SampleResponse, SamplingParams,
                                 Trajectory, is_encoded)
from twinkle.patch import Patch
from twinkle.sampler import generation
from twinkle.template import Template
from twinkle.template.utils import construct_template

logger = get_logger()


class _GenerationGate:
    """Fallback pause for engines with no native one: ``pause`` blocks new ``sample`` calls and waits
    for running ones; the gate stays closed until ``resume``."""

    def __init__(self):
        self._cond = threading.Condition()
        self._readers = 0
        self._paused = False

    @contextmanager
    def read(self):
        with self._cond:
            while self._paused:
                self._cond.wait()
            self._readers += 1
        try:
            yield
        finally:
            with self._cond:
                self._readers -= 1
                self._cond.notify_all()

    def pause(self):
        with self._cond:
            self._paused = True
            while self._readers:
                self._cond.wait()

    def resume(self):
        with self._cond:
            self._paused = False
            self._cond.notify_all()


class Sampler(ABC):
    # Teardown entries: ``close`` composes the subclass ``shutdown`` and releases owned replicas;
    # drivers call ``shutdown`` directly at the end of an infer or eval run.
    _lifecycle = ('close', 'shutdown')

    def __init__(self):
        self.engine = None
        self.template = None

    @remote_function(dispatch='all', collect='none', lazy_collect=False)
    def close(self) -> None:
        """Shut down this sampler's engine before its owned replicas are released."""
        shutdown = getattr(self, 'shutdown', None)
        if shutdown is not None:
            shutdown()

    def _init_template(self,
                       template: Optional[Union[Template, Type[Template], str]],
                       template_kwargs: Optional[dict] = None) -> None:
        """Build the constructor's ``template`` (a template instance, class or registered name)."""
        if template is not None:
            self.template = self._build_template(template, **(template_kwargs or {}))

    def _build_template(self, template_cls, **kwargs) -> Template:
        return construct_template(template_cls, _default_model_id=getattr(self, 'model_id', None), **kwargs)

    @abstractmethod
    def sample(
        self,
        inputs: Union[Trajectory, List[Trajectory]],
        sampling_params: Optional[SamplingParams] = None,
        adapter_name: str = '',
        *,
        num_samples: int = 1,
    ) -> List[SampleResponse]:
        """Sample responses for given inputs.

        Args:
            inputs: Complete trajectory dict(s), encoded with 'input_ids' or awaiting
                encoding with 'messages'. Normal sampling requires a template. Encoded
                multimodal inputs retain 'engine_input_ids' and original media.
            sampling_params: Sampling parameters.
            adapter_name: Optional LoRA adapter name.
            num_samples: Number of completions to generate per input prompt.

        Returns:
            SampleResponse containing sampled sequences.
            Total sequences = len(inputs) * num_samples.
        """
        pass

    def encode(
        self,
        inputs: Union[Trajectory, List[Trajectory]],
        pooling_params: Optional[PoolingParams] = None,
        adapter_name: str = '',
    ) -> List[PoolingResponse]:
        """Run a pooling (non-generative) forward and return the pooled output per input.

        Only samplers with a pooling-capable backend (vLLM, SGLang) override this; the default raises.

        Args:
            inputs: Either InputFeature(s) or Trajectory(s), as for :meth:`sample`.
            pooling_params: Which head to run and how to post-process it. Defaults to a plain embedding.
            adapter_name: Optional LoRA adapter name.

        Returns:
            One PoolingResponse per input, in input order.
        """
        raise NotImplementedError(f'{type(self).__name__} does not support pooling/encode; use a vLLM or '
                                  'SGLang sampler, or a HF forward via build_model(task=...).')

    @abstractmethod
    def apply_patch(self, patch_cls: Union[Patch, Type[Patch], str], **kwargs) -> None:
        ...

    @staticmethod
    def _not_encoded(inputs: Any) -> bool:
        """Check whether a trajectory dict still needs encoding."""
        assert isinstance(inputs, dict), f'Expected dict, got {type(inputs)}'
        return not is_encoded(inputs)

    def _is_trajectory(self, inputs: Any) -> bool:
        """Check whether the first input dict in a batch still needs encoding."""
        if isinstance(inputs, list):
            if not inputs:
                return False
            inputs = inputs[0]
        if isinstance(inputs, dict):
            return self._not_encoded(inputs)
        return False

    def _normalize_inputs(self, inputs) -> List:
        if isinstance(inputs, dict):
            return [inputs]
        return list(inputs)

    def encode_trajectory(self,
                          trajectory: Trajectory,
                          adapter_name: str = '',
                          add_generation_prompt: bool = True) -> InputFeature:
        if self.template is None:
            raise ValueError(f"Template not set for adapter '{adapter_name}'. Pass template= to the sampler.")
        return generation.encode_trajectory(self.template, trajectory, add_generation_prompt)

    def decode_response(self, token_ids: List[int], adapter_name: str = '') -> str:
        """Decode token ids to text."""
        template = self.template
        if template is None:
            raise ValueError(f"Template not set for adapter '{adapter_name}'. Pass template= to the sampler.")
        return template.decode(token_ids)

    @remote_function(dispatch='all', collect='first', lazy_collect=False)
    def set_template(self, template_cls: Union[Template, Type[Template], str], **kwargs):
        """Replace the template on every replica (server deployments pin it per request stream)."""
        self.template = self._build_template(template_cls, **kwargs)

    @remote_function(dispatch='all', collect='first', lazy_collect=False)
    def add_adapter_to_sampler(self, adapter_name: str, config: PeftConfig) -> None:
        raise NotImplementedError

    # Async submission (server)
    def _submit_in_loop(self, coro) -> Future:
        """Schedule the coroutine on the engine's background event loop, returning a Future waitable
        from this thread."""
        return asyncio.run_coroutine_threadsafe(coro, self._async_loop)

    def _start_async_loop(self) -> None:
        """Own a private event loop on a daemon thread so blocking calls work even inside an existing
        loop (Ray workers run uvloop, which forbids asyncio.run); only engine samplers call this."""
        self._async_loop = asyncio.new_event_loop()
        self._async_thread = threading.Thread(
            target=self._run_event_loop, daemon=True, name=f'{type(self).__name__}-EventLoop')
        self._async_thread.start()

    def _run_event_loop(self) -> None:
        asyncio.set_event_loop(self._async_loop)
        self._async_loop.run_forever()

    def _run_in_loop(self, coro):
        """Run a coroutine on the background loop and block until it returns."""
        return asyncio.run_coroutine_threadsafe(coro, self._async_loop).result()

    def _iter_in_loop(self, async_gen):
        """Drain an async generator on the background loop into a plain iterator.

        Ending or closing the iteration waits for the loop-side task to fully exit (weight-sync paths
        release weights right after a stream ends); an early close cancels the drain so the generator's
        ``finally`` cleanup runs and completes before the close returns.
        """
        q = queue.Queue()
        sentinel = object()
        started = queue.Queue()

        async def _drain():
            started.put(asyncio.current_task())
            try:
                async for item in async_gen:
                    q.put(item)
            except Exception as exc:
                q.put(exc)
            finally:
                try:
                    await async_gen.aclose()
                finally:
                    q.put(sentinel)

        asyncio.run_coroutine_threadsafe(_drain(), self._async_loop)
        try:
            while True:
                item = q.get()
                if item is sentinel:
                    break
                if isinstance(item, Exception):
                    raise item
                yield item
        finally:
            # The loop runs for the sampler's lifetime, so the drain always starts and hands over its task.
            task = started.get()
            if not task.done():
                self._async_loop.call_soon_threadsafe(task.cancel)

            async def _join():
                try:
                    await task
                except asyncio.CancelledError:
                    pass  # the early close above: the drain exited through the cancellation it asked for

            asyncio.run_coroutine_threadsafe(_join(), self._async_loop).result()

    @staticmethod
    async def _gather_generation_tasks(coroutines):
        """After one input fails or is cancelled, wait for the whole batch's generation coroutines to end before
        releasing the submission.
        """
        tasks = []
        try:
            for coroutine in coroutines:
                tasks.append(asyncio.create_task(coroutine))
            # A cancelled parent task does not re-cancel child tasks that are already running cleanup.
            return await asyncio.shield(asyncio.gather(*tasks))
        except BaseException:
            for task in tasks:
                if not task.done() and not task.cancelling():
                    task.cancel()
            cleanup = asyncio.gather(*tasks, return_exceptions=True)
            while not cleanup.done():
                try:
                    await asyncio.shield(cleanup)
                except asyncio.CancelledError:
                    continue
            cleanup.result()
            raise

    @remote_function(enable_continous_work=True, lazy_collect=True)
    def submit(
        self,
        trajectory: Trajectory,
        sampling_params: Optional[Union[SamplingParams, dict]] = None,
        adapter_name: str = '',
        adapter_path: Optional[str] = None,
        *,
        use_base_model: bool = False,
        token_only: bool = False,
    ) -> List[SampleResponse]:
        """Generate one trajectory; the caller gets a Future of the single-element response list.

        Routed to the least loaded replica; the replica's thread waits while the actor keeps serving.
        """
        if not hasattr(self, '_generate_inputs'):
            raise NotImplementedError(f'{type(self).__name__} does not support async submission: it has no '
                                      '_generate_inputs engine coroutine; use the vLLM/SGLang samplers.')
        with self._gate().read():
            return self._submit_in_loop(
                self._generate_inputs([trajectory],
                                      sampling_params,
                                      adapter_name,
                                      adapter_path,
                                      use_base_model=use_base_model,
                                      token_only=token_only)).result()

    # Pause / resume around a weight sync
    def _gate(self) -> _GenerationGate:
        gate = self.__dict__.get('_generation_gate')
        if gate is None:
            gate = self.__dict__.setdefault('_generation_gate', _GenerationGate())
        return gate

    def _pause_engine(self) -> bool:
        """Engine-native pause, keeping in-flight requests (or waiting for them). False if unsupported."""
        return False

    def _resume_engine(self) -> None:
        pass

    @remote_function(dispatch='all', collect='none', lazy_collect=False)
    def pause_generation(self) -> None:
        """Hold generation so weights can be swapped under it; requests continue after ``resume_generation``.

        Prefers the engine's native pause, then its wait mode, then a gate blocking new ``sample`` calls.
        """
        if self._pause_engine():
            return
        self._gate().pause()
        self._gate_holds_pause = True

    @remote_function(dispatch='all', collect='none', lazy_collect=False)
    def resume_generation(self) -> None:
        """Release :meth:`pause_generation`; idempotent."""
        if self.__dict__.pop('_gate_holds_pause', False):
            self._gate().resume()
        else:
            self._resume_engine()

    # In-flight requests (abort on shutdown / replica removal)
    async def _sample_engine_request(self, request_id: str, coroutine):
        """Run one engine request registered as in-flight; on caller cancellation abort it explicitly."""
        task = asyncio.create_task(coroutine)
        ids = self.__dict__.setdefault('_inflight_request_ids', set())
        ids.add(request_id)
        try:
            return await asyncio.shield(task)
        except BaseException:

            async def cleanup():
                try:
                    await self.engine.abort_request(request_id)
                except BaseException as error:
                    logger.warning('Failed to abort engine request %s; waiting for it to end naturally: %s', request_id,
                                   error)
                await asyncio.gather(task, return_exceptions=True)

            cleanup_task = asyncio.create_task(cleanup())
            while not cleanup_task.done():
                try:
                    await asyncio.shield(cleanup_task)
                except asyncio.CancelledError:
                    continue
            cleanup_task.result()
            raise
        finally:
            ids.discard(request_id)

    async def _abort_requests(self, request_ids) -> int:
        aborted = 0
        for request_id in request_ids:
            try:
                await self.engine.abort_request(request_id)
                aborted += 1
            except Exception as error:
                logger.warning('Failed to abort in-flight request %s: %s', request_id, error)
        return aborted

    async def _abort_all_inflight(self) -> int:
        return await self._abort_requests(list(self.__dict__.get('_inflight_request_ids', ())))

    @remote_function(dispatch='all', collect='none', lazy_collect=False)
    def abort_all_inflight(self) -> dict:
        """Abort every in-flight generation on this replica (server shutdown)."""
        if not hasattr(self, '_async_loop'):
            return {'aborted': 0}
        return {'aborted': asyncio.run_coroutine_threadsafe(self._abort_all_inflight(), self._async_loop).result()}

    @remote_function(dispatch='all', collect='none', lazy_collect=False)
    def abort_requests(self, request_ids: List[str]) -> dict:
        """Abort specific in-flight requests, leaving the replica's other generations running.

        Aborting a finished or unknown id is a harmless engine no-op, so the dispatch='all' fan-out is safe.
        """
        if not hasattr(self, '_async_loop'):
            return {'aborted': 0}
        return {
            'aborted': asyncio.run_coroutine_threadsafe(self._abort_requests(request_ids), self._async_loop).result()
        }

    def _drain(self) -> None:
        """Replica removal: abort what is running so those requests are resubmitted elsewhere."""
        if hasattr(self, '_async_loop'):
            asyncio.run_coroutine_threadsafe(self._abort_all_inflight(), self._async_loop).result()

    def _pressure(self) -> float:
        """Engine load in [0, 1+]: (waiting + running) / max_num_seqs; 0 when the engine cannot tell."""
        return 0.0
