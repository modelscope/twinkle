# Copyright (c) ModelScope Contributors. All rights reserved.
import asyncio
import os
import queue
import threading
import uuid
from abc import ABC, abstractmethod
from concurrent.futures import Future
from contextlib import contextmanager
from copy import copy
from peft import PeftConfig
from typing import Any, List, Optional, Type, Union

import twinkle
from twinkle import Platform, get_logger, remote_function
from twinkle.data_format import (InputFeature, PoolingParams, PoolingResponse, SampleResponse, SamplingParams,
                                 Trajectory, copy_trajectory, is_encoded)
from twinkle.patch import Patch, apply_patch
from twinkle.perf import timed
from twinkle.sampler import generation
from twinkle.sampler.generation import attach_features
from twinkle.template import Template
from twinkle.template.contract import engine_input_ids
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

    @staticmethod
    def _default_engine_kwargs(engine_kwargs: dict[str, Any], engine_name: str, seed_key: str) -> dict[str, Any]:
        """Fill in the tensor-parallel size (one rank per visible device) and a per-rank seed the caller
        left unset, so replicas do not all sample the same continuation."""
        if 'tensor_parallel_size' not in engine_kwargs:
            visible_devices = os.environ.get(Platform.visible_device_env(), '')
            tp_size = max(1, len([device for device in visible_devices.split(',') if device.strip()]))
            logger.info(f'{engine_name} TP size: {tp_size}')
            engine_kwargs['tensor_parallel_size'] = tp_size
        if engine_kwargs.get(seed_key) is None:
            engine_kwargs[seed_key] = 42 + Platform.get_rank()
        return engine_kwargs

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


class _EngineSampler(Sampler):
    """The body shared by the engine-backed samplers (vLLM, SGLang).

    Every call encodes its inputs with the template, resolves one LoRA argument and one media argument
    per input, and runs the engine on the private event loop. A subclass names its engine's spellings:
    ``template_backend`` for the template encoder, and the hooks :meth:`_extract_media`,
    :meth:`_resolve_loras`, :meth:`_engine_sample`, :meth:`_encode_single` and :meth:`_engine_stream` for
    the keyword names its engine takes.
    """

    #: ``template.encode_prompt(backend=...)`` name the engine's prompt encoder is selected with.
    template_backend: str

    def _extract_media(self, feat: Any) -> Optional[Any]:
        """The engine's media argument for one encoded input; ``None`` without media."""
        raise NotImplementedError

    async def _resolve_loras(self, adapter_path: Optional[str], adapter_name: str, adapter_paths: Optional[List],
                             use_base_model: bool, count: int) -> list:
        """One LoRA argument per input, in the shape :meth:`_engine_sample` and :meth:`_encode_single`
        read it. Resolved on the event loop: the blocking per-adapter wrapper would re-enter
        ``_run_in_loop`` from inside the loop and deadlock."""
        raise NotImplementedError

    def _engine_sample(self, prompt_ids: List[int], sampling_params: SamplingParams, request_id: str, lora, media,
                       feat: Any):
        """``engine.sample`` for one input, as the coroutine :meth:`_sample_single` awaits."""
        raise NotImplementedError

    async def _encode_single(self, feat: Any, pooling_params: PoolingParams, lora, media) -> PoolingResponse:
        """``engine.encode`` for one input, the pooling counterpart of :meth:`_engine_sample`."""
        raise NotImplementedError

    def _engine_stream(self, feat: Any, sampling_params: SamplingParams, adapter_name: str,
                       adapter_path: Optional[str]):
        """``engine.generate_stream`` for one input, as the async generator :meth:`sample_stream` drains."""
        raise NotImplementedError

    async def _encode_batch(self, pooling_params: PoolingParams, encoded_inputs: List, loras: list):
        """A pooling forward the engine serves for the whole batch at once (sglang's decision head);
        ``None`` sends the inputs through :meth:`_encode_single` one by one."""
        return None

    async def _after_receive_weights(self, base_sync_done: bool, peft_config) -> None:
        """Engine bookkeeping after :meth:`receive_weights` installed the weights."""

    @remote_function(dispatch='all', collect='first', lazy_collect=False)
    def apply_patch(self, patch_cls: Union[Patch, Type[Patch], str], **kwargs) -> None:
        apply_patch(self, patch_cls, **kwargs)

    async def _create_engine_async(self, engine_cls, model_id, engine_kwargs):
        """Create the engine in the background loop, which then drives all of its async operations."""
        return engine_cls(model_id=model_id, **engine_kwargs)

    @staticmethod
    async def _gather_samples(samples) -> List[Any]:
        """Finish every request before exposing the batch's result or failure."""
        tasks = [asyncio.create_task(sample) for sample in samples]
        batch = asyncio.gather(*tasks)
        try:
            return await asyncio.shield(batch)
        except BaseException:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            if not batch.cancelled():
                batch.exception()
            raise

    def _normalize_sampling_params(self, sampling_params) -> SamplingParams:
        if sampling_params is None:
            return SamplingParams()
        if isinstance(sampling_params, dict):
            return SamplingParams.from_dict(sampling_params)
        return sampling_params

    async def _sample_single(self,
                             feat: dict[str, Any],
                             sampling_params: SamplingParams,
                             media,
                             lora,
                             *,
                             logprobs_only: bool = False,
                             token_only: bool = False,
                             request_id: Optional[str] = None) -> SampleResponse:
        """Sample a single input asynchronously.

        ``request_id`` is this generation's engine handle: auto-generated when not given, and registered as
        in-flight for the duration of the call so :meth:`abort_all_inflight` can interrupt it.
        """
        if request_id is None:
            request_id = uuid.uuid4().hex
        feat = copy_trajectory(feat)
        prompt_ids = list(feat['input_ids']) if token_only else engine_input_ids(feat)
        response = await self._sample_engine_request(
            request_id,
            self._engine_sample(prompt_ids, sampling_params, request_id, lora, media, feat),
        )

        attach_features(self.template, [response], {0: feat}, logprobs_only=logprobs_only, token_only=token_only)
        return response

    @remote_function(enable_continous_work=True, sticky_key='session_id')
    @timed
    def sample(
        self,
        inputs: Union[Trajectory, List[Trajectory]],
        sampling_params: Optional[Union[SamplingParams, dict[str, Any]]] = None,
        adapter_name: str = '',
        adapter_path: Optional[str] = None,
        *,
        return_encoded: bool = False,
        use_base_model: bool = False,
        adapter_paths: Optional[List[Optional[str]]] = None,
        token_only: bool = False,
        session_id: Optional[str] = None,
    ) -> List[SampleResponse]:
        """Sample responses for given inputs.

        Args:
            inputs: Complete trajectory dict(s), encoded with 'input_ids' or awaiting
                encoding with 'messages'. Normal sampling requires a template. Encoded
                inputs retain 'engine_input_ids' and original media.

            sampling_params: Sampling parameters. ``num_samples`` on these controls how many
                completions are generated per prompt.

            adapter_name: LoRA adapter name; must already be registered with the engine
                (sglang) or is the name the adapter in ``adapter_path`` is loaded under (vLLM).

            adapter_path: Optional LoRA adapter path, applied to every input in this call.

            return_encoded: Accepted for signature parity with the other samplers; the response always
                carries the encoded features.

            use_base_model: Sample from the base model, ignoring the adapter.

            adapter_paths: Per-input LoRA paths, one entry per input (``None`` entries sample from the
                base model); several adapters can be served in one batch. Mutually exclusive with
                ``adapter_path``.

            token_only: Return token IDs and logprobs without template processing
                or training features. Inputs must already contain input_ids.

            session_id: Routing key: calls sharing it go to the same replica (a multi-turn episode
                keeps its prefix cache there).

        Returns:
            One SampleResponse per input, each holding ``sampling_params.num_samples`` sequences.

        Note:
            In Ray mode with several replicas, a list of inputs is spread request by request over the
            least loaded replicas; ``adapter_paths`` is a list too, so it stays aligned with ``inputs``.
        """
        # One sampling path: blocking sample drives the async core to completion; ``submit`` schedules
        # the SAME coroutine and hands back a Future, so the two cannot drift.
        with self._gate().read():
            return self._run_in_loop(
                self._generate_inputs(
                    inputs,
                    sampling_params,
                    adapter_name,
                    adapter_path,
                    return_encoded=return_encoded,
                    use_base_model=use_base_model,
                    adapter_paths=adapter_paths,
                    token_only=token_only))

    async def _generate_inputs(
        self,
        inputs: Union[Trajectory, List[Trajectory]],
        sampling_params: Optional[Union[SamplingParams, dict[str, Any]]] = None,
        adapter_name: str = '',
        adapter_path: Optional[str] = None,
        *,
        return_encoded: bool = False,
        use_base_model: bool = False,
        adapter_paths: Optional[List[Optional[str]]] = None,
        token_only: bool = False,
    ) -> List[SampleResponse]:
        """The async generation core shared by the blocking :meth:`sample` and the non-blocking ``submit``."""
        sampling_params = self._normalize_sampling_params(sampling_params)
        raw_inputs = self._normalize_inputs(inputs)
        if not raw_inputs:
            return []
        inputs_list = [copy_trajectory(item) for item in raw_inputs]
        generation.check_adapter_arguments(adapter_paths, adapter_path, len(inputs_list))

        # Check if inputs are Trajectory (not encoded) - aligned with Model.forward logic
        is_trajectory = 'input_ids' not in inputs_list[0]
        if token_only and is_trajectory:
            raise ValueError('Token-only sampling requires encoded input_ids.')
        logprobs_only = False
        if sampling_params.max_tokens == 0:
            # The engines have no zero-token request, so ask for one token and drop it.
            sampling_params = copy(sampling_params)
            sampling_params.max_tokens = 1
            logprobs_only = True

        if is_trajectory:
            if self.template is None:
                raise ValueError('Pass template= to the sampler to input an unencoded Trajectory')
            encoded_inputs = [
                self.template.encode_prompt(
                    traj, backend=self.template_backend, add_generation_prompt=not logprobs_only)
                for traj in inputs_list
            ]
        else:
            encoded_inputs = inputs_list
        media_list = [self._extract_media(feat) for feat in encoded_inputs]
        loras = await self._resolve_loras(adapter_path, adapter_name, adapter_paths, use_base_model,
                                          len(encoded_inputs))

        # ``request_id`` is this generation's engine handle: taken from the raw inputs before encoding
        # (the encoder does not carry it) and handed to the engine so an abort can address it.
        request_ids = [input.get('request_id') for input in inputs_list]

        return await self._gather_generation_tasks(
            self._sample_single(
                feat,
                sampling_params,
                media,
                lora,
                logprobs_only=logprobs_only,
                token_only=token_only,
                request_id=request_id,
            ) for feat, media, lora, request_id in zip(encoded_inputs, media_list, loras, request_ids))

    @remote_function(enable_continous_work=True)
    @timed
    def encode(
        self,
        inputs: Union[Trajectory, List[Trajectory]],
        pooling_params: Optional[Union[PoolingParams, dict[str, Any]]] = None,
        adapter_name: str = '',
        adapter_path: Optional[str] = None,
        *,
        adapter_paths: Optional[List[Optional[str]]] = None,
    ) -> List[PoolingResponse]:
        """Run a pooling forward (embedding / classify / decision) for each input.

        The engine must have been built for pooling (``runner='pooling'`` for vLLM, ``is_embedding=True``
        for sglang); against a generation engine the engine call raises.

        Args:
            inputs: Either InputFeature(s) or Trajectory(s). Trajectories are encoded with
                ``add_generation_prompt=False`` -- a pooling forward scores the whole sequence, so it
                must not end on a generation prompt.
            pooling_params: Which head to run and how to post-process it. Defaults to a plain embedding.
            adapter_name: LoRA adapter name; must already be registered with the engine (sglang).
            adapter_path: Optional LoRA adapter path, applied to every input in this call.
            adapter_paths: Per-input LoRA paths, one entry per input, routed in lockstep with ``inputs``.

        Returns:
            One PoolingResponse per input, in input order.
        """
        if pooling_params is None:
            pooling_params = PoolingParams()
        elif isinstance(pooling_params, dict):
            pooling_params = PoolingParams.from_dict(pooling_params)

        with self._gate().read():
            # Same gate contract as sample(): a pause waits for in-flight work and holds new calls.
            raw_inputs = self._normalize_inputs(inputs)
            inputs_list = [copy_trajectory(item) for item in raw_inputs]
            generation.check_adapter_arguments(adapter_paths, adapter_path, len(inputs_list))

            if not inputs_list:
                return []
            if 'input_ids' not in inputs_list[0]:
                if self.template is None:
                    raise ValueError('Pass template= to the sampler to input an unencoded Trajectory')
                encoded_inputs = [
                    self.template.encode_prompt(traj, backend=self.template_backend, add_generation_prompt=False)
                    for traj in inputs_list
                ]
            else:
                encoded_inputs = inputs_list
            media_list = [self._extract_media(feat) for feat in encoded_inputs]
            loras = self._run_in_loop(
                self._resolve_loras(adapter_path, adapter_name, adapter_paths, False, len(encoded_inputs)))

            async def _encode_all():
                responses = await self._encode_batch(pooling_params, encoded_inputs, loras)
                if responses is not None:
                    return responses
                return await self._gather_samples([
                    self._encode_single(feat, pooling_params, lora, media)
                    for feat, media, lora in zip(encoded_inputs, media_list, loras)
                ])

            return self._run_in_loop(_encode_all())

    def sample_stream(
        self,
        inputs: Union[InputFeature, Trajectory, dict[str, Any]],
        sampling_params: Optional[Union[SamplingParams, dict[str, Any]]] = None,
        adapter_name: str = '',
        adapter_path: Optional[str] = None,
    ):
        """Stream token deltas as the engine generates them.

        Deliberately undecorated: one request on one engine, and a generator cannot cross Ray's result
        boundary (the server's streaming route goes through ``sample_stream_to_queue``).

        Yields:
            (delta_text: str, finish_reason: str | None) tuples.
        """
        sampling_params = self._normalize_sampling_params(sampling_params)

        feat = copy_trajectory(inputs)
        if 'input_ids' not in feat:
            if self.template is None:
                raise ValueError('Template not set; pass template= to the sampler')
            feat = self.template.encode_prompt(feat, backend=self.template_backend)

        with self._gate().read():
            yield from self._iter_in_loop(self._engine_stream(feat, sampling_params, adapter_name, adapter_path))

    def sample_stream_to_queue(self, queue, inputs, sampling_params=None, adapter_name='', adapter_path=None):
        """Push streaming deltas to a cross-process Ray queue (the generator itself cannot cross Ray's
        result boundary); used by the server's /twinkle/sample_stream route."""
        from twinkle.utils.streaming import stream_to_queue
        stream_to_queue(self, queue, inputs, sampling_params, adapter_name, adapter_path)

    @remote_function(dispatch='all', collect='first', lazy_collect=False)
    @timed
    def sleep(self, level: int = 1) -> None:
        """Release device memory for colocate mode (sglang needs ``enable_memory_saver=True``)."""
        self._run_in_loop(self.engine.sleep(level))

    @remote_function(dispatch='all', collect='first', lazy_collect=False)
    @timed
    def wake_up(self, tags: List[str] = None) -> None:
        """Resume engine state (weights / kv cache) BEFORE the caller proceeds; eagerly collected so
        the next ``sample`` never reaches a sleeping engine."""
        self._run_in_loop(self.engine.wake_up(tags=tags))

    @remote_function(dispatch='all', collect='first')
    def reset_prefix_cache(self):
        self._run_in_loop(self.engine.reset_prefix_cache())

    @remote_function(dispatch='all', lazy_collect=True, offload_blocking=True)
    @timed
    def receive_weights(
        self,
        base_sync_done: bool = False,
        peft_config: dict = None,
        weights=None,
    ):
        """Receive weights from the trainer and stream them into the engine.

        With no ``weights`` argument the checkpoint engine supplies an async generator; either iterator
        is consumed one tensor at a time into a bucket, so peak extra memory is ~one bucket rather than a
        full model copy.

        Args:
            base_sync_done: If True, this is a LoRA-only sync (sglang raises: it registers adapters from a
                path, not tensors).
            peft_config: PEFT config dict for LoRA adapter loading.
            weights: Optional synchronous/asynchronous weight iterator. If
                omitted, weights are received from the checkpoint engine.
        """
        if weights is None:
            engine = self._get_or_create_checkpoint_engine()
            weights = engine.receive_weights()

        async def _receive_and_load():
            # Stream tensors directly into the engine; update_weights handles bucket packing
            # and the transfer internally.
            await self.engine.update_weights(
                weights,  # async/sync generator — not materialised
                peft_config=peft_config,
                base_sync_done=base_sync_done,
            )
            await self._after_receive_weights(base_sync_done, peft_config)

        self._run_in_loop(_receive_and_load())

    @remote_function(dispatch='all', collect='first', lazy_collect=False)
    def shutdown(self):
        """Shut down the engine and the background event loop; registered via atexit, idempotent.

        Every step runs even after an earlier one failed; the failures are raised together at the end.
        """
        if self._shutdown_called:
            return
        # Mark BEFORE the cleanup steps: a failure below must leave the terminal state, so a retried
        # shutdown is a no-op instead of resubmitting work to an already-stopped loop.
        self._shutdown_called = True
        name = type(self).__name__
        failures = []
        # Transfer participants must release their contexts while the engine loop is still available.
        try:
            if getattr(self, '_delta_receivers', None) or getattr(self, '_delta_endpoint', None) is not None:
                self.close_delta_sampler()
        except BaseException as error:
            failures.append(error)
            logger.exception('%s delta shutdown failed.', name)
        try:
            if hasattr(self, 'engine') and self.engine is not None:
                self._run_in_loop(self.engine.shutdown())
        except BaseException as error:
            failures.append(error)
            logger.exception('%s engine shutdown failed.', name)
        try:
            if hasattr(self, '_async_loop') and self._async_loop.is_running():
                self._async_loop.call_soon_threadsafe(self._async_loop.stop)
            if hasattr(self, '_async_thread') and self._async_thread.is_alive():
                self._async_thread.join(timeout=5)
                if self._async_thread.is_alive():
                    raise TimeoutError(f'{name} event loop did not stop within 5 seconds.')
        except BaseException as error:
            failures.append(error)
            logger.exception('%s event loop shutdown failed.', name)
        if failures:
            raise BaseExceptionGroup(f'{name} shutdown is incomplete', failures)
