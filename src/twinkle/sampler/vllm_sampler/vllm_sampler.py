# Copyright (c) ModelScope Contributors. All rights reserved.
import asyncio
import atexit
import numpy as np
import os
import uuid
from copy import copy
from typing import Any, Dict, List, Optional, Type, Union

from twinkle import DeviceMesh, get_logger, remote_class, remote_function, requires
from twinkle.checkpoint_engine import CheckpointEngineMixin
from twinkle.checkpoint_engine.delta.rollout.mixin import VLLMDeltaSamplerMixin
from twinkle.data_format import (InputFeature, PoolingParams, PoolingResponse, SampleResponse, SamplingParams,
                                 Trajectory, copy_trajectory)
from twinkle.hub import HubOperation
from twinkle.patch import Patch, apply_patch
from twinkle.perf import timed
from twinkle.sampler import generation
from twinkle.sampler.base import Sampler
from twinkle.sampler.generation import attach_features
from twinkle.template.contract import MediaBundle, engine_input_ids
from twinkle.utils import FullWeightLoadError, Platform

logger = get_logger()


def _unwrap_mm_ref(entry: Any) -> Any:
    """Unwrap an HF-datasets media cell ``{'bytes': ..., 'path': ...}`` to its loadable payload
    (the HF processor rejects a dict); any other entry passes through untouched."""
    if isinstance(entry, dict) and ('bytes' in entry or 'path' in entry):
        return entry.get('bytes') or entry.get('path')
    return entry


def _load_vllm_image(entry: Any) -> Any:
    """Decode one image entry to a PIL image, using the SAME loader as the template so vLLM's
    re-expanded vision grid matches the pad count frozen into ``input_ids``. Video only needs
    :func:`_unwrap_mm_ref`."""
    from twinkle.utils.vision_tools import load_image
    unwrapped = _unwrap_mm_ref(entry)
    if isinstance(unwrapped, (str, bytes, bytearray)):
        return load_image(unwrapped)
    return unwrapped


#: The actor's method-concurrency ceiling, sized to the in-flight generations a rollout driver keeps
#: open (each holds a slot while waiting); TWINKLE_SAMPLER_MAX_CONCURRENCY overrides it.
_ENV_SAMPLER_CONCURRENCY = os.environ.get('TWINKLE_SAMPLER_MAX_CONCURRENCY')
SAMPLER_MAX_CONCURRENCY = max(1, int(_ENV_SAMPLER_CONCURRENCY)) if _ENV_SAMPLER_CONCURRENCY else 256


@remote_class(max_concurrency=SAMPLER_MAX_CONCURRENCY)
class vLLMSampler(Sampler, CheckpointEngineMixin, VLLMDeltaSamplerMixin):
    """A vLLM-based sampler using VLLMEngine (AsyncLLM); tensor parallelism follows the visible GPUs
    unless set explicitly."""

    def __init__(self,
                 model_id: str,
                 engine_args: Dict[str, Any] = None,
                 device_mesh: DeviceMesh = None,
                 template: Optional[Any] = None,
                 template_kwargs: Optional[Dict[str, Any]] = None,
                 **kwargs):
        """Initialize vLLMSampler.

        Args:
            model_id: HuggingFace model ID or local path.
            engine_args: Arguments passed to VLLMEngine. If tensor_parallel_size
                is not specified, it will be automatically set based on the
                number of visible GPUs (from CUDA_VISIBLE_DEVICES).
            device_mesh: Parallel configuration for data parallelism.
            template: The chat template (instance, class or registered name) that encodes Trajectory
                inputs; built on every replica at construction.
            template_kwargs: Keyword arguments for building ``template``.
            **kwargs: Additional arguments.
        """
        os.environ['VLLM_WORKER_MULTIPROC_METHOD'] = 'spawn'
        os.environ['VLLM_ENGINE_ITERATION_TIMEOUT_S'] = '86400'
        super().__init__()
        requires('vllm')

        self.model_id = model_id
        self.device_mesh = device_mesh
        self._init_template(template, template_kwargs)

        # Create the engine in a dedicated background event loop: AsyncLLM's async methods must run
        # in the loop where the engine was created, and Ray workers run uvloop (no asyncio.run).
        self._start_async_loop()

        # Engine request ids currently mid-generation, so shutdown / replica removal can abort them.
        # Only touched from ``self._async_loop``.
        self._inflight_request_ids: set = set()

        # vLLM-only modules stay lazy so ``import twinkle.sampler`` (and the quant_sync subpackage) works
        # on hosts without vLLM.
        from twinkle.patch.vllm_lora_weights import VLLMLoraWeights
        from .vllm_engine import VLLMEngine
        engine_kwargs = engine_args.copy() if engine_args else {}

        # Auto-detect tensor_parallel_size from CUDA_VISIBLE_DEVICES
        if 'tensor_parallel_size' not in engine_kwargs:
            tp_size = 1
            visible_devices = os.environ.get(Platform.visible_device_env(), '')
            if visible_devices:
                num_gpus = len([d for d in visible_devices.split(',') if d.strip()])
                if num_gpus > 0:
                    tp_size = num_gpus
            logger.info(f'vLLM TP size: {tp_size}')
            engine_kwargs['tensor_parallel_size'] = tp_size

        # Set unique seed per engine based on rank for diverse sampling across DP workers
        # User can override by passing 'seed' in engine_args
        engine_seed = engine_kwargs.get('seed', None)
        if engine_seed is None:
            rank = Platform.get_rank()
            engine_seed = 42 + rank
            # set different seed to get different results
            engine_kwargs['seed'] = engine_seed

        # Create engine in the background event loop so all async operations
        # (including vLLM's internal background tasks) run in the same loop
        self.engine: VLLMEngine = self._run_in_loop(self._create_engine_async(VLLMEngine, model_id, engine_kwargs))
        # fix: On NPU, monkey_patch_model can trigger Triton compatibility errors and abort sampler init.
        # The patch is still applied unconditionally; a real NPU skip needs a platform branch here.
        self._run_in_loop(self.engine.engine.collective_rpc('monkey_patch_model'))

        VLLMLoraWeights()(self)

        self._shutdown_called = False
        atexit.register(self.shutdown)

    async def _create_engine_async(self, engine_cls, model_id, engine_kwargs):
        """Create engine in async context to ensure output_handler starts correctly."""
        return engine_cls(model_id=model_id, **engine_kwargs)

    def encode_trajectory_for_vllm(self,
                                   trajectory: Trajectory,
                                   adapter_name: str = '',
                                   add_generation_prompt=True) -> Dict[str, Any]:
        """Encode trajectory for vLLM.

        Messages should already use transformers standard format (content is List[Dict]).
        Encoding preserves the caller's conversation and original media references.
        """
        template = self.template
        if template is None:
            raise ValueError(f"Template not set for adapter '{adapter_name}'. Pass template= to the sampler.")
        encoded = template.encode(
            trajectory,
            add_generation_prompt=add_generation_prompt,
        )
        for key in encoded:
            if isinstance(encoded[key], np.ndarray):
                encoded[key] = encoded[key].tolist()
        return encoded

    @remote_function(dispatch='all', collect='first', lazy_collect=False)
    def apply_patch(self, patch_cls: Union[Patch, Type[Patch], str], **kwargs) -> None:
        apply_patch(self, patch_cls, **kwargs)

    @staticmethod
    def _extract_multi_modal_data(feat: Any) -> Optional[Dict[str, Any]]:
        """Convert a canonical media bundle (or a legacy feature) to vLLM's request shape."""
        media = feat if isinstance(feat, MediaBundle) else MediaBundle.from_sources(feat)
        result = {}
        if media.images:
            result['image'] = [_load_vllm_image(item) for item in media.images]
        if media.videos:
            result['video'] = [_unwrap_mm_ref(item) for item in media.videos]
        if media.audios:
            result['audio'] = [_unwrap_mm_ref(item) for item in media.audios]
        return result or None

    async def _sample_single(
        self,
        feat: Dict[str, Any],
        sampling_params: SamplingParams,
        lora_request: Optional[Any] = None,
        *,
        multi_modal_data: Optional[Dict[str, Any]] = None,
        logprobs_only: bool = False,
        disable_lora: bool = False,
        token_only: bool = False,
        request_id: Optional[str] = None,
    ) -> SampleResponse:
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
            self.engine.sample(
                prompt=prompt_ids,
                sampling_params=sampling_params,
                lora_request=lora_request,
                multi_modal_data=multi_modal_data,
                mm_processor_kwargs=feat.get('mm_processor_kwargs'),
                disable_lora=disable_lora,
                request_id=request_id,
            ),
        )

        attach_features(self.template, [response], {0: feat}, logprobs_only=logprobs_only, token_only=token_only)
        return response

    @staticmethod
    async def _gather_samples(samples) -> List[SampleResponse]:
        """Finish every prompt before exposing the batch's result or failure."""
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

    @remote_function(enable_continous_work=True, sticky_key='session_id')
    @timed
    def sample(
        self,
        inputs: Union[Trajectory, List[Trajectory]],
        sampling_params: Optional[Union[SamplingParams, Dict[str, Any]]] = None,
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
                multimodal inputs retain 'engine_input_ids' and original media.

            sampling_params: Sampling parameters.

            adapter_name: Optional LoRA adapter name.

            adapter_path: Optional LoRA adapter path, applied to every input in this call.

            adapter_paths: Per-input LoRA paths, one entry per input (``None`` entries sample from the
                base model); vLLM can mix several adapters in one batch. Requires ``enable_lora=True``.
                Mutually exclusive with ``adapter_path``.

            token_only: Return token IDs and logprobs without template processing
                or training features. Inputs must already contain input_ids.

            session_id: Routing key: calls sharing it go to the same replica (a multi-turn episode
                keeps its prefix cache there).

        Returns:
            SampleResponse containing sampled sequences.
            Total sequences = len(inputs) * num_samples.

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
        sampling_params: Optional[Union[SamplingParams, Dict[str, Any]]] = None,
        adapter_name: str = '',
        adapter_path: Optional[str] = None,
        *,
        return_encoded: bool = False,
        use_base_model: bool = False,
        adapter_paths: Optional[List[Optional[str]]] = None,
        token_only: bool = False,
    ) -> List[SampleResponse]:
        """The async generation core shared by the blocking :meth:`sample` and the non-blocking ``submit``.

        LoRA is resolved with the async ``_aload_lora``: the blocking ``_load_lora`` would call
        ``_run_in_loop`` from inside the loop and deadlock.
        """
        if sampling_params is None:
            sampling_params = SamplingParams()
        elif isinstance(sampling_params, dict):
            sampling_params = SamplingParams.from_dict(sampling_params)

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
            sampling_params = copy(sampling_params)
            sampling_params.max_tokens = 1
            logprobs_only = True

        if is_trajectory:
            if self.template is None:
                raise ValueError('Pass template= to the sampler to input an unencoded Trajectory')
            encoded_inputs = [
                self.template.encode_prompt(traj, backend='vllm', add_generation_prompt=not logprobs_only)
                for traj in inputs_list
            ]
        else:
            encoded_inputs = inputs_list
        multi_modal_data_list = [self._extract_multi_modal_data(feat) for feat in encoded_inputs]

        if adapter_paths is not None:
            lora_requests = [await self._aload_lora(path) for path in adapter_paths]
        else:
            lora_requests = [await self._aload_lora(adapter_path)] * len(encoded_inputs)

        # ``request_id`` addresses this exact generation for an abort: taken from the raw inputs before
        # encoding (the encoder does not carry it) and handed to the engine as the request id.
        request_ids = [input.get('request_id') for input in inputs_list]

        return await self._gather_generation_tasks(
            self._sample_single(
                feat,
                sampling_params,
                lora_request=lora_request,
                multi_modal_data=multi_modal_data,
                logprobs_only=logprobs_only,
                disable_lora=use_base_model,
                token_only=token_only,
                request_id=request_id,
            ) for feat, multi_modal_data, lora_request, request_id in zip(encoded_inputs, multi_modal_data_list,
                                                                          lora_requests, request_ids))

    async def _encode_single(
        self,
        feat: Dict[str, Any],
        pooling_params: PoolingParams,
        lora_request: Optional[Any] = None,
        *,
        multi_modal_data: Optional[Dict[str, Any]] = None,
    ) -> PoolingResponse:
        """Run a single pooling forward asynchronously, the counterpart of ``_sample_single``."""
        if pooling_params.task == 'decision':
            return await self._encode_decision_single(feat, pooling_params)
        return await self.engine.encode(
            prompt=engine_input_ids(feat),
            pooling_params=pooling_params,
            lora_request=lora_request,
            multi_modal_data=multi_modal_data,
            mm_processor_kwargs=feat.get('mm_processor_kwargs'),
        )

    async def _encode_decision_single(self, feat: Dict[str, Any], pooling_params: PoolingParams) -> PoolingResponse:
        """Score one decision record on the engine's native decision head.

        The record's ``decision_meta`` drives the request: clef rides as a token_classify
        joint-schema read, d3 as a plain classify read of the raw answer-code logits. Either way
        the raw logits come back untouched -- the caller masks and softmaxes them.
        """
        from .decision import DECISION_META_MISSING, decision_n_options, joint_schema

        meta = feat.get('decision_meta') if isinstance(feat, dict) else None
        if meta is None:
            raise ValueError(DECISION_META_MISSING)
        prompt = engine_input_ids(feat)
        kwargs: Dict[str, Any] = {}
        if pooling_params.decision_family == 'clef':
            kwargs['extra_kwargs'] = {'joint_schema': joint_schema(meta, len(prompt))}
        response = await self.engine.encode(prompt=prompt, pooling_params=pooling_params, **kwargs)
        counts = decision_n_options(meta)
        needed = sum(counts)
        scored = len(response.data)
        # clef returns exactly one logit per option of the record; d3 returns the raw logits of
        # every answer code, of which the record's own codes are a prefix.
        if (scored != needed if pooling_params.decision_family == 'clef' else scored < needed):
            raise RuntimeError(f'the decision head scored {scored} options, but the record has {needed} '
                               f'({counts}); the backend dropped part of the schema.')
        response.meta = {'n_options': counts}
        return response

    @remote_function(enable_continous_work=True)
    @timed
    def encode(
        self,
        inputs: Union[Trajectory, List[Trajectory]],
        pooling_params: Optional[Union[PoolingParams, Dict[str, Any]]] = None,
        adapter_name: str = '',
        adapter_path: Optional[str] = None,
        *,
        adapter_paths: Optional[List[Optional[str]]] = None,
    ) -> List[PoolingResponse]:
        """Run a pooling forward (embedding / classify) for each input.

        Requires the engine to have been built as a pooling runner (``runner='pooling'`` in
        ``engine_args``); against a generation engine vLLM raises.

        Args:
            inputs: Either InputFeature(s) or Trajectory(s). Trajectories are encoded with
                ``add_generation_prompt=False`` -- a pooling forward scores the whole sequence, so it
                must not end on a generation prompt.
            pooling_params: Which head to run and how to post-process it. Defaults to a plain embedding.
            adapter_name: Optional LoRA adapter name.
            adapter_path: Optional LoRA adapter path, applied to every input in this call.
            adapter_paths: Per-input LoRA paths, one entry per input, routed in lockstep with ``inputs``.

        Returns:
            One PoolingResponse per input, in input order.
        """
        if pooling_params is None:
            pooling_params = PoolingParams()
        elif isinstance(pooling_params, dict):
            pooling_params = PoolingParams.from_dict(pooling_params)
        if pooling_params.task == 'decision':
            from .decision import VLLM_DECISION_FAMILIES

            if pooling_params.decision_family not in VLLM_DECISION_FAMILIES:
                raise NotImplementedError(
                    f'vLLM has no native pooler for decision family {pooling_params.decision_family!r}; the '
                    f'families it serves natively are {", ".join(VLLM_DECISION_FAMILIES)}. Use the SGLang '
                    'sampler for kev, or the transformers forward.')

        with self._gate().read():
            # Same gate contract as sample(): a pause waits for in-flight work and holds new calls.
            raw_inputs = self._normalize_inputs(inputs)
            inputs_list = [copy_trajectory(item) for item in raw_inputs]
            generation.check_adapter_arguments(adapter_paths, adapter_path, len(inputs_list))
            if pooling_params.task == 'decision':
                requested = [path for path in (adapter_paths if adapter_paths is not None else [adapter_path]) if path]
                if requested:
                    raise ValueError("task 'decision' takes no adapter: the engine scores the decision head it "
                                     'loaded with the checkpoint and serves no per-request LoRA on this route. '
                                     'Merge the adapter first.')

            if not inputs_list:
                return []
            is_trajectory = 'input_ids' not in inputs_list[0]

            if is_trajectory:
                if self.template is None:
                    raise ValueError('Pass template= to the sampler to input an unencoded Trajectory')
                encoded_inputs = [
                    self.template.encode_prompt(traj, backend='vllm', add_generation_prompt=False)
                    for traj in inputs_list
                ]
            else:
                encoded_inputs = inputs_list
            multi_modal_data_list = [self._extract_multi_modal_data(feat) for feat in encoded_inputs]

            if adapter_paths is not None:
                lora_requests = [self._load_lora(path) for path in adapter_paths]
            else:
                lora_requests = [self._load_lora(adapter_path)] * len(encoded_inputs)

            async def _encode_all():
                tasks = [
                    self._encode_single(
                        feat,
                        pooling_params,
                        lora_request=lora_request,
                        multi_modal_data=multi_modal_data,
                    ) for feat, multi_modal_data, lora_request in zip(encoded_inputs, multi_modal_data_list,
                                                                      lora_requests)
                ]
                return await self._gather_samples(tasks)

            return self._run_in_loop(_encode_all())

    async def _aload_lora(self, adapter_path: Optional[str]):
        """Async :meth:`_load_lora`: resolve an adapter path to a ``LoRARequest`` on the event loop;
        the blocking wrapper would re-enter ``_run_in_loop`` and deadlock."""
        if adapter_path is None:
            return None
        logger.info(f'Loading LoRA from {adapter_path}')
        local_path = HubOperation.download_model(model_id_or_path=adapter_path)
        return await self.engine._get_or_load_lora(local_path)

    def _load_lora(self, adapter_path: Optional[str]):
        """Resolve an adapter path to a vLLM ``LoRARequest``, or None for the base model; cached by path."""
        return self._run_in_loop(self._aload_lora(adapter_path))

    def sample_stream(
        self,
        inputs: Union[InputFeature, Trajectory, Dict[str, Any]],
        sampling_params: Optional[Union[SamplingParams, Dict[str, Any]]] = None,
        adapter_name: str = '',
        adapter_path: Optional[str] = None,
    ):
        """Stream token deltas as they are generated by the vLLM engine.

        Yields:
            (delta_text: str, finish_reason: str | None) tuples.
        """
        if sampling_params is None:
            sampling_params = SamplingParams()
        elif isinstance(sampling_params, dict):
            sampling_params = SamplingParams.from_dict(sampling_params)

        feat = copy_trajectory(inputs)
        if 'input_ids' not in feat:
            if self.template is None:
                raise ValueError('Template not set; pass template= to the sampler')
            feat = self.template.encode_prompt(feat, backend='vllm')

        with self._gate().read():
            lora_request = self._load_lora(adapter_path)

            prompt = engine_input_ids(feat)
            # Mirrors the batched sample() seam: the media bundle travels alongside the
            # token ids, or the placeholders never expand and the model answers blind.
            multi_modal_data = self._extract_multi_modal_data(feat)

            yield from self._iter_in_loop(
                self.engine.generate_stream(
                    prompt=prompt,
                    sampling_params=sampling_params,
                    lora_request=lora_request,
                    multi_modal_data=multi_modal_data,
                    mm_processor_kwargs=feat.get('mm_processor_kwargs') if isinstance(feat, dict) else None,
                ))

    def sample_stream_to_queue(self, queue, inputs, sampling_params=None, adapter_name='', adapter_path=None):
        """Push streaming deltas to a cross-process Ray queue."""
        from twinkle.utils.streaming import stream_to_queue
        stream_to_queue(self, queue, inputs, sampling_params, adapter_name, adapter_path)

    @remote_function(dispatch='all', collect='first', lazy_collect=False)
    @timed
    def sleep(self, level: int = 1) -> None:
        """Release GPU memory for colocate mode."""
        self._run_in_loop(self.engine.sleep(level))

    @remote_function(dispatch='all', collect='first', lazy_collect=False)
    @timed
    def wake_up(self, tags: List[str] = None) -> None:
        """Resume engine state (weights / kv cache) BEFORE the caller proceeds; eagerly collected so
        the next ``sample`` never reaches a sleeping engine."""
        self._run_in_loop(self.engine.wake_up(tags=tags))

    def _pause_engine(self) -> bool:
        """vLLM's own pause: ``keep`` freezes running requests in place (their KV stays), older builds
        wait for them to finish instead."""
        import inspect
        pause = getattr(self.engine.engine, 'pause_generation', None)
        if pause is None:
            return False
        params = inspect.signature(pause).parameters
        if 'mode' in params:
            kwargs = {'mode': 'keep', 'clear_cache': False}
        elif 'wait_for_inflight_requests' in params:
            kwargs = {'wait_for_inflight_requests': True}
        else:
            return False
        self._run_in_loop(pause(**kwargs))
        return True

    def _resume_engine(self) -> None:
        self._run_in_loop(self.engine.engine.resume_generation())

    def _pressure(self) -> float:
        capacity = getattr(self.engine, 'max_num_seqs', None) or 0
        if not capacity:
            return 0.0
        return len(self._inflight_request_ids) / capacity

    @remote_function(dispatch='all', collect='first')
    def reset_prefix_cache(self):
        self._run_in_loop(self.engine.reset_prefix_cache())

    @remote_function(dispatch='all', collect='first')
    def reset_mm_cache(self):
        self._run_in_loop(self.engine.reset_mm_cache())

    @remote_function(dispatch='all', collect='first')
    def reset_encoder_cache(self):
        self._run_in_loop(self.engine.reset_encoder_cache())

    @remote_function(dispatch='all', collect='first', lazy_collect=False)
    def get_state_keys(self):
        return self._run_in_loop(self.engine.get_state_keys())

    @remote_function(dispatch='all', collect='flatten', lazy_collect=False)
    def get_spec_decode_metrics(self, reset: bool = True) -> List[Dict[str, float]]:
        """Speculative-decoding draft/accept counters since the previous call, one dict per replica;
        sum the counts across replicas before deriving ratios. See ``spec_metrics`` for the fields."""
        metrics = self.engine.spec_decode_metrics(reset=reset)
        return [metrics] if metrics else []

    @remote_function(dispatch='all', collect='none', lazy_collect=False)
    def direct_weight_sync_metadata(self):
        """Control-only metadata; model tensors never pass through this actor."""
        device = self.direct_weight_sync_device()
        if device is None:
            return None
        if getattr(self, '_direct_weight_targets', None) is None:
            self._direct_weight_targets = self._run_in_loop(self.engine.engine.collective_rpc('weight_sync_metadata'))
        return self._direct_weight_targets

    @remote_function(dispatch='all', lazy_collect=True, offload_blocking=True)
    @timed
    def receive_weights_direct(self, targets, *, auth_key='', base_sync_done=False, peft_config=None):

        async def receive():
            await self.engine.engine.collective_rpc(
                'update_weights_direct',
                kwargs={
                    'targets': targets,
                    'auth_key': auth_key,
                    'base_sync_done': base_sync_done,
                    'peft_config': peft_config
                })
            if base_sync_done and peft_config:
                await self.engine.refresh_synced_lora()
            elif not base_sync_done:
                self.engine.invalidate_synced_lora()

        self._run_in_loop(receive())

    @remote_function(dispatch='all', lazy_collect=True, offload_blocking=True)
    @timed
    def receive_weights(
        self,
        base_sync_done: bool = False,
        peft_config: dict = None,
        weights=None,
    ):
        """Receive weights from the trainer and stream them into vLLM.

        The weight iterator is consumed one tensor at a time into a GPU IPC bucket, so peak GPU
        overhead is ~1 bucket rather than a full model copy.

        Args:
            base_sync_done: If True, this is a LoRA-only sync.
            peft_config: PEFT config dict for LoRA adapter loading.
            weights: Optional synchronous/asynchronous weight iterator. If
                omitted, weights are received from the checkpoint engine.
        """
        if weights is None:
            engine = self._get_or_create_checkpoint_engine()
            weights = engine.receive_weights()

        async def _receive_and_load():
            # Stream tensors directly into vLLM via IPC; update_weights handles bucket packing
            # and ZMQ transfer internally.
            await self.engine.update_weights(
                weights,  # async/sync generator — not materialised
                peft_config=peft_config,
                base_sync_done=base_sync_done,
            )

            # After a LoRA sync, refresh the cached LoRARequest in engine
            # so that sample() can use it without per-request list_loras RPC.
            if base_sync_done and peft_config:
                await self.engine.refresh_synced_lora()
            elif not base_sync_done:
                # Base-model sync invalidates any previously synced LoRA.
                self.engine.invalidate_synced_lora()

        self._run_in_loop(_receive_and_load())

    @remote_function(dispatch='all', collect='first', lazy_collect=False)
    def unload_adapter_paths(self, adapter_paths: list[str]) -> None:
        """Unload policy snapshots from vLLM and clear cached requests."""
        self._run_in_loop(self.engine.unload_lora_paths(adapter_paths))

    @remote_function(dispatch='all', collect='first', lazy_collect=False, timeout=3600)
    @timed
    def load_full_weights_from_path(self, path: Optional[str] = None) -> int:
        """Load a full (non-LoRA) HF checkpoint into the engine's base model, without a trainer
        round-trip (training weights and optimizer state are never touched).

        Weights stream lazily one tensor at a time and stay on CPU (shared-memory path); names pass
        through untouched (the worker's ``load_weights`` does the stacking). Idempotent per resolved path.

        Args:
            path: Local checkpoint dir or a hub model id. Defaults to the ``model_id``
                the sampler was constructed with, i.e. the original pretrained weights.

        Returns:
            1 if weights were (re)loaded, 0 if that path was already loaded.
        """
        path = path or self.model_id
        resolved = path if os.path.exists(path) else HubOperation.download_model(path)
        if getattr(self, '_loaded_full_weights_path', None) == resolved:
            return 0
        shards = generation.full_weight_shards(resolved)

        def _iter_weights():
            return generation.iter_shard_tensors(shards)

        async def _load():
            await self.engine.update_weights(_iter_weights(), peft_config=None, base_sync_done=False)
            # A base-model swap invalidates any previously synced LoRA adapter,
            # mirroring the `not base_sync_done` branch of receive_weights().
            self.engine.invalidate_synced_lora()

        logger.info(f'Loading full-parameter weights into sampler base model from {resolved}')
        try:
            self._run_in_loop(_load())
            self.reset_prefix_cache()
        except Exception as error:
            raise FullWeightLoadError(f'Failed to install checkpoint {resolved}') from error
        self._loaded_full_weights_path = resolved
        logger.info(f'Reloaded base weights from {resolved} ({len(shards)} shard(s))')
        return 1

    @remote_function(dispatch='all', collect='first', lazy_collect=False)
    def shutdown(self):
        """Gracefully shutdown the vLLM engine and background event loop; registered via atexit,
        idempotent."""
        if self._shutdown_called:
            return
        # Mark BEFORE the cleanup steps: a failure below must leave the terminal state, so a retried
        # shutdown is a no-op instead of resubmitting work to an already-stopped loop.
        self._shutdown_called = True
        failures = []
        # Transfer participants must release their contexts while the engine loop is still available.
        try:
            if getattr(self, '_delta_receivers', None) or getattr(self, '_delta_endpoint', None) is not None:
                self.close_delta_sampler()
        except BaseException as error:
            failures.append(error)
            logger.exception('vLLMSampler delta shutdown failed.')
        try:
            if hasattr(self, 'engine') and self.engine is not None:
                self._run_in_loop(self.engine.shutdown())
        except BaseException as error:
            failures.append(error)
            logger.exception('vLLMSampler engine shutdown failed.')
        try:
            if hasattr(self, '_async_loop') and self._async_loop.is_running():
                self._async_loop.call_soon_threadsafe(self._async_loop.stop)
            if hasattr(self, '_async_thread') and self._async_thread.is_alive():
                self._async_thread.join(timeout=5)
                if self._async_thread.is_alive():
                    raise TimeoutError('vLLMSampler event loop did not stop within 5 seconds.')
        except BaseException as error:
            failures.append(error)
            logger.exception('vLLMSampler event loop shutdown failed.')
        if failures:
            raise BaseExceptionGroup('vLLMSampler shutdown is incomplete', failures)
