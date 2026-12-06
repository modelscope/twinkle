# Copyright (c) ModelScope Contributors. All rights reserved.
import asyncio
import atexit
import json
import os
import tempfile
import uuid
from copy import copy
from typing import Any, Dict, List, Optional, Type, Union

import numpy as np

from twinkle import DeviceMesh, get_logger, remote_class, remote_function, requires
from twinkle.checkpoint_engine import CheckpointEngineMixin
from twinkle.checkpoint_engine.delta.rollout.sglang_mixin import SGLangDeltaSamplerMixin
from twinkle.data_format import (InputFeature, PoolingParams, PoolingResponse, SampleResponse,
                                 SamplingParams, Trajectory)
from twinkle.hub import HubOperation
from twinkle.patch import Patch, apply_patch
from twinkle.perf import timed
from .decision import DECISION_META_MISSING, decision_layout, option_counts
from twinkle.sampler.base import Sampler
from twinkle.sampler.vllm_sampler.vllm_sampler import SAMPLER_MAX_CONCURRENCY
from twinkle.template.contract import MediaBundle, engine_input_ids
from twinkle.sampler import generation
from twinkle.sampler.generation import attach_features
from twinkle.data_format import copy_trajectory
from twinkle.utils import Platform

logger = get_logger()


@remote_class(max_concurrency=SAMPLER_MAX_CONCURRENCY)
class SGLangSampler(Sampler, CheckpointEngineMixin, SGLangDeltaSamplerMixin):
    """An sglang-based sampler using :class:`SGLangEngine`.

    Mirrors :class:`vLLMSampler`: tensor parallelism is taken from the visible devices unless given
    explicitly, sampling is dispatched across data-parallel actors, and weights arrive over the
    checkpoint engine's NCCL/HCCL broadcast.

    Two things differ from the vLLM sampler, both following from sglang's design:

    - Weight transport is simpler. sglang's ``update_weights_from_tensor`` serialises to its own TP
      workers, so there is no ZMQ-plus-CUDA-IPC layer to maintain here; :class:`SGLangEngine` streams
      the received tensors into it a bucket at a time.
    - :meth:`sleep`/:meth:`wake_up` need ``enable_memory_saver=True`` in ``engine_args``, and release by
      region rather than by level. Without it they log a warning and do nothing.

    Not supported:
        LoRA-only weight sync. sglang registers adapters from a path, not from tensors, so
        ``sync_weights(merge_and_sync=False)`` cannot push adapter deltas incrementally -- use the
        default ``sync_weights(merge_and_sync=True)``, which sends merged base weights.
    """


    def __init__(self,
                 model_id: str,
                 engine_args: Dict[str, Any] = None,
                 device_mesh: DeviceMesh = None,
                 template: Optional[Any] = None,
                 template_kwargs: Optional[Dict[str, Any]] = None,
                 **kwargs):
        """Initialize SGLangSampler.

        Args:
            model_id: HuggingFace/ModelScope model ID or local path.
            engine_args: Arguments passed to :class:`SGLangEngine`. If ``tensor_parallel_size`` is not
                specified it is set from the number of visible devices.
            device_mesh: Parallel configuration for data parallelism.
            template: The chat template (instance, class or registered name) that encodes Trajectory
                inputs; built on every replica at construction.
            template_kwargs: Keyword arguments for building ``template``.
            **kwargs: Additional arguments.
        """
        super().__init__()
        requires('sglang')

        self.model_id = model_id
        self.device_mesh = device_mesh
        self._init_template(template, template_kwargs)
        # adapter path -> the name sglang knows it by. Registration is not idempotent, so this is what
        # keeps per-input adapters from re-registering the same adapter on every request.
        self._registered_loras: Dict[str, str] = {}

        # A dedicated background event loop, for the same reason vLLMSampler has one, plus one reason
        # specific to sglang: the engine must be *constructed* on the loop that will drive it, so that
        # sglang pins its tokenizer_manager handle loop to that loop. See SGLangEngine's class
        # docstring for what breaks otherwise.
        self._start_async_loop()

        # Engine request ids currently mid-generation, so shutdown / replica removal can abort them.
        # Only touched from ``self._async_loop``.
        self._inflight_request_ids: set = set()

        from .sglang_engine import SGLangEngine, sglang_engine_arg_names
        engine_kwargs = dict(engine_args) if engine_args else {}
        # User-set keys are validated fail-loud BEFORE twinkle's defaults merge in (same contract
        # as vLLM's engine_kwargs guard): a typo'd or retired knob the user set on purpose must
        # raise, not warn-and-vanish in the engine's injected-key filter downstream.
        accepted = sglang_engine_arg_names()
        if accepted is not None:
            own_params = {'tensor_parallel_size', 'data_parallel_size', 'enable_memory_saver'}
            unknown_user_keys = set(engine_kwargs) - accepted - own_params
            if unknown_user_keys:
                raise RuntimeError('engine_args contain keys the installed sglang ServerArgs does not '
                                   f'know: {sorted(unknown_user_keys)}')
        # The delta lane validates its engine-side registration (custom_weight_loader) against
        # the exact kwargs the engine was built with, so keep the post-defaults copy.
        self._sglang_engine_kwargs = engine_kwargs

        if 'tensor_parallel_size' not in engine_kwargs:
            tp_size = 1
            visible_devices = os.environ.get(Platform.visible_device_env(), '')
            if visible_devices:
                num_devices = len([d for d in visible_devices.split(',') if d.strip()])
                if num_devices > 0:
                    tp_size = num_devices
            logger.info(f'sglang TP size: {tp_size}')
            engine_kwargs['tensor_parallel_size'] = tp_size

        # Distinct seed per DP rank, so replicas do not all sample the same continuation.
        # sglang spells this `random_seed`; user-supplied values win.
        if 'random_seed' not in engine_kwargs:
            engine_kwargs['random_seed'] = 42 + Platform.get_rank()

        # Normalize peft target suffixes into sglang's fused module vocabulary, and teach sglang the
        # Qwen3.5 GDN in_proj_ba geometry when an adapter targets it (see sglang_lora / sglang_ext_models).
        self._sglang_lora_cache_root = os.path.join(tempfile.gettempdir(), 'twinkle_sglang_lora')
        self._base_model_config = None
        self._prepare_sglang_lora_targets(engine_kwargs)

        self.engine: SGLangEngine = self._run_in_loop(self._create_engine_async(SGLangEngine, model_id, engine_kwargs))

        self._shutdown_called = False
        atexit.register(self.shutdown)

    async def _create_engine_async(self, engine_cls, model_id, engine_kwargs):
        """Create the engine on the background loop, which sglang then binds its handle loop to."""
        return engine_cls(model_id=model_id, **engine_kwargs)

    def _load_base_model_config(self) -> Dict[str, Any]:
        """The base model's config.json (text dims / architectures), read once from the hub cache."""
        if self._base_model_config is None:
            local = HubOperation.download_model(model_id_or_path=self.model_id)
            with open(os.path.join(local, 'config.json'), encoding='utf-8') as f:
                self._base_model_config = json.load(f)
        return self._base_model_config

    def _prepare_sglang_lora_targets(self, engine_kwargs: Dict[str, Any]) -> None:
        """Map ``lora_target_modules`` peft suffixes to sglang fused names; enable in_proj_ba support.

        sglang reserves LoRA buffers at startup from ``lora_target_modules`` and only understands its
        fused module vocabulary. dev hands us the trained peft suffixes (q_proj, in_proj_qkv, ...), so
        fold them here. When ``in_proj_ba`` is targeted, sglang's stock Qwen3.5 model cannot size its
        buffer; activate the external model package (imported in every TP worker) and point the model's
        architectures at the Twinkle subclass that teaches it the geometry.
        """
        from . import sglang_lora

        targets = engine_kwargs.get('lora_target_modules')
        if isinstance(targets, (list, tuple, set)):
            targets = sglang_lora.normalize_target_modules(targets)
            engine_kwargs['lora_target_modules'] = targets
        if not isinstance(targets, list) or 'in_proj_ba' not in targets:
            return
        # The external package registers Qwen3.5 subclasses under the stock architecture names that
        # teach sglang's LoRA memory pool the in_proj_ba geometry. sglang imports it in every TP worker.
        os.environ['SGLANG_EXTERNAL_MODEL_PACKAGE'] = 'twinkle.sampler.sglang_sampler.sglang_ext_models'
        logger.info('sglang LoRA: activated in_proj_ba support via external model package')

    @remote_function(dispatch='all', collect='first', lazy_collect=False)
    def apply_patch(self, patch_cls: Union[Patch, Type[Patch], str], **kwargs) -> None:
        apply_patch(self, patch_cls, **kwargs)

    def encode_trajectory_for_sglang(self,
                                     trajectory: Trajectory,
                                     adapter_name: str = '',
                                     add_generation_prompt=True) -> Dict[str, Any]:
        """Encode trajectory for sglang.

        Messages should already use transformers standard format (content is List[Dict]).
        ``encode`` preprocesses media refs in-place (to PIL objects).
        """
        template = self.template
        if template is None:
            raise ValueError(f"Template not set for adapter '{adapter_name}'. Pass template= to the sampler.")
        encoded = template.encode(trajectory, add_generation_prompt=add_generation_prompt)
        for key in encoded:
            if isinstance(encoded[key], np.ndarray):
                encoded[key] = encoded[key].tolist()
        return encoded

    @staticmethod
    def _extract_image_data(feat: Any) -> Optional[List[Any]]:
        """Convert canonical image media to SGLang's flat request shape."""
        from twinkle.utils.vision_tools import load_image

        media = feat if isinstance(feat, MediaBundle) else MediaBundle.from_sources(feat)
        if media.videos or media.audios:
            raise NotImplementedError('SGLang sampler supports image media only.')
        images = []
        for image in media.images:
            if isinstance(image, dict) and ('bytes' in image or 'path' in image):
                image = image.get('bytes') or image.get('path')
            images.append(load_image(image) if isinstance(image, (str, bytes, bytearray)) else image)
        return images or None

    async def _sample_single(
        self,
        feat: Dict[str, Any],
        sampling_params: SamplingParams,
        *,
        image_data: Optional[List[Any]] = None,
        lora_name: Optional[str] = None,
        logprobs_only: bool = False,
        token_only: bool = False,
        request_id: Optional[str] = None,
    ) -> SampleResponse:
        """Sample a single input asynchronously.

        ``request_id`` is this generation's engine handle (sglang's ``rid``): auto-generated when not given,
        and registered as in-flight for the duration of the call so :meth:`abort_all_inflight` (server
        shutdown) and replica removal can interrupt it. Mirrors ``vLLMSampler._sample_single``.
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
                image_data=image_data,
                lora_name=lora_name,
                request_id=request_id,
            ),
        )

        attach_features(self.template, [response], {0: feat}, logprobs_only=logprobs_only, token_only=token_only)
        return response

    @remote_function(enable_continous_work=True, sticky_key='session_id')
    @timed
    def sample(
        self,
        inputs: Union[Trajectory, List[Trajectory]],
        sampling_params: Optional[Union[SamplingParams, Dict[str, Any]]] = None,
        adapter_name: str = '',
        adapter_path: Optional[str] = None,
        *,
        adapter_paths: Optional[List[Optional[str]]] = None,
        use_base_model: bool = False,
        token_only: bool = False,
        session_id: Optional[str] = None,
    ) -> List[SampleResponse]:
        """Sample responses for given inputs.

        Args:
            inputs: Complete trajectory dict(s), encoded with 'input_ids' or awaiting
                encoding with 'messages'. Normal sampling requires a template. Encoded
                image inputs retain 'engine_input_ids' and original images.

            sampling_params: Sampling parameters. ``num_samples`` on these controls how many
                completions are generated per prompt.

            adapter_name: LoRA adapter name to sample with; must already be registered.

            adapter_path: Optional LoRA adapter path, registered under ``adapter_name`` before sampling.

            adapter_paths: Per-input LoRA paths, one entry per input (``None`` entries sample from the
                base model). sglang carries the adapter per request (``lora_path``) and admits up to
                ``max_loras_per_batch`` of them in one running batch, so several adapters can be served
                concurrently without serializing. Mutually exclusive with ``adapter_path``.

            session_id: Routing key: calls sharing it go to the same replica.

        Returns:
            One SampleResponse per input, each holding ``sampling_params.num_samples`` sequences.

        Note:
            In Ray mode with several replicas, a list of inputs is spread request by request over the
            least loaded replicas; ``adapter_paths`` is a list too, so it stays aligned with ``inputs``.
        """
        # One sampling path: the blocking sample is the async core driven to completion on the loop. The
        # non-blocking ``submit`` schedules the SAME coroutine on this loop and hands back a Future, so
        # an overlapped RL rollout and a plain blocking call cannot drift.
        with self._gate().read():
            return self._run_in_loop(
                self._generate_inputs(
                    inputs,
                    sampling_params,
                    adapter_name,
                    adapter_path,
                    adapter_paths=adapter_paths,
                    use_base_model=use_base_model,
                    token_only=token_only))

    async def _generate_inputs(
        self,
        inputs: Union[Trajectory, List[Trajectory]],
        sampling_params: Optional[Union[SamplingParams, Dict[str, Any]]] = None,
        adapter_name: str = '',
        adapter_path: Optional[str] = None,
        *,
        use_base_model: bool = False,
        adapter_paths: Optional[List[Optional[str]]] = None,
        token_only: bool = False,
    ) -> List[SampleResponse]:
        """The async generation core shared by the blocking :meth:`sample` and the non-blocking ``submit``.

        Mirrors :meth:`vLLMSampler._generate_inputs`. Adapters are registered with the async
        ``_aregister_lora`` rather than the blocking ``_register_lora`` because this already runs inside
        the event loop -- ``_register_lora`` would call ``_run_in_loop`` and deadlock on itself.
        ``use_base_model`` drops the adapter so the base weights are sampled.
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

        is_trajectory = 'input_ids' not in inputs_list[0]
        if token_only and is_trajectory:
            raise ValueError('Token-only sampling requires encoded input_ids.')
        logprobs_only = False
        if sampling_params.max_tokens == 0:
            # sglang has no zero-token request, so ask for one token and drop it.
            sampling_params = copy(sampling_params)
            sampling_params.max_tokens = 1
            logprobs_only = True

        if is_trajectory:
            if self.template is None:
                raise ValueError('Pass template= to the sampler to input an unencoded Trajectory')
            encoded_inputs = [self.template.encode_prompt(
                traj, backend='sglang', add_generation_prompt=not logprobs_only) for traj in inputs_list]
        else:
            encoded_inputs = inputs_list
        image_data_list = [self._extract_image_data(feat) for feat in encoded_inputs]

        if use_base_model:
            lora_names = [None] * len(encoded_inputs)
        elif adapter_paths is not None:
            lora_names = [await self._aregister_lora(path) for path in adapter_paths]
        else:
            registered = await self._aregister_lora(adapter_path, adapter_name)
            lora_names = [registered or (adapter_name or None)] * len(encoded_inputs)

        # ``request_id`` is the caller-side handle for async control (server submit/abort): taken from
        # the raw inputs before encoding (the encoder does not carry it) and handed to the engine as
        # the request id, so an abort can address this exact generation.
        request_ids = [input.get('request_id') for input in inputs_list]

        return await self._gather_generation_tasks(
            self._sample_single(
                feat,
                sampling_params,
                image_data=image_data,
                lora_name=lora_name,
                logprobs_only=logprobs_only,
                token_only=token_only,
                request_id=request_id,
            ) for feat, image_data, lora_name, request_id in zip(encoded_inputs, image_data_list,
                                                                        lora_names, request_ids))

    async def _encode_single(
        self,
        feat: Dict[str, Any],
        pooling_params: PoolingParams,
        *,
        image_data: Optional[List[Any]] = None,
        lora_name: Optional[str] = None,
    ) -> PoolingResponse:
        """Run a single pooling forward asynchronously, the counterpart of ``_sample_single``."""
        return await self.engine.encode(
            prompt=engine_input_ids(feat),
            pooling_params=pooling_params,
            image_data=image_data,
            lora_name=lora_name,
        )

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

        The pooling counterpart of :meth:`sample`, sharing its dispatch, trajectory encoding, LoRA
        registration and image extraction. The engine must have been started with ``is_embedding=True``
        in ``engine_args`` for these models; that flag is what routes the model to sglang's pooling
        forward. Without it sglang has no pooling head to run and :meth:`SGLangEngine.encode` raises.

        Args:
            inputs: Either InputFeature(s) or Trajectory(s). Trajectories are encoded with
                ``add_generation_prompt=False`` -- a pooling forward scores the whole sequence, so it
                must not end on a generation prompt.
            pooling_params: Which head to run and how to post-process it. Defaults to a plain embedding.
            adapter_name: LoRA adapter name to encode with; must already be registered.
            adapter_path: Optional LoRA adapter path, registered under ``adapter_name`` before encoding.
            adapter_paths: Per-input LoRA paths, one entry per input, sliced in lockstep with ``inputs``.

        Returns:
            One PoolingResponse per input, in input order.
        """
        if pooling_params is None:
            pooling_params = PoolingParams()
        elif isinstance(pooling_params, dict):
            pooling_params = PoolingParams.from_dict(pooling_params)

        with self._gate().read():
            # Same gate contract as sample(): a pause waits for in-flight work and holds new calls.
            inputs_list = self._normalize_inputs(inputs)
            generation.check_adapter_arguments(adapter_paths, adapter_path, len(inputs_list))

            if not inputs_list:
                return []
            is_trajectory = 'input_ids' not in inputs_list[0]

            if is_trajectory:
                if self.template is None:
                    raise ValueError('Pass template= to the sampler to input an unencoded Trajectory')
                encoded_inputs = [self.template.encode_prompt(
                    traj, backend='sglang', add_generation_prompt=False) for traj in inputs_list]
            else:
                encoded_inputs = inputs_list
            image_data_list = [self._extract_image_data(feat) for feat in encoded_inputs]

            if adapter_paths is not None:
                lora_names = [self._register_lora(path) for path in adapter_paths]
            else:
                registered = self._register_lora(adapter_path, adapter_name)
                lora_names = [registered or (adapter_name or None)] * len(encoded_inputs)

            async def _encode_all():
                if pooling_params.task == 'decision':
                    # The layout must be built on the rank that encoded the record, never in the caller.
                    if any(lora_name for lora_name in lora_names):
                        raise ValueError(
                            "task 'decision' takes no adapter: sglang scores the checkpoint weights it "
                            'loaded and serves no per-request LoRA on this route. Merge the adapter first.')
                    records = []
                    for feat in encoded_inputs:
                        meta = feat.get('decision_meta') if isinstance(feat, dict) else None
                        if meta is None:
                            raise ValueError(DECISION_META_MISSING)
                        ids = engine_input_ids(feat)
                        family = pooling_params.decision_family
                        records.append((ids, decision_layout(family, ids, meta), option_counts(family, meta)))
                    # One request carries every record: sglang schedules them itself.
                    logits = await self.engine.encode_decision([ids for ids, _, _ in records],
                                                               [layout for _, layout, _ in records])
                    responses: List[PoolingResponse] = []
                    for values, (ids, _, counts) in zip(logits, records):
                        if len(values) != sum(counts):
                            raise RuntimeError(
                                f'the decision head scored {len(values)} options, but the record has '
                                f'{sum(counts)} ({counts}); the backend dropped part of the layout.')
                        responses.append(
                            PoolingResponse(data=values, task='decision', prompt_token_ids=ids,
                                            meta={'n_options': counts}))
                    return responses
                tasks = [
                    self._encode_single(
                        feat,
                        pooling_params,
                        image_data=image_data,
                        lora_name=lora_name,
                        ) for feat, image_data, lora_name in zip(encoded_inputs, image_data_list, lora_names)]
                return await asyncio.gather(*tasks)

            return self._run_in_loop(_encode_all())

    async def _aregister_lora(self, adapter_path: Optional[str],
                              adapter_name: Optional[str] = None) -> Optional[str]:
        """Async :meth:`_register_lora`: register an adapter on the event loop, return its ``lora_path``.

        Split out so the async generation core (``_generate_inputs``) can ``await`` it directly; calling
        the blocking ``_register_lora`` from inside the loop would re-enter ``_run_in_loop`` and deadlock.

        Cached by path: ``load_lora_adapter`` on an already-registered name is an error, and per-input
        adapters would otherwise re-register the same adapter once per request. When no name is given
        one is generated, because several distinct adapters cannot all be called 'default'.
        """
        if adapter_path is None:
            return None
        if adapter_path in self._registered_loras:
            return self._registered_loras[adapter_path]
        lora_name = adapter_name or f'lora_{len(self._registered_loras)}'
        # Reserve the entry BEFORE the awaits: two concurrent registrations of DISTINCT unnamed
        # adapters would otherwise read the same ``len`` here, register under one shared name, and
        # silently overwrite each other's weights. The reservation itself advances the count so the
        # next registration gets a different name; a failed load rolls the reservation back.
        self._registered_loras[adapter_path] = lora_name
        logger.info(f'Loading LoRA {lora_name!r} from {adapter_path}')
        try:
            # Offload the (blocking) hub download off the event loop so it cannot stall other in-flight
            # generations sharing this loop. Inside the rollback domain: a failed download must not leave
            # the reservation behind, or later registrations of the same path would hit the cache and hand
            # the engine a name that was never loaded.
            local_path = await asyncio.to_thread(HubOperation.download_model, model_id_or_path=adapter_path)
            local_path = await asyncio.to_thread(self._normalize_adapter_for_sglang, local_path)
            await self.engine.load_lora_adapter(lora_name=lora_name, lora_path=local_path)
        except BaseException:
            self._registered_loras.pop(adapter_path, None)
            raise
        return lora_name

    def _normalize_adapter_for_sglang(self, local_path: str) -> str:
        """Return a path sglang can load faithfully: a normalized copy when the adapter needs it.

        A peft regex ``target_modules`` or a Qwen3.5 GDN split (in_proj_qkv/in_proj_b/in_proj_a) is
        rewritten into sglang's fused vocabulary and stacked weight layout in a twinkle-owned cache
        dir; the user's checkpoint is never touched. Adapters sglang already understands pass through.
        """
        from safetensors import safe_open
        from . import sglang_lora

        config_path = os.path.join(local_path, 'adapter_config.json')
        weights_path = os.path.join(local_path, 'adapter_model.safetensors')
        if not os.path.isfile(config_path) or not os.path.isfile(weights_path):
            return local_path
        with open(config_path, encoding='utf-8') as f:
            adapter_config = json.load(f)
        with safe_open(weights_path, framework='pt') as f:
            keys = list(f.keys())
        if not sglang_lora.needs_normalization(adapter_config, keys):
            return local_path
        os.makedirs(self._sglang_lora_cache_root, exist_ok=True)
        normalized = sglang_lora.materialize_normalized_adapter(
            local_path, self._load_base_model_config(), self._sglang_lora_cache_root)
        logger.info(f'sglang LoRA: normalized adapter {local_path} -> {normalized}')
        return normalized

    def _register_lora(self, adapter_path: Optional[str], adapter_name: Optional[str] = None) -> Optional[str]:
        """Register an adapter with sglang and return the name to send as ``lora_path``.

        Blocking wrapper over :meth:`_aregister_lora` for callers outside the event loop (``encode``,
        ``sample_stream``).
        """
        return self._run_in_loop(self._aregister_lora(adapter_path, adapter_name))

    def sample_stream(
        self,
        inputs: Union[InputFeature, Trajectory, Dict[str, Any]],
        sampling_params: Optional[Union[SamplingParams, Dict[str, Any]]] = None,
        adapter_name: str = '',
        adapter_path: Optional[str] = None,
    ):
        """Yield ``(delta_text, finish_reason)`` for a single input, mirroring ``vLLMSampler``.

        Deliberately undecorated: streaming is inherently one request on one engine, so there is
        nothing for ``slice_dp`` to slice, and a generator cannot cross Ray's result boundary.
        """
        if sampling_params is None:
            sampling_params = SamplingParams()
        elif isinstance(sampling_params, dict):
            sampling_params = SamplingParams.from_dict(sampling_params)

        feat = copy_trajectory(inputs)
        if 'input_ids' not in feat:
            if self.template is None:
                raise ValueError('Template not set; pass template= to the sampler')
            feat = self.template.encode_prompt(feat, backend='sglang')
        prompt = engine_input_ids(feat)
        with self._gate().read():
            lora_name = self._register_lora(adapter_path, adapter_name)

            yield from self._iter_in_loop(
                self.engine.generate_stream(
                    prompt=prompt,
                    sampling_params=sampling_params,
                    lora_name=lora_name,
                    image_data=self._extract_image_data(feat),
                ))

    def sample_stream_to_queue(self, queue, inputs, sampling_params=None, adapter_name='', adapter_path=None):
        """Push streaming deltas to a cross-process Ray queue.

        The server's /twinkle/sample_stream route drives the actor through this method (the
        generator itself cannot cross Ray's result boundary); without it the route's stream job
        died with AttributeError and the client saw one error chunk and zero deltas. Mirrors
        ``vLLMSampler.sample_stream_to_queue``.
        """
        from twinkle.utils.streaming import stream_to_queue
        stream_to_queue(self, queue, inputs, sampling_params, adapter_name, adapter_path)

    @remote_function(dispatch='all', collect='first', lazy_collect=False)
    @timed
    def sleep(self, level: int = 1) -> None:
        """Release device memory for colocate mode. Needs ``enable_memory_saver=True``."""
        self._run_in_loop(self.engine.sleep(level))

    @remote_function(dispatch='all', collect='first', lazy_collect=False)
    @timed
    def wake_up(self, tags: List[str] = None) -> None:
        self._run_in_loop(self.engine.wake_up(tags=tags))

    @remote_function(dispatch='all', collect='first')
    def reset_prefix_cache(self):
        self._run_in_loop(self.engine.reset_prefix_cache())

    def _pressure(self) -> float:
        server_args = getattr(getattr(self.engine, 'engine', None), 'server_args', None)
        capacity = getattr(server_args, 'max_running_requests', None) or 0
        if not capacity:
            return 0.0
        return len(self._inflight_request_ids) / capacity

    @remote_function(dispatch='all', lazy_collect=True, offload_blocking=True)
    @timed
    def receive_weights(
        self,
        base_sync_done: bool = False,
        peft_config: dict = None,
        weights=None,
    ):
        """Receive weights from the trainer and stream them into sglang.

        With no ``weights`` argument, the checkpoint engine supplies an async generator from its
        NCCL/HCCL/CUDA IPC transport. A local naive caller can instead provide the model's synchronous
        generator directly. Either iterator is handed straight to :meth:`SGLangEngine.update_weights`,
        which consumes it one tensor at a time into a bucket and forwards each full bucket to sglang.
        Peak extra memory is one bucket rather than a second copy of the model.

        Args:
            base_sync_done: If True, this would be a LoRA-only sync.
            peft_config: PEFT config dict for LoRA adapter loading.
            weights: Optional synchronous/asynchronous weight iterator. If
                omitted, weights are received from the checkpoint engine.

        Raises:
            NotImplementedError: For a LoRA-only sync; see the class docstring.
        """
        if weights is None:
            engine = self._get_or_create_checkpoint_engine()
            weights = engine.receive_weights()

        async def _receive_and_load():
            await self.engine.update_weights(
                weights,  # async/sync generator — not materialised
                peft_config=peft_config,
                base_sync_done=base_sync_done,
            )

        self._run_in_loop(_receive_and_load())

    @remote_function(dispatch='all', collect='first', lazy_collect=False)
    def shutdown(self):
        """Shut down the sglang engine and the background event loop.

        Registered via atexit so it runs on process exit before GC tears objects down in an
        unpredictable order. Idempotent.
        """
        if self._shutdown_called:
            return
        self._shutdown_called = True

        try:
            if getattr(self, 'engine', None) is not None:
                self._run_in_loop(self.engine.shutdown())
        except Exception as e:
            logger.warning(f'SGLangSampler engine shutdown error: {e}')

        try:
            if hasattr(self, '_async_loop') and self._async_loop.is_running():
                self._async_loop.call_soon_threadsafe(self._async_loop.stop)
            if hasattr(self, '_async_thread') and self._async_thread.is_alive():
                self._async_thread.join(timeout=5)
        except Exception as e:
            logger.warning(f'SGLangSampler event loop shutdown error: {e}')
