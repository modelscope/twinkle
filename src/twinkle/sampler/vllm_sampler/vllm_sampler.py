# Copyright (c) ModelScope Contributors. All rights reserved.
import atexit
import numpy as np
import os
from typing import Any, Dict, List, Optional

from twinkle import DeviceMesh, get_logger, remote_class, remote_function, requires
from twinkle.checkpoint_engine import CheckpointEngineMixin
from twinkle.checkpoint_engine.delta.rollout.mixin import VLLMDeltaSamplerMixin
from twinkle.data_format import Trajectory
from twinkle.hub import HubOperation
from twinkle.perf import timed
from twinkle.sampler import generation
from twinkle.sampler.base import _EngineSampler
from twinkle.template.contract import MediaBundle, engine_input_ids
from twinkle.utils import FullWeightLoadError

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
class vLLMSampler(_EngineSampler, CheckpointEngineMixin, VLLMDeltaSamplerMixin):
    """A vLLM-based sampler using VLLMEngine (AsyncLLM); tensor parallelism follows the visible GPUs
    unless set explicitly."""

    template_backend = 'vllm'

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

        self._default_engine_kwargs(engine_kwargs, 'vLLM', 'seed')

        # Create engine in the background event loop so all async operations
        # (including vLLM's internal background tasks) run in the same loop
        self.engine: VLLMEngine = self._run_in_loop(self._create_engine_async(VLLMEngine, model_id, engine_kwargs))
        # fix: On NPU, monkey_patch_model can trigger Triton compatibility errors and abort sampler init.
        # The patch is still applied unconditionally; a real NPU skip needs a platform branch here.
        self._run_in_loop(self.engine.engine.collective_rpc('monkey_patch_model'))

        VLLMLoraWeights()(self)

        self._shutdown_called = False
        atexit.register(self.shutdown)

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

    def _extract_media(self, feat: Any) -> Optional[Dict[str, Any]]:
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

    def _engine_sample(self, prompt_ids, sampling_params, request_id, lora, multi_modal_data, feat):
        """``engine.sample`` with vLLM's keyword names; ``lora`` is the ``(lora_request, disable_lora)`` pair
        :meth:`_resolve_loras` handed out."""
        lora_request, disable_lora = lora
        return self.engine.sample(
            prompt=prompt_ids,
            sampling_params=sampling_params,
            lora_request=lora_request,
            multi_modal_data=multi_modal_data,
            mm_processor_kwargs=feat.get('mm_processor_kwargs'),
            disable_lora=disable_lora,
            request_id=request_id,
        )

    async def _encode_single(self, feat, pooling_params, lora, multi_modal_data):
        """Run a single pooling forward asynchronously, the counterpart of ``_engine_sample``.

        ``task='decision'`` takes its own route: the engine's native decision head is scored without a LoRA
        request and its raw logits come back untouched."""
        if pooling_params.task == 'decision':
            return await self._encode_decision_single(feat, pooling_params)
        lora_request, _disable_lora = lora
        return await self.engine.encode(
            prompt=engine_input_ids(feat),
            pooling_params=pooling_params,
            lora_request=lora_request,
            multi_modal_data=multi_modal_data,
            mm_processor_kwargs=feat.get('mm_processor_kwargs'),
        )

    async def _encode_batch(self, pooling_params, encoded_inputs, loras):
        """``task='decision'`` is scored record by record on the engine's native decision head, so this
        only validates the route and returns ``None`` to send every input through ``_encode_single``."""
        if pooling_params.task != 'decision':
            return None
        from .decision import VLLM_DECISION_FAMILIES

        if pooling_params.decision_family not in VLLM_DECISION_FAMILIES:
            raise NotImplementedError(
                f'vLLM has no native pooler for decision family {pooling_params.decision_family!r}; the '
                f'families it serves natively are {", ".join(VLLM_DECISION_FAMILIES)}. Use the SGLang '
                'sampler for kev, or the transformers forward.')
        if any(lora_request for lora_request, _disable_lora in loras):
            raise ValueError("task 'decision' takes no adapter: the engine scores the decision head it "
                             'loaded with the checkpoint and serves no per-request LoRA on this route. '
                             'Merge the adapter first.')
        return None

    async def _encode_decision_single(self, feat, pooling_params):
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

    async def _resolve_loras(self, adapter_path, adapter_name, adapter_paths, use_base_model, count):
        """``disable_lora`` is vLLM's switch for sampling from the base model while an adapter is loaded."""
        if adapter_paths is not None:
            lora_requests = [await self._aload_lora(path) for path in adapter_paths]
        else:
            lora_requests = [await self._aload_lora(adapter_path)] * count
        return [(lora_request, use_base_model) for lora_request in lora_requests]

    def _engine_stream(self, feat, sampling_params, adapter_name, adapter_path):
        lora_request = self._load_lora(adapter_path)
        # Mirrors the batched sample() seam: the media bundle travels alongside the token ids, or the
        # placeholders never expand and the model answers blind.
        return self.engine.generate_stream(
            prompt=engine_input_ids(feat),
            sampling_params=sampling_params,
            lora_request=lora_request,
            multi_modal_data=self._extract_media(feat),
            mm_processor_kwargs=feat.get('mm_processor_kwargs') if isinstance(feat, dict) else None,
        )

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
        if getattr(self.engine, 'is_sleeping', False):
            # KV-cache/weight cumem pages still asleep: resuming now runs queued generates against
            # unmapped VA. EngineCore.wake_up resumes the scheduler once all tags are resident.
            return
        self._run_in_loop(self.engine.engine.resume_generation())

    def _pressure(self) -> float:
        capacity = getattr(self.engine, 'max_num_seqs', None) or 0
        if not capacity:
            return 0.0
        return len(self._inflight_request_ids) / capacity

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

    async def _after_receive_weights(self, base_sync_done, peft_config):
        # After a LoRA sync, refresh the cached LoRARequest in engine so that sample() can use it
        # without per-request list_loras RPC. A base-model sync invalidates any previously synced LoRA.
        if base_sync_done and peft_config:
            await self.engine.refresh_synced_lora()
        elif not base_sync_done:
            self.engine.invalidate_synced_lora()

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
