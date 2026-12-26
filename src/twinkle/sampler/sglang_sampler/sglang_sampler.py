# Copyright (c) ModelScope Contributors. All rights reserved.
import asyncio
import atexit
import json
import numpy as np
import os
import tempfile
import uuid
from typing import Any, Dict, List, Optional

from twinkle import DeviceMesh, get_logger, remote_class, requires
from twinkle.checkpoint_engine import CheckpointEngineMixin
from twinkle.checkpoint_engine.delta.rollout.sglang_mixin import SGLangDeltaSamplerMixin
from twinkle.data_format import PoolingResponse, Trajectory
from twinkle.hub import HubOperation
from twinkle.sampler.base import _EngineSampler
from twinkle.sampler.vllm_sampler.vllm_sampler import SAMPLER_MAX_CONCURRENCY
from twinkle.template.contract import MediaBundle, engine_input_ids
from .decision import DECISION_META_MISSING, decision_layout, option_counts

logger = get_logger()


@remote_class(max_concurrency=SAMPLER_MAX_CONCURRENCY)
class SGLangSampler(_EngineSampler, CheckpointEngineMixin, SGLangDeltaSamplerMixin):
    """An sglang-based sampler using :class:`SGLangEngine`; mirrors :class:`vLLMSampler`.

    :meth:`sleep`/:meth:`wake_up` need ``enable_memory_saver=True`` in ``engine_args``. A LoRA-only
    weight sync is materialized into twinkle's adapter cache and registered, because sglang loads
    adapters from a path rather than from tensors.
    """

    template_backend = 'sglang'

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
        #: path -> the in-flight load task, so concurrent samplers wait instead of using an unloaded name.
        self._lora_loads: Dict[str, asyncio.Task] = {}

        # The engine must be *constructed* on the loop that will drive it, so sglang pins its
        # tokenizer_manager handle loop to that loop (see SGLangEngine's class docstring).
        self._start_async_loop()

        # Engine request ids currently mid-generation, so shutdown / replica removal can abort them.
        # Only touched from ``self._async_loop``.
        self._inflight_request_ids: set = set()

        from .sglang_engine import SGLangEngine, sglang_engine_arg_names
        engine_kwargs = dict(engine_args) if engine_args else {}
        # User-set keys are validated fail-loud BEFORE twinkle's defaults merge in: a typo'd or retired
        # knob the user set on purpose must raise, not warn-and-vanish in the engine's injected-key filter.
        accepted = sglang_engine_arg_names()
        if accepted is not None:
            # The caller spells the resident-adapter cap with vLLM's ``max_loras``; sglang renamed that knob
            # between versions, so map it to the one the installed engine takes. An sglang name the user
            # set explicitly wins.
            if 'max_loras' in engine_kwargs:
                cap = engine_kwargs.pop('max_loras')
                name = next((n for n in ('max_device_loras', 'max_loras_per_batch') if n in accepted), None)
                if name is None:
                    raise RuntimeError('engine_args set max_loras, but the installed sglang takes neither '
                                       'max_device_loras nor max_loras_per_batch.')
                engine_kwargs.setdefault(name, cap)
            own_params = {'tensor_parallel_size', 'data_parallel_size', 'enable_memory_saver'}
            unknown_user_keys = set(engine_kwargs) - accepted - own_params
            if unknown_user_keys:
                raise RuntimeError('engine_args contain keys the installed sglang ServerArgs does not '
                                   f'know: {sorted(unknown_user_keys)}')
        # The delta lane validates its engine-side registration (custom_weight_loader) against
        # the exact kwargs the engine was built with, so keep the post-defaults copy.
        self._sglang_engine_kwargs = engine_kwargs

        # Distinct seed per DP rank, so replicas do not all sample the same continuation;
        # sglang spells this `random_seed`, user-supplied values win.
        self._default_engine_kwargs(engine_kwargs, 'sglang', 'random_seed')

        # Normalize peft target suffixes into sglang's fused module vocabulary, and load the external model
        # package whenever LoRA is on: it carries the module geometry sglang cannot derive by itself
        # (see sglang_lora / sglang_ext_models).
        self._sglang_lora_cache_root = os.path.join(tempfile.gettempdir(), 'twinkle_sglang_lora')
        # The synced adapter's directory is per replica: replicas and concurrent runs share this cache root.
        self._synced_adapter_dir = os.path.join(self._sglang_lora_cache_root, f'synced_{uuid.uuid4().hex}')
        self._base_model_config = None
        self._prepare_sglang_lora_targets(engine_kwargs)

        self.engine: SGLangEngine = self._run_in_loop(self._create_engine_async(SGLangEngine, model_id, engine_kwargs))

        self._shutdown_called = False
        atexit.register(self.shutdown)

    def _load_base_model_config(self) -> Dict[str, Any]:
        """The base model's config.json (text dims / architectures), read once from the hub cache."""
        if self._base_model_config is None:
            local = HubOperation.download_model(model_id_or_path=self.model_id)
            with open(os.path.join(local, 'config.json'), encoding='utf-8') as f:
                self._base_model_config = json.load(f)
        return self._base_model_config

    def _prepare_sglang_lora_targets(self, engine_kwargs: Dict[str, Any]) -> None:
        """Map ``lora_target_modules`` peft suffixes to sglang fused names; enable the external model package.

        sglang reserves LoRA buffers at startup from the geometry its model classes report. The external
        package registers subclasses under the stock architecture names for the geometry sglang cannot
        derive on its own: Qwen3.5 ``in_proj_ba``, and Qwen4's fused projections whose stock class has no
        ``get_hidden_dim`` at all. That second case does not depend on which modules the adapter targets,
        so the package is active whenever LoRA is on, not only when ``in_proj_ba`` is targeted.
        """
        from . import sglang_lora

        targets = engine_kwargs.get('lora_target_modules')
        if isinstance(targets, (list, tuple, set)):
            targets = sglang_lora.normalize_target_modules(targets)
            engine_kwargs['lora_target_modules'] = targets
        if not engine_kwargs.get('enable_lora'):
            return
        # sglang imports the package in every TP worker, before it resolves the model class.
        os.environ['SGLANG_EXTERNAL_MODEL_PACKAGE'] = 'twinkle.sampler.sglang_sampler.sglang_ext_models'
        logger.info('sglang LoRA: activated the external model package (fused GDN geometry)')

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

    def _extract_media(self, feat: Any) -> Optional[List[Any]]:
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

    def _engine_sample(self, prompt_ids, sampling_params, request_id, lora, image_data, feat):
        """``engine.sample`` with sglang's keyword names."""
        lora_name, disable_lora = lora
        return self.engine.sample(
            prompt=prompt_ids,
            sampling_params=sampling_params,
            image_data=image_data,
            lora_name=lora_name,
            disable_lora=disable_lora,
            request_id=request_id,
        )

    async def _resolve_loras(self, adapter_path, adapter_name, adapter_paths, use_base_model, count):
        """One ``(lora_name, disable_lora)`` pair per input.

        ``disable_lora`` is what keeps an explicit base-weight request base: the engine otherwise falls
        back to the adapter a LoRA-only weight sync installed. An unnamed adapter path already registered
        under ``adapter_name`` keeps serving under that name."""
        if use_base_model:
            return [(None, True)] * count
        if adapter_paths is not None:
            return [(await self._aregister_lora(path), path is None) for path in adapter_paths]
        registered = await self._aregister_lora(adapter_path, adapter_name)
        return [(registered or (adapter_name or None), False)] * count

    async def _encode_single(self, feat, pooling_params, lora, image_data):
        """Run a single pooling forward asynchronously, the counterpart of ``_engine_sample``."""
        lora_name, disable_lora = lora
        return await self.engine.encode(
            prompt=engine_input_ids(feat),
            pooling_params=pooling_params,
            image_data=image_data,
            lora_name=lora_name,
            disable_lora=disable_lora,
        )

    async def _encode_batch(self, pooling_params, encoded_inputs, loras) -> Optional[List[PoolingResponse]]:
        """Serve ``task='decision'`` with one request that carries every record; sglang schedules them
        itself. The layout must be built on the rank that encoded the record, never in the caller."""
        if pooling_params.task != 'decision':
            return None
        if any(lora_name for lora_name, _ in loras):
            raise ValueError("task 'decision' takes no adapter: sglang scores the checkpoint weights it "
                             'loaded and serves no per-request LoRA on this route. Merge the adapter first.')
        records = []
        for feat in encoded_inputs:
            meta = feat.get('decision_meta') if isinstance(feat, dict) else None
            if meta is None:
                raise ValueError(DECISION_META_MISSING)
            ids = engine_input_ids(feat)
            family = pooling_params.decision_family
            records.append((ids, decision_layout(family, ids, meta), option_counts(family, meta)))
        logits = await self.engine.encode_decision([ids for ids, _, _ in records], [layout for _, layout, _ in records])
        responses: List[PoolingResponse] = []
        for values, (ids, _, counts) in zip(logits, records):
            if len(values) != sum(counts):
                raise RuntimeError(f'the decision head scored {len(values)} options, but the record has '
                                   f'{sum(counts)} ({counts}); the backend dropped part of the layout.')
            responses.append(
                PoolingResponse(data=values, task='decision', prompt_token_ids=ids, meta={'n_options': counts}))
        return responses

    async def _aregister_lora(self, adapter_path: Optional[str], adapter_name: Optional[str] = None) -> Optional[str]:
        """Async :meth:`_register_lora`: register an adapter on the event loop, return its ``lora_path``.

        Must be awaited directly inside the loop (the blocking wrapper would deadlock). Cached by path:
        re-registering a name is an error; unnamed adapters get generated distinct names. Concurrent
        callers for one path share the in-flight load, so none is handed a name sglang has not loaded.
        """
        if adapter_path is None:
            return None
        if adapter_path in self._registered_loras:
            return self._registered_loras[adapter_path]
        pending = self._lora_loads.get(adapter_path)
        if pending is None:
            # Reserve the name BEFORE the awaits: concurrent registrations of distinct unnamed adapters
            # would otherwise share one name and overwrite each other; a failed load rolls it back.
            lora_name = adapter_name or f'lora_{len(self._registered_loras) + len(self._lora_loads)}'
            pending = asyncio.create_task(self._load_lora_once(adapter_path, lora_name))
            self._lora_loads[adapter_path] = pending
        # sglang rejects a lora_name the engine has not loaded yet, so every caller waits for the load.
        return await asyncio.shield(pending)

    async def _load_lora_once(self, adapter_path: str, lora_name: str) -> str:
        logger.info(f'Loading LoRA {lora_name!r} from {adapter_path}')
        try:
            # Offload the blocking hub download off the event loop; inside the rollback domain so a
            # failed download cannot leave a cached name that was never loaded.
            local_path = await asyncio.to_thread(HubOperation.download_model, model_id_or_path=adapter_path)
            local_path = await asyncio.to_thread(self._normalize_adapter_for_sglang, local_path)
            await self.engine.load_lora_adapter(lora_name=lora_name, lora_path=local_path)
        except BaseException:
            self._lora_loads.pop(adapter_path, None)
            raise
        self._registered_loras[adapter_path] = lora_name
        self._lora_loads.pop(adapter_path, None)
        return lora_name

    def _normalize_adapter_for_sglang(self, local_path: str) -> str:
        """Return a path sglang can load: a normalized copy in a twinkle-owned cache dir when the adapter
        has a regex target_modules or a GDN split; the user's checkpoint is never touched."""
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
        normalized = sglang_lora.materialize_normalized_adapter(local_path, self._load_base_model_config(),
                                                                self._sglang_lora_cache_root)
        logger.info(f'sglang LoRA: normalized adapter {local_path} -> {normalized}')
        return normalized

    def _materialize_synced_adapter(self, tensors: Dict[str, Any], peft_config: Dict[str, Any]) -> str:
        """Write a weight-synced adapter into twinkle's cache and return a path sglang can register.

        sglang loads adapters from a path, so tensors that arrived over the weight-sync channel become a
        peft adapter directory here, re-laid out into sglang's fused layout the same way an adapter
        directory is normalized. The directory is rewritten on every sync and deliberately bypasses the
        adapter cache, whose key ignores weight values and would keep serving the first round's copy.
        """
        from . import sglang_lora

        sglang_lora.write_adapter(self._synced_adapter_dir,
                                  sglang_lora.transform_state_dict(tensors, self._load_base_model_config()),
                                  sglang_lora.normalized_config(peft_config, tensors.keys()))
        logger.info(f'sglang LoRA: materialized synced adapter -> {self._synced_adapter_dir}')
        return self._synced_adapter_dir

    async def _after_receive_weights(self, base_sync_done: bool, peft_config) -> None:
        """Register a LoRA-only sync's adapter and point sampling at it; drop it on a base sync.

        The engine only collects the adapter tensors -- it cannot register them, because sglang loads
        adapters from a path -- so this is where they become an adapter sglang serves. Registering a
        name twice is an error in sglang, so the previous round's adapter is unloaded first.
        """
        engine = self.engine
        tensors = engine.take_pending_lora_tensors()
        previous = engine.synced_lora_name
        if not (base_sync_done and peft_config):
            if previous:
                await engine.unload_lora_adapter(previous)
            engine.synced_lora_name = None
            return
        if not tensors:
            raise RuntimeError('LoRA-only weight sync delivered no adapter tensors')
        if previous:
            await engine.unload_lora_adapter(previous)
        path = await asyncio.to_thread(self._materialize_synced_adapter, tensors, peft_config)
        await engine.load_lora_adapter(lora_name='twinkle_synced_lora', lora_path=path)
        engine.synced_lora_name = 'twinkle_synced_lora'

    def _register_lora(self, adapter_path: Optional[str], adapter_name: Optional[str] = None) -> Optional[str]:
        """Register an adapter and return its ``lora_path`` name; blocking wrapper for callers outside
        the event loop (``sample_stream``)."""
        return self._run_in_loop(self._aregister_lora(adapter_path, adapter_name))

    def _engine_stream(self, feat, sampling_params, adapter_name, adapter_path):
        return self.engine.generate_stream(
            prompt=engine_input_ids(feat),
            sampling_params=sampling_params,
            lora_name=self._register_lora(adapter_path, adapter_name),
            image_data=self._extract_media(feat),
        )

    def _pressure(self) -> float:
        server_args = getattr(getattr(self.engine, 'engine', None), 'server_args', None)
        capacity = getattr(server_args, 'max_running_requests', None) or 0
        if not capacity:
            return 0.0
        return len(self._inflight_request_ids) / capacity
