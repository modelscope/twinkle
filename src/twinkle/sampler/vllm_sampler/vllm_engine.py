# Copyright (c) ModelScope Contributors. All rights reserved.
import asyncio
import contextlib
import inspect
import json
import os
import torch
import uuid
from collections.abc import Mapping
from typing import Any, Dict, List, Optional, Union

from twinkle import get_logger
from twinkle.data_format.sampling import (PoolingParams, PoolingResponse, SampledSequence, SampleResponse, SamplingMask,
                                          SamplingParams, StopReason, pooling_to_list)
from twinkle.sampler.base_engine import BaseSamplerEngine
from twinkle.utils import Platform
from twinkle.utils.framework import Torch

logger = get_logger()

_FINISH_REASON_MAP: dict[str, StopReason] = {
    'stop': 'stop',
    'abort': 'abort',
    'error': 'error',
}


def _map_finish_reason(reason: str | None) -> StopReason:
    if reason is None:
        return 'length'
    return _FINISH_REASON_MAP.get(str(reason), 'length')


def _filter_engine_config(
    engine_config: Dict[str, Any],
    valid_args,
    enable_sampling_replay: bool,
):
    valid_args = set(valid_args)
    invalid_args = set(engine_config) - valid_args
    if enable_sampling_replay and 'enable_return_sampling_mask' in invalid_args:
        raise RuntimeError('Sampling replay requires a vLLM build whose AsyncEngineArgs accepts '
                           'enable_return_sampling_mask')
    filtered_engine_config = {key: value for key, value in engine_config.items() if key in valid_args}
    return filtered_engine_config, invalid_args


def _to_list(value):
    return value.tolist() if hasattr(value, 'tolist') else value


def _as_flat_int_list(values, field_name: str) -> List[int]:
    values = _to_list(values)
    if not isinstance(values, (list, tuple)) or any(isinstance(_to_list(value), (list, tuple)) for value in values):
        raise RuntimeError(f'vLLM sampling mask {field_name} must be a flat integer list')
    return [int(value) for value in values]


def _validate_sampling_mask_csr(token_ids: List[int], offsets: List[int], num_tokens: int) -> None:
    num_rows = len(offsets) - 1
    if num_rows != num_tokens:
        raise RuntimeError(f'vLLM sampling mask has {num_rows} rows for {num_tokens} sampled tokens')
    if not offsets or offsets[0] != 0 or offsets[-1] != len(token_ids):
        raise RuntimeError('vLLM sampling mask has invalid CSR endpoints')
    if any(start >= end for start, end in zip(offsets, offsets[1:])):
        raise RuntimeError('vLLM sampling mask contains an empty or invalid CSR row')


def _parse_flat_csr(raw_token_ids, raw_offsets) -> tuple[List[int], List[int]]:
    return (
        _as_flat_int_list(raw_token_ids, 'token_ids'),
        _as_flat_int_list(raw_offsets, 'offsets'),
    )


def _parse_token_rows(raw_token_ids, num_tokens: int) -> tuple[List[int], List[int]]:
    rows = _to_list(raw_token_ids)
    if not isinstance(rows, (list, tuple)) or len(rows) != num_tokens:
        raise RuntimeError('vLLM sampling mask without offsets must provide one token-id row '
                           'per sampled token')

    token_ids = []
    offsets = [0]
    for row in rows:
        token_row = _as_flat_int_list(row, 'token-id row')
        token_ids.extend(token_row)
        offsets.append(offsets[-1] + len(token_row))
    return token_ids, offsets


def _parse_chunked_csr(raw_token_ids, raw_offsets) -> tuple[List[int], List[int]]:
    token_chunks = _to_list(raw_token_ids)
    offset_chunks = _to_list(raw_offsets)
    if not isinstance(token_chunks, (list, tuple)) or not isinstance(offset_chunks, (list, tuple)) \
            or len(token_chunks) != len(offset_chunks):
        raise RuntimeError('vLLM chunked sampling mask must have matching token-id and offset chunks')

    token_ids = []
    offsets = [0]
    for chunk_idx, (token_chunk, offset_chunk) in enumerate(zip(token_chunks, offset_chunks)):
        chunk_token_ids = _as_flat_int_list(token_chunk, f'token_ids chunk {chunk_idx}')
        chunk_offsets = _as_flat_int_list(offset_chunk, f'offsets chunk {chunk_idx}')
        if (not chunk_offsets or chunk_offsets[0] != 0 or chunk_offsets[-1] != len(chunk_token_ids)
                or any(start >= end for start, end in zip(chunk_offsets, chunk_offsets[1:]))):
            raise RuntimeError(f'vLLM sampling mask chunk {chunk_idx} has invalid CSR offsets')
        base_offset = offsets[-1]
        token_ids.extend(chunk_token_ids)
        offsets.extend(base_offset + offset for offset in chunk_offsets[1:])
    return token_ids, offsets


def _copy_sampling_mask(mask, num_tokens: int, required: bool) -> Optional[SamplingMask]:
    if mask is None:
        if required:
            raise RuntimeError('vLLM output is missing sampling mask while sampling replay is enabled')
        return None

    raw_token_ids = _to_list(mask.token_ids)
    raw_offsets = _to_list(getattr(mask, 'offsets', None))
    if raw_offsets is None:
        token_ids, offsets = _parse_token_rows(raw_token_ids, num_tokens)
    elif any(isinstance(_to_list(offset), (list, tuple)) for offset in raw_offsets):
        # Some vLLM builds preserve local CSR tensors for each output chunk.
        token_ids, offsets = _parse_chunked_csr(raw_token_ids, raw_offsets)
    else:
        token_ids, offsets = _parse_flat_csr(raw_token_ids, raw_offsets)

    _validate_sampling_mask_csr(token_ids, offsets, num_tokens)
    return SamplingMask(token_ids=token_ids, offsets=offsets)


def _token_sampling_params(sampling_params, **kwargs):
    params = sampling_params.to_vllm(**kwargs)
    # Twinkle's logprobs=1 returns only the sampled token; vLLM calls that 0.
    if sampling_params.logprobs == 1:
        params.logprobs = 0
    if not params.stop and not getattr(params, 'bad_words', None):
        params.detokenize = False
    return params


def _set_sampling_replay_output_kind(vllm_params, enable_sampling_replay: bool) -> None:
    """Use the only vLLM output mode that carries the full sampling mask."""
    if not enable_sampling_replay:
        return
    from vllm.sampling_params import RequestOutputKind
    vllm_params.output_kind = RequestOutputKind.FINAL_ONLY


def _validate_sampling_replay_params(sampling_params, extra_kwargs: Dict[str, Any]) -> None:
    """Reject score-changing logits processors that a support mask cannot replay."""
    neutral_values = {
        'repetition_penalty': 1.0,
        'presence_penalty': 0.0,
        'frequency_penalty': 0.0,
        'logit_bias': None,
        'logits_processor': None,
        'logits_processors': None,
    }
    incompatible = []
    for name, neutral in neutral_values.items():
        values = []
        if isinstance(sampling_params, dict):
            if name in sampling_params:
                values.append(sampling_params[name])
        elif hasattr(sampling_params, name):
            values.append(getattr(sampling_params, name))
        if name in extra_kwargs:
            values.append(extra_kwargs[name])

        if neutral is None:
            enabled = any(bool(value) for value in values)
        else:
            enabled = any(value is not None and value != neutral for value in values)
        if enabled:
            incompatible.append(name)

    if incompatible:
        names = ', '.join(incompatible)
        raise ValueError('sampling replay does not support score-changing logits processors; '
                         f'disable these options: {names}')

    if 'top_k' in extra_kwargs:
        top_k = extra_kwargs['top_k']
    elif isinstance(sampling_params, dict):
        top_k = sampling_params.get('top_k')
    else:
        top_k = getattr(sampling_params, 'top_k', None)
    if not isinstance(top_k, int) or top_k <= 0:
        raise ValueError('sampling distribution replay requires top_k > 0 to bound sampling mask size, '
                         'reduce transfer overhead, and avoid potential OOMs')


def get_vllm_max_lora_rank(lora_rank: int) -> int:
    """Get the nearest allowed vLLM LoRA rank."""
    from typing import get_args
    try:
        from vllm.config.lora import MaxLoRARanks
        allowed_ranks = sorted(get_args(MaxLoRARanks))
        for rank in allowed_ranks:
            if lora_rank <= rank:
                return rank
        return allowed_ranks[-1]
    except ImportError:
        # Fallback for older vLLM versions
        return lora_rank


def _lora_request_accepts_is_3d(lora_request_cls) -> bool:
    """Return whether *lora_request_cls* accepts the ``is_3d_lora_weight`` field."""
    struct_fields = getattr(lora_request_cls, '__struct_fields__', None)
    if struct_fields is not None:
        return 'is_3d_lora_weight' in struct_fields
    try:
        params = inspect.signature(lora_request_cls).parameters
    except (TypeError, ValueError):
        return False
    return 'is_3d_lora_weight' in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())


def _check_ascend_lora_engine_config(
    engine_config: dict[str, Any],
    *,
    is_npu: bool | None = None,
    env: Mapping[str, str] | None = None,
    strict: bool = False,
) -> list[str]:
    """Warn (or raise when ``strict=True``) on Ascend NPU vLLM settings that conflict with MoE/graph LoRA."""
    if not engine_config.get('enable_lora', False):
        return []
    if is_npu is None:
        try:
            is_npu = Platform.device_prefix() == 'npu'
        except Exception:
            is_npu = False
    if not is_npu:
        return []

    environ = os.environ if env is None else env
    warnings: list[str] = []

    if engine_config.get('enable_expert_parallel', False):
        additional_config = engine_config.get('additional_config')
        if isinstance(additional_config, str):
            try:
                additional_config = json.loads(additional_config)
            except ValueError:
                additional_config = {}
        fused_mc2 = (
            additional_config.get('enable_fused_mc2') if isinstance(additional_config, dict) else getattr(
                additional_config, 'enable_fused_mc2', None))
        if fused_mc2 != 0:
            warnings.append('Ascend NPU LoRA with enable_expert_parallel=True requires '
                            "additional_config={'enable_fused_mc2': 0}; Fused MC2 is not supported with LoRA.")

    if not engine_config.get('enforce_eager', False):
        compilation_config = engine_config.get('compilation_config')
        if isinstance(compilation_config, str):
            try:
                compilation_config = json.loads(compilation_config)
            except ValueError:
                compilation_config = None
        cudagraph_mode = (
            compilation_config.get('cudagraph_mode') if isinstance(compilation_config, dict) else getattr(
                compilation_config, 'cudagraph_mode', None))
        if cudagraph_mode is not None:
            mode_str = getattr(cudagraph_mode, 'name', None) or str(cudagraph_mode)
            if 'FULL_DECODE_ONLY' in mode_str.upper() and environ.get('VLLM_USE_BREAKABLE_CUDAGRAPH') != '1':
                warnings.append('Ascend NPU LoRA with cudagraph_mode=FULL_DECODE_ONLY and enforce_eager=False '
                                'requires VLLM_USE_BREAKABLE_CUDAGRAPH=1.')

    dp_size = engine_config.get('data_parallel_size', 1)
    if isinstance(dp_size, int) and not isinstance(dp_size, bool) and dp_size > 1:
        warnings.append(f'Ascend NPU LoRA with data_parallel_size={dp_size} does not support routed-expert MoE LoRA '
                        '(requires data_parallel_size=1); attention and shared-expert adapters remain allowed.')

    for message in warnings:
        logger.warning('VLLMEngine: %s', message)
    if strict and warnings:
        bullet_list = '\n- '.join(warnings)
        raise ValueError(f'Invalid Ascend NPU LoRA engine configuration:\n- {bullet_list}')
    return warnings


class VLLMEngine(BaseSamplerEngine):
    """
    A vLLM-based inference engine for RL training.

    This engine uses vLLM v1's AsyncLLM and supports:
    - Tinker-compatible sample() API with logprobs
    - Multi-tenant LoRA adapters for client-server mode
    - Weight synchronization via load_weights (colocated) or device IPC
    - Sleep/wake_up for GPU memory management in colocated training

    Deployment scenarios:
    1. Standalone server (client-server): Multi-tenant, LoRA adapters indexed by URI
    2. Colocated with training (Ray): Single-tenant, weight sync via load_weights
    """

    def _check_delta_availability(self):
        if getattr(self, '_delta_unavailable', False):
            raise RuntimeError('rollout is unavailable until delta synchronization completes a full valid round')

    async def _delta_admitted_outputs(self, generator):
        self._check_delta_availability()
        try:
            async for output in generator:
                yield output
        finally:
            await generator.aclose()

    def __init__(
        self,
        model_id: str,
        *,
        tensor_parallel_size: int = 1,
        gpu_memory_utilization: float = 0.7,
        max_model_len: Optional[int] = None,
        max_num_seqs: int = 256,
        enable_lora: bool = False,
        max_loras: int = 1,
        max_lora_rank: int = 32,
        enable_sleep_mode: bool = False,
        enable_prefix_caching: bool = False,
        enforce_eager: bool = False,
        trust_remote_code: bool = True,
        dtype: str = 'auto',
        quantization: Optional[str] = None,
        load_format: str = 'auto',
        logprobs_mode: Optional[str] = None,
        runner: Optional[str] = None,
        enable_sampling_replay: bool = False,
        **kwargs,
    ):
        from twinkle.hub import HubOperation
        model_id = HubOperation.download_model(model_id)
        self.model_id = model_id
        self.tensor_parallel_size = tensor_parallel_size
        self.gpu_memory_utilization = gpu_memory_utilization
        self.max_model_len = max_model_len
        self.max_num_seqs = max_num_seqs
        self.enable_lora = enable_lora
        self.max_loras = max_loras
        self.max_lora_rank = max_lora_rank
        self.enable_sleep_mode = enable_sleep_mode
        self.enable_prefix_caching = enable_prefix_caching
        self.enforce_eager = enforce_eager
        self.trust_remote_code = trust_remote_code
        self.dtype = dtype
        self.quantization = quantization
        self.load_format = load_format
        self.enable_sampling_replay = enable_sampling_replay
        self.logprobs_mode = 'processed_logprobs' if enable_sampling_replay else (logprobs_mode or 'processed_logprobs')
        self.runner = runner
        self.engine_kwargs = kwargs or {}

        self._lora_request_cache: Dict[str, Any] = {}
        self._lora_load_tasks: Dict[str, asyncio.Task] = {}
        self._next_lora_id = 1

        # Cached LoRARequest for the RL-training synced LoRA.
        # Built lazily by ``refresh_synced_lora()`` after CheckpointEngine
        # finishes a LoRA sync, so ``sample()`` never needs to call
        # ``list_loras()`` per request.
        self._synced_lora_request: Optional[Any] = None

        # The sender owns the reusable bucket and IPC handle across updates.
        self._weight_sender = None

        # defect58 part②: a parent-death pipe keeps every EngineCore subprocess tied to this
        # process -- the kernel closes the write end when THIS process dies (even SIGKILL) and the
        # child exits on EOF, so a dead raylet can no longer strand the GPU's memory.
        from .engine_core_reaper import install_engine_core_parent_watch
        install_engine_core_parent_watch()

        # Initialize engine
        self.engine = self._create_engine()

        # Tokenizer is lazy loaded via get_tokenizer()
        self._tokenizer = None

    def _create_engine(self):
        """Create and return the vLLM engine."""
        os.environ['VLLM_USE_V1'] = '1'
        if self.enable_sampling_replay:
            os.environ['VLLM_USE_V2_MODEL_RUNNER'] = '1'
        # Platform hook: apply hardware vLLM fixes (e.g. vllm_metax) before any vllm
        # import in this process; no-op on platforms without explicit patches.
        Platform.apply_vllm_patch()
        from vllm.engine.arg_utils import AsyncEngineArgs
        from vllm.usage.usage_lib import UsageContext
        from vllm.v1.engine.async_llm import AsyncLLM

        # Build engine config
        engine_config = {
            'model': self.model_id,
            'tensor_parallel_size': self.tensor_parallel_size,
            'gpu_memory_utilization': self.gpu_memory_utilization,
            'max_num_seqs': self.max_num_seqs,
            'trust_remote_code': self.trust_remote_code,
            'enforce_eager': self.enforce_eager,
            'dtype': self.dtype,
            'load_format': self.load_format,
            'disable_log_stats': True,
            'enable_prefix_caching': self.enable_prefix_caching,
        }

        if self.tensor_parallel_size > 1:
            engine_config['distributed_executor_backend'] = 'mp'

        if self.max_model_len is not None:
            engine_config['max_model_len'] = self.max_model_len

        if self.quantization is not None:
            engine_config['quantization'] = self.quantization

        if self.enable_sleep_mode:
            engine_config['enable_sleep_mode'] = True

        # A pooling model (embedding/seq_cls/reranker/reward) is loaded by vLLM as a "pooling" runner,
        # which swaps the LM head for the pooling head and routes requests through ``encode`` instead of
        # ``generate``. logprobs_mode is a generation-only knob and is dropped here so vLLM does not
        # reject it against a pooling model. ``runner`` reaches AsyncEngineArgs through the signature
        # filter below, so an older vLLM that lacks it warns and ignores rather than failing to build.
        if self.runner is not None:
            engine_config['runner'] = self.runner
        if self.logprobs_mode is not None and self.runner != 'pooling':
            engine_config['logprobs_mode'] = self.logprobs_mode

        if self.enable_lora:
            engine_config['enable_lora'] = True
            engine_config['max_loras'] = self.max_loras
            engine_config['max_lora_rank'] = get_vllm_max_lora_rank(self.max_lora_rank)

        # Enable worker extension for weight synchronization
        engine_config['worker_extension_cls'] = (
            'twinkle.sampler.vllm_sampler.vllm_worker_extension.TwinkleWorkerExtension')

        engine_config.update(self.engine_kwargs)
        _check_ascend_lora_engine_config(engine_config)
        weight_transfer = engine_config.get('weight_transfer_config')
        backend = (weight_transfer.get('backend') if isinstance(weight_transfer, dict)
                   else getattr(weight_transfer, 'backend', None))
        if backend == 'twinkle_delta_ipc':
            engine_config.setdefault('enable_sleep_mode', True)
            self.enable_sleep_mode = engine_config['enable_sleep_mode']
            from .delta.transfer_engine import register_twinkle_delta_weight_transfer_engine, require_vllm_delta_support
            require_vllm_delta_support()
            register_twinkle_delta_weight_transfer_engine()
        elif backend == 'twinkle_delta_hccl':
            # Ascend NPU: sleep mode stays opt-in (engine_args / enable_sleep_mode), it is not forced on here.
            from .delta.transfer_engine import (register_twinkle_delta_hccl_weight_transfer_engine,
                                                require_vllm_delta_support)
            require_vllm_delta_support()
            register_twinkle_delta_hccl_weight_transfer_engine()
        if self.enable_sampling_replay:
            engine_config['enable_return_sampling_mask'] = True
            engine_config['logprobs_mode'] = 'processed_logprobs'
        valid_args = inspect.signature(AsyncEngineArgs).parameters.keys()
        # engine_kwargs are the caller's escape hatch into AsyncEngineArgs: a key the installed
        # vLLM does not know is a typo'd knob that would otherwise warn and vanish (the filter
        # below still carries twinkle's own injected keys, which are allowed to warn-and-drop).
        unknown_user_keys = set(self.engine_kwargs or ()) - set(valid_args)
        if unknown_user_keys:
            raise RuntimeError('engine_kwargs contain keys the installed vLLM AsyncEngineArgs does not '
                               f'know: {sorted(unknown_user_keys)}')
        if backend in ('twinkle_delta_ipc', 'twinkle_delta_hccl') and 'weight_transfer_config' not in valid_args:
            raise RuntimeError('delta_sharded requires vLLM AsyncEngineArgs.weight_transfer_config')
        filtered_engine_config, invalid_args = _filter_engine_config(
            engine_config,
            valid_args,
            self.enable_sampling_replay,
        )
        if invalid_args:
            logger.warning(f'VLLMEngine: Filtered out invalid arguments: {invalid_args}')
        # Create engine using vLLM v1 API
        engine_args = AsyncEngineArgs(**filtered_engine_config)
        vllm_config = engine_args.create_engine_config(usage_context=UsageContext.OPENAI_API_SERVER)

        engine = AsyncLLM.from_vllm_config(
            vllm_config=vllm_config,
            usage_context=UsageContext.OPENAI_API_SERVER,
            **self._spec_metrics_engine_kwargs(vllm_config),
        )

        logger.info(f'VLLMEngine initialized: model={self.model_id}')
        return engine

    @staticmethod
    def _spec_metrics_engine_kwargs(vllm_config: Any) -> Dict[str, Any]:
        """Engine kwargs that install the spec-decoding counter logger, when one is needed.

        Only a spec-enabled engine produces the stats, so a plain rollout keeps vLLM's own logging
        path untouched. A vLLM old enough to lack ``stat_loggers`` is not an error: the rollout
        still runs, it just cannot report acceptance (warned once here, not per step).
        """
        if getattr(vllm_config, 'speculative_config', None) is None:
            return {}
        from vllm.v1.engine.async_llm import AsyncLLM

        if 'stat_loggers' not in inspect.signature(AsyncLLM.from_vllm_config).parameters:
            logger.warning('This vLLM build has no AsyncLLM.from_vllm_config(stat_loggers=...): spec-decode '
                           'acceptance metrics will not be collected.')
            return {}
        from .spec_metrics import spec_decode_stat_logger

        return {'stat_loggers': [spec_decode_stat_logger]}

    def spec_decode_metrics(self, reset: bool = True) -> Dict[str, float]:
        """Draft/accept counters since the previous call; empty when spec decoding is off."""
        from .spec_metrics import spec_decode_metrics

        return spec_decode_metrics(reset=reset)

    async def get_tokenizer(self):
        """Get the tokenizer.

        vLLM >=0.19 returns a sync object; older versions return a coroutine.
        """
        if self._tokenizer is None:
            tok = self.engine.get_tokenizer()
            if inspect.isawaitable(tok):
                tok = await tok
            self._tokenizer = tok
        return self._tokenizer

    # =========================================================================
    # Core Sampling API
    # =========================================================================

    async def abort_request(self, request_id: str) -> None:
        """Abort an in-flight request so its ``generate()`` finishes with ``finish_reason='abort'``.

        Used on server shutdown and replica removal. vLLM v1's ``AsyncLLM.abort`` is a
        coroutine; under the hood ``OutputProcessor.abort_requests`` enqueues a final ``RequestOutput`` with
        ``FinishReason.ABORT`` that carries the tokens decoded so far -- and because that output counts as
        finished, it is emitted even in ``FINAL_ONLY`` mode -- so the caller gets ``stop_reason='abort'``
        plus the partial tokens. ``request_id`` is the external id passed to
        :meth:`sample`; aborting one already finished is a harmless no-op.
        """
        if self.engine is None:
            return
        await self.engine.abort(request_id)

    async def sample(self,
                     prompt: Union[List[int], str],
                     sampling_params: Union[SamplingParams, Dict[str, Any]],
                     lora_request: Optional[Any] = None,
                     request_id: Optional[str] = None,
                     priority: int = 0,
                     *,
                     multi_modal_data: Optional[Dict[str, Any]] = None,
                     mm_processor_kwargs: Optional[Dict[str, Any]] = None,
                     disable_lora: bool = False,
                     **kwargs) -> SampleResponse:
        """
        Sample completions from the model.

        Args:
            prompt: Input token IDs or string.
            sampling_params: Sampling parameters (tinker.types.SamplingParams or dict).
            lora_request: LoRARequest for sampling.
            request_id: Optional request ID for tracking.
            priority: Request priority (higher = more urgent).
            multi_modal_data: Optional dict of multimodal data for vLLM
                (e.g. ``{'image': [PIL_Image, ...], 'video': [...]}``)
            mm_processor_kwargs: Optional kwargs forwarded to vLLM's multimodal processor
                (e.g. ``{'do_resize': False}``)

        Returns:
            SampleResponse containing sequences and optionally prompt_logprobs.
        """
        from vllm.inputs import TextPrompt, TokensPrompt

        # Convert to vLLM params
        if self.enable_sampling_replay:
            _validate_sampling_replay_params(sampling_params, kwargs)
        if isinstance(sampling_params, dict):
            sampling_params = SamplingParams.from_dict(sampling_params)
        prompt_logprobs_k = sampling_params.prompt_logprobs or 0
        logprobs = sampling_params.logprobs or 0
        vllm_params = _token_sampling_params(sampling_params, **kwargs)
        _set_sampling_replay_output_kind(vllm_params, self.enable_sampling_replay)

        # Build request
        if request_id is None:
            request_id = uuid.uuid4().hex

        if isinstance(prompt, str):
            prompt = TextPrompt(prompt=prompt)
        else:
            prompt = TokensPrompt(prompt_token_ids=prompt)
        if multi_modal_data:
            prompt['multi_modal_data'] = multi_modal_data
        if mm_processor_kwargs:
            prompt['mm_processor_kwargs'] = mm_processor_kwargs

        if lora_request is not None and not self.enable_lora:
            logger.warning('lora_request provided but enable_lora is '
                           'False — LoRA will be ignored for this request')
            lora_request = None

        if disable_lora:
            lora_request = None
        elif lora_request is None and self._synced_lora_request is not None:
            # RL training path: use the LoRA synced via CheckpointEngine.
            # The request object is cached after the first ``list_loras``
            # check to avoid per-request RPC overhead.
            lora_request = self._synced_lora_request

        self._check_delta_availability()
        generator = self.engine.generate(
            prompt=prompt,
            sampling_params=vllm_params,
            request_id=request_id,
            lora_request=lora_request,
            priority=priority,
        )

        # Get final result
        result = None
        async for output in self._delta_admitted_outputs(generator):
            result = output

        if result is None:
            raise RuntimeError('Sampling did not produce a result')

        # Extract sequences
        sequences = []
        for output in result.outputs:
            token_ids = list(output.token_ids)
            sampling_mask = _copy_sampling_mask(
                getattr(output, 'sampling_mask', None),
                num_tokens=len(token_ids),
                required=self.enable_sampling_replay,
            )

            # Extract logprobs
            seq_logprobs = None
            if output.logprobs is not None:
                seq_logprobs = []
                for i, lp in enumerate(output.logprobs):
                    if i < len(token_ids):
                        tid = token_ids[i]
                        assert tid in lp, (
                            f'Sampled token {tid} not found in logprobs at position {i}. '
                            f'Available tokens: {list(lp.keys())}'
                        )
                        entries = [(tid, lp[tid].logprob)]
                        if logprobs != 1:
                            sorted_items = sorted(lp.items(), key=lambda x: -(x[1].logprob))[:logprobs]
                            entries.extend(
                                (candidate, item.logprob) for candidate, item in sorted_items if candidate != tid
                            )
                        seq_logprobs.append(entries)

            stop_reason: StopReason = _map_finish_reason(output.finish_reason)

            # vLLM's detokenizer already applied the stop-string trim to ``output.text`` (an excluded
            # stop is cut from the text, while ``output.token_ids`` keeps every sampled id). Carry that
            # trimmed text as ``decoded`` so the excluded stop is honoured decoded-only -- the complete
            # trajectory's token ids stay intact. When nothing forced detokenization (no stop/bad_words)
            # ``output.text`` is empty and the template decodes the tokens downstream instead.
            decoded_text = output.text if getattr(vllm_params, 'detokenize', False) else None

            routed_experts = getattr(output, 'routed_experts', None)
            sequences.append(
                SampledSequence(
                    stop_reason=stop_reason,
                    tokens=token_ids,
                    logprobs=seq_logprobs,
                    decoded=decoded_text,
                    routed_experts=routed_experts,
                    sampling_masks=sampling_mask,
                ))

        # Extract prompt logprobs if requested
        result_prompt_logprobs = None
        result_topk_prompt_logprobs = None
        if sampling_params.prompt_logprobs is not None and result.prompt_logprobs is not None:
            result_prompt_logprobs = []
            result_topk_prompt_logprobs = []

            for i, lp_dict in enumerate(result.prompt_logprobs):
                if lp_dict is None:
                    result_prompt_logprobs.append(None)
                    result_topk_prompt_logprobs.append(None)
                    continue

                # Get logprob for the actual token
                if i < len(result.prompt_token_ids):
                    token_id = result.prompt_token_ids[i]
                    if token_id in lp_dict:
                        lp_obj = lp_dict[token_id]
                        result_prompt_logprobs.append(lp_obj.logprob)
                    else:
                        result_prompt_logprobs.append(None)
                else:
                    result_prompt_logprobs.append(None)

                # Get top-k logprobs
                sorted_items = sorted(lp_dict.items(), key=lambda x: -(x[1].logprob))[:prompt_logprobs_k]
                result_topk_prompt_logprobs.append([(tid, lp_obj.logprob) for tid, lp_obj in sorted_items])
        return SampleResponse(
            sequences=sequences,
            prompt_token_ids=result.prompt_token_ids,
            prompt_logprobs=result_prompt_logprobs,
            topk_prompt_logprobs=result_topk_prompt_logprobs,
        )

    async def _supported_pooling_tasks(self):
        """Pooling tasks this engine's model supports, or None when the engine cannot report them.

        vLLM v1 AsyncLLM exposes the cached ``get_supported_tasks``; older engines lack it, so the
        caller leaves the request task untouched rather than guessing a backend mapping.
        """
        getter = getattr(self.engine, 'get_supported_tasks', None)
        if getter is None:
            return None
        return await getter()

    async def encode(self,
                     prompt: Union[List[int], str],
                     pooling_params: Optional[Union[PoolingParams, Dict[str, Any]]] = None,
                     request_id: Optional[str] = None,
                     priority: int = 0,
                     *,
                     lora_request: Optional[Any] = None,
                     multi_modal_data: Optional[Dict[str, Any]] = None,
                     mm_processor_kwargs: Optional[Dict[str, Any]] = None,
                     **kwargs) -> PoolingResponse:
        """Run a pooling forward (embedding / classify) and return the pooled output.

        The pooling counterpart of :meth:`sample`. It requires the engine to have been built as a
        pooling runner (``runner='pooling'``); against a generation engine vLLM has no pooling head to
        run and raises. ``encode`` returns an async generator just like ``generate``, so the final
        ``PoolingRequestOutput`` is drained the same way and its ``outputs.data`` tensor flattened.

        Args:
            prompt: Input token IDs or a string.
            pooling_params: Which head to run and how to post-process it. Defaults to a plain embedding.
            request_id: Optional request ID for tracking.
            priority: Request priority (higher = more urgent).
            lora_request: LoRARequest for multi-tenant pooling adapters.
            multi_modal_data: Optional multimodal data for a multimodal embedding model.
            mm_processor_kwargs: Optional kwargs forwarded to vLLM's multimodal processor.
        """
        from vllm.inputs import TextPrompt, TokensPrompt

        if pooling_params is None:
            pooling_params = PoolingParams()
        elif isinstance(pooling_params, dict):
            pooling_params = PoolingParams.from_dict(pooling_params)
        # Some reward architectures (e.g. vLLM's native InternLM2ForRewardModel) build a
        # token_classify pooler and reject task='classify' ("Unsupported task: 'classify'"). Map the
        # classify request onto token_classify for such engines and read the reward off the last
        # prompt token's row below; engines that support classify natively are left untouched.
        backend_task = None
        if pooling_params.task == "classify":
            supported = await self._supported_pooling_tasks()
            if supported is not None and "classify" not in supported and "token_classify" in supported:
                backend_task = "token_classify"
        vllm_pooling = pooling_params.to_vllm(task=backend_task, **kwargs)

        if request_id is None:
            request_id = uuid.uuid4().hex

        prompt_token_ids = None
        if isinstance(prompt, str):
            prompt_obj = TextPrompt(prompt=prompt)
        else:
            prompt_token_ids = list(prompt)
            prompt_obj = TokensPrompt(prompt_token_ids=prompt_token_ids)
        if multi_modal_data:
            prompt_obj['multi_modal_data'] = multi_modal_data
        if mm_processor_kwargs:
            prompt_obj['mm_processor_kwargs'] = mm_processor_kwargs

        if lora_request is not None and not self.enable_lora:
            logger.warning('lora_request provided but enable_lora is False — LoRA will be ignored for '
                           'this pooling request')
            lora_request = None

        self._check_delta_availability()
        generator = self.engine.encode(
            prompt=prompt_obj,
            pooling_params=vllm_pooling,
            request_id=request_id,
            lora_request=lora_request,
            priority=priority,
        )

        result = None
        async for output in self._delta_admitted_outputs(generator):
            result = output
        if result is None:
            raise RuntimeError('Pooling encode did not produce a result')

        raw = result.outputs.data
        if backend_task == "token_classify":
            # token_classify returns one row per prompt token ([T, C]); the classify/reward readout
            # is the LAST prompt token's row -- the position a sequence-classification head scores.
            raw = raw[-1]
        data = pooling_to_list(raw, normalize=pooling_params.normalize)
        return PoolingResponse(data=data, task=pooling_params.task, prompt_token_ids=prompt_token_ids)

    async def generate_stream(self,
                              prompt: Union[List[int], str],
                              sampling_params: Union[SamplingParams, Dict[str, Any]],
                              lora_request: Optional[Any] = None,
                              request_id: Optional[str] = None,
                              priority: int = 0,
                              *,
                              disable_lora: bool = False,
                              multi_modal_data: Optional[Dict[str, Any]] = None,
                              mm_processor_kwargs: Optional[Dict[str, Any]] = None,
                              **kwargs):
        """Stream token deltas as they are generated.

        Yields:
            (delta_text: str, finish_reason: str | None) tuples. The final
            yield has a non-None finish_reason ('stop' or 'length').
        """
        from vllm.inputs import TextPrompt, TokensPrompt
        from vllm.sampling_params import RequestOutputKind

        if isinstance(sampling_params, dict):
            sampling_params = SamplingParams.from_dict(sampling_params)
        vllm_params = sampling_params.to_vllm(**kwargs)
        vllm_params.output_kind = RequestOutputKind.DELTA

        if request_id is None:
            request_id = uuid.uuid4().hex

        if isinstance(prompt, str):
            prompt = TextPrompt(prompt=prompt)
        else:
            prompt = TokensPrompt(prompt_token_ids=prompt)
        # Same attachment convention as sample(): multimodal payloads ride on the
        # prompt object itself -- without them vLLM never expands the media
        # placeholders and the model only sees the un-expanded prompt tokens.
        if multi_modal_data:
            prompt['multi_modal_data'] = multi_modal_data
        if mm_processor_kwargs:
            prompt['mm_processor_kwargs'] = mm_processor_kwargs

        if lora_request is not None and not self.enable_lora:
            lora_request = None

        if disable_lora:
            lora_request = None
        elif lora_request is None and self._synced_lora_request is not None:
            lora_request = self._synced_lora_request

        self._check_delta_availability()
        generator = self.engine.generate(
            prompt=prompt,
            sampling_params=vllm_params,
            request_id=request_id,
            lora_request=lora_request,
            priority=priority,
        )

        tokenizer = await self.get_tokenizer()
        async with contextlib.aclosing(self._delta_admitted_outputs(generator)) as outputs:
            async for output in outputs:
                for comp_output in output.outputs:
                    delta_token_ids = list(comp_output.token_ids)
                    delta_text = tokenizer.decode(delta_token_ids, skip_special_tokens=True) if delta_token_ids else ''
                    finish_reason: Optional[str] = None
                    if comp_output.finish_reason is not None:
                        finish_reason = _map_finish_reason(comp_output.finish_reason)
                    yield delta_text, finish_reason

    # -----------------------------------------------------------------
    # RL-training synced LoRA helpers
    # -----------------------------------------------------------------

    async def refresh_synced_lora(self) -> None:
        """Refresh the cached LoRARequest for the RL-training synced LoRA.

        Called by ``vLLMSampler.receive_weights`` after a successful LoRA
        sync via CheckpointEngine.  Subsequent ``sample()`` calls will use
        the cached request object without any ``list_loras()`` RPC.
        """
        from vllm.lora.request import LoRARequest

        from twinkle.sampler.vllm_sampler.vllm_worker_extension import VLLM_LORA_INT_ID, VLLM_LORA_NAME, VLLM_LORA_PATH
        loaded = await self.engine.list_loras()
        if VLLM_LORA_INT_ID in loaded:
            self._synced_lora_request = LoRARequest(
                lora_name=VLLM_LORA_NAME,
                lora_int_id=VLLM_LORA_INT_ID,
                lora_path=VLLM_LORA_PATH,
            )
        else:
            self._synced_lora_request = None

    def invalidate_synced_lora(self) -> None:
        """Clear the cached synced LoRA request.

        Called before a new base-model weight sync that replaces the model
        weights (invalidating any previously loaded LoRA).
        """
        self._synced_lora_request = None

    def _generate_lora_id(self) -> int:
        """Generate a unique LoRA int ID."""
        lora_id = self._next_lora_id
        self._next_lora_id += 1
        return lora_id

    async def _get_or_load_lora(
        self,
        lora_path: str,
    ):
        """Get or load a LoRA adapter from *lora_path*.

        Args:
            lora_path: Resolved filesystem path to the LoRA adapter directory.

        Returns:
            ``LoRARequest``; loading problems raise (see :meth:`_load_lora`).
        """
        if lora_path in self._lora_request_cache:
            logger.debug(f'Using cached LoRA request for {lora_path}')
            return self._lora_request_cache[lora_path]

        load_task = self._lora_load_tasks.get(lora_path)
        if load_task is None:
            load_task = asyncio.create_task(self._load_lora(lora_path))
            self._lora_load_tasks[lora_path] = load_task
        try:
            lora_request = await load_task
        finally:
            if self._lora_load_tasks.get(lora_path) is load_task:
                self._lora_load_tasks.pop(lora_path)
        if lora_request is not None:
            self._lora_request_cache[lora_path] = lora_request
        return lora_request

    async def _load_lora(self, lora_path: str):
        from vllm.lora.request import LoRARequest

        from twinkle.patch.vllm_lora_weights import infer_is_3d_lora_weight

        # Fail loudly, matching the sglang side: a silent None here means the sampler keeps serving
        # BASE weights -- an RL policy rollout would train on a different model than it samples.
        if not os.path.exists(lora_path):
            raise FileNotFoundError(f'LoRA path does not exist: {lora_path}')

        config_path = os.path.join(lora_path, 'adapter_config.json')
        if not os.path.exists(config_path):
            raise FileNotFoundError(f'adapter_config.json not found in {lora_path}')

        lora_int_id = self._generate_lora_id()
        lora_name = str(lora_int_id)

        is_3d_lora_weight = infer_is_3d_lora_weight(lora_path=lora_path)
        lora_kwargs: dict[str, Any] = {
            'lora_name': lora_name,
            'lora_int_id': lora_int_id,
            'lora_path': lora_path,
        }
        if _lora_request_accepts_is_3d(LoRARequest):
            lora_kwargs['is_3d_lora_weight'] = is_3d_lora_weight
        elif is_3d_lora_weight:
            logger.warning(
                'Adapter at %s requires is_3d_lora_weight=True, '
                'but installed vLLM LoRARequest does not accept is_3d_lora_weight',
                lora_path,
            )

        lora_request = LoRARequest(**lora_kwargs)

        logger.info(f'Loading LoRA from {lora_path}')
        try:
            await self.engine.add_lora(lora_request)
        except Exception as e:
            raise RuntimeError(f'Failed to load LoRA from {lora_path}: {e}') from e
        return lora_request

    async def unload_lora_paths(self, adapter_paths: list[str]) -> None:
        """Evict selected LoRA requests without requiring their files to exist."""
        for adapter_path in adapter_paths:
            normalized = os.path.abspath(os.path.expanduser(adapter_path))
            request = self._lora_request_cache.pop(normalized, None)
            if request is None:
                request = self._lora_request_cache.pop(adapter_path, None)
            load_task = self._lora_load_tasks.pop(normalized, None)
            if load_task is None:
                load_task = self._lora_load_tasks.pop(adapter_path, None)
            if load_task is not None and not load_task.done():
                load_task.cancel()
                await asyncio.gather(load_task, return_exceptions=True)
            elif request is None and load_task is not None:
                try:
                    request = load_task.result()
                except (asyncio.CancelledError, Exception):
                    request = None
            if request is None:
                continue
            try:
                result = self.engine.remove_lora(request.lora_int_id)
                if inspect.isawaitable(result):
                    await result
            except Exception as exc:
                logger.warning('Failed to unload LoRA %s: %s', adapter_path, exc)

    async def sleep(self, level: int = 2) -> None:
        """Release colocated vLLM memory. Matches the installed vLLM levels.

        0 leaves the engine resident (swift v4: do not sleep). 1 offloads weights to CPU and
        discards the KV cache. 2 discards weights and KV; vLLM keeps named buffers.
        """
        if int(level) <= 0:
            return
        if not self.enable_sleep_mode:
            logger.warning('sleep_mode not enabled, skipping sleep')
            return

        await self.engine.sleep(level=level)
        logger.debug(f'Engine sleeping at level {level}')

    async def wake_up(self, tags: Optional[List[str]] = None) -> None:
        """
        Resume weights and/or KV cache to GPU memory.

        Used in colocated mode before inference.

        Args:
            tags: What to resume. Options: ['weights', 'kv_cache'].
                  If None, resumes both.
            reload_weights: If True and level 2 sleep was used (weights discarded),
                  reload weights from disk via collective_rpc("reload_weights").

        """
        if not self.enable_sleep_mode:
            logger.warning('sleep_mode not enabled, skipping wake_up')
            return

        if tags is None:
            tags = ['weights', 'kv_cache']

        await self.engine.wake_up(tags=tags)

        logger.debug(f'Engine waking up with tags: {tags}')

    async def reset_prefix_cache(self) -> None:
        await self.engine.reset_prefix_cache()

    async def reset_mm_cache(self) -> None:
        """Clear the multimodal processor cache and profiling dummy data.

        Should be called once after engine initialization to free memory
        used by dummy inputs during vLLM profiling (dummy run).  Also
        clears the mm_processor_cache so that subsequent requests are
        processed fresh.
        """
        await self.engine.reset_mm_cache()

    async def reset_encoder_cache(self) -> None:
        """Clear the GPU-side vision encoder embedding cache.

        Must be called after model weights are updated (e.g. via
        ``receive_weights``) to ensure stale embeddings computed with
        old weights are not reused for the same images.

        Requires vLLM >= 0.16.
        """
        if not hasattr(self.engine, 'reset_encoder_cache'):
            return
        await self.engine.reset_encoder_cache()

    async def get_state_keys(self) -> List[str]:
        results = await self.engine.collective_rpc('get_state_keys')
        all_keys = set()
        for r in results:
            all_keys.update(r)
        return list(all_keys)

    async def update_weights(self, weights, **kwargs) -> None:
        """Stream local/checkpoint-engine weights through the shared IPC sender."""
        from .weight_transfer import VLLMWeightSender

        sender = getattr(self, '_weight_sender', None)
        if sender is None:
            sender = self._weight_sender = VLLMWeightSender(self.engine)
        await sender.update_weights(weights, **kwargs)

    async def shutdown(self) -> None:
        """Shutdown the vLLM engine and release all resources.

        This method should be called before the process exits to ensure
        proper cleanup of the vLLM AsyncLLM engine and its subprocesses.
        """
        import gc

        logger.info('Shutting down VLLMEngine...')

        self._weight_sender = None

        if self.engine is not None:
            try:
                # vLLM v1 AsyncLLM has shutdown() method. It is synchronous on vLLM>=0.23 (returns
                # None) but was a coroutine on older versions, so only await an awaitable result --
                # blindly awaiting the sync return raises "NoneType can't be used in 'await'".
                if hasattr(self.engine, 'shutdown'):
                    result = self.engine.shutdown()
                    if inspect.isawaitable(result):
                        await result
                elif hasattr(self.engine, 'engine_core'):
                    # For older versions, try to stop engine core
                    if hasattr(self.engine.engine_core, 'shutdown'):
                        result = self.engine.engine_core.shutdown()
                        if inspect.isawaitable(result):
                            await result
            except Exception as e:
                logger.warning(f'Error during engine shutdown: {e}')
            finally:
                self.engine = None

        # Clear LoRA state
        self._lora_request_cache.clear()

        # Force garbage collection
        gc.collect()

        Torch.empty_cache()
        Torch.ipc_collect()

        logger.info('VLLMEngine shutdown complete')
