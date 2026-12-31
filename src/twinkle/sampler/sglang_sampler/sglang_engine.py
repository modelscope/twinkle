# Copyright (c) ModelScope Contributors. All rights reserved.
import inspect
import torch
from functools import lru_cache
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from twinkle import Platform, get_logger, requires
from twinkle.data_format.sampling import (PoolingParams, PoolingResponse, SampledSequence, SampleResponse,
                                          SamplingParams, StopReason, pooling_to_list)
from twinkle.sampler.base_engine import BaseSamplerEngine
from .weight_sync import (DELTA_STREAM_END_MARKER, DELTA_STREAM_START_MARKER, WeightUpdateSession,
                          assemble_atomic_units_async, atomic_group_specs)

logger = get_logger()

# What sglang reports as a finish reason, in twinkle's vocabulary. sglang gives either a bare string or
# a dict whose `type` holds one of these.
_FINISH_REASONS: Dict[str, StopReason] = {
    'stop': 'stop',
    'eos_token': 'stop',
    'stop_str': 'stop',
    'length': 'length',
    'abort': 'abort',
}


def sglang_engine_arg_names() -> Optional[set]:
    """Names of the engine arguments the installed sglang accepts, or ``None`` only when sglang is not
    importable; a probe erroring for any other reason must raise, not disable downstream checks."""
    try:
        from sglang.srt.server_args import ServerArgs
    except ImportError:
        return None
    accepted = set(getattr(ServerArgs, '__annotations__', {}) or {})
    try:
        accepted |= set(inspect.signature(ServerArgs).parameters)
    except (TypeError, ValueError):
        pass
    return accepted or None


@lru_cache(maxsize=1)
def _generate_request_field_names() -> frozenset[str]:
    from sglang.srt.managers.io_struct import GenerateReqInput

    return frozenset(getattr(GenerateReqInput, '__annotations__', {}) or {})


class SGLangEngine(BaseSamplerEngine):
    """Token-level inference on sglang's offline engine: token ids in, SampleResponse out.

    Every request goes through ``engine.tokenizer_manager``, not ``sglang.Engine``'s sync wrappers
    (they call ``run_until_complete`` and fail on an already-running loop). **Build this engine inside
    the event loop that will drive it**, or requests deadlock against a handle loop attached elsewhere.
    Sleep/wake require ``enable_memory_saver=True`` at startup.
    """

    # Class-level default so lightweight engine doubles created with object.__new__ keep working.
    pipeline_parallel_size = 1

    def __init__(
        self,
        model_id: str,
        tensor_parallel_size: int = 1,
        data_parallel_size: int = 1,
        enable_memory_saver: bool = False,
        **engine_kwargs,
    ):
        """Start the sglang engine.

        Args:
            model_id: Model path or hub id, passed as sglang's ``model_path``.
            tensor_parallel_size: sglang's ``tp_size``.
            data_parallel_size: sglang's ``dp_size``. Note this is sglang-internal data parallelism,
                distinct from the data parallelism twinkle does across sampler actors.
            enable_memory_saver: Required for :meth:`sleep`/:meth:`wake_up` to do anything.
            **engine_kwargs: Passed through to ``sglang.Engine``.
        """
        requires('sglang')
        import sglang as sgl

        from twinkle.hub import HubOperation

        # sglang reads model_path itself and treats an unknown scheme as a remote-connector type,
        # so a hub id has to become a local directory here, exactly as the vLLM engine does.
        model_id = HubOperation.download_model(model_id)
        self.model_id = model_id
        self.tensor_parallel_size = tensor_parallel_size
        self.pipeline_parallel_size = int(engine_kwargs.get('pp_size', 1))
        self._tokenizer = None
        self._memory_saver_enabled = enable_memory_saver
        # Which memory regions sleep() gave up, so wake_up() can ask for exactly those back.
        self._offloaded_tags: List[str] = []
        # The adapter a LoRA-only weight sync installed; sample()/encode() fall back to it when the
        # caller names none. None once a base sync invalidated it.
        self.synced_lora_name: Optional[str] = None
        # Tensors of an in-flight LoRA-only sync, handed to the sampler through take_pending_lora_tensors.
        self._pending_lora_tensors: Optional[Dict[str, torch.Tensor]] = None

        if engine_kwargs.get('enable_lora'):
            # FusedMoEWithLoRA reads the base experts' quant info through get_moe_quant_info, which
            # only the triton MoE runner implements; every other runner raises NotImplementedError
            # while the LoRA manager wraps the experts. An explicit caller value still wins.
            engine_kwargs.setdefault('moe_runner_backend', 'triton')
        kwargs = dict(
            model_path=model_id,
            tp_size=tensor_parallel_size,
            dp_size=data_parallel_size,
            enable_memory_saver=enable_memory_saver,
            **self._accepted_engine_kwargs(engine_kwargs),
        )
        logger.info(f'Creating sglang Engine: tp_size={tensor_parallel_size}, dp_size={data_parallel_size}')
        self.engine = sgl.Engine(**kwargs)

    @staticmethod
    def _accepted_engine_kwargs(engine_kwargs: Dict[str, Any]) -> Dict[str, Any]:
        """The caller's passthrough args minus ones the installed sglang does not accept (retired/renamed knobs).

        Warn-and-drop applies to twinkle-injected/defaulted keys only; user-set keys are validated
        fail-loud by SGLangSampler before the merge.
        """
        accepted = sglang_engine_arg_names()
        if accepted is None:
            return dict(engine_kwargs)
        unknown = sorted(key for key in engine_kwargs if key not in accepted)
        if unknown:
            import sglang
            logger.warning(f'sglang {getattr(sglang, "__version__", "?")} does not accept engine argument(s) '
                           f'{unknown}; dropping them. These are retired or renamed knobs, and one left at its '
                           'config default must not stop the engine from starting.')
        return {key: value for key, value in engine_kwargs.items() if key not in unknown}

    @property
    def _manager(self):
        """sglang's tokenizer_manager, where the awaitable form of every request lives (see class docstring)."""
        return self.engine.tokenizer_manager

    def _hf_config(self) -> Any:
        model_config = getattr(self._manager, 'model_config', None)
        return getattr(model_config, 'hf_config', model_config)

    async def get_tokenizer(self):
        if self._tokenizer is None:
            tokenizer = getattr(self.engine, 'tokenizer_manager', None)
            tokenizer = getattr(tokenizer, 'tokenizer', None)
            if tokenizer is None:
                from transformers import AutoTokenizer
                tokenizer = AutoTokenizer.from_pretrained(self.model_id, trust_remote_code=True)
            self._tokenizer = tokenizer
        return self._tokenizer

    async def _prompt_token_ids(self, outputs, requested_ids, first_meta, prompt) -> List[int]:
        returned_ids = next(
            (output.get('prompt_token_ids')
             for output in outputs if isinstance(output, dict) and output.get('prompt_token_ids') is not None), None)
        if returned_ids is not None:
            return list(returned_ids)
        if requested_ids is None:
            tokenizer = await self.get_tokenizer()
            return tokenizer.encode(prompt, add_special_tokens=False)
        # Older SGLang without return_prompt_token_ids: recover media-expanded ids from input logprobs.
        prompt_logprobs = first_meta.get('input_token_logprobs') or []
        if prompt_logprobs and len(prompt_logprobs) != len(requested_ids):
            expanded = [int(entry[1]) for entry in prompt_logprobs if len(entry) > 1 and entry[1] is not None]
            if len(expanded) == len(prompt_logprobs):
                return expanded
        return requested_ids

    # Core Sampling API

    async def abort_request(self, request_id: str) -> None:
        """Abort an in-flight request (``rid`` from :meth:`sample`); it returns finish reason ``'abort'`` + partial
        tokens.

        sglang's abort API is sync in some releases and a coroutine in others, so await only an
        awaitable result -- awaiting a sync abort's ``None`` raises ``TypeError``.
        """
        abort = getattr(self._manager, 'abort_request', None)
        if abort is None:
            raise NotImplementedError('this sglang build exposes no tokenizer_manager.abort_request; '
                                      'partial rollout (interrupt/resume) requires it')
        result = abort(request_id)
        if inspect.isawaitable(result):
            await result

    def _generate_request(
        self,
        prompt: Union[List[int], str],
        sampling_params: SamplingParams,
        request_id: Optional[str] = None,
        *,
        image_data: Optional[Any] = None,
        lora_name: Optional[str] = None,
        disable_lora: bool = False,
        stream: bool = False,
        **kwargs,
    ):
        from sglang.srt.managers.io_struct import GenerateReqInput

        request: Dict[str, Any] = {'sampling_params': sampling_params.to_sglang(**kwargs)}
        if stream:
            request['stream'] = True
        else:
            request['return_logprob'] = True
            request['logprob_start_len'] = 0 if sampling_params.prompt_logprobs is not None else -1
            top_k = max(sampling_params.logprobs or 0, sampling_params.prompt_logprobs or 0)
            if top_k > 0:
                request['top_logprobs_num'] = top_k
            if 'return_prompt_token_ids' in _generate_request_field_names():
                request['return_prompt_token_ids'] = True
        if isinstance(prompt, str):
            request['text'] = prompt
        else:
            request['input_ids'] = list(prompt)
        if image_data is not None:
            request['image_data'] = image_data
        lora_name = self._served_lora_name(lora_name, disable_lora)
        if lora_name:
            request['lora_path'] = lora_name
        if request_id is not None:
            request['rid'] = request_id
        return GenerateReqInput(**request)

    async def sample(
        self,
        prompt: Union[List[int], str],
        sampling_params: Union[SamplingParams, Dict[str, Any]],
        request_id: Optional[str] = None,
        *,
        image_data: Optional[Any] = None,
        lora_name: Optional[str] = None,
        disable_lora: bool = False,
        **kwargs,
    ) -> SampleResponse:
        """Sample completions for one prompt.

        Args:
            prompt: Token ids, or text.
            sampling_params: Twinkle sampling parameters, or a dict of them.
            request_id: Passed to sglang as ``rid``.
            image_data: Images for multimodal models, in any form sglang accepts (path, URL, base64,
                PIL object), one entry per image.
            lora_name: Name of a LoRA adapter already registered by ``load_lora_adapter``; defaults to
                the adapter a LoRA-only weight sync installed.
            disable_lora: Serve the base weights even when a LoRA-only weight sync installed an adapter.
            **kwargs: Extra sampling parameters, merged into the dict sglang receives.
        """
        if isinstance(sampling_params, dict):
            sampling_params = SamplingParams.from_dict(sampling_params)
        request = self._generate_request(
            prompt,
            sampling_params,
            request_id,
            image_data=image_data,
            lora_name=lora_name,
            disable_lora=disable_lora,
            **kwargs)
        generator = self._manager.generate_request(request, None)
        outputs = await generator.__anext__()
        # With `n > 1` sglang returns one dict per sample; with n == 1, a single dict.
        outputs = outputs if isinstance(outputs, list) else [outputs]
        first_meta = (outputs[0].get('meta_info') or {}) if outputs else {}

        prompt_token_ids = await self._prompt_token_ids(outputs, request.input_ids, first_meta, prompt)

        sequences = []
        for output in outputs:
            meta = output.get('meta_info') or {}
            tokens = self._output_token_ids(meta, output)
            seq_logprobs, seq_logprob_tokens = self._sequence_logprobs_and_tokens(meta, tokens,
                                                                                  sampling_params.logprobs)
            sequences.append(
                SampledSequence(
                    stop_reason=self._map_finish_reason(meta.get('finish_reason')),
                    tokens=tokens,
                    logprobs=seq_logprobs,
                    logprob_tokens=seq_logprob_tokens,
                ))

        # Prompt logprobs describe the shared prompt, so they are the same on every sample.
        prompt_logprobs, topk_prompt_logprobs = self._prompt_logprobs(first_meta, sampling_params.prompt_logprobs)
        return SampleResponse(
            sequences=sequences,
            prompt_token_ids=list(prompt_token_ids),
            prompt_logprobs=prompt_logprobs,
            topk_prompt_logprobs=topk_prompt_logprobs,
        )

    async def encode(
        self,
        prompt: Union[List[int], str, List[str], List[List[str]]],
        pooling_params: Optional[Union[PoolingParams, Dict[str, Any]]] = None,
        request_id: Optional[str] = None,
        *,
        image_data: Optional[Any] = None,
        lora_name: Optional[str] = None,
        disable_lora: bool = False,
        **kwargs,
    ) -> PoolingResponse:
        """Run a pooling forward on sglang and return the pooled output.

        The engine must have been started with ``is_embedding=True`` (via ``engine_kwargs``) for these
        models. A cross-encoder request (``pooling_params.is_cross_encoder``) scores a *pair* of texts:
        ``prompt`` must then be the text pair(s) (``[query, doc]`` or a list of them), not token ids.

        Args:
            prompt: Token ids or text for embed/classify; a text pair (or list of pairs) when
                ``pooling_params.is_cross_encoder``.
            pooling_params: Which head to run and how to post-process it. Defaults to a plain embedding.
            request_id: Passed to sglang as ``rid``.
            image_data: Images for a multimodal embedding model, in any form sglang accepts.
            lora_name: Name of a LoRA adapter already registered by ``load_lora_adapter``.
            disable_lora: Serve the base weights even when a LoRA-only weight sync installed an adapter.
        """
        from sglang.srt.managers.io_struct import EmbeddingReqInput

        if pooling_params is None:
            pooling_params = PoolingParams()
        elif isinstance(pooling_params, dict):
            pooling_params = PoolingParams.from_dict(pooling_params)
        task = pooling_params.task

        prompt_token_ids: Optional[List[int]] = None
        if pooling_params.is_cross_encoder:
            # Cross-encoder: sglang wants the raw text pair(s), not token ids.
            obj = EmbeddingReqInput(text=prompt, is_cross_encoder_request=True)
        else:
            req: Dict[str, Any] = {}
            if isinstance(prompt, str) or (isinstance(prompt, list) and prompt and isinstance(prompt[0], str)):
                req['text'] = prompt
            else:
                prompt_token_ids = list(prompt)
                req['input_ids'] = prompt_token_ids
            if image_data is not None:
                req['image_data'] = image_data
            if pooling_params.dimensions is not None:
                req['dimensions'] = pooling_params.dimensions
            lora_name = self._served_lora_name(lora_name, disable_lora)
            if lora_name:
                req['lora_path'] = lora_name
            if request_id is not None:
                req['rid'] = request_id
            obj = EmbeddingReqInput(**req)

        generator = self._manager.generate_request(obj, None)
        output = await generator.__anext__()

        raw = output.get('embedding') if isinstance(output, dict) else output
        if raw is None:
            raise RuntimeError('sglang pooling returned no embedding; was the engine started with '
                               'is_embedding=True for this model?')
        data = pooling_to_list(raw, normalize=pooling_params.normalize)
        if prompt_token_ids is None and isinstance(output, dict):
            meta = output.get('meta_info') or {}
            prompt_token_ids = meta.get('prompt_token_ids')
        return PoolingResponse(data=data, task=task, prompt_token_ids=prompt_token_ids)

    async def encode_decision(
        self,
        input_ids: List[List[int]],
        layouts: List[List[int]],
    ) -> List[List[float]]:
        """Score the options of every record in one decision (System-1 scoring) request batch.

        Args:
            input_ids: Token ids of each record.
            layouts: The packed decision layout of each record, one per ``input_ids`` entry.

        Returns:
            One flat per-option logit list per record, in input order.
        """
        from sglang.srt.managers.io_struct import EmbeddingReqInput

        if len(input_ids) != len(layouts):
            raise ValueError(f'encode_decision got {len(input_ids)} records but {len(layouts)} layouts')
        request = EmbeddingReqInput(
            input_ids=[list(ids) for ids in input_ids], decision_layout=[list(layout) for layout in layouts])
        generator = self._manager.generate_request(request, None)
        output = await generator.__anext__()
        rets = output if isinstance(output, list) else [output]
        if len(rets) != len(input_ids):
            raise RuntimeError(f'the sglang engine returned {len(rets)} decision results for a '
                               f'{len(input_ids)}-request batch.')
        logits: List[List[float]] = []
        for index, ret in enumerate(rets):
            scores = ret.get('embedding') if isinstance(ret, dict) else None
            if not scores:
                raise RuntimeError(f'the sglang decision pooler scored no options for record {index}; the decision '
                                   'layout did not match the prompt it read.')
            logits.append([float(value) for value in scores])
        return logits

    async def generate_stream(self,
                              prompt: Union[List[int], str],
                              sampling_params: Union[SamplingParams, Dict[str, Any]],
                              lora_name: Optional[str] = None,
                              image_data: Optional[Any] = None,
                              disable_lora: bool = False,
                              **kwargs):
        """Yield ``(delta_text, finish_reason)`` as sglang produces tokens.

        sglang streams *cumulative* text per chunk, so the delta is derived from what was already emitted.

        Yields:
            ``(delta_text, None)`` per chunk, then a final ``('', reason)`` once sglang reports one.
        """
        if isinstance(sampling_params, dict):
            sampling_params = SamplingParams.from_dict(sampling_params)
        request = self._generate_request(
            prompt,
            sampling_params,
            image_data=image_data,
            lora_name=lora_name,
            disable_lora=disable_lora,
            stream=True,
            **kwargs)

        emitted = 0
        finish_reason = None
        generator = self._manager.generate_request(request, None)
        async for chunk in generator:
            text = chunk.get('text') or ''
            if len(text) > emitted:
                yield text[emitted:], None
                emitted = len(text)
            reason = (chunk.get('meta_info') or {}).get('finish_reason')
            if reason:
                finish_reason = self._map_finish_reason(reason)
        yield '', finish_reason or 'stop'

    @staticmethod
    def _map_finish_reason(reason: Any) -> StopReason:
        """Twinkle's stop reason for sglang's finish reason (a dict or bare string); unrecognised becomes ``error``."""
        if isinstance(reason, dict):
            reason = reason.get('type')
        if reason is None:
            return 'stop'
        return _FINISH_REASONS.get(str(reason), 'error')

    @staticmethod
    def _output_token_ids(meta: Dict[str, Any], output: Dict[str, Any]) -> List[int]:
        token_ids = output.get('output_ids')
        if token_ids is not None:
            return [int(token_id) for token_id in token_ids]
        token_logprobs = meta.get('output_token_logprobs')
        if token_logprobs is None:
            if output.get('text'):
                raise RuntimeError('SGLang omitted the requested sampled token IDs')
            return []
        return [int(entry[1]) for entry in token_logprobs]

    @classmethod
    def _sequence_logprobs(cls, meta: Dict[str, Any], tokens: List[int],
                           logprobs_k: int | None) -> List[List[Tuple[int, float]]] | None:
        """Return each sampled token first, followed by its requested alternatives."""
        return cls._sequence_logprobs_and_tokens(meta, tokens, logprobs_k)[0]

    @classmethod
    def _sequence_logprobs_and_tokens(
            cls, meta: dict[str, Any], tokens: list[int],
            logprobs_k: int | None) -> tuple[list[list[tuple[int, float]]] | None, list[list[str]] | None]:
        """``(logprobs, token_texts)`` built in one pass so the texts stay aligned entry-for-entry;
        a triple without text falls back to the token id string."""
        if logprobs_k is None:
            return None, None
        token_logprobs = meta.get('output_token_logprobs')
        if not token_logprobs:
            return None, None
        sampled = cls._to_token_logprobs(token_logprobs)
        if len(sampled) != len(tokens) or any(entry[0] != token for entry, token in zip(sampled, tokens, strict=False)):
            raise RuntimeError('SGLang sampled logprobs must align with the generated tokens')
        result = [[entry] for entry in sampled]
        texts = [[cls._entry_text(entry)] for entry in token_logprobs]
        top_logprobs = meta.get('output_top_logprobs')
        if logprobs_k > 1 and top_logprobs:
            for entries, entry_texts, position in zip(result, texts, top_logprobs, strict=True):
                candidates = cls._to_token_logprobs(position)[:logprobs_k]
                for (tid, logprob), raw in zip(candidates, position[:logprobs_k], strict=True):
                    if tid != entries[0][0]:
                        entries.append((tid, logprob))
                        entry_texts.append(cls._entry_text(raw))
        return result, texts

    @staticmethod
    def _entry_text(entry: Any) -> str:
        """The decoded piece of one sglang ``(logprob, token_id, text)`` triple, or the id string."""
        text = entry[2] if len(entry) > 2 else None
        return text if isinstance(text, str) else str(int(entry[1]))

    @classmethod
    def _prompt_logprobs(cls, meta: Dict[str, Any], prompt_logprobs_k: int):
        """Prompt-token logprobs, in the two forms :class:`SampleResponse` carries them; the first
        prompt token's logprob is ``None`` and passed through."""
        if prompt_logprobs_k is None:
            return None, None
        token_logprobs = meta.get('input_token_logprobs')
        if not token_logprobs:
            return None, None
        flat = [None if entry[0] is None else float(entry[0]) for entry in token_logprobs]

        topk = None
        top_logprobs = meta.get('input_top_logprobs')
        if top_logprobs:
            topk = [
                None if position is None else cls._to_token_logprobs(position)[:prompt_logprobs_k]
                for position in top_logprobs
            ]
        return flat, topk

    @staticmethod
    def _to_token_logprobs(entries: Sequence[Any]) -> List[Tuple[int, float]]:
        """sglang's ``(logprob, token_id, text)`` entries as twinkle's ``(token_id, logprob)`` pairs;
        the reversed order is asserted so a silent swap cannot corrupt downstream ratios."""
        result = []
        for entry in entries:
            logprob, token_id = entry[0], entry[1]
            assert isinstance(token_id,
                              int), (f'Expected sglang logprob entries as (logprob, token_id, ...), got {entry!r}. '
                                     'The tuple order may have changed between sglang versions.')
            result.append((token_id, float(logprob)))
        return result

    # Weight synchronisation

    async def update_weights(
        self,
        weights,
        peft_config: Optional[dict] = None,
        base_sync_done: bool = False,
        bucket_size_mb: int = 2048,
        **kwargs,
    ) -> None:
        """Load new weights into the running engine, in buckets.

        Accepts a ``dict[str, Tensor]`` or an (async) generator of ``(name, tensor)``; peak extra memory
        is one bucket. The KV cache is flushed once, after the last bucket.

        Args:
            weights: The new weights.
            peft_config: PEFT config, for a LoRA-only sync.
            base_sync_done: Whether the base model has already been synced.
            bucket_size_mb: How much to accumulate before handing a bucket to sglang.

        A LoRA-only sync (``base_sync_done`` with a ``peft_config``) installs no base weights: sglang
        registers adapters from a path, so the tensors are collected here and the sampler takes them
        with :meth:`take_pending_lora_tensors` to write and register them.
        """
        if base_sync_done and peft_config:
            collected: Dict[str, torch.Tensor] = {}
            async for name, tensor in self._as_async_iter(weights):
                # Checkpoint transports yield views into a reusable receive buffer; own the values.
                collected[name] = tensor.detach().clone()
            if not collected:
                raise RuntimeError('LoRA-only weight sync delivered no adapter tensors; the engine would keep '
                                   'serving the previous adapter.')
            self._pending_lora_tensors = collected
            logger.info(f'Collected {len(collected)} adapter tensors for sglang registration')
            return

        specs = atomic_group_specs(self._hf_config())
        session = WeightUpdateSession(self._manager)
        bucket_limit = int(bucket_size_mb) << 20
        bucket: List[Tuple[str, torch.Tensor]] = []
        bucket_bytes = 0
        total = 0

        async def owned_weights():
            async for name, tensor in self._as_async_iter(weights):
                # Checkpoint transports yield views into a reusable receive buffer. Own the values
                # before advancing the iterator: its next receive can overwrite an unfinished bucket.
                yield name, tensor.detach().clone()

        try:
            async for unit in assemble_atomic_units_async(owned_weights(), specs):
                unit_bytes = sum(tensor.numel() * tensor.element_size() for _, tensor in unit)
                bucket.extend(unit)
                bucket_bytes += unit_bytes
                total += len(unit)
                if bucket_bytes >= bucket_limit:
                    await session.open()
                    await self._flush_bucket(bucket, flush_cache=False, use_session=False)
                    bucket, bucket_bytes = [], 0
            if bucket:
                await session.open()
                await self._flush_bucket(bucket, flush_cache=True, use_session=False)
            elif total:
                # Everything went out in full buckets, so the cache still has to be dropped.
                await session.open()
                await self._manager.flush_cache()
        finally:
            await session.close()

        if total == 0:
            logger.warning('update_weights called with no weights')
        else:
            logger.info(f'Updated {total} weights into the sglang engine')

    async def update_weights_delta(self, flushes: list[tuple[list[tuple[str, torch.Tensor]], bool]]) -> None:
        """Apply the delta engine's collected flushes: one tensor update per flush.

        ``flushes`` is the trainer's ``(named_tensors, is_last)`` stream; each flush carries
        ``__delta_spec__`` / ``__positions__`` / ``__values__`` and is decoded and masked-applied inside
        every TP worker by twinkle's delta loader. The KV cache is flushed once, on the last flush.
        """
        from twinkle.checkpoint_engine.delta.rollout.sglang_loader import LOADER_FQN

        session = WeightUpdateSession(self._manager)
        applied = 0
        try:
            for index, (named, is_last) in enumerate(flushes):
                items = list(named)
                if index == 0:
                    items.insert(0, (DELTA_STREAM_START_MARKER, torch.zeros(1, dtype=torch.uint8)))
                if is_last:
                    items.append((DELTA_STREAM_END_MARKER, torch.zeros(1, dtype=torch.uint8)))
                await session.open()
                await self._flush_bucket(items, flush_cache=is_last, load_format=LOADER_FQN, use_session=False)
                applied += 1
        finally:
            await session.close()
        if applied:
            logger.info(f'Applied {applied} delta flushes into the sglang engine (in-place via the delta loader)')
        else:
            logger.info('delta round carried no flushes: the rollout weights are unchanged')

    async def _flush_bucket(self,
                            bucket: List[Tuple[str, torch.Tensor]],
                            flush_cache: bool,
                            load_format: Optional[str] = None,
                            *,
                            use_session: bool = True) -> None:
        """Hand one bucket to sglang, which forwards it to the engine ranks as device IPC handles.

        ``monkey_patch_torch_reductions`` (idempotent) maps handles by physical device UUID so TP workers
        with a different CUDA enumeration map them onto the right card. The caller brackets the whole
        weight stream with :class:`WeightUpdateSession`.
        """
        from sglang.srt.managers.io_struct import UpdateWeightsFromTensorReqInput
        from sglang.srt.utils import MultiprocessingSerializer
        from sglang.srt.utils.patch_torch import monkey_patch_torch_reductions

        monkey_patch_torch_reductions()
        # Every tensor must be in device memory before serialization: the IPC payload carries a device
        # index that sglang's patched reducer indexes unconditionally; host flush streams are staged here.
        device = torch.device(Platform.get_local_device())
        staged = [(name, tensor.detach().to(device)) for name, tensor in bucket]
        request = UpdateWeightsFromTensorReqInput(
            serialized_named_tensors=[
                MultiprocessingSerializer.serialize(staged)
                for _ in range(self.tensor_parallel_size * self.pipeline_parallel_size)
            ],
            load_format=load_format,
            flush_cache=flush_cache,
        )
        success, message = await self._update_bucket_tensors(request, bucket, use_session)
        if not success:
            raise RuntimeError(f'sglang rejected a weight update bucket of {len(bucket)} tensors: {message}')

    async def _update_bucket_tensors(self, request, bucket, use_session: bool):
        if not use_session:
            return await self._manager.update_weights_from_tensor(request, None)
        session = WeightUpdateSession(self._manager)
        await session.open()
        try:
            return await self._manager.update_weights_from_tensor(request, None)
        finally:
            await session.close()

    @staticmethod
    async def _as_async_iter(weights):
        """``weights`` as an async iterator, whichever of the three forms it arrived in."""
        if isinstance(weights, dict):
            for item in weights.items():
                yield item
        elif hasattr(weights, '__aiter__'):
            async for item in weights:
                yield item
        else:
            for item in weights:
                yield item

    # Memory and lifecycle

    async def sleep(self, level: int = 1, **kwargs) -> None:
        """Give back device memory while training runs: level 1 drops the KV cache and keeps weights
        resident; level 2 and above drops both."""
        if not self._memory_saver_enabled:
            logger.warning('sleep() does nothing unless the engine was created with '
                           'enable_memory_saver=True; skipping.')
            return
        from sglang.srt.constants import GPU_MEMORY_TYPE_KV_CACHE, GPU_MEMORY_TYPE_WEIGHTS
        from sglang.srt.managers.io_struct import ReleaseMemoryOccupationReqInput
        tags = [GPU_MEMORY_TYPE_KV_CACHE]
        if level >= 2:
            tags.append(GPU_MEMORY_TYPE_WEIGHTS)
        # Only release what this level asks for and is still resident: a level-1 sleep must not
        # skip a later level-2 weight release, and re-releasing would touch freed memory.
        tags = [tag for tag in tags if tag not in self._offloaded_tags]
        if not tags:
            return
        await self._manager.release_memory_occupation(ReleaseMemoryOccupationReqInput(tags=tags), None)
        self._offloaded_tags = self._offloaded_tags + tags

    async def wake_up(self, tags: Optional[List[str]] = None, **kwargs) -> None:
        """Take the memory back; defaults to resuming exactly what :meth:`sleep` gave up.

        Passing ``tags=None`` through to sglang after a level-1 sleep raises ``KeyError: 'weights'``
        (weights were never offloaded), so only offloaded tags are requested.
        """
        if not self._memory_saver_enabled:
            logger.warning('wake_up() does nothing unless the engine was created with '
                           'enable_memory_saver=True; skipping.')
            return
        from sglang.srt.managers.io_struct import ResumeMemoryOccupationReqInput

        requested = self._offloaded_tags if tags is None else tags
        tags = [tag for tag in requested if tag in self._offloaded_tags]
        if not tags:
            return
        await self._manager.resume_memory_occupation(ResumeMemoryOccupationReqInput(tags=tags), None)
        self._offloaded_tags = [tag for tag in self._offloaded_tags if tag not in tags]

    async def reset_prefix_cache(self) -> None:
        await self._manager.flush_cache()

    def _served_lora_name(self, lora_name: Optional[str], disable_lora: bool) -> Optional[str]:
        """The adapter a request serves: the one it names, else the one a LoRA-only weight sync installed
        unless the caller asked for the base weights."""
        if lora_name or disable_lora:
            return lora_name
        return self.synced_lora_name

    def take_pending_lora_tensors(self) -> Optional[Dict[str, torch.Tensor]]:
        """The tensors a LoRA-only sync collected, or None; handed over once."""
        tensors, self._pending_lora_tensors = self._pending_lora_tensors, None
        return tensors

    async def load_lora_adapter(self, lora_name: str, lora_path: str, pinned: bool = False) -> None:
        result = await self.engine.async_load_lora_adapter(lora_name=lora_name, lora_path=lora_path, pinned=pinned)
        self._raise_for_lora_result(result, 'load', lora_name)

    async def unload_lora_adapter(self, lora_name: str) -> None:
        result = await self.engine.async_unload_lora_adapter(lora_name=lora_name)
        self._raise_for_lora_result(result, 'unload', lora_name)

    @staticmethod
    def _raise_for_lora_result(result, action: str, lora_name: str) -> None:
        """sglang reports a refused control call in the payload instead of raising; sampling would then
        fail with an unrelated 'adapter never loaded'."""
        if getattr(result, 'success', True) is False:
            raise RuntimeError(f'sglang refused to {action} LoRA adapter {lora_name!r}: '
                               f'{getattr(result, "error_message", "")}')

    async def shutdown(self) -> None:
        try:
            # Unlike the rest, Engine.shutdown only tears down subprocesses and touches no event loop.
            self.engine.shutdown()
        except Exception as e:  # noqa: BLE001  -- shutdown runs on the way out; never raise from here
            logger.warning(f'sglang engine shutdown error: {e}')
