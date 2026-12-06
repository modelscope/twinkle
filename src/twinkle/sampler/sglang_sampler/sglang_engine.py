# Copyright (c) ModelScope Contributors. All rights reserved.
import inspect
import torch
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from twinkle import Platform, get_logger, requires
from twinkle.data_format.sampling import (PoolingParams, PoolingResponse, SampledSequence, SampleResponse,
                                           SamplingParams, StopReason, pooling_to_list)
from twinkle.sampler.base_engine import BaseSamplerEngine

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
    """Names of the engine arguments the installed sglang accepts, or ``None`` when it cannot be probed.

    Public so the config side can drop its own default-valued knobs before they reach the sampler:
    both lanes (this module's warn-and-drop filter for twinkle-injected keys, the sampler's
    fail-loud guard for user-set keys, the config's default filter) judge against one source of
    truth. ``None`` only when sglang is not importable -- a probe that errors for any other reason
    must raise, not disable every check downstream.
    """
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


class SGLangEngine(BaseSamplerEngine):
    """Token-level inference on sglang's offline engine.

    Same role as :class:`VLLMEngine`: take token ids, return a
    :class:`~twinkle.data_format.SampleResponse`. The differences that matter are all in how sglang
    states things, not in what it can do:

    - Sampling parameters are a plain dict, and the token budget is called ``max_new_tokens``. See
      :meth:`SamplingParams.to_sglang`.
    - Logprobs are requested per request (``return_logprob``/``top_logprobs_num``/``logprob_start_len``)
      rather than through the sampling parameters, and come back as ``(logprob, token_id, text)`` --
      logprob first, the opposite of vLLM's mapping.
    - Weight updates land through ``update_weights_from_tensor``, which does its own serialisation out to
      the TP workers. The whole ZMQ-and-CUDA-IPC layer :class:`VLLMEngine` has to implement by hand is
      internal to sglang here.
    - Releasing memory is by region (``kv_cache``/``weights``) rather than by level, and needs the engine
      to have been started with ``enable_memory_saver=True``.

    Event loop contract:
        Every method here goes through ``engine.tokenizer_manager`` rather than the same-named methods on
        ``sglang.Engine``. This is not stylistic. ``sglang.Engine``'s non-generate methods are sync
        wrappers shaped like ``self.loop.run_until_complete(self.tokenizer_manager.foo(...))``, and
        ``Engine.__init__`` binds ``self.loop`` to the running loop if there is one. So once this engine
        is built inside the loop that drives it -- which is what :class:`SGLangSampler` does, and what
        sglang needs in order to pin its tokenizer_manager handle loop to that same loop -- every one of
        those wrappers raises ``RuntimeError: This event loop is already running``. Awaiting the
        tokenizer_manager coroutines directly keeps all traffic on the one loop, which is also the only
        arrangement sglang's handle loop tolerates.

        The corollary is a construction requirement: **build this engine inside the event loop that will
        drive it.** Building it outside gives sglang a second, idle loop, and requests awaited on the
        driving loop then deadlock against a handle loop attached elsewhere.
    """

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
            enable_memory_saver: Required for :meth:`sleep`/:meth:`wake_up` to do anything. Off by
                default because it costs a memory-saver allocator on every allocation.
            **engine_kwargs: Passed through to ``sglang.Engine``.
        """
        requires('sglang')
        import sglang as sgl

        self.model_id = model_id
        self.tensor_parallel_size = tensor_parallel_size
        self._tokenizer = None
        self._memory_saver_enabled = enable_memory_saver
        # Which memory regions sleep() gave up, so wake_up() can ask for exactly those back.
        self._offloaded_tags: List[str] = []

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
        """The caller's passthrough args minus the ones the installed sglang does not have.

        sglang retires and renames engine knobs across releases -- ``enable_ep_moe`` is gone from
        0.5.x, which spells expert parallelism ``ep_size`` -- and ``Engine`` accepts ``**kwargs``
        only to reject unknown names at startup. A caller therefore cannot forward a config block
        wholesale: one retired knob, even left at its default, stops the engine before it starts.
        This warn-and-drop lane is for twinkle's own injected/defaulted keys only; keys the USER
        set are validated fail-loud by SGLangSampler before the merge (same contract as vLLM's
        engine_kwargs guard), so a purpose-set knob is never silently discarded here.
        """
        accepted = sglang_engine_arg_names()
        if accepted is None:
            return dict(engine_kwargs)
        unknown = sorted(key for key in engine_kwargs if key not in accepted)
        if unknown:
            import sglang
            logger.warning(
                f'sglang {getattr(sglang, "__version__", "?")} does not accept engine argument(s) '
                f'{unknown}; dropping them. These are retired or renamed knobs, and one left at its '
                'config default must not stop the engine from starting.')
        return {key: value for key, value in engine_kwargs.items() if key not in unknown}

    @property
    def _manager(self):
        """sglang's tokenizer_manager, which is where the awaitable form of every request lives.

        See the event loop contract in the class docstring for why this is used in place of the
        same-named ``sglang.Engine`` methods.
        """
        return self.engine.tokenizer_manager

    async def get_tokenizer(self):
        if self._tokenizer is None:
            tokenizer = getattr(self.engine, 'tokenizer_manager', None)
            tokenizer = getattr(tokenizer, 'tokenizer', None)
            if tokenizer is None:
                from transformers import AutoTokenizer
                tokenizer = AutoTokenizer.from_pretrained(self.model_id, trust_remote_code=True)
            self._tokenizer = tokenizer
        return self._tokenizer

    # =========================================================================
    # Core Sampling API
    # =========================================================================

    async def abort_request(self, request_id: str) -> None:
        """Abort an in-flight request so it comes back with finish reason ``'abort'`` + partial tokens.

        The sglang counterpart of :meth:`VLLMEngine.abort_request`, and the trigger half of partial rollout.
        Routed through ``tokenizer_manager`` (``self._manager``) rather than ``sgl.Engine.abort_request`` for
        the same event-loop reason as every other request here (see the class docstring): the ``Engine``
        wrapper would call ``run_until_complete`` on a loop that is already running. sglang's abort API has
        been sync in some releases and a coroutine in others, so await only an awaitable result rather than
        blindly awaiting -- a sync abort returns ``None`` and awaiting that raises ``TypeError``.
        ``request_id`` is the ``rid`` passed to :meth:`sample`.
        """
        abort = getattr(self._manager, 'abort_request', None)
        if abort is None:
            raise NotImplementedError('this sglang build exposes no tokenizer_manager.abort_request; '
                                      'partial rollout (interrupt/resume) requires it')
        result = abort(request_id)
        if inspect.isawaitable(result):
            await result

    async def sample(
        self,
        prompt: Union[List[int], str],
        sampling_params: Union[SamplingParams, Dict[str, Any]],
        request_id: Optional[str] = None,
        *,
        image_data: Optional[Any] = None,
        lora_name: Optional[str] = None,
        **kwargs,
    ) -> SampleResponse:
        """Sample completions for one prompt.

        Args:
            prompt: Token ids, or text. Token ids are the path the sampler uses; text is tokenised
                afterwards only to fill in ``prompt_token_ids``, which sglang does not return.
            sampling_params: Twinkle sampling parameters, or a dict of them.
            request_id: Passed to sglang as ``rid``.
            image_data: Images for multimodal models, in any form sglang accepts (path, URL, base64,
                PIL object), one entry per image.
            lora_name: Name of a LoRA adapter already registered by ``load_lora_adapter``.
            **kwargs: Extra sampling parameters, merged into the dict sglang receives.
        """
        if isinstance(sampling_params, dict):
            sampling_params = SamplingParams.from_dict(sampling_params)
        logprobs_k = sampling_params.logprobs or 0
        prompt_logprobs_k = sampling_params.prompt_logprobs or 0

        request: Dict[str, Any] = {'sampling_params': sampling_params.to_sglang(**kwargs)}
        if isinstance(prompt, str):
            request['prompt'] = prompt
        else:
            request['input_ids'] = list(prompt)

        # SGLang exposes actual sampled IDs through output_token_logprobs, even when callers omit logprobs.
        request['return_logprob'] = True
        top_k = max(logprobs_k, prompt_logprobs_k)
        if top_k > 0:
            request['top_logprobs_num'] = top_k
        request['logprob_start_len'] = 0 if sampling_params.prompt_logprobs is not None else -1
        if image_data is not None:
            request['image_data'] = image_data
        if lora_name:
            request['lora_path'] = lora_name
        if request_id is not None:
            request['rid'] = request_id

        outputs = await self.engine.async_generate(**request)
        # With `n > 1` sglang returns one dict per sample; with n == 1, a single dict.
        outputs = outputs if isinstance(outputs, list) else [outputs]

        prompt_token_ids = request.get('input_ids')
        if prompt_token_ids is None:
            tokenizer = await self.get_tokenizer()
            prompt_token_ids = tokenizer.encode(prompt, add_special_tokens=False)

        sequences = []
        for output in outputs:
            meta = output.get('meta_info') or {}
            tokens = self._output_token_ids(meta, output)
            seq_logprobs, seq_logprob_tokens = self._sequence_logprobs_and_tokens(
                meta, tokens, sampling_params.logprobs)
            sequences.append(
                SampledSequence(
                    stop_reason=self._map_finish_reason(meta.get('finish_reason')),
                    tokens=tokens,
                    logprobs=seq_logprobs,
                    logprob_tokens=seq_logprob_tokens,
                )
            )

        # Prompt logprobs describe the shared prompt, so they are the same on every sample.
        first_meta = (outputs[0].get('meta_info') or {}) if outputs else {}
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
        **kwargs,
    ) -> PoolingResponse:
        """Run a pooling forward on sglang and return the pooled output.

        The pooling counterpart of :meth:`sample`. sglang has no separate offline ``encode`` coroutine
        that takes token ids -- its ``Engine.encode``/``async_encode`` wrap ``EmbeddingReqInput`` and
        only expose a *text* argument -- so this goes straight to ``tokenizer_manager.generate_request``
        with an ``EmbeddingReqInput`` built here, which is the same handle :meth:`update_weights` and
        :meth:`sleep` already use and the only way to feed sglang pre-tokenised input. The pooled output
        comes back under ``embedding`` for every non-cross-encoder task (an embedding vector, or the
        class logits for a classify model).

        The engine must have been started with ``is_embedding=True`` for these models; that flag is what
        routes the model to sglang's pooling forward, and it is passed through ``engine_kwargs``.

        A cross-encoder request (``pooling_params.is_cross_encoder``) is the exception: sglang scores a
        *pair* of texts, not token ids, so ``prompt`` must then be the text pair(s) (``[query, doc]`` or
        a list of them) and is passed as ``is_cross_encoder_request=True``.

        Args:
            prompt: Token ids or text for embed/classify; a text pair (or list of pairs) when
                ``pooling_params.is_cross_encoder``.
            pooling_params: Which head to run and how to post-process it. Defaults to a plain embedding.
            request_id: Passed to sglang as ``rid``.
            image_data: Images for a multimodal embedding model, in any form sglang accepts.
            lora_name: Name of a LoRA adapter already registered by ``load_lora_adapter``.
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

        SGLang's decision pooler reads pre-tokenised input plus the packed ``decision_layout`` of each
        record, so like :meth:`encode` this goes to ``tokenizer_manager.generate_request``. The
        per-request ``embedding`` is the flat per-option logit list of that record, in layout order.

        Args:
            input_ids: Token ids of each record.
            layouts: The packed decision layout of each record, one per ``input_ids`` entry.

        Returns:
            One flat per-option logit list per record, in input order.
        """
        from sglang.srt.managers.io_struct import EmbeddingReqInput

        if len(input_ids) != len(layouts):
            raise ValueError(f'encode_decision got {len(input_ids)} records but {len(layouts)} layouts')
        request = EmbeddingReqInput(input_ids=[list(ids) for ids in input_ids], decision_layout=[list(l) for l in layouts])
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
                raise RuntimeError(
                    f'the sglang decision pooler scored no options for record {index}; the decision '
                    'layout did not match the prompt it read.')
            logits.append([float(value) for value in scores])
        return logits

    async def generate_stream(self,
                              prompt: Union[List[int], str],
                              sampling_params: Union[SamplingParams, Dict[str, Any]],
                              lora_name: Optional[str] = None,
                              image_data: Optional[Any] = None,
                              **kwargs):
        """Yield ``(delta_text, finish_reason)`` as sglang produces tokens.

        sglang's streaming sends the *cumulative* text on every chunk, not the increment, so the delta
        has to be derived by remembering how much was already emitted. Forwarding the raw chunk instead
        would replay the whole completion on each event.

        Yields:
            ``(delta_text, None)`` per chunk, then a final ``('', reason)`` once sglang reports one.
        """
        if isinstance(sampling_params, dict):
            sampling_params = SamplingParams.from_dict(sampling_params)

        request: Dict[str, Any] = {'sampling_params': sampling_params.to_sglang(**kwargs), 'stream': True}
        if isinstance(prompt, str):
            request['prompt'] = prompt
        else:
            request['input_ids'] = list(prompt)
        if lora_name:
            request['lora_path'] = lora_name
        if image_data is not None:
            request['image_data'] = image_data

        emitted = 0
        finish_reason = None
        async for chunk in await self.engine.async_generate(**request):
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
        """Twinkle's stop reason for whatever sglang reported.

        sglang gives a dict (``{'type': 'stop', 'matched': ...}``) in most versions and a bare string in
        others. Anything unrecognised becomes ``error`` rather than being quietly called a normal stop.
        """
        if isinstance(reason, dict):
            reason = reason.get('type')
        if reason is None:
            return 'stop'
        return _FINISH_REASONS.get(str(reason), 'error')

    @staticmethod
    def _output_token_ids(meta: Dict[str, Any], output: Dict[str, Any]) -> List[int]:
        token_logprobs = meta.get('output_token_logprobs')
        if token_logprobs is None:
            if output.get('text'):
                raise RuntimeError('SGLang omitted the requested sampled token IDs')
            return []
        return [int(entry[1]) for entry in token_logprobs]

    @classmethod
    def _sequence_logprobs(
        cls, meta: Dict[str, Any], tokens: List[int], logprobs_k: int | None
    ) -> List[List[Tuple[int, float]]] | None:
        """Return each sampled token first, followed by its requested alternatives."""
        return cls._sequence_logprobs_and_tokens(meta, tokens, logprobs_k)[0]

    @classmethod
    def _sequence_logprobs_and_tokens(
        cls, meta: dict[str, Any], tokens: list[int], logprobs_k: int | None
    ) -> tuple[list[list[tuple[int, float]]] | None, list[list[str]] | None]:
        """``(logprobs, token_texts)`` built in one pass so the texts stay aligned entry-for-entry.

        sglang's ``(logprob, token_id, text)`` triples carry the decoded piece the OpenAI gateway
        needs for ``logprobs.content`` (it has no tokenizer); a triple without text falls back to
        the token id string rather than dropping the position.
        """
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
        """Prompt-token logprobs, in the two forms :class:`SampleResponse` carries them.

        The first prompt token has no logprob -- nothing preceded it -- and sglang reports that as
        ``None``, which is passed through rather than filled in.
        """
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
        """sglang's ``(logprob, token_id, text)`` entries as twinkle's ``(token_id, logprob)`` pairs.

        The order is reversed between the two, so the token id is asserted to be an integer: a silent
        swap here would put logprobs where token ids are expected and corrupt every downstream ratio.
        """
        result = []
        for entry in entries:
            logprob, token_id = entry[0], entry[1]
            assert isinstance(token_id,
                              int), (f'Expected sglang logprob entries as (logprob, token_id, ...), got {entry!r}. '
                                     'The tuple order may have changed between sglang versions.')
            result.append((token_id, float(logprob)))
        return result

    # =========================================================================
    # Weight synchronisation
    # =========================================================================

    async def update_weights(
        self,
        weights,
        peft_config: Optional[dict] = None,
        base_sync_done: bool = False,
        bucket_size_mb: int = 2048,
        **kwargs,
    ) -> None:
        """Load new weights into the running engine, in buckets.

        Accepts a ``dict[str, Tensor]`` or an (async) generator of ``(name, tensor)``. The generator is
        consumed a tensor at a time into a bucket and handed to sglang once the bucket is full, so peak
        extra memory is one bucket rather than a second copy of the model -- the same reason
        :class:`VLLMEngine` streams.

        The KV cache is flushed once, after the last bucket. Flushing per bucket would be correct but
        pays the cost N times for a model that is only consistent again at the end anyway.

        Args:
            weights: The new weights.
            peft_config: PEFT config, for a LoRA-only sync. Not supported here; see below.
            base_sync_done: Whether the base model has already been synced.
            bucket_size_mb: How much to accumulate before handing a bucket to sglang.

        Raises:
            NotImplementedError: For a LoRA-only sync. sglang's tensor path updates base weights only;
                its adapters are registered by ``load_lora_adapter``, which reads from a path, so an
                incremental LoRA sync would have to write the adapter to disk first. Use
                ``sync_weights(merge_and_sync=True)``, which sends merged base weights.
        """
        if base_sync_done and peft_config:
            raise NotImplementedError(
                'SGLangEngine cannot apply a LoRA-only weight sync: sglang loads adapters from a path '
                'via load_lora_adapter, not from tensors. Call sync_weights(merge_and_sync=True) to '
                'send merged base weights instead.')

        weight_aiter = self._as_async_iter(weights)
        bucket_limit = int(bucket_size_mb) << 20
        bucket: List[Tuple[str, torch.Tensor]] = []
        bucket_bytes = 0
        total = 0

        async for name, tensor in weight_aiter:
            # Checkpoint transports yield views into a reusable receive buffer. Own the values
            # before advancing the iterator: its next receive can overwrite an unfinished bucket.
            bucket.append((name, tensor.detach().clone()))
            bucket_bytes += tensor.numel() * tensor.element_size()
            total += 1
            if bucket_bytes >= bucket_limit:
                await self._flush_bucket(bucket, flush_cache=False)
                bucket, bucket_bytes = [], 0

        if bucket:
            await self._flush_bucket(bucket, flush_cache=True)
        elif total:
            # Everything went out in full buckets, so the cache still has to be dropped.
            await self._manager.flush_cache()

        if total == 0:
            logger.warning('update_weights called with no weights')
        else:
            logger.info(f'Updated {total} weights into the sglang engine')

    async def update_weights_delta(self, flushes: list[tuple[list[tuple[str, torch.Tensor]], bool]]) -> None:
        """Apply the delta engine's collected flushes: one tensor update per flush.

        ``flushes`` is the trainer's collected ``(named_tensors, is_last)`` stream (see
        :class:`twinkle.checkpoint_engine.delta.transport.collect_engine.DeltaCollectEngine`):
        each flush carries ``__delta_spec__`` / ``__positions__`` / ``__values__`` and is handed
        to sglang with ``load_format`` pointing at twinkle's delta loader, which decodes and
        masked-applies it inside every TP worker process. The KV cache is flushed once, on the
        stream's last flush -- the model is only consistent again at the end of the stream, the
        same reason :meth:`update_weights` buckets with ``flush_cache=False``.
        """
        from twinkle.checkpoint_engine.delta.rollout.sglang_loader import LOADER_FQN

        applied = 0
        for named, is_last in flushes:
            await self._flush_bucket(list(named), flush_cache=is_last, load_format=LOADER_FQN)
            applied += 1
        if applied:
            logger.info(f'Applied {applied} delta flushes into the sglang engine (in-place via the delta loader)')
        else:
            logger.info('delta round carried no flushes: the rollout weights are unchanged')

    async def _flush_bucket(self, bucket: List[Tuple[str, torch.Tensor]], flush_cache: bool,
                            load_format: Optional[str] = None) -> None:
        """Hand one bucket to sglang, which forwards it to the TP workers as device IPC handles.

        ``monkey_patch_torch_reductions`` swaps the device index inside each handle for the physical
        device UUID (the flow sglang's own weight sync and verl's integration use): a TP worker whose
        CUDA enumeration differs from this process's then maps the handle onto its own card instead
        of whatever carries the same index here. Idempotent, so calling it per flush is free.

        When sglang exposes begin/end weight-update sessions, bracket exactly one bucket to restore
        packed weights before loading and finalize them afterwards. Older versions expose only
        update_weights_from_tensor and receive the same bucket directly.
        """
        from sglang.srt.managers.io_struct import UpdateWeightsFromTensorReqInput
        from sglang.srt.utils import MultiprocessingSerializer
        from sglang.srt.utils.patch_torch import monkey_patch_torch_reductions

        monkey_patch_torch_reductions()
        # Every tensor must be in device memory before it is serialized: the payload each TP worker
        # receives is a device IPC handle, and a host tensor's reduction tuple carries no device index
        # at all, which sglang's patched reducer indexes unconditionally. The collect transport
        # returns its flush stream on the host, so stage it here -- the same reason the vLLM lane
        # stages host tensors into its device bucket instead of switching the wire format.
        device = torch.device(Platform.get_local_device())
        staged = [(name, tensor.detach().to(device)) for name, tensor in bucket]
        request = UpdateWeightsFromTensorReqInput(
            serialized_named_tensors=[MultiprocessingSerializer.serialize(staged)
                                      for _ in range(self.tensor_parallel_size)],
            load_format=load_format,
            flush_cache=flush_cache,
        )
        closed, end_message = True, ''
        if callable(getattr(self._manager, 'begin_weight_update', None)):
            from sglang.srt.managers.io_struct import BeginWeightUpdateReqInput, EndWeightUpdateReqInput

            # The selector defaults to 'all', including the draft runner when one is attached.
            opened, begin_message = await self._manager.begin_weight_update(BeginWeightUpdateReqInput(), None)
            if not opened:
                raise RuntimeError(f'sglang refused to open a weight-update session: {begin_message}')
            try:
                success, message = await self._manager.update_weights_from_tensor(request, None)
            finally:
                closed, end_message = await self._manager.end_weight_update(EndWeightUpdateReqInput(), None)
        else:
            success, message = await self._manager.update_weights_from_tensor(request, None)
        if not success:
            raise RuntimeError(f'sglang rejected a weight update bucket of {len(bucket)} tensors: {message}')
        if not closed:
            raise RuntimeError(f'sglang refused to close a weight-update session: {end_message}')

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

    # =========================================================================
    # Memory and lifecycle
    # =========================================================================

    async def sleep(self, level: int = 1, **kwargs) -> None:
        """Give back device memory while training runs.

        sglang releases by region rather than by level, so the vLLM-style ``level`` is read as how much
        to give up: level 1 drops the KV cache and keeps the weights resident, level 2 and above drops
        both.
        """
        if not self._memory_saver_enabled:
            logger.warning('sleep() does nothing unless the engine was created with '
                           'enable_memory_saver=True; skipping.')
            return
        from sglang.srt.constants import GPU_MEMORY_TYPE_KV_CACHE, GPU_MEMORY_TYPE_WEIGHTS
        from sglang.srt.managers.io_struct import ReleaseMemoryOccupationReqInput

        tags = [GPU_MEMORY_TYPE_KV_CACHE]
        if level >= 2:
            tags.append(GPU_MEMORY_TYPE_WEIGHTS)
        await self._manager.release_memory_occupation(ReleaseMemoryOccupationReqInput(tags=tags), None)
        self._offloaded_tags = tags

    async def wake_up(self, tags: Optional[List[str]] = None, **kwargs) -> None:
        """Take the memory back.

        Defaults to resuming exactly what :meth:`sleep` gave up. sglang reads ``tags=None`` as every
        region and then removes each from its offload set unconditionally, so passing None after a
        level-1 sleep raises ``KeyError: 'weights'`` -- the weights were never offloaded.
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

    async def load_lora_adapter(self, lora_name: str, lora_path: str, pinned: bool = False) -> None:
        await self.engine.async_load_lora_adapter(lora_name=lora_name, lora_path=lora_path, pinned=pinned)

    async def unload_lora_adapter(self, lora_name: str) -> None:
        await self.engine.async_unload_lora_adapter(lora_name=lora_name)

    async def shutdown(self) -> None:
        try:
            # Unlike the rest, Engine.shutdown only tears down subprocesses and touches no event loop.
            self.engine.shutdown()
        except Exception as e:  # noqa: BLE001  -- shutdown runs on the way out; never raise from here
            logger.warning(f'sglang engine shutdown error: {e}')
