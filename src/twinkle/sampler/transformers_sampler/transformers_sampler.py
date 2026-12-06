# Copyright (c) ModelScope Contributors. All rights reserved.
"""A :class:`~twinkle.sampler.Sampler` on plain transformers ``generate()``.

Drop-in for :class:`~twinkle.sampler.vLLMSampler`: same constructor shape
(``model_id, engine_args, device_mesh``), same ``sample`` / ``sample_stream`` / ``shutdown`` surface,
same synchronous-blocking convention. Swapping backends should not require touching call sites.

Two capabilities exist here that the vLLM path does not have:

- ``strict=False`` degrades **per input** instead of failing the batch. Offline sampling over a large
  corpus routinely hits a handful of rows that cannot be encoded (over-length, broken media refs); the
  legacy sampler set ``engine.strict = False`` for exactly this, and losing it would mean one bad row
  discards a whole run's worth of work.
- batching is explicit. transformers has no continuous batching, so inputs are grouped and padded up
  front by the engine's ``batch_sample``.

Not provided, deliberately: colocated weight sync. ``vLLMSampler`` mixes in ``CheckpointEngineMixin``
to receive NCCL-broadcast weights mid-training; this backend is for inference, evaluation and offline
sampling, and a half-working ``receive_weights`` would be worse than an absent one. ``update_weights``
on the engine covers the simple in-process refresh.

And not needed, in the one case where it would otherwise be: passing ``model=<TransformersModel>``
instead of ``model_id`` makes this a facade over a model that already exists, generating inside its
workers. Nothing is loaded and nothing is synced, because there is only ever one set of weights.
"""

from __future__ import annotations
import atexit
import os
from copy import copy
from typing import Any, Optional, Union

from twinkle import DeviceMesh, get_logger, remote_class, remote_function, requires
from twinkle.data_format import InputFeature, SampleResponse, SamplingParams, Trajectory
from twinkle.hub import HubOperation
from twinkle.patch import Patch, apply_patch
from twinkle.perf import timed
from twinkle.sampler import generation
from twinkle.sampler.base import Sampler
from twinkle.data_format import copy_trajectory
from twinkle.utils import FullWeightLoadError
from twinkle.utils.device_mesh import data_parallel_width

logger = get_logger()


@remote_class()
class TransformersSampler(Sampler):
    """Sample with ``AutoModelForCausalLM.generate()``."""


    def __init__(
        self,
        model_id: str = None,
        engine_args: dict[str, Any] = None,
        device_mesh: DeviceMesh = None,
        template: Optional[Any] = None,
        template_kwargs: Optional[dict[str, Any]] = None,
        *,
        model: Any = None,
        **kwargs,
    ):
        """
        Args:
            model_id: HuggingFace model id or local path. Mutually exclusive with ``model``.
            engine_args: Forwarded to :class:`~twinkle.sampler.TransformersEngine` -- ``dtype``,
                ``device_map``, ``max_model_len``, ``attn_implementation``, ``trust_remote_code``, plus
                anything ``from_pretrained`` accepts. Also accepts ``max_batch_size`` (see below).
                Note that its ``model`` entry is a different thing from the ``model`` argument here: it
                is a bare ``nn.Module`` for the engine to generate with in this process, whereas ``model``
                below is a ``TransformersModel`` whose workers do the generating. Both avoid a reload;
                the first is what ``TransformersModel.generate`` uses internally.
            device_mesh: Data-parallel layout of this sampler's replicas.
            template: The chat template (instance, class or registered name) that encodes Trajectory
                inputs. In facade mode it is handed to the model, where encoding happens.
            template_kwargs: Keyword arguments for building ``template``.
            model: A ``TransformersModel`` to generate from instead of loading one. Sampling is then
                done by its workers, on the weights they already hold -- no second copy of the model,
                and no weight sync, which is what makes this worth having during training. Construct
                this facade on the driver without a ``remote_group``: it holds no weights itself, so it
                needs no workers of its own, and the model's ``generate`` does the data-rank slicing.
                ``engine_args`` and ``device_mesh`` belong to the model in this mode and are ignored.
            **kwargs: Accepted and ignored, for signature parity with the other samplers.
        """
        super().__init__()
        requires("transformers")

        if (model_id is None) == (model is None):
            raise ValueError(
                "Pass either model_id, to load a model to sample from, or model, to sample "
                "from one that already exists -- not both and not neither."
            )
        self.model = model
        self.model_id = model_id
        self.device_mesh = device_mesh
        engine_kwargs = dict(engine_args or {})
        # How many prompts go into one padded generate(). Larger is faster until the padding waste
        # from mixed prompt lengths outweighs it, and until activations stop fitting.
        self.max_batch_size = engine_kwargs.pop("max_batch_size", 8)

        # Mirror the other samplers: a private loop on a background thread, so the public methods stay
        # synchronous and blocking even when the caller already runs inside an event loop.
        self._start_async_loop()

        if model is not None:
            # Nothing to build: generation happens in the model's workers.
            self.engine = None
        else:
            from .transformers_engine import TransformersEngine

            self.engine: TransformersEngine = TransformersEngine(model_id, **engine_kwargs)
        if template is not None:
            self.set_template(template, **(template_kwargs or {}))

        self._shutdown_called = False
        atexit.register(self.shutdown)

    def apply_patch(self, patch_cls: Patch | type[Patch] | str, **kwargs) -> None:
        apply_patch(self, patch_cls, **kwargs)

    @remote_function(dispatch="all", collect="first", lazy_collect=False)
    def set_template(self, template_cls, **kwargs):
        """Set the template that turns messages into token ids.

        Handed to the model in facade mode, because that is where encoding happens. It would not work
        here in any case: the base implementation defaults ``model_id`` from this object, and a facade
        has none.
        """
        if self.model is not None:
            return self.model.set_template(template_cls, **kwargs)
        return super().set_template(template_cls, **kwargs)

    # ------------------------------------------------------------------ sampling

    # Same declaration as vLLM/sglang: each request goes to one replica (least loaded, or the one its
    # session_id is pinned to).
    @remote_function(enable_continous_work=True, sticky_key="session_id")
    @timed
    def sample(
        self,
        inputs: InputFeature | list[InputFeature] | Trajectory | list[Trajectory],
        sampling_params: SamplingParams | dict[str, Any] | None = None,
        adapter_name: str = "",
        adapter_path: str | None = None,
        *,
        return_encoded: bool = False,
        use_base_model: bool = False,
        adapter_paths: list[str | None] | None = None,
        strict: bool = True,
        session_id: str | None = None,
    ) -> list[SampleResponse]:
        """Sample completions for ``inputs``.

        Args:
            inputs: ``InputFeature``(s) carrying ``input_ids``, or ``Trajectory``(s) carrying
                ``messages`` (which then requires the sampler to be built with ``template=``).
            sampling_params: ``max_tokens == 0`` means "score, do not generate", matching the vLLM
                backend: one token is generated and discarded so the prompt gets its logprobs.
            adapter_name: Name for the adapter loaded from ``adapter_path``.
            adapter_path: peft adapter to apply to every input in this call.
            adapter_paths: Per-input adapters, one entry per input. Accepted for parity with
                ``vLLMSampler``, but served differently: peft activates one adapter at a time, so
                inputs are grouped by adapter and each group gets its own batch. Correct, and slower
                than vLLM in proportion to the number of distinct adapters -- there is no way to mix
                adapters inside a single transformers forward. Mutually exclusive with ``adapter_path``.
            use_base_model: Ignore any loaded adapter for this call.
            strict: When False, an input that fails to encode or generate yields an empty
                ``SampleResponse`` with ``stop_reason='error'`` instead of aborting the batch, so one
                bad row cannot discard a long offline run. Positions are preserved: the result list
                always lines up with ``inputs``.
            session_id: Routing key: calls sharing it go to the same replica.

        Returns:
            One ``SampleResponse`` per input, each holding ``num_samples`` sequences.
        """
        # Hold the generation gate for the whole call, exactly like the vLLM/SGLang samplers:
        # this backend has no native engine pause, so pause_generation() falls back to the gate,
        # and a sample that never reads it would let the pause spin silently while generation runs.
        with self._gate().read():
            if self.model is not None:
                # Everything below -- encoding, adapter grouping, chunking -- is what the model runs on its
                # own side, so it is forwarded whole rather than half-done here. This does not double-slice:
                # a facade owns no actors, so the decorator above runs it in place and only the model's
                # ``generate`` dispatches. ``inputs`` is normalized to a list first because ``generate``
                # slices by data rank at its own decorator boundary: a bare ``Trajectory`` dict would be
                # recursed into and its ``messages`` split across ranks, whereas a list is sliced as the
                # batch it is.
                inputs_list = self._normalize_inputs(inputs)
                # ``generate`` dispatches ``slice_dp``: every data rank must receive an element (the
                # dispatch guard refuses an empty shard -- a collective on the workers would hang).
                # EvalScope submits per-sample, so a batch smaller than the model's DP width is a
                # normal call here, not a caller error. Replicate the last input up to that width and
                # trim the collected responses back -- the same replicate-and-trim the evaluator's
                # ``SamplerBatcher._complete_batch`` applies for meshed samplers. ``dp_flatten``
                # collects in input order, so the first ``len(inputs_list)`` responses are the
                # caller's; generation is per-input, the replicated rows cannot change their results.
                width = data_parallel_width(getattr(self.model, 'device_mesh', None))
                padded = inputs_list + [inputs_list[-1]] * (width - len(inputs_list)) if 0 < len(inputs_list) < width \
                    else inputs_list
                responses = self.model.generate(
                    padded,
                    sampling_params=sampling_params,
                    adapter_name=adapter_name,
                    adapter_path=adapter_path,
                    return_encoded=return_encoded,
                    use_base_model=use_base_model,
                    adapter_paths=adapter_paths,
                    strict=strict,
                )
                # ``dp_flatten`` collects in input order, so the caller's responses are the first ones.
                return list(responses)[:len(inputs_list)] if len(padded) != len(inputs_list) else responses
            params = self._coerce_params(sampling_params)
            inputs_list = self._normalize_inputs(inputs)
            if not inputs_list:
                return []
            generation.check_adapter_arguments(adapter_paths, adapter_path, len(inputs_list))

            logprobs_only = params.max_tokens == 0
            if logprobs_only:
                params = copy(params)
                params.max_tokens = 1

            encoded, failures = generation.encode_all(
                self.template, inputs_list, logprobs_only=logprobs_only, strict=strict
            )

            results: list[SampleResponse | None] = [None] * len(inputs_list)
            for index, response in failures.items():
                results[index] = response

            pending = [index for index in range(len(inputs_list)) if results[index] is None]
            # One bucket per distinct adapter: a batch can only run under a single active adapter.
            for path, indices in generation.group_by_adapter(pending, adapter_paths, adapter_path).items():
                adapter_uri = self._resolve_adapter(path, adapter_name, use_base_model)
                for chunk in generation.chunks(indices, self.max_batch_size):
                    for index, response in zip(
                        chunk, self._run_chunk(chunk, encoded, params, adapter_uri, strict), strict=False
                    ):  # noqa: E501
                        results[index] = response

            generation.attach_features(self.template, results, encoded, logprobs_only=logprobs_only)
            return [r if r is not None else generation.error_response(encoded.get(i, {})) for i, r in enumerate(results)]

    def sample_stream(
        self,
        inputs: InputFeature | Trajectory | dict[str, Any],
        sampling_params: SamplingParams | dict[str, Any] | None = None,
        adapter_name: str = "",
        adapter_path: str | None = None,
    ):
        """Yield ``(delta_text, finish_reason)`` tuples for a single input."""
        # Same gate contract as sample(): a pause waits for the stream to drain.
        with self._gate().read():
            if self.model is not None:
                yield from self.model.generate_stream(
                    inputs, sampling_params=sampling_params, adapter_name=adapter_name, adapter_path=adapter_path
                )
                return
            params = self._coerce_params(sampling_params)
            feat = copy_trajectory(inputs)
            if self._not_encoded(feat):
                if self.template is None:
                    raise ValueError('Template not set; pass template= to the sampler')
                feat = self.template.encode_prompt(feat, backend='transformers')
            adapter_uri = self._resolve_adapter(adapter_path, adapter_name, use_base_model=False)
            prompt = generation.prompt_ids(feat)
            extra = generation.collate_extra_model_inputs([0], {0: feat}, self.template)
            yield from self._iter_in_loop(
                self.engine.generate_stream(prompt=prompt, sampling_params=params, lora_request=adapter_uri,
                                            extra_model_inputs=extra, use_base_model=adapter_uri is None)
            )

    # ------------------------------------------------------------------ engine passthrough

    def _own_engine(self):
        """The engine this sampler loaded, or a clear failure when it is a facade over a model.

        A facade has no memory of its own to control, and quietly doing nothing would be worse: a caller
        putting a sampler to sleep to free the device would believe it had.
        """
        if self.engine is None:
            raise RuntimeError(
                "This sampler generates through the model it was given, which owns those "
                "weights and that memory; there is no engine here to control. Call the "
                "corresponding method on the model instead."
            )
        return self.engine

    @remote_function(dispatch="all", collect="first", lazy_collect=False)
    def get_state_keys(self):
        return self._run_in_loop(self._own_engine().get_state_keys())

    @remote_function(dispatch="all", collect="first", lazy_collect=False)
    @timed
    def sleep(self, level: int = 1) -> None:
        self._run_in_loop(self._own_engine().sleep(level=level))

    @remote_function(dispatch="all", collect="first", lazy_collect=False)
    @timed
    def wake_up(self, tags: list[str] = None) -> None:
        self._run_in_loop(self._own_engine().wake_up(tags=tags))

    @remote_function(dispatch="all", collect="first", lazy_collect=False, timeout=3600)
    @timed
    def load_full_weights_from_path(self, path: Optional[str] = None) -> int:
        """Load a full (non-LoRA) HF checkpoint into the engine's base model.

        The transformers counterpart of :meth:`vLLMSampler.load_full_weights_from_path`, with
        the same contract: weights are read from disk and streamed straight into the live
        model -- no trainer round-trip, so training weights and optimizer state are never
        touched. Full-parameter training uses the same entry point: its checkpoint is a plain
        HF directory (no ``adapter_config.json``), so it replaces the base weights instead of
        loading as a LoRA adapter. The served ``torch`` backend reaches this through
        ``twinkle_server.sampler.weights.resolve_sampler_weights``.

        Tensors are yielded lazily one at a time (never materialising a full state dict) and
        installed under the engine's generate lock; every checkpoint key must match a live
        parameter, so a wrong-architecture checkpoint fails loud instead of silently no-op'ing
        through ``strict=False``. Shard headers are validated BEFORE any live weight changes.

        Idempotent: repeated calls with the same resolved path are skipped.

        Args:
            path: Local checkpoint dir or a hub model id. Defaults to the ``model_id``
                the sampler was constructed with, i.e. the original pretrained weights.

        Returns:
            1 if weights were (re)loaded, 0 if that path was already loaded.
        """
        import glob
        import json
        from safetensors import safe_open

        engine = self._own_engine()
        path = path or self.model_id
        resolved = path if os.path.exists(path) else HubOperation.download_model(path)
        if getattr(self, '_loaded_full_weights_path', None) == resolved:
            return 0
        if os.path.isfile(os.path.join(resolved, 'adapter_config.json')):
            raise ValueError(f'{resolved} is a LoRA adapter directory, not a full checkpoint; '
                             'pass it as adapter_path to sample() instead')

        # Resolve the shard list eagerly so a bad path fails here rather than part-way
        # through streaming tensors into a live model.
        index_path = os.path.join(resolved, 'model.safetensors.index.json')
        if os.path.exists(index_path):
            with open(index_path, encoding='utf-8') as f:
                weight_map = json.load(f)['weight_map']
            shards = [os.path.join(resolved, s) for s in sorted(set(weight_map.values()))]
        else:
            shards = sorted(glob.glob(os.path.join(resolved, '*.safetensors')))
        if not shards:
            raise FileNotFoundError(f'No .safetensors weights found under {resolved}')
        # Check every shard header before changing any live weights.
        for shard in shards:
            with safe_open(shard, framework='pt', device='cpu') as f:
                if not list(f.keys()):
                    raise ValueError(f'Empty checkpoint shard: {shard}')

        def _iter_weights():
            # safe_open + get_tensor reads one tensor at a time (mmap-backed), so peak
            # host memory is a single tensor rather than the whole shard.
            for shard in shards:
                with safe_open(shard, framework='pt', device='cpu') as f:
                    for name in f.keys():
                        yield name, f.get_tensor(name)

        logger.info(f'Loading full-parameter weights into sampler base model from {resolved}')
        try:
            self._run_in_loop(engine.load_full_weights(_iter_weights()))
        except Exception as error:
            raise FullWeightLoadError(f'Failed to install checkpoint {resolved}') from error
        self._loaded_full_weights_path = resolved
        logger.info(f'Reloaded base weights from {resolved} ({len(shards)} shard(s))')
        return 1

    @remote_function(dispatch="all", collect="first", lazy_collect=False)
    def add_adapter_to_sampler(self, adapter_name: str, config: Any) -> None:
        raise NotImplementedError("TransformersSampler loads adapters from disk; pass adapter_path to sample().")

    @remote_function(dispatch="all", collect="first", lazy_collect=False)
    def shutdown(self):
        """Release the model and stop the background loop. Idempotent; also runs via ``atexit``."""
        if self._shutdown_called:
            return
        self._shutdown_called = True
        try:
            if getattr(self, "engine", None) is not None:
                self._run_in_loop(self.engine.shutdown())
        except Exception as e:
            logger.warning(f"TransformersSampler engine shutdown error: {e}")
        try:
            if self._async_loop.is_running():
                self._async_loop.call_soon_threadsafe(self._async_loop.stop)
            if self._async_thread.is_alive():
                self._async_thread.join(timeout=5)
        except Exception as e:
            logger.warning(f"TransformersSampler event loop shutdown error: {e}")

    # ------------------------------------------------------------------ internals

    @staticmethod
    def _coerce_params(sampling_params) -> SamplingParams:
        if sampling_params is None:
            return SamplingParams()
        if isinstance(sampling_params, dict):
            return SamplingParams.from_dict(sampling_params)
        return sampling_params

    def _resolve_adapter(self, adapter_path: str | None, adapter_name: str, use_base_model: bool) -> str | None:
        if use_base_model or adapter_path is None:
            return None
        local_path = HubOperation.download_model(model_id_or_path=adapter_path)
        return self.engine.load_lora(local_path, adapter_name or None)

    def _run_chunk(
        self,
        chunk: list[int],
        encoded: dict[int, dict[str, Any]],
        params: SamplingParams,
        adapter_uri: str | None,
        strict: bool,
    ) -> list[SampleResponse]:
        """Generate for one padded batch, falling back to one-at-a-time to isolate a bad input."""

        def call_batch(prompts, extra):
            return self._run_in_loop(
                self.engine.batch_sample(
                    prompts,
                    params,
                    num_samples=params.num_samples,
                    logprobs=params.logprobs is not None,
                    include_prompt_logprobs=params.prompt_logprobs is not None,
                    topk_prompt_logprobs=params.prompt_logprobs or 0,
                    adapter_uri=adapter_uri,
                    extra_model_inputs=extra or None,
                    use_base_model=adapter_uri is None,
                )
            )

        return generation.run_chunk(chunk, encoded, call_batch, template=self.template, strict=strict)
