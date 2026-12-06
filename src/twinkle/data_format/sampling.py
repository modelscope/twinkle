# Copyright (c) ModelScope Contributors. All rights reserved.
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Optional, Union

from .trajectory import Trajectory

StopReason = Literal["length", "stop", "abort", "error"]

#: Generation budget when ``max_tokens`` is unset; the engines' own defaults disagree (vLLM caps
#: an unspecified request at 16 tokens), so the unset case is normalised here once.
DEFAULT_MAX_TOKENS = 2048


class _StaticLogitBiasProcessor:
    """Transformers-compatible processor that applies a constant token-id bias."""

    def __init__(self, logit_bias: Mapping[int, float]):
        self.logit_bias = {int(token_id): float(value) for token_id, value in logit_bias.items()}

    def __call__(self, input_ids, scores):
        import torch

        ids = torch.as_tensor(
            list(self.logit_bias),
            dtype=torch.long,
            device=scores.device,
        )
        bias = torch.as_tensor(
            list(self.logit_bias.values()),
            dtype=scores.dtype,
            device=scores.device,
        )
        biased = scores.clone()
        return biased.index_copy_(-1, ids, biased.index_select(-1, ids) + bias)


@dataclass
class SamplingParams:
    max_tokens: int | None = None
    seed: int | None = None
    stop: str | Sequence[str] | Sequence[int] | None = None
    # Whether what ``stop`` matched stays in the output; vLLM drops it by default (string and token-id
    # forms alike), so an agent stopped at '</tool_call>' would train on unclosed blocks every turn.
    include_stop_str_in_output: bool = False
    temperature: float = 1.0
    top_k: int = -1
    top_p: float = 1.0
    repetition_penalty: float = 1.0
    logprobs: int = None
    prompt_logprobs: int = None
    logit_bias: dict[int, float] | None = None
    num_samples: int = 1

    def __post_init__(self):
        if not isinstance(self.temperature, (int, float)):
            raise ValueError(f"temperature must be a number, got {type(self.temperature)}")
        if self.temperature < 0:
            raise ValueError(f"temperature must be >= 0, got {self.temperature}")

        if not isinstance(self.top_p, (int, float)):
            raise ValueError(f"top_p must be a number, got {type(self.top_p)}")
        if not 0 < self.top_p <= 1:
            raise ValueError(f"top_p must be in range (0, 1], got {self.top_p}")

        if not isinstance(self.top_k, int):
            raise ValueError(f"top_k must be an int, got {type(self.top_k)}")
        if self.top_k != -1 and self.top_k < 1:
            raise ValueError(f"top_k must be -1 or >= 1, got {self.top_k}")

        if self.logprobs is not None:
            if not isinstance(self.logprobs, int):
                raise ValueError(f"logprobs must be an int or None, got {type(self.logprobs)}")
            if self.logprobs < 0:
                raise ValueError(f"logprobs must be >= 0, got {self.logprobs}")

        if self.prompt_logprobs is not None:
            if not isinstance(self.prompt_logprobs, int):
                raise ValueError(f"prompt_logprobs must be an int or None, got {type(self.prompt_logprobs)}")
            if self.prompt_logprobs < 0:
                raise ValueError(f"prompt_logprobs must be >= 0, got {self.prompt_logprobs}")

        if self.logit_bias is not None:
            if not isinstance(self.logit_bias, Mapping):
                raise ValueError(f"logit_bias must be a mapping or None, got {type(self.logit_bias)}")
            normalized = {}
            for token_id, value in self.logit_bias.items():
                if isinstance(token_id, bool):
                    raise ValueError(f"logit_bias token ids must be integers, got {token_id!r}")
                try:
                    token_id = int(token_id)
                except (TypeError, ValueError) as error:
                    raise ValueError(f"logit_bias token ids must be integers, got {token_id!r}") from error
                if token_id < 0:
                    raise ValueError(f"logit_bias token ids must be non-negative, got {token_id}")
                if not isinstance(value, (int, float)) or isinstance(value, bool):
                    raise ValueError(f"logit_bias values must be numeric, got {value!r}")
                value = float(value)
                if math.isnan(value) or value == float('inf'):
                    raise ValueError(f"logit_bias values must be finite or -inf, got {value}")
                normalized[token_id] = value
            self.logit_bias = normalized or None

        if not isinstance(self.num_samples, int):
            raise ValueError(f"num_samples must be an int, got {type(self.num_samples)}")
        if self.num_samples < 1:
            raise ValueError(f"num_samples must be >= 1, got {self.num_samples}")

        if self.max_tokens is not None:
            if not isinstance(self.max_tokens, int):
                raise ValueError(f"max_tokens must be an int or None, got {type(self.max_tokens)}")
            if self.max_tokens < 0:
                raise ValueError(f"max_tokens must be >= 1, got {self.max_tokens}")

        if not isinstance(self.repetition_penalty, (int, float)):
            raise ValueError(f"repetition_penalty must be a number, got {type(self.repetition_penalty)}")
        if self.repetition_penalty <= 0:
            raise ValueError(f"repetition_penalty must be > 0, got {self.repetition_penalty}")

    def to_vllm(self, **kwargs):
        """Convert to vLLM SamplingParams."""
        from vllm import SamplingParams as VLLMSamplingParams

        kwargs = {
            "temperature": self.temperature,
            "top_p": self.top_p,
            "n": self.num_samples,
            **kwargs,
        }

        kwargs["max_tokens"] = DEFAULT_MAX_TOKENS if self.max_tokens is None else self.max_tokens

        if self.seed is not None:
            kwargs["seed"] = self.seed

        # Always carried, including -1 ("disabled"): omitting it would let engine defaults
        # (possibly seeded from generation_config.json) keep filtering; a caller override wins.
        kwargs.setdefault("top_k", self.top_k)

        if self.repetition_penalty != 1.0:
            kwargs["repetition_penalty"] = self.repetition_penalty

        if self.stop:
            if isinstance(self.stop, str):
                kwargs["stop"] = [self.stop]
            elif isinstance(self.stop, (list, tuple)) and self.stop and isinstance(self.stop[0], int):
                kwargs["stop_token_ids"] = list(self.stop)
            else:
                kwargs["stop"] = list(self.stop)
            if self.include_stop_str_in_output:
                kwargs["include_stop_str_in_output"] = True

        if self.logprobs is not None:
            kwargs["logprobs"] = self.logprobs

        if self.prompt_logprobs is not None:
            kwargs["prompt_logprobs"] = self.prompt_logprobs

        if self.logit_bias:
            kwargs["logit_bias"] = dict(self.logit_bias)

        vllm_params = VLLMSamplingParams(**kwargs)
        if self.num_samples > 1:
            from vllm.sampling_params import RequestOutputKind

            vllm_params.output_kind = RequestOutputKind.FINAL_ONLY
        return vllm_params

    def to_sglang(self, **kwargs) -> dict[str, Any]:
        """Convert to the dict sglang takes as its ``sampling_params``.

        sglang calls the token budget ``max_new_tokens``, the seed ``sampling_seed``, and keeps stop
        token ids separate from stop strings. ``logprobs``/``prompt_logprobs`` are deliberately absent:
        sglang requests those per generate() call rather than through the sampling parameters, so
        :class:`~twinkle.sampler.SGLangEngine` translates them instead.
        """
        params = {
            "temperature": self.temperature,
            "top_p": self.top_p,
            "n": self.num_samples,
            **kwargs,
        }

        params["max_new_tokens"] = DEFAULT_MAX_TOKENS if self.max_tokens is None else self.max_tokens

        if self.seed is not None:
            params["sampling_seed"] = self.seed

        # -1 means "all tokens" to sglang; carry it explicitly so a model-declared
        # default top_k cannot survive a request that disabled top-k (see to_vllm).
        params.setdefault("top_k", self.top_k)

        if self.repetition_penalty != 1.0:
            params["repetition_penalty"] = self.repetition_penalty

        if self.stop:
            if isinstance(self.stop, str):
                params["stop"] = [self.stop]
            elif isinstance(self.stop, (list, tuple)) and self.stop and isinstance(self.stop[0], int):
                params["stop_token_ids"] = list(self.stop)
            else:
                params["stop"] = list(self.stop)
            if self.include_stop_str_in_output:
                params["no_stop_trim"] = True

        if self.logit_bias:
            params["logit_bias"] = dict(self.logit_bias)

        return params

    def to_transformers(self, tokenizer=None) -> dict[str, Any]:
        """Convert to transformers generate() kwargs."""
        import torch

        gen_kwargs = {
            "do_sample": self.temperature > 0,
            "temperature": self.temperature,
            "top_p": self.top_p,
        }

        if self.max_tokens is not None:
            gen_kwargs["max_new_tokens"] = self.max_tokens
        else:
            gen_kwargs["max_new_tokens"] = DEFAULT_MAX_TOKENS

        if self.seed is not None:
            torch.manual_seed(self.seed)

        # HF spells "disabled" as 0; carry it explicitly so generation_config's own top_k
        # cannot keep filtering a request that asked for no top-k cut.
        gen_kwargs["top_k"] = self.top_k if self.top_k > 0 else 0

        if self.repetition_penalty != 1.0:
            gen_kwargs["repetition_penalty"] = self.repetition_penalty

        if self.logit_bias:
            from transformers import LogitsProcessorList

            gen_kwargs["logits_processor"] = LogitsProcessorList(
                [_StaticLogitBiasProcessor(self.logit_bias)])

        if tokenizer is not None:
            gen_kwargs["pad_token_id"] = tokenizer.pad_token_id
            gen_kwargs["eos_token_id"] = tokenizer.eos_token_id

            if self.stop:
                if not isinstance(self.stop, str) and isinstance(self.stop[0], int):
                    eos = tokenizer.eos_token_id
                    eos_ids = [] if eos is None else ([eos] if isinstance(eos, int) else list(eos))
                    gen_kwargs["eos_token_id"] = eos_ids + list(self.stop)
                else:
                    from transformers import StopStringCriteria, StoppingCriteriaList
                    stops = [self.stop] if isinstance(self.stop, str) else list(self.stop)
                    gen_kwargs["stopping_criteria"] = StoppingCriteriaList([StopStringCriteria(tokenizer, stops)])

        return gen_kwargs

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "SamplingParams":
        """Create SamplingParams from a dict; keys that are not fields are ignored.

        The caller's dict is never mutated: the max_new_tokens -> max_tokens rename happens on a copy.
        """
        d = dict(d)
        if "max_new_tokens" in d and "max_tokens" not in d:
            d["max_tokens"] = d.pop("max_new_tokens")

        valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in d.items() if k in valid_fields}

        return cls(**filtered)


@dataclass
class SamplingMask:
    """CSR token support sets aligned with sampled sequence tokens."""

    token_ids: list[int]
    offsets: list[int]


@dataclass
class SampledSequence:
    """A single sampled sequence with tokens and logprobs."""

    stop_reason: StopReason
    tokens: list[int]
    logprobs: list[list[tuple[int, float]]] | None = None
    #: Decoded text pieces aligned entry-for-entry with ``logprobs`` (sampled token first, then
    #: the top-k alternatives); backends that cannot detokenize leave this ``None``.
    logprob_tokens: list[list[str]] | None = None
    decoded: str = None
    new_input_feature: Trajectory | None = None
    routed_experts: Any | None = None
    sampling_masks: SamplingMask | None = None


@dataclass
class SampleResponse:
    """Response from a sampling request."""

    sequences: Sequence[SampledSequence]
    prompt_token_ids: list[int] | None = None
    prompt_logprobs: list[float | None] | None = None
    topk_prompt_logprobs: list[list[tuple[int, float]] | None] | None = None


#: Pooling heads in vLLM's vocabulary; a cross-encoder relevance score is served as ``classify``
#: (flagged via is_cross_encoder), while a generative reranker runs on the generation path.
PoolingTask = Literal["embed", "classify", "decision"]

#: The decision (System-1 scoring) checkpoint families a serving engine scores natively.
DECISION_FAMILIES = ("kev", "clef")


def pooling_to_list(raw: Any, normalize: bool = False) -> list[float]:
    """Coerce a backend's pooled output to a flat ``List[float]``.

    Backends disagree on the container (tensor, list/array, bare scalar); everything downstream
    wants plain floats. ``normalize`` L2-normalises the vector, as retrieval embeddings need.
    """
    values = raw
    if hasattr(values, "detach"):
        values = values.detach()
    if hasattr(values, "float"):
        try:
            values = values.float()
        except (TypeError, ValueError, RuntimeError):
            pass
    if hasattr(values, "cpu"):
        try:
            values = values.cpu()
        except (TypeError, ValueError, RuntimeError):
            pass
    if hasattr(values, "tolist"):
        values = values.tolist()
    if isinstance(values, (int, float)):
        values = [float(values)]
    else:
        values = [float(v) for v in values]
    if normalize:
        import math

        norm = math.sqrt(sum(v * v for v in values))
        if norm > 0:
            values = [v / norm for v in values]
    return values


@dataclass
class PoolingParams:
    """Parameters for a pooling (non-generative) forward -- the counterpart of :class:`SamplingParams`.

    ``task`` uses vLLM's pooling vocabulary directly. ``use_activation`` applies the head's
    activation (sigmoid on a cross-encoder score, softmax on class logits). ``is_cross_encoder``
    marks a (query, document) relevance score; sglang routes on it explicitly, vLLM infers it
    from the model. ``dimensions`` truncates an embedding (Matryoshka-style); ``normalize``
    L2-normalises the vector. ``decision`` is a System-1 scoring forward (one logit per option),
    served only by SGLang for the ``decision_family`` checkpoint families (``kev`` / ``clef``).
    """

    task: PoolingTask = "embed"
    use_activation: bool = False
    is_cross_encoder: bool = False
    dimensions: int | None = None
    normalize: bool = False
    decision_family: str | None = None

    def __post_init__(self):
        valid = ("embed", "classify", "decision")
        if self.task not in valid:
            raise ValueError(f"task must be one of {valid}, got {self.task!r}")
        if self.task == "decision" and self.decision_family not in DECISION_FAMILIES:
            raise ValueError(f"task 'decision' needs decision_family one of {DECISION_FAMILIES}, "
                             f"got {self.decision_family!r}")
        if self.task != "decision" and self.decision_family is not None:
            raise ValueError('decision_family is only read by task \'decision\'; set task or drop it.')
        if self.dimensions is not None:
            if not isinstance(self.dimensions, int) or isinstance(self.dimensions, bool):
                raise ValueError(f"dimensions must be an int or None, got {type(self.dimensions)}")
            if self.dimensions <= 0:
                raise ValueError(f"dimensions must be > 0, got {self.dimensions}")

    def to_vllm(self, *, task: str | None = None, **kwargs):
        """Convert to vLLM's ``PoolingParams``, keeping only the fields the installed version takes.

        ``task`` overrides the request task for the backend call (e.g. the vLLM backend maps a
        ``classify`` request onto ``token_classify`` for a reward architecture whose pooler only
        supports that task); the caller-facing :class:`PoolingResponse` keeps the original task.
        """
        import inspect

        from vllm.pooling_params import PoolingParams as VLLMPoolingParams

        params = dict(kwargs)
        signature = inspect.signature(VLLMPoolingParams).parameters
        if "task" in signature:
            params["task"] = task if task is not None else self.task
        if self.use_activation:
            if "use_activation" in signature:
                params["use_activation"] = True
            elif "activation" in signature:
                params["activation"] = True
        if self.dimensions is not None and "dimensions" in signature:
            params["dimensions"] = self.dimensions
        return VLLMPoolingParams(**params)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "PoolingParams":
        """Create PoolingParams from a dict, ignoring keys that are not fields."""
        valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in d.items() if k in valid_fields}
        return cls(**filtered)


@dataclass
class PoolingResponse:
    """Response from a pooling (encode) request.

    ``data`` is a flat list of floats whose meaning follows ``task``: an embedding vector for
    ``embed``, per-class logits/probs for ``classify`` (a cross-encoder score is the single value),
    or one logit per option for ``decision``. Plain python so it crosses Ray's result boundary
    and serialises to jsonl without further conversion.
    """

    data: list[float]
    task: PoolingTask = "embed"
    prompt_token_ids: list[int] | None = None
    #: What the backend adds about the record it scored; ``decision`` names the option count of each
    #: question (``n_options``), the boundaries ``data``'s flat logits are grouped by.
    meta: dict | None = None


def _sampler_candidates(tokens: list[int], logprobs) -> list[list[tuple[int, float]]]:
    """Per-token ``(token_id, logprob)`` candidates; a scalar logprob means sampled-only."""
    if logprobs is None:
        return []
    if len(logprobs) != len(tokens):
        raise RuntimeError('sampled tokens and logprobs must have the same length')
    rows: list[list[tuple[int, float]]] = []
    for token, position in zip(tokens, logprobs):
        if isinstance(position, (int, float)):
            rows.append([(int(token), float(position))])
        else:
            rows.append([(int(token_id), float(value)) for token_id, value in (position or [])])
    return rows


def topk_head(tokens: list[int], logprobs) -> tuple[list[list[int]], list[list[float]]]:
    """Sampler logprobs as (ids, logps) heads, one row per sampled token."""
    rows = _sampler_candidates(tokens, logprobs)
    return [[token_id for token_id, _ in row] for row in rows], [[value for _, value in row] for row in rows]


def sampled_token_logprobs(tokens: list[int], logprobs) -> list[float]:
    """Normalize sampler logprobs to one scalar for each sampled token."""
    result: list[float] = []
    for token, row in zip(tokens, _sampler_candidates(tokens, logprobs)):
        matched = next((value for token_id, value in row if token_id == int(token)), None)
        if matched is None:
            raise RuntimeError(f"sampled token {token} is missing from its returned logprobs: {row!r}.")
        result.append(float(matched))
    return result
