# Copyright (c) ModelScope Contributors. All rights reserved.
"""Deterministic numpy-only mock sampler; duck-typed against the Sampler surface rather than subclassed to keep the module self-contained."""

from __future__ import annotations
import time
from collections.abc import Iterable
from typing import Any

import numpy as np

from twinkle import remote_class, remote_function
from twinkle.data_format import SampledSequence, SampleResponse, SamplingParams
from twinkle.patch import apply_patch
from twinkle.utils.logger import get_logger
from twinkle.utils.seed import stable_seed

logger = get_logger()


@remote_class()
class MockSampler:
    """Deterministic mock sampler for CPU-only testing.

    Opt-in multi-turn knobs (construction time or per-call ``sample()`` kwargs):

    - ``stop_reason`` (default ``'length'``): stop reason for every sampled sequence;
      ``'stop'`` lets a multi-turn loop proceed to tool-call parsing.
    - ``tool_call_text`` (default ``None``): emitted as ``SampledSequence.decoded`` on
      the configured turns to exercise tool-call parsing.
    - ``tool_call_turns`` (default ``(1,)`` when ``tool_call_text`` is set): 1-based turn
      indices for injection; one turn is one ``sample()`` invocation.
    """

    def __init__(
        self,
        model_id: str,
        *,
        seed: int = 0,
        vocab_size: int = 32,
        stop_reason: str = "length",
        tool_call_text: str | None = None,
        tool_call_turns: Iterable[int] | None = None,
        **kwargs: Any,
    ) -> None:
        self.model_id = model_id
        self._seed = int(seed)
        self._vocab_size = int(vocab_size)
        self._adapters: dict[str, Any] = {}
        # Multi-turn control-flow knobs (see class docstring).
        self._stop_reason = str(stop_reason)
        self._tool_call_text = tool_call_text
        self._tool_call_turns = self._normalize_turns(tool_call_turns, tool_call_text)
        # Per-round counter for ``tool_call_turns``; only consulted when tool-call injection is
        # active, so the default path stays stateless and deterministic.
        self._round = 0
        # Surface extra ctor kwargs as a DEBUG warning so real-backend signature drift is
        # visible instead of silently discarded.
        if kwargs:
            logger.debug("MockSampler ignoring unknown ctor kwargs: %s", sorted(kwargs))
        # Match the Sampler base attributes so duck-typed callers don't surprise.
        self.engine = None
        self.template = None

    # ----- Sampler interface --------------------------------------------- #

    @remote_function()
    def unload_adapter_paths(self, adapter_paths: list[str]) -> None:
        """Mirror the production cache-eviction API for control-plane tests."""
        return None

    @remote_function()
    def sample(
        self,
        inputs: Any,
        sampling_params: SamplingParams | None = None,
        adapter_name: str = "",
        *,
        num_samples: int = 1,
        **kwargs: Any,
    ) -> list[SampleResponse]:
        # Real samplers accept extra kwargs (adapter_path, adapter_uri, ...) that handlers always
        # forward; swallow them so the mock stays callable through the same call sites.
        max_tokens = self._resolve_max_tokens(sampling_params)
        if max_tokens is None or max_tokens < 1:
            raise ValueError(
                f"max_tokens must be >= 1, got {max_tokens!r} (set sampling_params.max_tokens to a positive integer)"
            )

        # Per-call knobs override ctor defaults; advance the round counter that
        # ``tool_call_turns`` addresses.
        stop_reason = self._resolve_stop_reason(kwargs)
        tool_call_text = self._resolve_tool_call_text(kwargs)
        tool_call_turns = self._resolve_tool_call_turns(kwargs, tool_call_text)
        self._round += 1
        inject_tool_call = tool_call_text is not None and self._round in tool_call_turns
        decoded = tool_call_text if inject_tool_call else None

        normalized = self._normalize_inputs(inputs)
        responses: list[SampleResponse] = []
        for prompt_idx, pif in enumerate(normalized):
            sequences: list[SampledSequence] = []
            for sample_idx in range(num_samples):
                seed = stable_seed(self.model_id, adapter_name, self._seed, prompt_idx, sample_idx)
                rng = np.random.default_rng(seed)
                tokens = [int(t) for t in rng.integers(low=0, high=max(1, self._vocab_size), size=max_tokens)]
                logprobs_per_token = rng.uniform(-2.0, 0.0, size=max_tokens).astype(float).tolist()
                # ``SampledSequence.logprobs`` is top-k per position; the mock returns top-1 with
                # the chosen token (the tinker handler flattens it to a single logprob).
                logprobs = [[(tok, float(lp))] for tok, lp in zip(tokens, logprobs_per_token, strict=False)]
                sequences.append(
                    SampledSequence(
                        stop_reason=stop_reason,
                        tokens=tokens,
                        logprobs=logprobs,
                        decoded=decoded,
                        new_input_feature=self._build_new_input_feature(pif, tokens),
                    )
                )
            responses.append(SampleResponse(sequences=sequences))
        return responses

    @remote_function()
    def sample_stream(
        self,
        inputs: Any,
        sampling_params: SamplingParams | None = None,
        adapter_name: str = "",
        adapter_path: str | None = None,
    ):
        """Yield (delta_text, finish_reason) tuples one token at a time."""
        max_tokens = self._resolve_max_tokens(sampling_params)
        if max_tokens is None or max_tokens < 1:
            raise ValueError(f"max_tokens must be >= 1, got {max_tokens!r}")

        seed = stable_seed(self.model_id, adapter_name, 0, 0)
        rng = np.random.default_rng(seed)
        tokens = [int(t) for t in rng.integers(low=0, high=max(1, self._vocab_size), size=max_tokens)]

        for i, tok in enumerate(tokens):
            is_last = i == len(tokens) - 1
            time.sleep(0.05)
            yield str(tok), ("length" if is_last else None)

    def sample_stream_to_queue(self, queue, inputs, sampling_params=None, adapter_name="", adapter_path=None):
        """Push streaming deltas to a cross-process Ray queue."""
        from twinkle.utils.streaming import stream_to_queue

        stream_to_queue(self, queue, inputs, sampling_params, adapter_name, adapter_path)

    @remote_function()
    def apply_patch(self, patch_cls: Any, **kwargs: Any) -> None:
        apply_patch(self, patch_cls, **kwargs)

    @remote_function()
    def load_full_weights_from_path(self, path: str, *args: Any, **kwargs: Any) -> int:
        """No-op full-weight load for the mock full-parameter sampling path."""
        return 0

    @remote_function()
    def set_template(self, template_cls: Any, **kwargs: Any) -> None:
        """Acknowledge template setup; mock generation only operates on token IDs."""
        return None

    @remote_function()
    def reset_prefix_cache(self) -> None:
        return None

    # ----- Adapter management -------------------------------------------- #

    @remote_function()
    def add_adapter_to_sampler(self, adapter_name: str, config: Any) -> None:
        self._adapters[adapter_name] = config

    @remote_function()
    def has_adapter(self, adapter_name: str) -> bool:
        return adapter_name in self._adapters

    # ----- Helpers ------------------------------------------------------- #

    @staticmethod
    def _normalize_inputs(inputs: Any) -> list[Any]:
        if inputs is None:
            return [None]
        if isinstance(inputs, list):
            return inputs if inputs else [None]
        return [inputs]

    @staticmethod
    def _resolve_max_tokens(params: SamplingParams | None) -> int | None:
        if params is None:
            return None
        return getattr(params, "max_tokens", None)

    @staticmethod
    def _normalize_turns(turns: Iterable[int] | None, tool_call_text: str | None) -> frozenset[int]:
        """Normalise ``tool_call_turns``; defaults to ``{1}`` when ``tool_call_text`` is set."""
        if turns is None:
            return frozenset({1}) if tool_call_text is not None else frozenset()
        return frozenset(int(t) for t in turns)

    def _resolve_stop_reason(self, kwargs: dict[str, Any]) -> str:
        if "stop_reason" in kwargs and kwargs["stop_reason"] is not None:
            return str(kwargs["stop_reason"])
        return self._stop_reason

    def _resolve_tool_call_text(self, kwargs: dict[str, Any]) -> str | None:
        if "tool_call_text" in kwargs:
            return kwargs["tool_call_text"]
        return self._tool_call_text

    def _resolve_tool_call_turns(
        self,
        kwargs: dict[str, Any],
        tool_call_text: str | None,
    ) -> frozenset[int]:
        if "tool_call_turns" in kwargs and kwargs["tool_call_turns"] is not None:
            return self._normalize_turns(kwargs["tool_call_turns"], tool_call_text)
        if tool_call_text is not None and not self._tool_call_turns:
            return frozenset({1})
        return self._tool_call_turns

    @staticmethod
    def _build_new_input_feature(pif: Any, tokens: list[int]) -> dict[str, Any]:
        """Deterministically append sampled ``tokens`` to ``pif``; labels and completion mask
        mark the positions predicting sampled tokens, no tokenizer or template needed.
        """
        feat: dict[str, Any] = dict(pif) if isinstance(pif, dict) else {}
        prev_ids = list(feat.get("input_ids") or [])
        prev_labels = feat.get("labels")
        if prev_labels is not None and len(prev_labels) == len(prev_ids):
            labels = list(prev_labels)
        else:
            # No (or misaligned) prior labels: treat the entire prior context as
            # non-trainable so only this round's sampled tokens count.
            labels = [-100] * len(prev_ids)
        prev_mask = feat.get("completion_mask")
        if prev_mask is not None and len(prev_mask) == len(prev_ids):
            completion_mask = list(prev_mask)
        else:
            completion_mask = [0 if label == -100 else 1 for label in labels]

        feat["input_ids"] = prev_ids + list(tokens)
        # The wire feature is in prediction order. The first new token is
        # predicted at the last prompt position, and the tail remains masked.
        scored_tokens = tokens if prev_ids else tokens[1:]
        feat["labels"] = labels[:-1] + scored_tokens + [-100]
        feat["completion_mask"] = completion_mask[:-1] + [1] * len(scored_tokens) + [0]
        feat["length"] = len(feat["input_ids"])
        if "attention_mask" in feat:
            feat["attention_mask"] = list(feat["attention_mask"]) + [1] * len(tokens)
        if "position_ids" in feat:
            feat["position_ids"] = list(range(feat["length"]))
        return feat
