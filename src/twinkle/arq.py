# Copyright (c) ModelScope Contributors. All rights reserved.
"""Shared primitives for Autoregressive Q PPO (ARQ-PPO).

ARQ-PPO reserves two otherwise unused vocabulary entries as the positive and
negative value readouts.  The same causal LM head therefore produces:

* policy log-probabilities over ordinary vocabulary tokens;
* ``V(s_t)`` from the hidden state immediately before an assistant action;
* ``Q(s_t, a_t)`` from the hidden state on the action's final token.

Only the two value rows of the LM head are projected for V/Q.  Policy
log-probabilities are evaluated in chunks so a forward never materialises a
full ``[batch, sequence, vocab]`` tensor just for this loss.
"""

from __future__ import annotations
import contextlib
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Optional

import torch
import torch.nn.functional as F

from twinkle.data_format import trainable_runs, turn_token_spans

ARQ_ROLLOUT_LOGIT_BIAS = -100.0
ARQ_OUTPUT_FIELDS = ("arq_v_values", "arq_q_values")


def _single_token_id(
    tokenizer,
    token: str | None,
    token_id: int | None,
    name: str,
) -> tuple[int, str]:
    """Resolve one token and prove that it is atomic in this tokenizer."""
    encoded_from_text = None
    if token is not None:
        encoded = tokenizer.encode(token, add_special_tokens=False)
        if len(encoded) != 1:
            raise ValueError(f"ARQ {name} token {token!r} must encode to exactly one token, got {encoded!r}")
        encoded_from_text = int(encoded[0])

    if token_id is None and encoded_from_text is None:
        raise ValueError(f"ARQ requires either the {name} token string or its token id")

    resolved = int(token_id) if token_id is not None else encoded_from_text
    if encoded_from_text is not None and resolved != encoded_from_text:
        raise ValueError(
            f"ARQ {name} token id {resolved} disagrees with tokenizer encoding {encoded_from_text} for {token!r}"
        )

    vocab_size = len(tokenizer)
    if resolved < 0 or resolved >= vocab_size:
        raise ValueError(f"ARQ {name} token id {resolved} is outside the tokenizer vocabulary [0, {vocab_size})")

    if token is None:
        try:
            token = tokenizer.decode(
                [resolved],
                skip_special_tokens=False,
                clean_up_tokenization_spaces=False,
            )
        except TypeError:
            token = tokenizer.decode([resolved], skip_special_tokens=False)
        if tokenizer.encode(token, add_special_tokens=False) != [resolved]:
            raise ValueError(
                f"ARQ {name} token id {resolved} is not a stable single-token string; "
                "configure the token text explicitly"
            )
    return resolved, token


def resolve_value_tokens(
    tokenizer,
    *,
    positive_token: str | None = None,
    negative_token: str | None = None,
    positive_token_id: int | None = None,
    negative_token_id: int | None = None,
) -> dict[str, Any]:
    """Resolve a stable, distinct positive/negative value-token pair."""
    if tokenizer is None:
        raise ValueError("ARQ value-token resolution requires a tokenizer")

    positive_id, positive = _single_token_id(tokenizer, positive_token, positive_token_id, "positive")
    negative_id, negative = _single_token_id(tokenizer, negative_token, negative_token_id, "negative")
    if positive_id == negative_id:
        raise ValueError("ARQ positive and negative value tokens must differ")

    protected_ids = {
        int(token_id)
        for token_id in (
            getattr(tokenizer, "bos_token_id", None),
            getattr(tokenizer, "eos_token_id", None),
            getattr(tokenizer, "pad_token_id", None),
        )
        if token_id is not None
    }
    if {positive_id, negative_id} & protected_ids:
        raise ValueError("ARQ value tokens cannot be BOS, EOS, or PAD")
    if {positive, negative} & {"<|im_start|>", "<|im_end|>"}:
        raise ValueError("ARQ value tokens cannot be chat-template delimiters")

    return {
        "positive_token_id": positive_id,
        "negative_token_id": negative_id,
        "positive_token": positive,
        "negative_token": negative,
    }


def merge_logit_bias(
    current: Mapping[int | str, float] | None,
    excluded_token_ids: Iterable[int],
    *,
    bias: float = ARQ_ROLLOUT_LOGIT_BIAS,
) -> dict[int, float]:
    """Merge ARQ exclusions into an existing token-id logit-bias map."""
    merged = {int(token_id): float(value) for token_id, value in dict(current or {}).items()}
    for token_id in excluded_token_ids:
        token_id = int(token_id)
        if token_id < 0:
            raise ValueError(f"ARQ excluded token id must be non-negative, got {token_id}")
        previous = merged.get(token_id)
        merged[token_id] = float(bias) if previous is None else min(previous, float(bias))
    return merged


@dataclass(frozen=True)
class ARQConfig:
    """Algorithm-critical ARQ-PPO configuration.

    ``positive_token_id`` and ``negative_token_id`` identify the two reserved
    readout rows in the LM head.  Values are bounded by ``reward_max`` through a
    tanh readout, and ``value_temperature`` scales the logit gap.
    """

    positive_token_id: int
    negative_token_id: int
    value_temperature: float = 1.0
    reward_max: float = 1.0

    def __post_init__(self) -> None:
        if int(self.positive_token_id) == int(self.negative_token_id):
            raise ValueError("ARQ positive and negative value token ids must differ")
        if int(self.positive_token_id) < 0 or int(self.negative_token_id) < 0:
            raise ValueError("ARQ value token ids must be non-negative")
        if self.value_temperature <= 0:
            raise ValueError(f"ARQ value_temperature must be positive, got {self.value_temperature}")
        if self.reward_max <= 0:
            raise ValueError(f"ARQ reward_max must be positive, got {self.reward_max}")

    @property
    def value_token_ids(self) -> tuple[int, int]:
        return int(self.positive_token_id), int(self.negative_token_id)

    @classmethod
    def from_tokenizer(
        cls,
        tokenizer,
        *,
        positive_token: str | None = None,
        negative_token: str | None = None,
        positive_token_id: int | None = None,
        negative_token_id: int | None = None,
        value_temperature: float = 1.0,
        reward_max: float = 1.0,
    ) -> ARQConfig:
        resolved = resolve_value_tokens(
            tokenizer,
            positive_token=positive_token,
            negative_token=negative_token,
            positive_token_id=positive_token_id,
            negative_token_id=negative_token_id,
        )
        return cls(
            positive_token_id=resolved["positive_token_id"],
            negative_token_id=resolved["negative_token_id"],
            value_temperature=value_temperature,
            reward_max=reward_max,
        )

    def mask_sampling_params(self, params):
        """Return ``params`` with the two value tokens suppressed."""
        return replace(
            params,
            logit_bias=merge_logit_bias(
                getattr(params, "logit_bias", None),
                self.value_token_ids,
            ),
        )


@dataclass(frozen=True)
class ARQTurnLayout:
    """Full-input token positions for one trajectory's trainable turns."""

    policy_positions: tuple[int, ...]
    target_token_ids: tuple[int, ...]
    turn_spans: tuple[tuple[int, int], ...]
    value_positions: tuple[int, ...]
    action_positions: tuple[int, ...]

    @property
    def num_turns(self) -> int:
        return len(self.turn_spans)


def build_turn_layout(encoded: Mapping[str, Any]) -> ARQTurnLayout:
    """Build exact policy/V/Q positions for one encoded trajectory.

    ``trainable_runs`` returns input-order positions of policy-produced tokens.
    The LM head input before token ``j`` is ``j - 1``; the hidden state on token
    ``j`` (after consuming it) is the Q boundary.
    """
    runs = trainable_runs(dict(encoded))
    positions = [position for run in runs for position in run]
    spans = tuple(turn_token_spans(dict(encoded)))
    if not positions:
        raise ValueError("ARQ requires at least one trainable assistant token")
    if len(spans) != len(runs):
        raise ValueError(f"ARQ turn spans ({len(spans)}) disagree with trainable runs ({len(runs)})")
    if positions[0] <= 0:
        raise ValueError("ARQ cannot read V(s) before the first input token")

    labels = list(encoded.get("labels") or ())
    policy_positions = tuple(position - 1 for position in positions)
    # ``labels`` arrive shifted: labels[j - 1] is the target token at input
    # position j, which is exactly the policy action selected by hidden[j - 1].
    target_token_ids = tuple(int(labels[position - 1]) for position in positions)
    value_positions: list[int] = []
    action_positions: list[int] = []
    for start, end in spans:
        if start >= end or end > len(positions):
            raise ValueError(f"ARQ turn span {(start, end)} is outside {len(positions)} trainable tokens")
        value_positions.append(positions[start] - 1)
        action_positions.append(positions[end - 1])
    return ARQTurnLayout(
        policy_positions=policy_positions,
        target_token_ids=target_token_ids,
        turn_spans=spans,
        value_positions=tuple(value_positions),
        action_positions=tuple(action_positions),
    )


def _lm_head_linear(lm_head):
    """Return the linear module carrying the vocabulary projection."""
    module = lm_head
    for _ in range(8):
        if module is None:
            break
        if getattr(module, "weight", None) is not None:
            return module
        module = getattr(module, "base_layer", None)
    raise ValueError("ARQ needs a linear LM head exposing a weight tensor")


def lm_head_weight_bias(lm_head) -> tuple[torch.Tensor, torch.Tensor | None]:
    linear = _lm_head_linear(lm_head)
    return linear.weight, getattr(linear, "bias", None)


@contextlib.contextmanager
def _readable_parameter(param):
    """Yield a sharded LM-head parameter fully readable for a direct projection."""
    if param is None:
        yield None
    elif hasattr(param, "full_tensor"):
        yield param.full_tensor()
    elif hasattr(param, "ds_id"):
        from deepspeed.runtime.zero import GatheredParameters

        with GatheredParameters([param]):
            yield param
    else:
        yield param


@contextlib.contextmanager
def readable_lm_head_weight_bias(lm_head):
    """Gather the head once for the projection a forward skipped."""
    weight, bias = lm_head_weight_bias(lm_head)
    with contextlib.ExitStack() as stack:
        weight = stack.enter_context(_readable_parameter(weight))
        bias = stack.enter_context(_readable_parameter(bias))
        yield weight, bias


def _align_hidden_dtype(hidden_states: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Apply the cast that the skipped Linear forward would have made."""
    return hidden_states if hidden_states.dtype == weight.dtype else hidden_states.to(weight.dtype)


def _project_value_logits_from_weight(
    hidden_states: torch.Tensor,
    row_indices: Sequence[int],
    token_positions: Sequence[int],
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    value_token_ids: Sequence[int],
) -> torch.Tensor:
    token_ids = tuple(int(token_id) for token_id in value_token_ids)
    if len(token_ids) != 2 or token_ids[0] == token_ids[1]:
        raise ValueError("ARQ requires exactly two distinct value token ids")
    if any(token_id < 0 or token_id >= weight.shape[0] for token_id in token_ids):
        raise ValueError("ARQ value token id is outside the LM-head vocabulary")
    if not row_indices:
        return hidden_states.new_empty((0, 2))

    rows = torch.as_tensor(row_indices, dtype=torch.long, device=hidden_states.device)
    positions = torch.as_tensor(token_positions, dtype=torch.long, device=hidden_states.device)
    if bool((positions < 0).any()) or bool((positions >= hidden_states.shape[1]).any()):
        raise ValueError("ARQ boundary position is outside the sequence")
    boundary_hidden = _align_hidden_dtype(hidden_states[rows, positions], weight)
    ids = torch.as_tensor(token_ids, dtype=torch.long, device=weight.device)
    selected_weight = weight.index_select(0, ids)
    selected_bias = bias.index_select(0, ids) if bias is not None else None
    return F.linear(boundary_hidden, selected_weight, selected_bias)


def project_value_logits(
    hidden_states: torch.Tensor,
    row_indices: Sequence[int],
    token_positions: Sequence[int],
    lm_head,
    value_token_ids: Sequence[int],
) -> torch.Tensor:
    """Project only the two value-token rows at the requested boundaries."""
    if hidden_states.ndim != 3:
        raise ValueError(f"ARQ hidden states must be [batch, sequence, hidden], got {tuple(hidden_states.shape)}")
    if len(row_indices) != len(token_positions):
        raise ValueError("ARQ boundary row/token position counts differ")
    with readable_lm_head_weight_bias(lm_head) as (weight, bias):
        return _project_value_logits_from_weight(
            hidden_states,
            row_indices,
            token_positions,
            weight,
            bias,
            value_token_ids,
        )


def values_from_logit_gaps(
    positive_logits: torch.Tensor,
    negative_logits: torch.Tensor,
    *,
    value_temperature: float,
    reward_max: float,
) -> dict[str, torch.Tensor]:
    """Convert the value-token logit gap into a bounded scalar value."""
    if value_temperature <= 0:
        raise ValueError(f"ARQ value_temperature must be positive, got {value_temperature}")
    if reward_max <= 0:
        raise ValueError(f"ARQ reward_max must be positive, got {reward_max}")
    gaps = (positive_logits - negative_logits) / value_temperature
    readouts = torch.tanh(gaps)
    return {"gaps": gaps, "readouts": readouts, "values": reward_max * readouts}


def readout_turn_values(
    *,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    completion_mask: torch.Tensor | None,
    hidden_states: torch.Tensor,
    lm_head,
    config: ARQConfig,
) -> dict[str, list[torch.Tensor]]:
    """Read per-turn V/Q tensors from a padded causal-LM forward."""
    if input_ids.ndim != 2 or labels.ndim != 2:
        raise ValueError("ARQ v1 requires padded [batch, sequence] input_ids and labels")
    if hidden_states.ndim != 3 or hidden_states.shape[:2] != labels.shape:
        raise ValueError(
            f"ARQ hidden/label shapes disagree: hidden={tuple(hidden_states.shape)} labels={tuple(labels.shape)}"
        )
    if completion_mask is not None and completion_mask.shape != labels.shape:
        raise ValueError("ARQ completion_mask must match labels")

    v_rows: list[int] = []
    v_positions: list[int] = []
    q_rows: list[int] = []
    q_positions: list[int] = []
    turn_counts: list[int] = []
    for row in range(labels.shape[0]):
        encoded = {
            "input_ids": input_ids[row].detach().cpu().tolist(),
            "labels": labels[row].detach().cpu().tolist(),
            "completion_mask": (completion_mask[row].detach().cpu().tolist() if completion_mask is not None else None),
        }
        layout = build_turn_layout(encoded)
        turn_counts.append(layout.num_turns)
        v_rows.extend([row] * layout.num_turns)
        v_positions.extend(layout.value_positions)
        q_rows.extend([row] * layout.num_turns)
        q_positions.extend(layout.action_positions)

    with readable_lm_head_weight_bias(lm_head) as (weight, bias):
        v_logits = _project_value_logits_from_weight(
            hidden_states,
            v_rows,
            v_positions,
            weight,
            bias,
            config.value_token_ids,
        )
        q_logits = _project_value_logits_from_weight(
            hidden_states,
            q_rows,
            q_positions,
            weight,
            bias,
            config.value_token_ids,
        )
    v = values_from_logit_gaps(
        v_logits[:, 0],
        v_logits[:, 1],
        value_temperature=config.value_temperature,
        reward_max=config.reward_max,
    )["values"]
    q = values_from_logit_gaps(
        q_logits[:, 0],
        q_logits[:, 1],
        value_temperature=config.value_temperature,
        reward_max=config.reward_max,
    )["values"]

    v_rows_out: list[torch.Tensor] = []
    q_rows_out: list[torch.Tensor] = []
    cursor = 0
    for count in turn_counts:
        v_rows_out.append(v[cursor : cursor + count])
        q_rows_out.append(q[cursor : cursor + count])
        cursor += count
    return {"arq_v_values": v_rows_out, "arq_q_values": q_rows_out}


def mask_value_tokens_(
    logits: torch.Tensor,
    value_token_ids: Iterable[int],
) -> torch.Tensor:
    """Mask reserved value tokens in-place with the dtype's finite minimum."""
    ids = tuple(dict.fromkeys(int(token_id) for token_id in value_token_ids))
    if not ids:
        return logits
    if any(token_id < 0 or token_id >= logits.shape[-1] for token_id in ids):
        raise ValueError("ARQ value token id is outside the policy vocabulary")
    index = torch.as_tensor(ids, dtype=torch.long, device=logits.device)
    logits.index_fill_(-1, index, torch.finfo(logits.dtype).min)
    return logits


def selected_log_probs(
    hidden_states: torch.Tensor,
    row_indices: Sequence[int],
    token_positions: Sequence[int],
    target_token_ids: Sequence[int],
    lm_head,
    *,
    excluded_token_ids: Sequence[int],
    chunk_size: int = 128,
    temperature: float = 1.0,
    return_entropy: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Selected policy log-probs without retaining a full-vocabulary tensor."""
    if hidden_states.ndim != 3:
        raise ValueError("ARQ policy hidden states must be rank 3")
    count = len(row_indices)
    if count != len(token_positions) or count != len(target_token_ids):
        raise ValueError("ARQ policy row/position/target counts differ")
    if count == 0:
        empty = hidden_states.new_empty((0,))
        return (empty, empty if return_entropy else None)
    if chunk_size < 1:
        raise ValueError(f"ARQ chunk_size must be positive, got {chunk_size}")
    if temperature <= 0:
        raise ValueError(f"ARQ policy temperature must be positive, got {temperature}")

    rows = torch.as_tensor(row_indices, dtype=torch.long, device=hidden_states.device)
    positions = torch.as_tensor(token_positions, dtype=torch.long, device=hidden_states.device)
    targets = torch.as_tensor(target_token_ids, dtype=torch.long, device=hidden_states.device)
    value_ids = torch.as_tensor(
        tuple(dict.fromkeys(int(token_id) for token_id in excluded_token_ids)),
        dtype=torch.long,
        device=targets.device,
    )
    if value_ids.numel() and bool(torch.isin(targets, value_ids).any()):
        raise ValueError("ARQ policy targets contain a reserved value token")

    logps: list[torch.Tensor] = []
    entropies: list[torch.Tensor] = []
    selected_hidden = hidden_states[rows, positions]
    with readable_lm_head_weight_bias(lm_head) as (weight, bias):
        if torch.any(targets < 0) or torch.any(targets >= weight.shape[0]):
            raise ValueError("ARQ policy target token id is outside the LM-head vocabulary")
        selected_hidden = _align_hidden_dtype(selected_hidden, weight)
        for start in range(0, count, chunk_size):
            stop = min(start + chunk_size, count)
            logits = F.linear(selected_hidden[start:stop], weight, bias)
            if temperature != 1.0:
                logits = logits / temperature
            mask_value_tokens_(logits, excluded_token_ids)
            log_probs = F.log_softmax(logits.float(), dim=-1)
            chosen = log_probs.gather(-1, targets[start:stop, None]).squeeze(-1)
            logps.append(chosen.to(hidden_states.dtype))
            if return_entropy:
                probs = log_probs.exp()
                entropy = -(probs * log_probs).sum(dim=-1)
                entropies.append(entropy.to(hidden_states.dtype))
    return torch.cat(logps), torch.cat(entropies) if return_entropy else None


__all__ = [
    "ARQConfig",
    "ARQ_OUTPUT_FIELDS",
    "ARQ_ROLLOUT_LOGIT_BIAS",
    "ARQTurnLayout",
    "build_turn_layout",
    "lm_head_weight_bias",
    "mask_value_tokens_",
    "merge_logit_bias",
    "project_value_logits",
    "readable_lm_head_weight_bias",
    "readout_turn_values",
    "resolve_value_tokens",
    "selected_log_probs",
    "values_from_logit_gaps",
]
