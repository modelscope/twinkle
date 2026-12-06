# Copyright (c) ModelScope Contributors. All rights reserved.
"""Token account of one episode: the tokens trained on are exactly the sampler-returned ids, never re-encoded text."""

from collections.abc import Sequence
from dataclasses import replace
from typing import Any

from twinkle.data_format import Trajectory, copy_trajectory
from twinkle.data_format import last_assistant_text as _traj_last_assistant_text
from twinkle.data_format import turn_token_spans, validate_trajectory
from twinkle.data_format.trajectory import _trainable_positions
from twinkle.data_format.sampling import SampledSequence, SamplingMask, sampled_token_logprobs, topk_head
from twinkle.template.base import Template
from twinkle.template.contract import coerce_tool_call_arguments, engine_input_ids
from twinkle_agentic.utils.token_utils import append_ids



def last_assistant_text(messages: list[dict] | None) -> str:
    """The newest assistant turn's text (multimodal parts flattened to text), for logging / rule-based reward."""
    return _traj_last_assistant_text({"messages": messages})


class _TrajectoryLedger:
    """Shared ownership and message operations for token and message accounting."""

    @property
    def input_feature(self) -> Trajectory:
        return self._trajectory

    @property
    def messages(self) -> list[dict[str, Any]]:
        return copy_trajectory({'messages': self._trajectory.get('messages') or []})['messages']

    @property
    def tools(self) -> list[dict[str, Any]]:
        return copy_trajectory({'tools': self._trajectory.get('tools') or []})['tools']

    def replace_last_message(self, message: dict[str, Any]) -> None:
        if self._trajectory.get("messages"):
            self._trajectory["messages"][-1] = copy_trajectory(message)

    def clear_tools(self) -> None:
        self._trajectory["tools"] = []

    def _sampled_trajectory(self, seq: SampledSequence) -> Trajectory:
        feature = seq.new_input_feature
        if feature is None or 'messages' not in feature:
            raise RuntimeError(f"sampler must return a complete trajectory for {self.label}")
        sampled = copy_trajectory(feature)
        previous = self.messages
        messages = sampled.get('messages') or []
        if (len(messages) != len(previous) + 1 or messages[-1].get('role') != 'assistant'
                or messages[:-1] != previous):
            raise RuntimeError(f"sampler must preserve the history and append one assistant message for {self.label}")
        for key in ('tools', 'user_data'):
            if (sampled.get(key) or []) != (self._trajectory.get(key) or []):
                raise RuntimeError(f"sampler changed the recorded {key} for {self.label}")
        return sampled

    def _continue_messages(self, previous, sampled) -> None:
        if not previous or previous[-1].get("role") != "assistant":
            raise RuntimeError(f"continuation without an open assistant turn at {self.label}")
        incoming = sampled.get("messages") or []
        if len(incoming) != len(previous) + 1 or incoming[-1].get("role") != "assistant":
            raise RuntimeError(f"continuation must append one assistant message at {self.label}")
        last, delta = dict(previous[-1]), incoming[-1]
        for key in ("content", "reasoning_content"):
            if key in delta:
                before, after = last.get(key) or "", delta.get(key) or ""
                if isinstance(before, list) or isinstance(after, list):
                    before = before if isinstance(before, list) else ([{"type": "text", "text": before}] if before else [])
                    after = after if isinstance(after, list) else ([{"type": "text", "text": after}] if after else [])
                last[key] = before + after
        if delta.get("tool_calls"):
            last["tool_calls"] = list(last.get("tool_calls") or []) + list(delta["tool_calls"])
        last.update({key: value for key, value in delta.items()
                     if key not in ('role', 'content', 'reasoning_content', 'tool_calls')})
        sampled["messages"] = previous[:-1] + [last]


class TurnLedger(_TrajectoryLedger):
    """Token ids, labels and logprobs for one episode; not thread-safe (one episode steps at a time).

    Usage: :meth:`open`, then :meth:`record` per generation and :meth:`observe` per
    non-model append, then :meth:`merge`. Appending methods answer False when the
    append did not fit, leaving the last fitting state intact.
    """

    def __init__(
        self, template: Template, *, label: str = "trajectory", max_tokens: int | None = None, backend: str = "vllm"
    ) -> None:
        """
        Args:
            template: encodes the opening turn and every bridge after it; one
                template for the whole episode (two would disagree on special tokens).
            label: how this episode is named in error messages; pass an index or task id.
            max_tokens: the length past which the episode is over; None uses the
                template's own limit.
        """
        self.template = template
        self.label = label
        self.max_tokens = max_tokens
        self.backend = backend
        self._trajectory: Trajectory = {}
        self._logprobs: list[Any] = []
        self._sampling_masks: Any = None
        self._turns = 0
        self._turn_rewards: list[float] = []
        self._turn_dones: list[bool] = []

    # ---------------------------------------------------------------- reading



    @property
    def logprobs(self) -> list[Any]:
        """One entry per policy-produced token, in order. Empty when unsampled."""
        return self._logprobs

    @property
    def turns(self) -> int:
        """Generations banked. Not turns *attempted*: a failed call is not here."""
        return self._turns

    def full(self) -> bool:
        """Has the episode reached :attr:`max_tokens`? Never true without one."""
        if self.max_tokens is None:
            return False
        return len(self._trajectory.get("input_ids") or []) >= self.max_tokens

    def unfit(self, params: Any) -> bool:
        """Would this turn's completion budget overrun the template's ``max_length``?

        Checked before each turn so an over-budget turn ends the episode truncated.
        ``params`` without ``max_tokens`` is not checkable and answers False.
        """
        max_length = getattr(self.template, "max_length", None)
        turn_budget = params.get("max_tokens") if isinstance(params, dict) else getattr(params, "max_tokens", None)
        if max_length is None or turn_budget is None:
            return False
        return len(self._trajectory.get("input_ids") or []) + int(turn_budget) > max_length

    def capped_turn_params(self, params: Any) -> Any | None:
        """Cap the turn's completion budget to the room left under ``max_length``.

        Returns the capped params, or ``None`` when not even one token fits (the caller
        ends the episode truncated rather than emitting a zero-response sample).
        """
        max_length = getattr(self.template, "max_length", None)
        turn_budget = params.get("max_tokens") if isinstance(params, dict) else getattr(params, "max_tokens", None)
        if max_length is None or turn_budget is None:
            return None
        room = int(max_length) - len(self._trajectory.get("input_ids") or [])
        if room <= 0:
            return None
        capped = min(int(turn_budget), room)
        if isinstance(params, dict):
            return {**params, "max_tokens": capped}
        return replace(params, max_tokens=capped)

    # ------------------------------------------------------- text operations
    # Forwarding surface to the template's text operations; MessageLedger answers the same three without a template.

    def parse_tool_call(self, decoded: str) -> list[dict[str, Any]]:
        """Structured tool calls, with arguments restored from this episode's tool schemas."""
        calls = self.template.parse_tool_call(decoded)
        tools = self._trajectory.get("tools")
        return list(coerce_tool_call_arguments(calls, tools))

    def tool_call_errors(self, decoded: str) -> list[str]:
        """Malformed tool-call markup errors in ``decoded`` (template-specific)."""
        return self.template.tool_call_errors(decoded)

    def decode_tokens(self, seq: SampledSequence) -> str:
        """Text of a generation decoded from its tokens without special tokens; falls back to ``seq.decoded`` when there is no tokenizer or no tokens."""
        tokenizer = getattr(self.template, "tokenizer", None)
        if tokenizer is None or not seq.tokens:
            return seq.decoded or ""
        return tokenizer.decode(seq.tokens, skip_special_tokens=True)

    # ---------------------------------------------------------------- writing

    def open(self, trajectory: Trajectory, *, tools: list[dict[str, Any]] | None = None) -> None:
        """Encode an unencoded opening once, or adopt its existing token history."""
        feature = copy_trajectory(trajectory)
        if tools is not None:
            feature["tools"] = copy_trajectory({"tools": tools})["tools"]
        if "input_ids" not in feature:
            feature = self.template.encode_prompt(feature, backend=self.backend, add_generation_prompt=True)
        engine_input_ids(feature)
        self.adopt(feature)
        self._logprobs = []
        self._sampling_masks = None
        self._turns = 0
        self._turn_rewards = []
        self._turn_dones = []

    def record(self, seq: SampledSequence) -> None:
        """Adopt the sampler's complete trajectory without re-encoding its reply."""
        self._trajectory = self._sampled_trajectory(seq)
        self._turns += 1
        self._turn_rewards.append(0.0)
        self._turn_dones.append(False)
        self._extend_logprobs(seq)
        self._extend_sampling_masks(seq)

    def _sampled_trajectory(self, seq: SampledSequence) -> Trajectory:
        sampled = super()._sampled_trajectory(seq)
        if 'input_ids' not in sampled:
            raise RuntimeError(f"sampler must return a complete encoded trajectory for {self.label}")
        for key in ("input_ids", "labels", "completion_mask", "engine_input_ids"):
            if key in sampled and hasattr(sampled[key], "tolist"):
                sampled[key] = sampled[key].tolist()
        expected = list(self._trajectory.get("input_ids", [])) + list(seq.tokens)
        if list(sampled["input_ids"]) != expected:
            raise RuntimeError(f"sampler changed the recorded token prefix for {self.label}")
        if engine_input_ids(sampled) != engine_input_ids(self._trajectory) + list(seq.tokens):
            raise RuntimeError(f"sampler changed the recorded engine token prefix for {self.label}")
        for key, fill in (('labels', -100), ('completion_mask', 0)):
            values = sampled.get(key)
            if values is None or len(values) != len(expected) or (values and values[-1] != fill):
                raise RuntimeError(f"sampler returned misaligned {key} for {self.label}")
            before = self._trajectory.get(key)
            width = max(len(expected) - len(seq.tokens) - 1, 0)
            if before is not None and list(values[:width]) != list(before[:width]):
                raise RuntimeError(f"sampler changed the recorded {key} for {self.label}")
        return sampled

    def record_continuation(self, seq: SampledSequence) -> None:
        """Continue the existing assistant turn while retaining sampled token positions."""
        previous = self.messages
        sampled = self._sampled_trajectory(seq)
        self._continue_messages(previous, sampled)
        self._trajectory = sampled
        self._extend_logprobs(seq)
        self._extend_sampling_masks(seq)

    def record_turn_outcome(self, *, reward: float = 0.0, done: bool = False) -> None:
        """Accumulate the environment outcome observed after the newest assistant turn."""
        if self._turns == 0:
            raise RuntimeError(f'cannot record a turn outcome before any generation at {self.label}')
        reward = float(reward)
        if not (reward == reward and abs(reward) != float('inf')):
            raise ValueError(f'turn reward must be finite, got {reward}')
        self._turn_rewards[-1] += reward
        self._turn_dones[-1] = bool(self._turn_dones[-1] or done)

    def mark_terminal(self, *, done: bool) -> None:
        """Mark the final turn terminal when the episode ended normally."""
        if done and self._turn_dones:
            self._turn_dones[-1] = True

    def _extend_sampling_masks(self, seq: SampledSequence) -> None:
        """Keep CSR support sets aligned across sampled turns and continuations."""
        width = len(_trainable_positions(self._trajectory['input_ids'], self._trajectory.get('labels'),
                                        self._trajectory.get('completion_mask')))
        previous = self._sampling_masks
        previous_width = len(previous.offsets) - 1 if previous is not None else 0
        mask = seq.sampling_masks
        if mask is None:
            if width != previous_width:
                self._sampling_masks = None
            return
        if len(mask.offsets) != len(seq.tokens) + 1:
            raise RuntimeError(f"sampling masks do not align with the generated tokens for {self.label}")
        if width != previous_width + len(seq.tokens):
            self._sampling_masks = None
            return
        tokens = list(previous.token_ids) if previous is not None else []
        offsets = list(previous.offsets) if previous is not None else [0]
        base = len(tokens)
        tokens.extend(mask.token_ids)
        offsets.extend(base + offset for offset in mask.offsets[1:])
        self._sampling_masks = SamplingMask(token_ids=tokens, offsets=offsets)

    def _extend_logprobs(self, seq: SampledSequence) -> None:
        """Append one generation's logprobs -- one per sampled token, or raise; ``None`` (unsampled) is allowed."""
        if seq.logprobs is None:
            return
        if len(seq.logprobs) != len(seq.tokens):
            raise RuntimeError(
                f"logprobs length ({len(seq.logprobs)}) does not match "
                f"sampled token count ({len(seq.tokens)}) at turn "
                f"{self._turns} ({self.label})"
            )
        self._logprobs.extend(seq.logprobs)

    def observe(self, messages: Sequence[dict[str, Any]]) -> bool:
        """Append environment messages with separate training and engine bridges."""
        previous = self.messages
        kwargs = {"gen_prompt_before": False, "gen_prompt_after": True, "tools": self.tools}
        bridge = self.template.render_delta(previous, list(messages), **kwargs)
        if self.unfit({'max_tokens': len(bridge)}):
            return False
        engine_bridge = self.template.render_delta(previous, list(messages), engine=True,
                                                    backend=self.backend, **kwargs)
        extended = append_ids(self._trajectory, bridge, self.template, trainable=False,
                              engine_ids=engine_bridge)
        if extended is None:
            return False
        extended["messages"] = previous + copy_trajectory({"messages": list(messages)})["messages"]
        self._trajectory = extended
        return True



    def adopt(self, input_feature: Trajectory) -> None:
        """Adopt an encoded opening; sampled history must only be extended incrementally."""
        self._trajectory = copy_trajectory(input_feature)
        for key in ("input_ids", "labels", "completion_mask", "engine_input_ids"):
            if key in self._trajectory and hasattr(self._trajectory[key], "tolist"):
                self._trajectory[key] = self._trajectory[key].tolist()

    # ---------------------------------------------------------------- closing

    def merge(self, trajectory: Trajectory, **fields: Any) -> Trajectory:
        """The trajectory plus the account, audited first; token fields land at top level (already encoded).

        Also emits the training view: ``response_token_ids``, ``response_positions``
        (shifted-labels scoring positions), ``rollout_logps`` (one scalar per response
        token), and ``replay_mask`` beside a routed ``routed_experts``.
        """
        self.audit()
        out = {**copy_trajectory(trajectory), **copy_trajectory(self._trajectory)}
        out["messages"] = self.messages or copy_trajectory({'messages': trajectory.get('messages') or []})['messages']
        out["tools"] = self.tools
        out["logprobs"] = copy_trajectory({'logprobs': self._logprobs})['logprobs'] if self._logprobs else None
        labels = self._trajectory.get("labels") or []
        input_ids = self._trajectory.get("input_ids") or []
        completion_mask = self._trajectory.get("completion_mask")
        positions = _trainable_positions(input_ids, labels, completion_mask)
        if positions and positions[0] == 0:
            # Trainable position 0 means no prompt: its label lives nowhere under the
            # shifted convention, so refuse instead of guessing an index that scores nothing.
            raise RuntimeError(
                f"the first input token of {self.label} is policy-produced; an episode with no "
                "prompt has no response position to score."
            )
        out["response_token_ids"] = [input_ids[j] for j in positions]
        out["response_positions"] = [j - 1 for j in positions]
        if self._logprobs:
            # No logprobs leaves the field ABSENT, not empty: an empty rollout_logps reads
            # as a zero-token response and validate_trajectory rejects it.
            out["rollout_logps"] = sampled_token_logprobs(out["response_token_ids"], self._logprobs)
            out["rollout_topk_ids"], out["rollout_topk_logps"] = topk_head(out["response_token_ids"],
                                                                              self._logprobs)
        if "routed_experts" in self._trajectory:
            out["replay_mask"] = (
                list(completion_mask) if completion_mask is not None else [int(label != -100) for label in labels]
            )
        out.pop('sampling_masks', None)
        if self._sampling_masks is not None:
            out["sampling_masks"] = SamplingMask(token_ids=list(self._sampling_masks.token_ids),
                                                  offsets=list(self._sampling_masks.offsets))
        if self._turn_rewards:
            out['arq_turn_rewards'] = list(self._turn_rewards)
            out['arq_turn_dones'] = list(self._turn_dones)
        out.update(fields)
        # Assert the response contract at the producer so a bad encoding fails this
        # episode's step instead of a training batch far downstream.
        validate_trajectory(out)
        return out

    def audit(self) -> None:
        """Raise unless there is exactly one logprob per trainable token; skipped when nothing was sampled."""
        if not self._logprobs:
            return
        labels = self._trajectory.get("labels") or []
        completion_mask = self._trajectory.get("completion_mask")
        if completion_mask is None:
            expected = sum(1 for label in labels if label != -100)
        elif len(completion_mask) != len(labels):
            raise RuntimeError(
                f"completion_mask/labels misaligned for {self.label}: {len(completion_mask)} != {len(labels)}"
            )
        else:
            expected = sum(1 for label, flag in zip(labels, completion_mask, strict=False) if label != -100 and flag)
        if len(self._logprobs) != expected:
            raise RuntimeError(
                f"logprobs/policy-token alignment failed for {self.label}: "
                f"{len(self._logprobs)} logprobs vs {expected} positions selected "
                "by (labels != -100) & completion_mask."
            )


class MessageLedger(_TrajectoryLedger):
    """Message-level counterpart of :class:`TurnLedger` for text-only backends; never encodes.

    Same call surface, but ``merge`` emits no ``input_ids`` / ``labels`` / ``logprobs``,
    ``audit`` is a no-op and ``full`` is always False: the output is a transcript, not a
    trainable sample. Without a template, tool calls must arrive structurally on the
    assistant message.
    """

    def __init__(
        self, *, label: str = "trajectory", max_tokens: int | None = None, template: Template | None = None
    ) -> None:
        self.label = label
        # Taken for signature parity with TurnLedger and ignored: there are no
        # tokens to budget at the message level.
        self.max_tokens = max_tokens
        # Optional template used ONLY for text operations (parse_tool_call / tool_call_errors /
        # decode_tokens); accounting stays message-level and never encodes.
        self._template = template
        # One live dict handed out by ``input_feature`` and annotated in place by the loop;
        # ``messages`` is the very list the writer methods append to.
        self._trajectory: dict[str, Any] = {"messages": [], "tools": []}
        self._turns = 0

    # ---------------------------------------------------------------- reading



    @property
    def logprobs(self) -> list[Any]:
        """Always empty: a text-only backend reports no logprobs."""
        return []

    @property
    def turns(self) -> int:
        """Replies banked."""
        return self._turns

    def full(self) -> bool:
        """Never full: there is no token budget at the message level."""
        return False

    def unfit(self, params: Any) -> bool:
        """Never unfit: a message-level episode has no token ids to budget against."""
        return False

    # ------------------------------------------------------- text operations

    def parse_tool_call(self, decoded: str) -> list[dict[str, Any]]:
        """Tool calls in ``decoded``: parsed via the template when present, else structural-only (empty)."""
        if self._template is not None:
            return self._template.parse_tool_call(decoded)
        return []

    def tool_call_errors(self, decoded: str) -> list[str]:
        """Malformed tool-call markup errors in ``decoded`` (template-specific); empty without a template."""
        if self._template is not None:
            return self._template.tool_call_errors(decoded)
        return []

    def decode_tokens(self, seq: SampledSequence) -> str:
        """Text of a reply: decoded from its tokens when a template/tokenizer is present, else ``seq.decoded``."""
        tokenizer = getattr(self._template, "tokenizer", None) if self._template is not None else None
        if tokenizer is None or not seq.tokens:
            return seq.decoded or ""
        return tokenizer.decode(seq.tokens, skip_special_tokens=True)

    # ---------------------------------------------------------------- writing

    def open(self, trajectory: Trajectory, *, tools: list[dict[str, Any]] | None = None) -> None:
        """Own the complete opening without tokenizing it."""
        self._trajectory = copy_trajectory(trajectory)
        self._trajectory.setdefault("messages", [])
        self._trajectory["tools"] = copy_trajectory({"tools": tools if tools is not None else trajectory.get("tools", [])})["tools"]
        self._turns = 0

    def record(self, seq: SampledSequence) -> None:
        """Adopt a structured reply, or append a text-only streaming result."""
        if seq.new_input_feature is not None:
            self._trajectory = self._sampled_trajectory(seq)
        elif not seq.tokens:
            self._trajectory["messages"].append({"role": "assistant", "content": seq.decoded or ""})
        else:
            raise RuntimeError(f"sampler omitted its trajectory for {self.label}")
        self._turns += 1

    def record_continuation(self, seq: SampledSequence) -> None:
        """Extend the same assistant message, including structured continuation fields."""
        previous = self.messages
        if seq.new_input_feature is not None:
            sampled = self._sampled_trajectory(seq)
        elif not seq.tokens:
            sampled = copy_trajectory(self._trajectory)
            sampled["messages"] = previous + [{"role": "assistant", "content": seq.decoded or ""}]
        else:
            raise RuntimeError(f"sampler omitted its trajectory for {self.label}")
        self._continue_messages(previous, sampled)
        self._trajectory = sampled

    def observe(self, messages: Sequence[dict[str, Any]]) -> bool:
        """Append messages the model did not write. Always fits: no token budget."""
        self._trajectory["messages"].extend(copy_trajectory({'messages': list(messages)})['messages'])
        return True



    # ---------------------------------------------------------------- closing

    def merge(self, trajectory: Trajectory, **fields: Any) -> Trajectory:
        """The trajectory plus the transcript; no token fields and no audit (nothing to align)."""
        out = {**copy_trajectory(trajectory), **copy_trajectory(self._trajectory)}
        out["messages"] = self.messages
        out["tools"] = self.tools
        out.update(fields)
        return out

    def audit(self) -> None:
        """Nothing to align at the message level."""
        return


__all__ = ['MessageLedger', 'TurnLedger', 'turn_token_spans']
