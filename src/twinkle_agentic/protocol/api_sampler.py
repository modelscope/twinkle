# Copyright (c) ModelScope Contributors. All rights reserved.

from typing import Any, Literal, Optional, Union

from twinkle.data_format import Trajectory, copy_trajectory, last_assistant_text
from twinkle.data_format.sampling import SampledSequence, SampleResponse, SamplingParams, StopReason
from twinkle.template import Template
from twinkle_agentic.utils.token_utils import encode_appended_turn
from .base import API

_FINISH_TO_STOP: dict[str | None, StopReason] = {
    'stop': 'stop',
    'length': 'length',
    'tool_calls': 'stop',
    'function_call': 'stop',
    'content_filter': 'abort',
}


class APIGenerationError(RuntimeError):
    """The endpoint failed before returning a response to validate."""


def _normalise_assistant(reply: Any, turn: int) -> dict[str, Any]:
    """Make an API reply safe to render and feed into the next turn."""
    if not isinstance(reply, dict):
        raise TypeError(f'API must return an assistant message dict, got {type(reply).__name__}')
    message = copy_trajectory(reply)
    message['role'] = 'assistant'
    message['content'] = reply.get('content') or ''
    tool_calls = reply.get('tool_calls') or []
    if tool_calls:
        normalised = []
        for i, tool_call in enumerate(tool_calls):
            tool_call = dict(tool_call)
            tool_call.setdefault('id', f'call_{turn}_{i}')
            tool_call.setdefault('type', 'function')
            normalised.append(tool_call)
        message['tool_calls'] = normalised
    finish_reason = reply.get('finish_reason')
    if finish_reason is not None:
        message['finish_reason'] = finish_reason
    return message


class APISampler:
    """Normalize one :class:`API` turn into a :class:`SampledSequence`; also sampler-shaped (:meth:`sample`).

    With a local ``template`` the turn is tokenised locally and carries token ids;
    without one the turn is adopted on the message list only and carries no tokens.
    """

    def __init__(
        self,
        api: API,
        template: Template | None = None,
        *,
        tools: list[dict[str, Any]] | None = None,
        appended_as: Literal['demonstration', 'context'] = 'demonstration',
        api_kwargs: dict[str, Any] | None = None,
    ):
        """
        Args:
            template: the local template to tokenise the reply with; ``None`` when the
                served model has no local copy (the reply then stays text-only).
            appended_as: how the turn enters training -- ``'demonstration'``
                (scored by SFT, skipped by RL) or ``'context'`` (no loss).
                ``'completion'`` is refused: it would claim a per-token log-prob
                the API never returns.
            api_kwargs: request fields forwarded to every API call.
        """
        if appended_as not in ('demonstration', 'context'):
            raise ValueError("APISampler appended_as must be 'demonstration' or 'context', "
                             f'got {appended_as!r}; an API turn has no log-prob to be a completion.')
        self.api = api
        self.template = template
        self.tools = list(tools) if tools else None
        self.appended_as = appended_as
        self.api_kwargs = dict(api_kwargs or {})

    def __call__(self,
                 prefix: Trajectory,
                 sampling_params: SamplingParams | None = None,
                 **adapter_kwargs) -> SampledSequence:
        """Generate one external turn in the callback's normalized shape.

        ``adapter_path`` names a server-side adapter the endpoint applies (forwarded as the request's
        ``adapter_uri``); ``use_base_model`` asks for the bare served model, which is the absence of an
        ``adapter_uri`` and needs no field. Other adapter kwargs the API lacks are ignored.
        """
        if sampling_params is None:
            sampling_params = SamplingParams()
        if sampling_params.num_samples != 1:
            raise ValueError(f'APISampler draws one turn per input; got num_samples={sampling_params.num_samples}.')
        feature = copy_trajectory(prefix)
        messages = feature.get('messages') or []
        if not messages:
            raise ValueError('APISampler needs an encoded prefix carrying its messages.')
        tools = feature.get('tools', self.tools)
        if tools is not None:
            feature['tools'] = copy_trajectory({'tools': tools})['tools']
        request = copy_trajectory(feature)
        if tools:
            request['tools'] = list(tools)

        call_kwargs = dict(self.api_kwargs)
        adapter_path = adapter_kwargs.get('adapter_path')
        if adapter_path:
            call_kwargs['adapter_uri'] = adapter_path
        # The endpoint renders the chat template itself; forward the local template's rendering
        # switches (enable_thinking / preserve_thinking) so the served generation matches the
        # template the rollout accounts tokens with, instead of the server's defaults.
        if self.template is not None:
            template_kwargs = dict(call_kwargs.get('chat_template_kwargs') or {})
            if getattr(self.template, '_explicit_enable_thinking', False):
                template_kwargs.setdefault('enable_thinking', self.template.enable_thinking)
            preserve_thinking = getattr(self.template, 'preserve_thinking', None)
            if preserve_thinking is not None:
                template_kwargs.setdefault('preserve_thinking', preserve_thinking)
            if template_kwargs:
                call_kwargs['chat_template_kwargs'] = template_kwargs
        try:
            reply = self.api(request, sampling_params, **call_kwargs)
        except Exception as exc:
            raise APIGenerationError(f'{type(exc).__name__}: {exc}') from exc
        if isinstance(reply, list):
            raise TypeError('APISampler expects one message per turn but the API returned a '
                            'list; num_samples > 1 is rejected above, so this is an API bug.')
        turn = sum(message.get('role') == 'assistant' for message in messages) + 1
        reply = _normalise_assistant(reply, turn)

        if self.template is None:
            # No local template to encode with: adopt the reply as the next assistant message
            # (its tool calls stay structural) and report no tokens.
            feature['messages'] = [*messages, reply]
            new_tokens = []
            new_input_feature = feature
        else:
            if 'input_ids' not in feature:
                feature = self.template.encode_prompt(feature, backend='transformers')
            new_tokens = encode_appended_turn(messages, reply, self.template, tools)
            # Append the decoded reply through the template's single "append one turn" entry,
            # which owns the messages / engine ids / reasoning_started bookkeeping.
            new_input_feature = self.template.append_completion(
                feature, new_tokens, appended_as=self.appended_as, message=reply)

        return SampledSequence(
            stop_reason=_FINISH_TO_STOP.get(reply.get('finish_reason'), 'stop'),
            tokens=new_tokens,
            logprobs=None,
            decoded=last_assistant_text(new_input_feature),
            new_input_feature=new_input_feature,
        )

    def sample(self,
               inputs: list[Any],
               sampling_params: SamplingParams | None = None,
               **kwargs) -> list[SampleResponse]:
        """One API turn per input, in the sampler's return shape; adapter kwargs reach the API call."""
        return [SampleResponse(sequences=[self(item, sampling_params, **kwargs)]) for item in inputs]
