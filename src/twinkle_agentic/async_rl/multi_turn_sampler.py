# Copyright (c) ModelScope Contributors. All rights reserved.
"""Compose MultiTurnRollout episodes with the native TQ sampler path."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any

from twinkle import DeviceMesh
from twinkle.data_format import SampledSequence, SampleResponse, SamplingParams
from twinkle.infra import remote_class, remote_function
from twinkle_agentic.rollout.multi_turn import MultiTurnRollout
from .types import LoraContext, RolloutPolicy
from .utils import _extract_sampled_token_logps
from .vllm_sampler_tq import VLLMSamplerTQ, _GeneratedSample

MultiTurnEpisodeFactory = Callable[..., tuple[MultiTurnRollout, Callable[[], None] | None]]

_STEP_RETURN_FIELDS = ('step_rewards', 'turn_token_counts', 'turn_spans', 'step_credit_valid')


@remote_class()
class MultiTurnVLLMSamplerTQ(VLLMSamplerTQ):
    """Run complete MultiTurnRollout episodes through the native TQ write path."""

    def __init__(
        self,
        *args,
        device_mesh: DeviceMesh | None = None,
        multi_turn_factory: MultiTurnEpisodeFactory,
        step_return_contexts: set[str] | frozenset[str] | None = None,
        **kwargs,
    ):
        self.multi_turn_factory = multi_turn_factory
        super().__init__(
            *args,
            device_mesh=device_mesh,
            step_return_contexts=step_return_contexts,
            **kwargs,
        )

    async def _generate_group_samples(
        self,
        context: LoraContext,
        sources: list[dict[str, Any]],
        sampling_params: SamplingParams,
        *,
        allow_partial_rollout: bool,
    ) -> list[_GeneratedSample]:
        if allow_partial_rollout:
            raise ValueError('MultiTurnVLLMSamplerTQ requires allow_partial_rollout=false')
        if self.context_manager is None:
            raise RuntimeError('context_manager is required for multi-turn prompt-group sampling')
        policy = await self.context_manager.acquire_rollout_policy.remote(context)
        try:
            tasks = [self._generate_multi_turn_sample(context, source, sampling_params, policy) for source in sources]
            return list(await asyncio.gather(*tasks))
        finally:
            await self.context_manager.release_rollout_policy.remote(policy)

    async def _generate_multi_turn_sample(
        self,
        context: LoraContext,
        source: dict[str, Any],
        sampling_params: SamplingParams,
        policy: RolloutPolicy,
    ) -> _GeneratedSample:
        return await asyncio.to_thread(self._run_multi_turn_episode, context, source, sampling_params, policy)

    def _run_multi_turn_episode(
        self,
        context: LoraContext,
        source: dict[str, Any],
        sampling_params: SamplingParams,
        policy: RolloutPolicy,
    ) -> _GeneratedSample:
        base_evaluate = super().evaluate

        def respond(_sampler, _api, params, *, input_feature, **_kwargs):
            responses = base_evaluate([input_feature], params, context.adapter_name, policy.adapter_path)
            if len(responses) != 1 or len(responses[0].sequences) != 1:
                raise RuntimeError('multi-turn sampler expected exactly one SampledSequence per turn')
            return responses[0].sequences[0]

        is_step_return = context.key in self.step_return_contexts
        rollout, cleanup = self.multi_turn_factory(
            context=context,
            source=source,
            template=self.template,
            sampling_params=sampling_params,
            response_callback=respond,
            track_step_returns=is_step_return,
        )
        try:
            rows = rollout([source], sampling_params=sampling_params)
        finally:
            if cleanup is not None:
                cleanup()
        if len(rows) != 1:
            raise RuntimeError(f'multi-turn rollout returned {len(rows)} rows for one generation')

        row = dict(rows[0])
        if is_step_return:
            _require_step_return_fields(row)
        else:
            for field_name in _STEP_RETURN_FIELDS:
                row.pop(field_name, None)

        tokens = _sampled_token_ids(row)
        logprobs = _extract_sampled_token_logps(row.get('logprobs'))
        if len(tokens) != len(logprobs):
            raise RuntimeError(f'multi-turn tokens/logprobs length mismatch: {len(tokens)} != {len(logprobs)}')
        if is_step_return and sum(int(value) for value in row['turn_token_counts']) != len(tokens):
            raise RuntimeError('multi-turn turn_token_counts do not cover the sampled action tokens')

        sequence = SampledSequence(
            stop_reason=row.get('stop_reason') or 'stop',
            tokens=tokens,
            logprobs=[[(token, float(logprob))] for token, logprob in zip(tokens, logprobs)],
            decoded=None,
            new_input_feature=row,
        )
        return _GeneratedSample(
            SampleResponse(sequences=[sequence], prompt_token_ids=source.get('input_ids')),
            (policy, ),
            1,
            False,
            False,
        )

    @remote_function(dispatch='slice_dp', collect='flatten', lazy_collect=False)
    def evaluate(
        self,
        inputs: list[dict[str, Any]],
        sampling_params: SamplingParams,
        adapter_name: str,
        adapter_path: str,
    ) -> list[SampleResponse]:
        context = LoraContext('evaluation', 'evaluation', getattr(self, 'model_id', ''), adapter_name)
        policy = RolloutPolicy(context.key, adapter_name, 0, adapter_path)
        return [self._run_multi_turn_episode(context, source, sampling_params, policy).response for source in inputs]


def _require_step_return_fields(row: dict[str, Any]) -> None:
    missing = [field_name for field_name in _STEP_RETURN_FIELDS if field_name not in row]
    if missing:
        raise ValueError(f'StepReturnAdvantage rollout is missing fields {missing}')
    if row['step_credit_valid'] is not True:
        raise ValueError('StepReturnAdvantage rollout did not verify its action spans')


def _sampled_token_ids(row: dict[str, Any]) -> list[int]:
    input_ids = list(row.get('input_ids') or [])
    spans = row.get('turn_spans') or []
    if spans:
        tokens: list[int] = []
        for start, end in spans:
            start, end = int(start), int(end)
            if start < 0 or end < start or end > len(input_ids):
                raise ValueError(f'invalid sampled action span [{start}, {end}) for length {len(input_ids)}')
            tokens.extend(int(token) for token in input_ids[start:end])
        return tokens

    labels = row.get('labels') or []
    mask = row.get('completion_mask')
    return [
        int(token) for index, token in enumerate(labels)
        if int(token) != -100 and (mask is None or (index < len(mask) and mask[index]))
    ]


__all__ = ['MultiTurnEpisodeFactory', 'MultiTurnVLLMSamplerTQ']
