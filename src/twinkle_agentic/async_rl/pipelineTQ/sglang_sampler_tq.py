# Copyright (c) ModelScope Contributors. All rights reserved.
"""SGLang sampler with the non-blocking submission API for the client/server data plane (no native TQ path)."""
from __future__ import annotations

import asyncio
from copy import copy
from typing import Any

from twinkle import remote_class
from twinkle.data_format import SampleResponse, SamplingParams
from twinkle.sampler.sglang_sampler import SGLangSampler
from .generation_submissions import GenerationSubmissionMixin


@remote_class()
class SGLangSamplerTQ(SGLangSampler, GenerationSubmissionMixin):
    """:class:`SGLangSampler` that admits generations without blocking the Ray actor.

    ``SGLangSampler`` must stay ahead of the explicit mixin base: it already inherits the mixin,
    and listing the mixin first would fail C3 linearisation at import.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # The mixin's quartet tracks admitted-but-uncollected submissions here. SGLangSampler has no
        # such map, so initialise it after the engine (and its background loop) is up.
        self._generation_submissions: dict[str, Any] = {}

    async def _generate_inputs(
        self,
        inputs: Any,
        sampling_params: SamplingParams | dict[str, Any] | None,
        *,
        adapter_name: str,
        adapter_path: str | None,
        use_base_model: bool,
    ) -> list[SampleResponse]:
        """Asynchronous counterpart of ``SGLangSampler.sample`` for the data-plane path."""
        if sampling_params is None:
            sampling_params = SamplingParams()
        elif isinstance(sampling_params, dict):
            sampling_params = SamplingParams.from_dict(sampling_params)

        inputs_list = self._normalize_inputs(inputs)
        if not inputs_list:
            return []

        # Force logprobs>=1 so sglang returns exact token ids (otherwise it re-tokenises text and ids
        # can drift); copy() so the caller's params are untouched.
        sampling_params = copy(sampling_params)
        if not sampling_params.logprobs:
            sampling_params.logprobs = 1

        is_trajectory = 'input_ids' not in inputs_list[0]
        logprobs_only = False
        if sampling_params.max_tokens == 0:
            # sglang has no zero-token request, so ask for one token and drop it (mirrors SGLangSampler).
            sampling_params.max_tokens = 1
            logprobs_only = True

        image_data_list = [self._extract_image_data(feat) for feat in inputs_list]
        if is_trajectory:
            if self.template is None:
                raise ValueError('Use set_template to add a template when trying to input Trajectory')
            encoded_inputs = [
                self.encode_trajectory_for_sglang(trajectory, adapter_name, not logprobs_only)
                for trajectory in inputs_list
            ]
        else:
            encoded_inputs = inputs_list

        lora_name = None
        if not use_base_model:
            lora_name = await self._aregister_lora(adapter_path, adapter_name)

        return await asyncio.gather(*(
            self._sample_single(
                feat,
                sampling_params,
                image_data=image_data,
                lora_name=lora_name,
                logprobs_only=logprobs_only,
            ) for feat, image_data in zip(encoded_inputs, image_data_list)))
