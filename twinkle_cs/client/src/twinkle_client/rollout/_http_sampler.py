# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations
import threading
from contextlib import contextmanager, nullcontext
from functools import partial
from typing import Any, Dict, List, Optional

from twinkle.data_format.sampling import SampledSequence, SampleResponse, SamplingMask
from twinkle.data_format import copy_trajectory
from twinkle.protocol.json_utils import media_ref as _media_ref
from twinkle.protocol.routed_experts import decode_routed_experts
from twinkle.template.contract import MediaBundle, engine_input_ids, feature_has_media


class HTTPSampler:
    """A served sampler behind the ``sample`` call :class:`MultiTurnRollout` makes;
    the server keeps no episode state.

    Prompts send engine token IDs with media uploaded alongside; returned tokens are
    appended via the episode's template without retokenizing. ``adapter_path`` selects
    the policy weights (None: the server's base weights).
    """

    def __init__(self, sampler, template, *, adapter_name: str = '', return_routed_experts: bool = False):
        self.sampler = sampler
        self.template = template
        self.adapter_name = adapter_name
        self.return_routed_experts = return_routed_experts
        self.adapter_path: Optional[str] = None
        self.adapter_lease = None
        self.on_adapter_task_unknown = None

    def sample(self,
               inputs: Any,
               sampling_params: Any = None,
               *,
               adapter_path: Optional[str] = None,
               use_base_model: bool = False,
               session_id: Optional[str] = None) -> List[SampleResponse]:
        """One ``SampleResponse`` per input; ``session_id`` is accepted and unused (one server)."""
        del session_id
        if adapter_path and use_base_model:
            raise ValueError('adapter_path and use_base_model=True ask for opposite weights.')
        items = inputs if isinstance(inputs, list) else [inputs]
        if self.adapter_lease is not None and not use_base_model:
            scope = self.adapter_lease(adapter_path or None)
        else:
            scope = nullcontext(None if use_base_model else (adapter_path or self.adapter_path))
        with scope as adapter_uri:
            return [self._sample_one(item, sampling_params, adapter_uri) for item in items]

    def _sample_one(self, item: Any, sampling_params: Any, adapter_uri: Optional[str]) -> SampleResponse:
        prompt_feature = copy_trajectory(item)
        scoring = (sampling_params.get('max_tokens') if isinstance(sampling_params, dict)
                   else getattr(sampling_params, 'max_tokens', None)) == 0
        if 'input_ids' not in prompt_feature:
            prompt_feature = self.template.encode_prompt(
                prompt_feature, backend='vllm', add_generation_prompt=not scoring)
        media = MediaBundle.from_sources(prompt_feature)
        if feature_has_media(prompt_feature) and not media:
            raise ValueError('Multimodal token-only sampling requires original media.')
        prefix_ids = list(prompt_feature['input_ids'])
        engine_ids = engine_input_ids(prompt_feature)
        if not media and engine_ids != prefix_ids:
            raise ValueError('A text trajectory must have identical training and engine input_ids.')
        wire_media = _wire_media(media)
        entry = {'input_ids': engine_ids, **wire_media}
        if prompt_feature.get('mm_processor_kwargs'):
            entry['mm_processor_kwargs'] = prompt_feature['mm_processor_kwargs']
        options = {}
        if adapter_uri is not None and self.on_adapter_task_unknown is not None:
            options['on_outcome_unknown'] = partial(self.on_adapter_task_unknown, adapter_uri)
        responses = self.sampler.sample(
            [entry], sampling_params, adapter_name=self.adapter_name, adapter_uri=adapter_uri, token_only=True,
            return_routed_experts=self.return_routed_experts, **options)
        if len(responses) != 1:
            raise RuntimeError(f'the server returned {len(responses)} responses for one prompt.')
        response = responses[0]
        if media:
            echoed = getattr(response, 'prompt_token_ids_echoed', None)
            prompt_ids = response.prompt_token_ids
            # Older SGLang servers echoed the request without setting this flag.
            legacy_echo = echoed is None and prompt_ids == engine_ids
            expected = engine_ids if echoed is True else prefix_ids
            if prompt_ids != expected and not legacy_echo:
                prefix = 'request' if echoed is True else 'expanded training prompt'
                raise ValueError(f'Remote sampler prompt_token_ids do not match the {prefix}. '
                                 'Check that the training and sampler media processors use the same settings.')
        elif response.prompt_token_ids != engine_ids:
            raise RuntimeError('Token-only sampling returned different or missing prompt_token_ids; '
                               'the training prefix must match the sampled text prompt exactly.')
        sequences = []
        for seq in response.sequences:
            tokens = list(seq.tokens)
            if seq.logprobs is not None and len(seq.logprobs) != len(tokens):
                raise RuntimeError('Token-only sampling must return one logprob entry per sampled token.')
            feature = (copy_trajectory(prompt_feature) if scoring or (seq.stop_reason == 'error' and not tokens)
                       else self.template.append_completion(prompt_feature, tokens))
            if list(feature['input_ids']) != prefix_ids + tokens:
                raise RuntimeError('Appending sampled tokens changed or truncated input_ids; '
                                   'increase max_length or use a template that preserves the sampled sequence.')
            for key, refs in wire_media.items():
                if key not in feature or _is_raw_media(feature[key]):
                    feature[key] = refs
            # Routing belongs to this generation; a missing export must not reuse the prefix's old routing.
            routed_experts = decode_routed_experts(seq.routed_experts)
            feature.pop('routed_experts', None)
            if routed_experts is not None:
                feature['routed_experts'] = routed_experts
            if seq.sampling_masks is not None and len(seq.sampling_masks.offsets) != len(tokens) + 1:
                raise RuntimeError('Token-only sampling masks must contain one CSR segment per sampled token.')
            sampling_masks = (SamplingMask(token_ids=list(seq.sampling_masks.token_ids),
                                           offsets=list(seq.sampling_masks.offsets))
                              if seq.sampling_masks is not None else None)
            sequences.append(SampledSequence(
                stop_reason=seq.stop_reason, tokens=tokens, logprobs=seq.logprobs,
                decoded=self.template.decode(tokens), new_input_feature=feature,
                routed_experts=routed_experts, sampling_masks=sampling_masks))
        return SampleResponse(sequences=sequences, prompt_token_ids=response.prompt_token_ids,
                              prompt_logprobs=response.prompt_logprobs,
                              topk_prompt_logprobs=response.topk_prompt_logprobs)


class ClientCheckpointManager:
    """Publish temporary rollout weights after each policy update.

    After restoring a trainer and this manager's version, call :meth:`sync_weights`
    before starting the driver. The prior publication may have expired.
    """

    def __init__(self, model, sampler: HTTPSampler):
        self.model = model
        self.sampler = sampler
        self._version = 0
        self._lock = threading.Lock()
        self._publication = threading.Condition()
        self._publishing = False
        self._readers = 0
        sampler.adapter_lease = self._lease_adapter

    @contextmanager
    def _lease_adapter(self, requested: str | None):
        with self._publication:
            self._publication.wait_for(lambda: not self._publishing)
            uri = requested or self.sampler.adapter_path
            if uri is None:
                raise RuntimeError('Call sync_weights() before sampling with the training policy.')
            uses_current = uri == self.sampler.adapter_path
            if uses_current:
                self._readers += 1
        try:
            yield uri
        finally:
            if uses_current:
                with self._publication:
                    self._readers -= 1
                    if self._readers == 0:
                        self._publication.notify_all()

    def sync_weights(self) -> None:
        with self._lock:
            # The server protects work once it resolves the URI. Drain local readers
            # before publishing so requests that have only captured it cannot race retirement.
            try:
                with self._publication:
                    self._publishing = True
                    self._publication.wait_for(lambda: self._readers == 0)
                saved = self.model.save(name=None, is_sampler=True, save_optimizer=False)
                self.sampler.adapter_path = saved.twinkle_path
                self._version += 1
            finally:
                with self._publication:
                    self._publishing = False
                    self._publication.notify_all()

    def state_dict(self) -> Dict[str, Any]:
        with self._lock:
            return {'format': 'twinkle.client-checkpoint-manager.v1', 'version': self._version}

    def load_state_dict(self, state: Optional[Dict[str, Any]]) -> None:
        if state is None:
            return
        if not isinstance(state, dict) or state.get('format') != 'twinkle.client-checkpoint-manager.v1':
            raise ValueError('unsupported ClientCheckpointManager component state')
        version = state.get('version')
        if isinstance(version, bool) or not isinstance(version, int) or version < 0:
            raise ValueError('ClientCheckpointManager state version must be a non-negative integer')
        with self._lock, self._publication:
            self._version = version
            self.sampler.adapter_path = None

    def version(self) -> int:
        return self._version


def _wire_media(media: Any) -> Dict[str, List[str]]:
    """Original media references as URL or ``data:`` URI wire strings."""
    out = {}
    for key in ('images', 'videos', 'audios'):
        values = getattr(media, key, ()) or ()
        if values:
            out[key] = [_media_ref(value) for value in values]
    return out


def _is_raw_media(value: Any) -> bool:
    entries = value if isinstance(value, (list, tuple)) else [value]
    return bool(entries) and all(
        isinstance(entry, (str, bytes, bytearray))
        or (isinstance(entry, dict) and ('bytes' in entry or 'path' in entry))
        or callable(getattr(entry, 'save', None))
        for entry in entries)
