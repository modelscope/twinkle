# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

import torch
from typing import Any, Optional

from twinkle import get_logger
from twinkle.data_format import InputFeature, SampledSequence, SampleResponse, Trajectory, copy_trajectory, is_encoded
from twinkle.template.contract import engine_input_ids
from twinkle.template.contract.encoding import validate_sampling_prefix

logger = get_logger()


def full_weight_shards(model_dir: str) -> list[str]:
    """The safetensors shard files of an HF checkpoint under ``model_dir``, each header checked eagerly."""
    import glob
    import json
    import os
    from safetensors import safe_open

    index_path = os.path.join(model_dir, 'model.safetensors.index.json')
    if os.path.exists(index_path):
        with open(index_path, encoding='utf-8') as f:
            weight_map = json.load(f)['weight_map']
        shards = [os.path.join(model_dir, s) for s in sorted(set(weight_map.values()))]
    else:
        shards = sorted(glob.glob(os.path.join(model_dir, '*.safetensors')))
    if not shards:
        raise FileNotFoundError(f'No .safetensors weights found under {model_dir}')
    for shard in shards:
        with safe_open(shard, framework='pt', device='cpu') as f:
            if not list(f.keys()):
                raise ValueError(f'Empty checkpoint shard: {shard}')
    return shards


def iter_shard_tensors(shards: list[str]):
    """Yield ``(name, tensor)`` from each shard; one tensor is held in host memory at a time."""
    from safetensors import safe_open

    for shard in shards:
        with safe_open(shard, framework='pt', device='cpu') as f:
            for name in f.keys():
                yield name, f.get_tensor(name)


def not_encoded(inputs: Any) -> bool:
    """Whether ``inputs`` is still a raw ``Trajectory`` (``messages``) rather than an encoded
    ``InputFeature`` (``input_ids`` or ``input_embedding``)."""
    assert isinstance(inputs, dict), f'Expected dict, got {type(inputs)}'
    return not is_encoded(inputs)


def encode_trajectory(template, trajectory, add_generation_prompt: bool = True):
    """Encode a complete prompt while retaining conversation and numerical fields."""
    if template is None:
        raise ValueError('Template not set; call set_template() before encoding a Trajectory')
    feature = template.encode_prompt(trajectory, backend='transformers', add_generation_prompt=add_generation_prompt)
    if not isinstance(feature, dict) or feature.get('input_ids') is None:
        raise ValueError("encode_prompt must return 'input_ids' in a complete trajectory")
    return feature


def error_response(feat: dict[str, Any]) -> SampleResponse:
    """Placeholder for an input dropped under ``strict=False``: empty tokens and ``stop_reason='error'``,
    keeping the caller's positional zip against its inputs aligned."""
    return SampleResponse(
        sequences=[
            SampledSequence(stop_reason='error', tokens=[], decoded='', new_input_feature=copy_trajectory(feat))
        ],
        # ``is_encoded`` classifies by key presence; tolerate ``input_ids=None`` like a missing key --
        # the placeholder must never raise, or one bad row ends the whole run.
        prompt_token_ids=list(feat.get('input_ids') or []),
    )


def encode_all(template, inputs_list, *, logprobs_only: bool, strict: bool):
    encoded, failures = {}, {}
    for index, item in enumerate(inputs_list):
        try:
            feature = copy_trajectory(item)
            if not_encoded(feature):
                feature = encode_trajectory(template, feature, add_generation_prompt=not logprobs_only)
            engine_input_ids(feature)
            encoded[index] = feature
        except Exception as exc:
            if strict:
                raise
            logger.warning(f'Dropping input {index}, encode failed: {exc}')
            encoded[index] = copy_trajectory(item)
            failures[index] = error_response(encoded[index])
    return encoded, failures


def prompt_ids(feat):
    ids = feat['input_ids']
    return [int(value) for value in (ids.tolist() if hasattr(ids, 'tolist') else ids)]


def collate_extra_model_inputs(chunk: list[int], encoded: dict[int, dict[str, Any]], template=None) -> dict[str, Any]:
    """Collate the multimodal tensors the template encoded for ``chunk`` into one batched dict.

    Tensors concatenate along dim 0 (how HF lays out a multi-image prompt). ``input_ids`` /
    ``attention_mask`` / ``labels`` are excluded: the engine rebuilds the first two from the left-padded
    prompt ids. Text-only rows contribute no tensor keys, so a plain batch returns ``{}``.
    """
    engine_fields = {
        'input_ids', 'attention_mask', 'labels', 'completion_mask', 'loss_scale', 'routed_experts', 'replay_mask',
        'engine_input_ids'
    }
    blocked = engine_fields | (Trajectory.__annotations__.keys() - InputFeature.__annotations__.keys())
    result, consumed = {}, set()
    if template is not None and hasattr(template, 'pop_media') and hasattr(template, 'collate_media'):
        media = []
        for index in chunk:
            row = copy_trajectory(encoded[index])
            if '_trajectory_columns' not in row:
                row['_trajectory_columns'] = [
                    key for key, value in row.items()
                    if key not in InputFeature.__annotations__ and isinstance(value, (str, int, float, bool))
                ]
            media.append(template.pop_media(row))
        consumed = {key for row in media for key in row}
        result = {key: value for key, value in template.collate_media(media).items() if key not in engine_fields}
    collected: dict[str, list[torch.Tensor]] = {}
    companions = set()
    for index in chunk:
        for key, value in encoded[index].items():
            if (value is None or key in result or key in consumed or key in blocked
                    or key in encoded[index].get('_trajectory_columns', ())):
                continue
            if key in ('token_type_ids', 'position_ids') or key.endswith('_token_type_ids'):
                companions.add(key)
            elif isinstance(value, torch.Tensor):
                collected.setdefault(key, []).append(value)
            elif type(value).__module__.startswith('numpy'):
                collected.setdefault(key, []).append(torch.as_tensor(value))
    result.update({key: torch.cat(values, dim=0) for key, values in collected.items()})
    width = max(len(encoded[index]['input_ids']) for index in chunk)
    for key in companions:
        prototype = torch.as_tensor(next(encoded[index][key] for index in chunk if encoded[index].get(key) is not None))
        if key == 'position_ids' and prototype.ndim == 3 and prototype.shape[1] == 1:
            prototype = prototype.squeeze(1)
        elif key == 'position_ids' and prototype.ndim == 2 and prototype.shape[0] == 1:
            prototype = prototype.squeeze(0)
        leading = prototype.shape[:-1] if key == 'position_ids' else ()
        rows = []
        for index in chunk:
            length = len(encoded[index]['input_ids'])
            value = encoded[index].get(key)
            if value is None:
                value = (
                    torch.arange(length, device=prototype.device).expand(*leading, length)
                    if key == 'position_ids' else prototype.new_zeros(length))
            else:
                value = torch.as_tensor(value, device=prototype.device)
                if key == 'position_ids' and value.ndim == 3 and value.shape[1] == 1:
                    value = value.squeeze(1)
                elif key == 'position_ids' and value.ndim == 2 and value.shape[0] == 1:
                    value = value.squeeze(0)
                elif key != 'position_ids':
                    value = value.reshape(-1)
            if value.shape != (*leading, length):
                raise ValueError(f'{key} must align with the prompt input_ids')
            rows.append(torch.nn.functional.pad(value, (width - length, 0)))
        result[key] = torch.stack(rows, dim=1 if leading else 0)
    return result


def attach_features(template, results, encoded, *, logprobs_only=False, token_only=False):
    """Finalize all backends' candidates without mixing token-only and complete-trajectory outputs."""
    for index, response in enumerate(results):
        feat = encoded.get(index)
        if response is None or feat is None:
            continue
        if not token_only and feat.get('input_ids') is not None:
            validate_sampling_prefix(feat, response.prompt_token_ids)
        for seq in response.sequences:
            if logprobs_only:
                seq.tokens = []
                seq.logprobs = None
                seq.logprob_tokens = None
                seq.decoded = None
                seq.sampling_masks = None
            if token_only:
                seq.decoded = None
                seq.new_input_feature = None
                continue
            if logprobs_only or (seq.stop_reason == 'error' and not seq.tokens):
                seq.new_input_feature = copy_trajectory(feat)
            else:
                if template is None:
                    raise ValueError('normal sampling requires a template; use token_only for engine primitives')
                seq.new_input_feature = template.append_completion(feat, list(seq.tokens or ()))
                if seq.decoded is None:
                    # Decode without special tokens (e.g. EOS) to match the streaming surface and
                    # the transformers engine; tokenizer.decode would keep them.
                    seq.decoded = template.decode(seq.tokens, skip_special_tokens=True)
            seq.new_input_feature.pop('routed_experts', None)
            if seq.routed_experts is not None:
                # Native training consumes the array directly. The HTTP boundary renders its JSON representation.
                seq.new_input_feature['routed_experts'] = seq.routed_experts


def group_by_adapter(pending: list[int], adapter_paths: list[str | None] | None,
                     adapter_path: str | None) -> dict[str | None, list[int]]:
    """Bucket the pending input indices by which adapter they need.

    Insertion order is preserved per bucket; peft activates one adapter at a time, so a batch cannot
    mix adapters.
    """
    if adapter_paths is None:
        return {adapter_path: pending}
    groups: dict[str | None, list[int]] = {}
    for index in pending:
        groups.setdefault(adapter_paths[index], []).append(index)
    return groups


def check_adapter_arguments(adapter_paths: list[str | None] | None, adapter_path: str | None, num_inputs: int) -> None:
    """Check the per-call adapter contract: one adapter for the whole call (``adapter_path``) or one per
    input (``adapter_paths``, aligned with the inputs), never both."""
    if adapter_paths is None:
        return
    if adapter_path is not None:
        raise ValueError('Pass either adapter_path (one adapter for the whole call) or adapter_paths '
                         '(one per input), not both.')
    if len(adapter_paths) != num_inputs:
        raise ValueError(f'adapter_paths has {len(adapter_paths)} entries but there are '
                         f'{num_inputs} inputs; they must correspond one-to-one so that '
                         'routing keeps them aligned.')


def chunks(items: list[int], size: int):
    """Yield consecutive sublists of at most ``size`` items."""
    for start in range(0, len(items), size):
        yield items[start:start + size]


def run_chunk(
    chunk: list[int],
    encoded: dict[int, dict[str, Any]],
    call_batch,
    *,
    template=None,
    strict: bool = True,
) -> list[SampleResponse]:
    """Generate one padded batch, falling back to one-at-a-time to isolate a bad input when not strict.

    ``call_batch(prompts, extra_model_inputs)`` runs the engine and returns one response per prompt;
    the caller supplies it because samplers await an async engine while training models call it inline.
    """
    prompts = [prompt_ids(encoded[i]) for i in chunk]
    # A vision-language model needs the image tensors the template encoded (pixel_values and friends)
    # alongside the prompt ids; a text-only batch collates to nothing and passes an empty dict.
    try:
        extra = collate_extra_model_inputs(chunk, encoded, template)
        return call_batch(prompts, extra)
    except Exception as exc:
        if strict:
            raise
        if len(chunk) == 1:
            # Nothing to isolate, but the non-strict contract still holds: drop the bad row with an
            # error placeholder regardless of how the inputs were chunked.
            logger.warning(f'Input {chunk[0]} dropped, generate failed: {exc}')
            return [error_response(encoded[chunk[0]])]
        logger.warning(f'Batch of {len(chunk)} failed ({exc}); retrying individually to isolate the input')
        out: list[SampleResponse] = []
        for position, index in enumerate(chunk):
            try:
                out.append(call_batch([prompts[position]], collate_extra_model_inputs([index], encoded, template))[0])
            except Exception as inner:
                logger.warning(f'Input dropped, generate failed: {inner}')
                out.append(error_response(encoded.get(index) or {}))
        return out
