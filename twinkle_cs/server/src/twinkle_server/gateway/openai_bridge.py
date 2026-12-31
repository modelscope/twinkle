# Copyright (c) ModelScope Contributors. All rights reserved.
"""Pure OpenAI ↔ Twinkle translation functions (no server dependency); responses
keep OpenAI's exact shape — no extra fields."""
from __future__ import annotations

import time
import uuid
from typing import Any


def _extract_sampling_params(body: dict[str, Any]) -> dict[str, Any]:
    """Extract OpenAI sampling knobs into a twinkle ``sampling_params`` dict
    (``n`` → ``num_samples``, ``frequency_penalty`` → ``repetition_penalty``,
    ``logprobs``+``top_logprobs`` → one int); only fields the body sets are carried."""
    sampling_params: dict[str, Any] = {}
    if body.get('temperature') is not None:
        sampling_params['temperature'] = body['temperature']
    if body.get('top_p') is not None:
        sampling_params['top_p'] = body['top_p']
    if body.get('max_tokens') is not None:
        sampling_params['max_tokens'] = body['max_tokens']
    if body.get('max_completion_tokens') is not None:
        sampling_params['max_tokens'] = body['max_completion_tokens']
    if body.get('seed') is not None:
        sampling_params['seed'] = body['seed']
    if body.get('stop') is not None:
        sampling_params['stop'] = body['stop']
    if body.get('n') is not None:
        sampling_params['num_samples'] = body['n']
    if body.get('frequency_penalty') is not None:
        sampling_params['repetition_penalty'] = 1.0 + body['frequency_penalty']
    if body.get('logprobs') and body.get('top_logprobs') is not None:
        sampling_params['logprobs'] = body['top_logprobs']
    return sampling_params


def _require_model(body: dict[str, Any]) -> str:
    model = body.get('model')
    if not model or not isinstance(model, str):
        raise ValueError('model')
    return model


def _is_token_ids(value: Any) -> bool:
    """True for a non-empty list of plain ints -- OpenAI's token-id prompt/input form."""
    return (isinstance(value, list) and bool(value)
            and all(isinstance(t, int) and not isinstance(t, bool) for t in value))


def _text_trajectory(text: str) -> dict[str, Any]:
    """One bare text as a single-user-turn Trajectory; the gateway has no tokenizer,
    so text runs through the model's chat template while token ids skip it."""
    return {'messages': [{'role': 'user', 'content': text}]}


def translate_chat_request(body: dict[str, Any]) -> tuple[dict[str, Any], str]:
    """Translate an OpenAI chat completion request body to a SampleRequest dict.

    Returns:
        ``(sample_request_dict, model)`` where model is the requested model name.

    Raises:
        ValueError: If required fields are missing or invalid.
    """
    model = _require_model(body)

    messages = body.get('messages')
    if not messages:
        raise ValueError('messages')

    # Build Trajectory input (OpenAI messages are already in the right shape)
    trajectory: dict[str, Any] = {'messages': messages}
    if body.get('tools'):
        trajectory['tools'] = body['tools']
    # Rendering switches the caller's template applies (enable_thinking / preserve_thinking); the
    # sampler's chat template reads them so served generation matches the caller's template.
    if body.get('chat_template_kwargs'):
        trajectory['chat_template_kwargs'] = body['chat_template_kwargs']

    sampling_params = _extract_sampling_params(body)

    sample_request = {
        'inputs': trajectory,
        'sampling_params': sampling_params or None,
    }

    adapter_uri = body.get('adapter_uri')
    if adapter_uri:
        sample_request['adapter_uri'] = adapter_uri

    return sample_request, model


def _chat_logprobs(seq: dict[str, Any]) -> dict[str, Any] | None:
    """OpenAI ``choices[i].logprobs`` from a sequence's per-position logprob rows:
    the sampled token first, then its top-k alternatives. Token pieces come from
    the backend's ``logprob_tokens``; without them, fall back to the token id
    string with ``bytes`` null."""
    rows = seq.get('logprobs')
    if rows is None:
        return None
    text_rows = seq.get('logprob_tokens') or []
    content = []
    for i, row in enumerate(rows):
        if not row:
            continue
        texts = text_rows[i] if i < len(text_rows) else None
        entries = []
        for j, entry in enumerate(row):
            token_id, logprob = int(entry[0]), float(entry[1])
            piece = texts[j] if texts is not None and j < len(texts) else None
            token = piece if isinstance(piece, str) else str(token_id)
            entries.append({
                'token': token,
                'logprob': logprob,
                'bytes': list(token.encode('utf-8', 'surrogatepass')) if isinstance(piece, str) else None,
            })
        content.append({**entries[0], 'top_logprobs': entries})
    return {'content': content}


def translate_response(
    sampler_response: dict[str, Any],
    model: str,
    request_id: str | None = None,
) -> dict[str, Any]:
    """Translate a SampleResponseModelList dict to an OpenAI ChatCompletion dict."""
    if request_id is None:
        request_id = f'chatcmpl-{uuid.uuid4().hex[:24]}'

    samples = sampler_response.get('samples', [])
    choices = []
    total_tokens = 0
    prompt_tokens = 0

    for sample in samples:
        sequences = sample.get('sequences', [])
        prompt_token_ids = sample.get('prompt_token_ids')
        # Counted once per sample, not once per sequence: n>1 shares one prompt.
        prompt_tokens += len(prompt_token_ids or [])
        for seq in sequences:
            decoded = seq.get('decoded') or ''
            finish_reason = _map_stop_reason(seq.get('stop_reason'))
            tokens = seq.get('tokens', [])
            total_tokens += len(tokens)

            choice: dict[str, Any] = {
                'index': len(choices),
                'message': {
                    'role': 'assistant',
                    'content': decoded,
                },
                'finish_reason': finish_reason,
                # Null when logprobs were not requested (OpenAI's shape); keep the per-token
                # evidence when they were -- it demonstrates a served LoRA adapter is active.
                'logprobs': _chat_logprobs(seq),
            }
            choices.append(choice)

    return {
        'id': request_id,
        'object': 'chat.completion',
        'created': int(time.time()),
        'model': model,
        'choices': choices,
        'usage': {
            'prompt_tokens': prompt_tokens,
            'completion_tokens': total_tokens,
            'total_tokens': prompt_tokens + total_tokens,
        },
    }


def translate_stream_chunk(
    delta_text: str,
    model: str,
    index: int = 0,
    finish_reason: str | None = None,
    request_id: str | None = None,
    is_first: bool = False,
) -> dict[str, Any]:
    """Build one OpenAI ChatCompletionChunk for SSE streaming."""
    if request_id is None:
        request_id = f'chatcmpl-{uuid.uuid4().hex[:24]}'

    delta: dict[str, Any] = {}
    if is_first:
        delta['role'] = 'assistant'
    if delta_text:
        delta['content'] = delta_text

    return {
        'id': request_id,
        'object': 'chat.completion.chunk',
        'created': int(time.time()),
        'model': model,
        'choices': [{
            'index': index,
            'delta': delta,
            'finish_reason': finish_reason,
        }],
    }


def make_error(
    message: str,
    error_type: str = 'invalid_request_error',
    param: str | None = None,
    code: str | None = None,
) -> dict[str, Any]:
    """Build an OpenAI-shaped error response body."""
    error: dict[str, Any] = {
        'message': message,
        'type': error_type,
    }
    if param is not None:
        error['param'] = param
    if code is not None:
        error['code'] = code
    return {'error': error}


def _map_stop_reason(stop_reason: str | None) -> str:
    """Map Twinkle stop_reason to OpenAI finish_reason."""
    if stop_reason in ('stop', 'abort', 'error'):
        return 'stop'
    return 'length'


def translate_completion_request(body: dict[str, Any]) -> tuple[dict[str, Any], str]:
    """Translate an OpenAI text-completion body to a SampleRequest dict.

    ``prompt`` accepts a string, list of strings, token-id list, or list of such
    lists; text becomes single-user-turn Trajectories, token ids pre-encoded
    InputFeatures. Completion-style ``logprobs`` is a bare int mapped separately.

    Returns:
        ``(sample_request_dict, model)``.

    Raises:
        ValueError: missing/invalid ``model`` or ``prompt``, or ``echo``/``suffix``
            set (unsupported; silently dropping them would change the request).
    """
    model = _require_model(body)

    for unsupported in ('echo', 'suffix'):
        if body.get(unsupported):
            raise ValueError(unsupported)

    prompt = body.get('prompt')
    if isinstance(prompt, str):
        inputs: list[dict[str, Any]] = [_text_trajectory(prompt)]
    elif isinstance(prompt, list) and prompt and all(isinstance(t, str) for t in prompt):
        inputs = [_text_trajectory(t) for t in prompt]
    elif _is_token_ids(prompt):
        inputs = [{'input_ids': prompt}]
    elif isinstance(prompt, list) and prompt and all(_is_token_ids(t) for t in prompt):
        inputs = [{'input_ids': t} for t in prompt]
    else:
        raise ValueError('prompt')

    sampling_params = _extract_sampling_params(body)
    if isinstance(body.get('logprobs'), int) and not isinstance(body['logprobs'], bool):
        sampling_params['logprobs'] = body['logprobs']

    sample_request = {
        'inputs': inputs,
        'sampling_params': sampling_params or None,
    }

    adapter_uri = body.get('adapter_uri')
    if adapter_uri:
        sample_request['adapter_uri'] = adapter_uri

    return sample_request, model


def translate_completion_response(
    sampler_response: dict[str, Any],
    model: str,
    request_id: str | None = None,
) -> dict[str, Any]:
    """Translate to an OpenAI ``text_completion`` dict: one choice per sequence with
    decoded ``text``; ``logprobs`` stays null (use /infer for raw per-token logprobs)."""
    if request_id is None:
        request_id = f'cmpl-{uuid.uuid4().hex[:24]}'

    samples = sampler_response.get('samples', [])
    choices: list[dict[str, Any]] = []
    prompt_tokens = 0
    completion_tokens = 0

    for sample in samples:
        prompt_tokens += len(sample.get('prompt_token_ids') or [])
        for seq in sample.get('sequences', []):
            tokens = seq.get('tokens', [])
            completion_tokens += len(tokens)
            choices.append({
                'index': len(choices),
                'text': seq.get('decoded') or '',
                'finish_reason': _map_stop_reason(seq.get('stop_reason')),
                'logprobs': None,
            })

    return {
        'id': request_id,
        'object': 'text_completion',
        'created': int(time.time()),
        'model': model,
        'choices': choices,
        'usage': {
            'prompt_tokens': prompt_tokens,
            'completion_tokens': completion_tokens,
            'total_tokens': prompt_tokens + completion_tokens,
        },
    }


def translate_completion_stream_chunk(
    delta_text: str,
    model: str,
    finish_reason: str | None,
    request_id: str | None = None,
) -> dict[str, Any]:
    """Translate one sampler NDJSON delta (``{"delta", "finish_reason"}``) to an
    OpenAI ``text_completion.chunk``."""
    if request_id is None:
        request_id = f'cmpl-{uuid.uuid4().hex[:24]}'
    return {
        'id': request_id,
        'object': 'text_completion.chunk',
        'created': int(time.time()),
        'model': model,
        'choices': [{
            'index': 0,
            'text': delta_text or '',
            'finish_reason': finish_reason,
        }],
    }


def translate_embedding_request(body: dict[str, Any]) -> tuple[dict[str, Any], str]:
    """Translate an OpenAI embeddings body to a ``/twinkle/encode`` request dict.

    ``input`` is a string or list of strings (token ids also accepted); each text
    becomes a single-user-turn Trajectory. ``dimensions`` (Matryoshka truncation)
    goes into ``pooling_params``; ``task`` is fixed to ``embed``.

    Raises:
        ValueError: missing or invalid ``model`` / ``input``.
    """
    model = _require_model(body)

    raw_input = body.get('input')
    if isinstance(raw_input, str):
        inputs = [_text_trajectory(raw_input)]
    elif isinstance(raw_input, list) and raw_input and all(isinstance(t, str) for t in raw_input):
        inputs = [_text_trajectory(t) for t in raw_input]
    elif _is_token_ids(raw_input):
        inputs = [{'input_ids': raw_input}]
    elif isinstance(raw_input, list) and raw_input and all(_is_token_ids(t) for t in raw_input):
        inputs = [{'input_ids': t} for t in raw_input]
    else:
        raise ValueError('input')

    pooling_params: dict[str, Any] = {'task': 'embed'}
    if isinstance(body.get('dimensions'), int) and not isinstance(body['dimensions'], bool):
        pooling_params['dimensions'] = body['dimensions']

    encode_request = {
        'inputs': inputs,
        'pooling_params': pooling_params,
    }
    return encode_request, model


def translate_embedding_response(encode_data: dict[str, Any], model: str) -> dict[str, Any]:
    """Translate a ``/twinkle/encode`` result (``{'data': [[float, ...], ...]}``) to OpenAI's embedding list."""
    vectors = encode_data.get('data', [])
    return {
        'object': 'list',
        'model': model,
        'data': [{
            'object': 'embedding',
            'index': index,
            'embedding': vector
        } for index, vector in enumerate(vectors)],
        # usage is a zero placeholder: the pooling forward has no tokenizer to count tokens, and
        # OpenAI makes the field mandatory. Clients that bill on token counts must count their side.
        'usage': {
            'prompt_tokens': 0,
            'total_tokens': 0
        },
    }


class InferModelConflictError(ValueError):
    """An infer batch explicitly names more than one model."""


def translate_infer_request(body: Any) -> tuple[dict[str, Any], str]:
    """Translate a rollout ``/infer`` body (bare list or
    ``{'infer_requests': [...], 'request_config': {...}}``) to a batched SampleRequest
    dict; all model names must match. Logprobs are always enabled because rollout
    recomputes importance ratios from them.

    Raises:
        ValueError: missing, invalid or inconsistent requests, messages or model names.
    """
    if isinstance(body, list):
        infer_requests, request_config = body, {}
    elif isinstance(body, dict):
        infer_requests = body.get('infer_requests') or ([body] if body.get('messages') else [])
        request_config = body.get('request_config') or {}
    else:
        raise ValueError('infer_requests')

    if not infer_requests:
        raise ValueError('infer_requests')

    model = request_config.get('model')
    if model is not None and (not isinstance(model, str) or not model):
        raise ValueError('model')

    inputs = []
    for item in infer_requests:
        messages = item.get('messages') if isinstance(item, dict) else None
        if not messages:
            raise ValueError('messages')
        inputs.append({'messages': messages})

        item_model = item.get('model')
        if item_model is None:
            continue
        if not isinstance(item_model, str) or not item_model:
            raise ValueError('model')
        if model is not None and item_model != model:
            raise InferModelConflictError('Conflicting model names in /infer batch. Use one model name per batch.')
        model = item_model

    if model is None:
        raise ValueError('model')

    sampling_params = _extract_sampling_params(request_config)
    # Rollout recomputes importance ratios against the served per-token logprobs, so they are
    # forced on: at least the minimum count even when the request did not ask for them.
    sampling_params['logprobs'] = max(int(sampling_params.get('logprobs') or 0), 1)
    for name in ('top_k', 'prompt_logprobs'):
        if request_config.get(name) is not None:
            sampling_params[name] = request_config[name]

    sample_request = {
        'inputs': inputs,
        'sampling_params': sampling_params,
    }
    return sample_request, model


def translate_infer_response(sampler_response: dict[str, Any]) -> list[dict[str, Any]]:
    """Translate to rollout's token-level records: one per prompt with the exact
    ``prompt_token_ids``, prompt logprobs and per-sequence tokens / logprobs /
    new_input_feature (token-in-token-out; no re-tokenization)."""
    records = []
    for sample in sampler_response.get('samples', []):
        records.append({
            'prompt_token_ids':
            sample.get('prompt_token_ids'),
            'prompt_logprobs':
            sample.get('prompt_logprobs'),
            'topk_prompt_logprobs':
            sample.get('topk_prompt_logprobs'),
            'sequences': [{
                'tokens': seq.get('tokens'),
                'logprobs': seq.get('logprobs'),
                'decoded': seq.get('decoded'),
                'finish_reason': _map_stop_reason(seq.get('stop_reason')),
                'new_input_feature': seq.get('new_input_feature'),
            } for seq in sample.get('sequences', [])],
        })
    return records
