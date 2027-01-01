# Copyright (c) ModelScope Contributors. All rights reserved.
"""Wire schema for the inline ``inputs`` data plane; FastAPI validates a batch during body parsing.

Strict on declared fields, open on the field set: unknown JSON-native keys are kept and
re-exported. Unions MUST stay shallowest-first (nesting depth encodes tensor rank; deepest-first
is ~40x slower on large 2-D inputs) -- ``test_wire_schema.py`` checks the ordering structurally.
VLM fields also accept a versioned tensor envelope without traversing individual values.
"""
from __future__ import annotations

from collections.abc import Mapping
from pydantic import BeforeValidator, Field, StrictBool, StrictInt, field_validator, model_validator
from typing import Annotated, Any, Literal, Union

from twinkle.data_format.encoding import ENCODED_INPUT_KEYS
from twinkle.protocol.tensor_wire import TensorPayload, decode_tensor, encode_tensor
from twinkle.protocol.types.base import DataModel

# Leaf types: shallowest-first, ``StrictInt`` for tensor ``tolist()`` values (lax int would
# coerce bools/floats); ``union_mode='left_to_right'`` makes the declared order load-bearing.

_LEFT_TO_RIGHT = Field(union_mode='left_to_right')

Ints1to2 = Annotated[Union[list[StrictInt], list[list[StrictInt]]], _LEFT_TO_RIGHT]
Ints1to3 = Annotated[Union[list[StrictInt], list[list[StrictInt]], list[list[list[StrictInt]]]], _LEFT_TO_RIGHT]


class RoutedExpertsPayload(DataModel):
    """``{dtype, shape, data}`` envelope for ``[seq_len, num_layers, topk]`` routing rows;
    ``twinkle.protocol.routed_experts`` owns the encoding."""
    dtype: str
    shape: list[StrictInt]
    data: str

    @model_validator(mode='after')
    def _exactly_three_dimensions(self):
        if len(self.shape) != 3:
            raise ValueError(f'routed_experts must be [seq_len, num_layers, topk], got shape {self.shape}')
        return self


_Number = Union[StrictInt, float]
Numbers1to2 = Annotated[Union[list[_Number], list[list[_Number]]], _LEFT_TO_RIGHT]
# labels also carries classification targets: scalar (single_label/regression), float one-hot
# list (multi_label), or int token list (causal_lm); the backend interprets the shape per task.
WireLabels = Annotated[Union[StrictInt, float, list[_Number], list[list[_Number]]], _LEFT_TO_RIGHT]
Numbers1to4 = Annotated[Union[list[_Number], list[list[_Number]], list[list[list[_Number]]],
                              list[list[list[list[_Number]]]]], _LEFT_TO_RIGHT]

# Media references are strings on the wire (path, URL, or ``data:`` URI); PIL/bytes/ndarray
# are valid in-process but not JSON, so they are not declared here.
MediaList = list[str]

# VLM tensor fields batched by concatenation; a consistency test asserts this set equals
# ``InputProcessor.VLM_CONCAT_FIELDS`` (this module must stay free of heavyweight imports).
VLM_TENSOR_FIELDS: frozenset[str] = frozenset({
    'pixel_values',
    'image_position_ids',
    'image_grid_thw',
    'pixel_values_videos',
    'video_grid_thw',
    'input_features',
    'input_features_mask',
    'feature_attention_mask',
    'grid_thws',
})


def encode_tensor_batch(batch: Any) -> tuple[Any, list[tuple[list[int], str]]]:
    """Copy batch rows and mark only fields converted by this call."""
    fields = []

    def encode(item, path):
        if isinstance(item, (list, tuple)):
            return [encode(child, [*path, i]) for i, child in enumerate(item)]
        if not isinstance(item, Mapping) or ('messages' in item
                                             and all(item.get(k) is None for k in ENCODED_INPUT_KEYS)):
            return item
        row = dict(item)
        for key in VLM_TENSOR_FIELDS.intersection(row):
            payload = encode_tensor(row[key])
            if payload is not None:
                row[key] = payload
                fields.append((path, key))
        return row

    return encode(batch, []), fields


def decode_tensor_batch(batch: Any, fields: list[tuple[list[int], str]] | None) -> Any:
    """Restore the marked fields in a freshly deserialized batch."""
    for path, key in fields or ():
        if key not in VLM_TENSOR_FIELDS:
            raise ValueError(f'Unexpected tensor field: {key}')
        row = batch
        for i in path:
            if not isinstance(row, list) or not 0 <= i < len(row):
                raise ValueError('Invalid tensor batch index')
            row = row[i]
        if not isinstance(row, dict) or key not in row:
            raise ValueError(f'Missing tensor field: {key}')
        row[key] = decode_tensor(row[key])
    return batch


class WireMessage(DataModel):
    """One conversation turn, as sent over HTTP."""

    role: Literal['system', 'user', 'assistant', 'tool'] | None = None
    type: str | None = None
    content: str | list[dict[str, Any]] | None = None
    tool_calls: list[dict[str, Any]] | None = None
    tool_call_id: str | None = None
    reasoning_content: str | None = None
    images: MediaList | None = None
    videos: MediaList | None = None
    audios: MediaList | None = None


class _WireConversation(DataModel):
    """Conversation fields shared by raw and encoded trajectories."""

    messages: list[WireMessage] | None = None
    tools: list[dict[str, Any]] | None = None
    user_data: list[tuple[str, str]] | None = None
    images: MediaList | None = None
    videos: MediaList | None = None
    audios: MediaList | None = None
    prompt: str | None = None
    engine_input_ids: list[StrictInt] | None = None
    reasoning_started: StrictBool | None = None
    mm_processor_kwargs: dict[str, Any] | None = None


class WireInputFeature(_WireConversation):
    """An already-encoded entry: token ids (or embeddings) plus aligned tensors."""

    input_ids: Ints1to2 | None = None
    input_embedding: Numbers1to2 | None = None
    attention_mask: Ints1to2 | None = None
    labels: WireLabels | None = None
    completion_mask: Ints1to2 | None = None
    # 1-D standard encoding, 2-D Qwen-VL mrope ``[3, T]``, 3-D megatron ``[3, 1, N]``.
    position_ids: Ints1to3 | None = None
    # Exactly ``[seq_len, num_layers, topk]``, carried as a compact envelope.
    routed_experts: RoutedExpertsPayload | None = None
    # Mirrors input_ids' dimensionality: a multi-document row (reranker training folds one encoded
    # entry per positive/negative) carries one length per document, exactly as Ints1to2 carries 2-D ids.
    length: StrictInt | list[StrictInt] | None = None

    # Some training templates use images for encoded tensors. Raw trajectories still use media references.
    images: MediaList | Numbers1to4 | None = None

    pixel_values: TensorPayload | Numbers1to4 | None = None
    image_position_ids: TensorPayload | Ints1to3 | None = None
    image_grid_thw: TensorPayload | Numbers1to4 | None = None
    pixel_values_videos: TensorPayload | Numbers1to4 | None = None
    video_grid_thw: TensorPayload | Numbers1to4 | None = None
    input_features: TensorPayload | Numbers1to4 | None = None
    input_features_mask: TensorPayload | Numbers1to4 | None = None
    feature_attention_mask: TensorPayload | Numbers1to4 | None = None
    grid_thws: TensorPayload | Numbers1to4 | None = None

    @field_validator('image_position_ids')
    @classmethod
    def validate_image_position_ids(cls, value):
        if isinstance(value, TensorPayload):
            if not value.dtype.startswith(('int', 'uint')) or not 1 <= len(value.shape) <= 3:
                raise ValueError('image_position_ids must be a 1D to 3D integer tensor')
        return value

    @model_validator(mode='after')
    def require_encoded_key(self) -> WireInputFeature:
        """At least one encoded-input key must be present (embedding-only batches are legitimate;
        same rule as the backends' :data:`ENCODED_INPUT_KEYS`).
        """
        if all(getattr(self, key, None) is None for key in ENCODED_INPUT_KEYS):
            raise ValueError(f'an encoded entry requires one of {list(ENCODED_INPUT_KEYS)}')
        return self


class WireTrajectory(_WireConversation):
    """A raw conversation awaiting template encoding."""

    messages: list[WireMessage]

    @model_validator(mode='after')
    def require_unencoded(self) -> WireTrajectory:
        if any(getattr(self, key, None) is not None for key in ENCODED_INPUT_KEYS):
            raise ValueError('an encoded trajectory must use the encoded batch branch')
        return self


# Homogeneous batch: a union of *lists* (encoded-first) so mixed batches fail. Packed batches are
# lists of GROUPS -- the group, not its member, is the unit sliced across data ranks (encoded only).
WireInputs = Union[list[WireInputFeature], list[WireTrajectory], list[list[WireInputFeature]]]


def _as_batch(value: Any) -> Any:
    """Accept a single entry where a batch is expected (normalise a lone mapping to a one-element list)."""
    return [value] if isinstance(value, Mapping) else value


#: The declared type of an inline ``inputs`` request field.
WireInputBatch = Annotated[WireInputs, BeforeValidator(_as_batch)]

# Every ``inputs`` key Twinkle_Core reads; maintained by hand (an AST scan's false negatives
# would silently disable the consistency check). When adding a read of a new key, add it here.
CORE_INPUT_KEYS: frozenset[str] = frozenset({
    'input_ids',
    'input_embedding',
    'attention_mask',
    'labels',
    'completion_mask',
    'position_ids',
    'routed_experts',
    'length',
    'messages',
    'images',
    'videos',
    'audios',
    'tools',
    'user_data',
    'prompt',
    'engine_input_ids',
    'reasoning_started',
    'mm_processor_kwargs',
}) | VLM_TENSOR_FIELDS


def declared_wire_keys() -> frozenset[str]:
    """Union of the field names declared across the wire input models."""
    return frozenset(WireInputFeature.model_fields) | frozenset(WireTrajectory.model_fields)


def export(entry: WireInputFeature | WireTrajectory) -> dict[str, Any]:
    """Render a validated entry as the plain dict the backend consumes.

    ``exclude_none=True`` is required: the backend branches on key presence, so emitting unset
    optionals as None would change behaviour. Unknown caller keys are preserved (extra='allow').
    """
    return entry.model_dump(exclude_none=True)


def export_batch(entries: list[Any]) -> list[dict[str, Any]]:
    """Export a validated batch, leaving already-plain entries untouched."""
    return [
        export_batch(entry) if isinstance(entry, list) else export(entry) if isinstance(entry, DataModel) else entry
        for entry in entries
    ]
