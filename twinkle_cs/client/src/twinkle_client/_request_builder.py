# Copyright (c) ModelScope Contributors. All rights reserved.
"""Build a twinkle-native request body from caller kwargs; the request model is the source of truth.

Undeclared names route to the model's single passthrough region; with none or more
than one region they raise instead of guessing a target.
"""
from __future__ import annotations

import sys
from dataclasses import asdict, is_dataclass
from pydantic import BaseModel
from typing import Any, Mapping

from twinkle.protocol.json_utils import json_safe
from twinkle.protocol.types.base import FieldRole, fields_with_role
from twinkle_client.exceptions import TwinkleClientValidationError


def to_wire_value(value: Any) -> Any:
    """Recursively convert a caller value to its JSON wire representation."""
    if isinstance(value, (str, int, float, bool, type(None))):
        return value
    if isinstance(value, (bytes, bytearray, memoryview)):
        raise TwinkleClientValidationError('Binary values are not supported by the JSON transport')
    component_id = getattr(value, 'processor_id', None)
    if isinstance(component_id, str):
        return component_id
    if isinstance(value, Mapping):
        return {str(key): to_wire_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [to_wire_value(item) for item in value]

    from twinkle.protocol.serialize import is_dataset_meta, serialize_object
    if isinstance(value, getattr(sys.modules.get('peft'), 'LoraConfig', ())) or is_dataset_meta(value):
        return serialize_object(value)
    if is_dataclass(value) and not isinstance(value, type):
        return to_wire_value(asdict(value))
    if isinstance(value, BaseModel):
        return value.model_dump(mode='json')
    return json_safe(value)


def to_wire_inputs(value: Any, *, tensor_wire_v1: bool = False) -> list[Any]:
    """The wire's inline ``inputs`` field: a batch of raw trajectories or encoded entries.

    Raw trajectories go through ``wire_trajectory``; encoded entries keep their tensors
    but dataset ``{'bytes', 'path'}`` media refs are resolved by ``media_ref``.
    """
    from twinkle.data_format.encoding import ENCODED_INPUT_KEYS
    from twinkle.protocol.json_utils import media_ref, wire_trajectory
    from twinkle.protocol.types.data import _as_batch, encode_tensor_fields

    def dataset_reference(item: Any) -> bool:
        return isinstance(item, Mapping) and ('bytes' in item or 'path' in item)

    if not isinstance(value, (Mapping, list, tuple)):
        value = to_wire_value(value)
    entries = []
    for entry in _as_batch(value):
        if isinstance(entry, list):
            # A packed list group stays one batch item; members take the same per-entry
            # conversion. A tuple item is not a group and keeps the generic conversion.
            entries.append(to_wire_inputs(entry, tensor_wire_v1=tensor_wire_v1))
            continue
        if not isinstance(entry, Mapping):
            entries.append(to_wire_value(entry))
            continue
        encoded = any(entry.get(key) is not None for key in ENCODED_INPUT_KEYS)
        if not encoded and 'messages' in entry:
            entries.append(wire_trajectory(entry))
            continue
        entry = dict(entry)
        if encoded and tensor_wire_v1:
            encode_tensor_fields(entry)
        for key in ('images', 'videos', 'audios'):
            media = entry.get(key)
            if media is None:
                continue
            items = media if isinstance(media, (list, tuple)) else [media]
            entry[key] = [media_ref(item) if dataset_reference(item) else item for item in items]
        entries.append(to_wire_value(entry))
    return entries


def build_request(model_cls: type[BaseModel], tensor_wire_v1: bool = False, /, **values: Any) -> BaseModel:
    """Instantiate ``model_cls`` from caller arguments, routing undeclared names.

    ``None`` values for undeclared names are dropped, never routed into a passthrough region.

    Raises:
        TwinkleClientValidationError: an argument has no field and no unambiguous
            passthrough region, or it collides with an explicitly passed region key.
        pydantic.ValidationError: the assembled body violates the model.
    """
    declared = model_cls.model_fields
    regions = fields_with_role(model_cls, FieldRole.Passthrough)

    body: dict[str, Any] = {}
    routed: dict[str, Any] = {}
    for name, value in values.items():
        if name in declared:
            # ``inputs`` is the wire's one trajectory-typed field (WireInputBatch in types/data.py);
            # its raw entries carry media that only the protocol's trajectory conversion resolves.
            if value is None:
                body[name] = None
            elif name == 'inputs':
                body[name] = to_wire_inputs(value, tensor_wire_v1=tensor_wire_v1)
            else:
                body[name] = to_wire_value(value)
        elif value is None:
            continue
        elif len(regions) == 1:
            routed[name] = to_wire_value(value)
        elif not regions:
            raise TwinkleClientValidationError(
                f'{model_cls.__name__} has no field {name!r} and no passthrough region to put it in; '
                f'known fields: {sorted(declared)}')
        else:
            raise TwinkleClientValidationError(
                f'{model_cls.__name__} has no field {name!r} and more than one passthrough region, so its '
                f'target is ambiguous. Pass it inside one of: {sorted(regions)}')

    if routed:
        region = next(iter(regions))
        explicit = body.get(region) or {}
        if not isinstance(explicit, Mapping):
            raise TwinkleClientValidationError(f'{region} must be a mapping, got {type(explicit).__name__}')
        collisions = set(explicit) & set(routed)
        if collisions:
            raise TwinkleClientValidationError(
                f'these arguments were passed both directly and inside {region}: {sorted(collisions)}')
        body[region] = {**explicit, **routed}

    return model_cls(**body)


def request_json(body: BaseModel) -> str:
    """Serialize a request body once; ``exclude_none=True`` keeps unset optionals off the wire."""
    return body.model_dump_json(exclude_none=True)
