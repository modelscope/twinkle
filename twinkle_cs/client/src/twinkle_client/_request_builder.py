# Copyright (c) ModelScope Contributors. All rights reserved.
"""Build a twinkle-native request body from a caller's keyword arguments.

Every public client method used to hand-assemble a ``json_data`` dict. That made the
request schema a second, implicit source of truth: a field the server declared but the
client never sent, or a name only one side spelled correctly, was invisible until a
request failed on the wire. Here the request *model* is the only source of truth --
the client instantiates it, so the same rules that guard the server also guard the
caller, in-process and without a round trip.

Routing a caller's ``**kwargs`` needs exactly three rules, all read off the model:

1. the name is a declared field -> assign it to that field;
2. it is not declared and the model has exactly one passthrough region -> put it there;
3. it is not declared and the model has none, or more than one -> raise.

Rule 3 does not guess. A processor call has both ``init_kwargs`` (the constructor's
arguments) and ``call_kwargs`` (the invoked method's); no rule based on the name alone
can tell which one a caller meant, and choosing wrong sends a valid argument to the
wrong callable -- a silently wrong result rather than an error.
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
    """Recursively convert a caller value to its JSON wire representation.

    ``ClientTransport.post`` and schema-driven request construction both use this
    function. ``post_model`` remains a separate Pydantic JSON entry point and
    deliberately excludes unset optionals.
    """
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


def to_wire_inputs(value: Any) -> list[Any]:
    """The wire's inline ``inputs`` field: a batch of raw trajectories or encoded entries.

    Media travel as strings on the wire. A raw trajectory goes through the protocol's own
    ``wire_trajectory`` (the conversion the sampler paths and the server's rollout handler
    apply). An encoded entry keeps its tensors, but a dataset ``{'bytes', 'path'}`` reference
    among its media is still resolved by the protocol's ``media_ref`` (path / URL / ``data:``
    URI); a raw bytes value cannot cross the JSON transport otherwise.
    """
    from twinkle.data_format.encoding import ENCODED_INPUT_KEYS
    from twinkle.protocol.json_utils import media_ref, wire_trajectory
    from twinkle.protocol.types.data import _as_batch

    def dataset_reference(item: Any) -> bool:
        return isinstance(item, Mapping) and ('bytes' in item or 'path' in item)

    if not isinstance(value, (Mapping, list, tuple)):
        value = to_wire_value(value)
    entries = []
    for entry in _as_batch(value):
        if isinstance(entry, list):
            # A packed group: its members take the same per-entry conversion, and the group
            # stays one item of the batch (see WireInputs). A tuple item is not a group: it
            # keeps the generic conversion it always had.
            entries.append(to_wire_inputs(entry))
            continue
        if not isinstance(entry, Mapping):
            entries.append(to_wire_value(entry))
            continue
        encoded = any(entry.get(key) is not None for key in ENCODED_INPUT_KEYS)
        if not encoded and 'messages' in entry:
            entries.append(wire_trajectory(entry))
            continue
        entry = dict(entry)
        for key in ('images', 'videos', 'audios'):
            media = entry.get(key)
            if media is None:
                continue
            items = media if isinstance(media, (list, tuple)) else [media]
            entry[key] = [media_ref(item) if dataset_reference(item) else item for item in items]
        entries.append(to_wire_value(entry))
    return entries


def build_request(model_cls: type[BaseModel], /, **values: Any) -> BaseModel:
    """Instantiate ``model_cls`` from caller arguments, routing undeclared names.

    ``None`` values for undeclared names are dropped rather than routed: client methods
    pass optional arguments unconditionally, and forwarding an explicit ``None`` into a
    passthrough region would hand the backend a null it never had before.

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
                body[name] = to_wire_inputs(value)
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
    """Serialize a request body once.

    ``exclude_none=True`` keeps unset optionals off the wire, which is what lets the
    server treat "absent" and "not requested" as the same thing rather than maintaining
    a second set of defaults. One pydantic-core pass, not a Python-level walk followed
    by ``json.dumps``.
    """
    return body.model_dump_json(exclude_none=True)
