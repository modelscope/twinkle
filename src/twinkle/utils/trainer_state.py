# Copyright (c) ModelScope Contributors. All rights reserved.
"""``trainer_state.json`` with tensor-bearing ``component_states``.

The training state of a checkpoint is a dict written as JSON. Online-RL recipes also persist
their resume state under ``component_states`` (``StreamingDriver.state_dict``), and those states
hold the prompt rows a resume re-submits -- which for a multimodal run carry tensors. JSON cannot
hold a tensor, so the state is split at write time into two files beside each other:

* ``trainer_state.json``: the dict itself, every tensor leaf replaced by ``{"__tensor__": key}``;
* ``component_states.safetensors``: those tensors under their keys, written only when there are any.

Reading puts them back together. Everything else in the state stays plain JSON (bytes and PIL
images travel as base64), so a text-only checkpoint is byte-for-byte what it was before, and the
checkpoint keeps one binary format: safetensors, like the weights. Two things do not survive as
their exact Python type, as they never did under plain JSON: a tuple comes back a list, and an
ndarray comes back a tensor.
"""

import base64
import json
import os
from collections.abc import Mapping
from typing import Any, Dict, Tuple

COMPONENT_STATES_FILE = 'component_states.safetensors'
#: The JSON leaf standing in for a tensor held by the sidecar.
TENSOR = '__tensor__'
BYTES = '__bytes__'
IMAGE = '__image__'
_SCALARS = (str, int, float, bool, type(None))
_JSON_KEYS = (str, int, float, bool, type(None))


def dump_trainer_state(trainer_state: Dict[str, Any], path: str, **json_kwargs: Any) -> None:
    """Write ``trainer_state`` to ``path`` as JSON, with its ``component_states`` tensors in the sidecar.

    ``json_kwargs`` go to ``json.dump``. Call it in the place of the plain ``json.dump`` of the
    trainer state: the sidecar lands before the JSON, so a directory whose ``trainer_state.json``
    is there holds everything the state refers to.
    """
    states = trainer_state.get('component_states')
    if states:
        skeleton, tensors = split_component_states(states)
        trainer_state = dict(trainer_state, component_states=skeleton)
        if tensors:
            from safetensors.torch import save_file

            save_file(tensors, os.path.join(os.path.dirname(os.path.abspath(path)), COMPONENT_STATES_FILE))
    with open(path, 'w', encoding='utf-8') as handle:
        json.dump(trainer_state, handle, **json_kwargs)


def load_trainer_state(path: str) -> Dict[str, Any]:
    """Read back what :func:`dump_trainer_state` wrote: the JSON, its tensors restored in place."""
    with open(path, encoding='utf-8') as handle:
        trainer_state = json.load(handle)
    states = trainer_state.get('component_states')
    if not states:
        return trainer_state
    tensors = {}
    sidecar = os.path.join(os.path.dirname(os.path.abspath(path)), COMPONENT_STATES_FILE)
    if _has_tensor_leaves(states):
        if not os.path.isfile(sidecar):
            raise FileNotFoundError(f'{path} refers to {COMPONENT_STATES_FILE}, which is missing from the checkpoint; '
                                    'the component states cannot be restored from the JSON alone.')
        from safetensors.torch import load_file

        tensors = load_file(sidecar, device='cpu')
    trainer_state['component_states'] = join_component_states(states, tensors)
    return trainer_state


def split_component_states(states: Any) -> Tuple[Any, Dict[str, Any]]:
    """``(skeleton, tensors)``: the JSON-safe copy of ``states`` and every tensor it holds, by key."""
    tensors: Dict[str, Any] = {}
    return _split(states, tensors, ''), tensors


def join_component_states(skeleton: Any, tensors: Mapping[str, Any]) -> Any:
    """The state whose skeleton this is, each ``{"__tensor__": key}`` leaf filled from ``tensors``."""
    left = dict(tensors)
    joined = _join(skeleton, left, '')
    if left:
        raise ValueError(f'component_states.safetensors holds {len(left)} tensors the trainer state does not refer '
                         f'to (first: {next(iter(left))!r}); the two files do not belong together.')
    return joined


def _has_tensor_leaves(value: Any) -> bool:
    if isinstance(value, Mapping):
        if TENSOR in value:
            return True
        return any(_has_tensor_leaves(item) for item in value.values())
    if isinstance(value, list):
        return any(_has_tensor_leaves(item) for item in value)
    return False


def _split(value: Any, tensors: Dict[str, Any], path: str) -> Any:
    import numpy as np

    if isinstance(value, _SCALARS):
        return value
    if isinstance(value, (bytes, bytearray, memoryview)):
        return {BYTES: base64.b64encode(bytes(value)).decode('ascii')}
    if isinstance(value, os.PathLike):
        return os.fspath(value)
    if isinstance(value, Mapping):
        for key in value:
            if not isinstance(key, _JSON_KEYS):
                raise TypeError(f'component state at {path} has a {type(key).__name__} dict key {key!r}; keys must be '
                                'str / int / float / bool / None to be written as JSON.')
        return {key: _split(item, tensors, f'{path}.{key}') for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_split(item, tensors, f'{path}[{index}]') for index, item in enumerate(value)]

    tensor = _as_tensor(value, path)
    if tensor is not None:
        key = path.lstrip('.') or 'tensor'
        while key in tensors:
            key += '_'
        tensors[key] = tensor
        return {TENSOR: key}
    if isinstance(value, np.generic):
        return value.item()
    if type(value).__module__.startswith('PIL.'):
        from io import BytesIO

        from PIL import Image

        if isinstance(value, Image.Image):
            buffer = BytesIO()
            value.save(buffer, format='PNG')
            return {IMAGE: 'PNG', BYTES: base64.b64encode(buffer.getvalue()).decode('ascii')}
    raise TypeError(f'component state at {path} contains an unsupported {type(value).__module__}.'
                    f'{type(value).__qualname__}; use JSON values, tensor, ndarray, PIL.Image or bytes')


def _as_tensor(value: Any, path: str) -> Any:
    """The CPU tensor behind ``value`` (a tensor, or an ndarray as a tensor), or ``None``."""
    module = type(value).__module__
    if module.startswith('torch'):
        import torch

        if isinstance(value, torch.Tensor):
            if value.layout != torch.strided:
                raise TypeError(f'component state at {path} has unsupported tensor layout {value.layout}')
            if value.is_quantized:
                raise TypeError(f'component state at {path} cannot persist a quantized tensor')
            if value.device.type == 'meta':
                raise TypeError(f'component state at {path} cannot persist a meta tensor')
            return value.detach().to('cpu').contiguous()
    if module.startswith('numpy'):
        import numpy as np
        import torch

        if isinstance(value, np.ndarray):
            if value.dtype.hasobject:
                raise TypeError(f'component state at {path} cannot persist an object-dtype ndarray')
            try:
                return torch.from_numpy(np.ascontiguousarray(value))
            except (TypeError, RuntimeError) as exc:
                raise TypeError(f'component state at {path} has ndarray dtype {value.dtype}, which a tensor cannot '
                                'hold') from exc
    return None


def _join(value: Any, tensors: Mapping[str, Any], path: str) -> Any:
    if isinstance(value, Mapping):
        if TENSOR in value:
            if set(value) != {TENSOR}:
                raise ValueError(f'component state at {path} is a malformed tensor reference: {dict(value)!r}')
            key = value[TENSOR]
            if key not in tensors:
                raise ValueError(f'component state at {path} refers to tensor {key!r}, which {COMPONENT_STATES_FILE} '
                                 'does not hold.')
            tensor = tensors.pop(key)
            return tensor
        if set(value) == {BYTES}:
            return base64.b64decode(value[BYTES], validate=True)
        if set(value) == {IMAGE, BYTES}:
            from io import BytesIO

            from PIL import Image

            with Image.open(BytesIO(base64.b64decode(value[BYTES], validate=True))) as image:
                return image.copy()
        return {key: _join(item, tensors, f'{path}.{key}') for key, item in value.items()}
    if isinstance(value, list):
        return [_join(item, tensors, f'{path}[{index}]') for index, item in enumerate(value)]
    return value
