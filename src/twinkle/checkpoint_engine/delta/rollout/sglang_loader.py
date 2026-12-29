# Copyright (c) ModelScope Contributors. All rights reserved.
"""In-process sparse delta apply for SGLang, loaded via ``custom_weight_loader``.

Wire contract per flush:

* ``__delta_spec__`` -- uint8 tensor holding a JSON manifest
  ``{"encoding", "params": [DeltaParam-dict...], "checksum"}``.
* ``__positions__`` -- uint8 blob; per-param slices are byte offsets ``pos_start:pos_end``
  (``indices`` packs little-endian int32 absolute positions). Absent for dense flushes.
* ``__values__`` -- the changed values in the flush's uniform dtype; per-param slices are
  element offsets ``val_start:val_end``.
"""
from __future__ import annotations

import torch
from collections.abc import Iterable, Iterator
from contextlib import contextmanager

from twinkle import get_logger
from ..protocol.decode import DeltaPatch, decode_delta_wire

logger = get_logger()

# Cap on the densified tensors handed to one model.load_weights call, matching SGLang's own
# delta-apply chunking default.
CHUNK_BYTES = 512 << 20

# Import path callers pass both in the server args' custom_weight_loader list and, per request,
# as load_format.
LOADER_FQN = 'twinkle.checkpoint_engine.delta.rollout.sglang_loader.apply_delta'


def apply_delta(model: torch.nn.Module, named_tensors: Iterable[tuple[str, torch.Tensor]]) -> None:
    """Decode one sparse delta flush and masked-apply it onto ``model`` in place.

    Fused groups may straddle flush boundaries: incomplete groups wait on the model until their
    partner arrives, and the end-of-stream marker fails the round if any half is still waiting.
    """
    from twinkle.sampler.sglang_sampler.weight_sync import (DELTA_STREAM_END_MARKER, DELTA_STREAM_START_MARKER,
                                                            AtomicUnitAssembler, atomic_group_specs)

    items = list(named_tensors)
    markers = {name for name, _ in items if name in (DELTA_STREAM_START_MARKER, DELTA_STREAM_END_MARKER)}
    round_start = DELTA_STREAM_START_MARKER in markers
    end_of_stream = DELTA_STREAM_END_MARKER in markers
    wire = [(name, tensor) for name, tensor in items if name not in markers]
    encoding, patches = decode_delta_wire(wire)  # validates the checksum, slices params
    if round_start:
        previous = getattr(model, '_twinkle_delta_atomic_assembler', None)
        if previous is not None and previous.pending:
            logger.warning('Discarding incomplete fused weight groups from the previous delta round: %s',
                           previous.pending)
        model._twinkle_delta_atomic_assembler = None
    assembler = getattr(model, '_twinkle_delta_atomic_assembler', None)
    if assembler is None:
        assembler = AtomicUnitAssembler(atomic_group_specs(getattr(model, 'config', None)))
        model._twinkle_delta_atomic_assembler = assembler
    units: list[list[tuple[str, tuple[str, DeltaPatch]]]] = []
    for patch in patches:
        unit = assembler.add(patch.name, (encoding, patch))
        if unit is not None:
            units.append(unit)
    if end_of_stream:
        try:
            assembler.finish()
        finally:
            model._twinkle_delta_atomic_assembler = None

    applied_names: list[str] = []
    try:
        with _masked_copy():
            chunk: list[tuple[str, torch.Tensor]] = []
            chunk_bytes = 0
            for unit in units:
                tensors = [(name, _densify(unit_encoding, patch)) for name, (unit_encoding, patch) in unit]
                applied_names.extend(name for name, _ in tensors)
                unit_bytes = sum(tensor.numel() * tensor.element_size() for _, tensor in tensors)
                if chunk and chunk_bytes + unit_bytes > CHUNK_BYTES:
                    model.load_weights(chunk)
                    chunk, chunk_bytes = [], 0
                chunk.extend(tensors)
                chunk_bytes += unit_bytes
                if chunk_bytes > CHUNK_BYTES:
                    model.load_weights(chunk)
                    chunk, chunk_bytes = [], 0
            if chunk:
                model.load_weights(chunk)
        _assert_no_nan(model, applied_names)
    except Exception:
        model._twinkle_delta_atomic_assembler = None
        raise


def _assert_no_nan(model: torch.nn.Module, names: Iterable[str]) -> None:
    """Fail loud when a NaN reached a parameter this flush wrote (masked-write leak or trainer NaN).

    Only the written parameters (``names``) are read; results are OR'ed on the device, one sync.
    """
    params = dict(model.named_parameters())
    written = [(name, params[name]) for name in dict.fromkeys(names)
               if name in params and params[name].is_floating_point()]
    hit = False
    for _, param in written:
        hit = hit | torch.isnan(param).any()
    if not bool(hit):
        return
    spoiled = [name for name, param in written if bool(torch.isnan(param).any())]
    raise RuntimeError(f'delta apply left NaN in {len(spoiled)} parameter(s), e.g. {spoiled[:5]}; '
                       'the sparse update was not applied correctly')


def _densify(encoding: str, patch: DeltaPatch) -> torch.Tensor:
    """One patch as a full-shape tensor: dense values are reshaped, sparse ones NaN-masked.

    The NaN sentinel keeps the masked ``copy_`` on-stream -- no device-to-host sync per parameter.
    """
    if encoding == 'dense':
        return patch.values.to(patch.dtype).view(patch.shape)
    numel = 1
    for dim in patch.shape:
        numel *= dim
    flat = torch.full((numel, ), float('nan'), dtype=patch.dtype, device=patch.values.device)
    if patch.values.numel():
        flat.index_copy_(0, patch.positions.view(torch.int32).to(torch.int64), patch.values.to(patch.dtype))
    return flat.view(patch.shape)


@contextmanager
def _masked_copy() -> Iterator[None]:
    """Temporarily make ``Tensor.copy_`` and ``Tensor.__setitem__`` skip NaN positions in the source.

    Both are masked because some loaders write through index assignment rather than ``copy_``.
    Only floating-point tensor values are touched; dense sources degenerate to a plain copy.
    The NaN sentinel assumes the model's own weights never legitimately contain NaN.
    """
    orig_copy = torch.Tensor.copy_
    orig_setitem = torch.Tensor.__setitem__

    def masked_copy_(self: torch.Tensor, src: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        if isinstance(src, torch.Tensor) and src.is_floating_point() and self.shape == src.shape:
            cast = src.to(self.dtype)
            return orig_copy(self, torch.where(torch.isnan(cast), self, cast))
        return orig_copy(self, src, *args, **kwargs)

    def masked_setitem_(self: torch.Tensor, key, value) -> None:
        if isinstance(value, torch.Tensor) and value.is_floating_point():
            dest = self[key]
            if isinstance(dest, torch.Tensor) and dest.shape == value.shape:
                cast = value.to(self.dtype)
                value = torch.where(torch.isnan(cast), dest, cast)
        return orig_setitem(self, key, value)

    torch.Tensor.copy_ = masked_copy_
    torch.Tensor.__setitem__ = masked_setitem_
    try:
        yield
    finally:
        torch.Tensor.copy_ = orig_copy
        torch.Tensor.__setitem__ = orig_setitem
