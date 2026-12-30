# Copyright (c) ModelScope Contributors. All rights reserved.
"""Atomic grouping and session helpers for SGLang weight synchronisation."""
from __future__ import annotations

import dataclasses
from typing import Any, AsyncIterable, AsyncIterator, Iterable, Iterator

# Flush markers bracket one complete delta round so the in-engine delta loader resets
# any stale fused-group state at round start and fails the round if any group is left
# half-filled at stream end.
DELTA_STREAM_START_MARKER = '__twinkle_delta_stream_start__'
DELTA_STREAM_END_MARKER = '__twinkle_delta_stream_end__'


@dataclasses.dataclass(frozen=True)
class AtomicGroupSpec:
    """HF-name suffixes that one SGLang ``load_weights`` call must receive together."""
    key: str
    suffixes: tuple[str, ...]


def _text_config(config: Any) -> Any:
    return getattr(config, 'text_config', None) or config


def atomic_group_specs(config: Any) -> tuple[AtomicGroupSpec, ...]:
    """Fused weight pairs SGLang's loaders must receive in one ``load_weights`` call.

    DeepSeek V4 fuses ``wq_a``/``wkv``, compressor, and quantized ``wo_a`` pairs; MLA loaders
    (DeepSeek, GLM5, GLM4-MoE-Lite, ...) cache ``q_a_proj``/``kv_a_proj_with_mqa`` locally while
    fusing ``q_lora_rank`` attention projections.
    """
    if config is None:
        return ()
    text = _text_config(config)
    model_type = str(getattr(text, 'model_type', None) or getattr(config, 'model_type', '') or '')
    specs: list[AtomicGroupSpec] = []
    if model_type.startswith('deepseek_v4'):
        for attention in ('self_attn', 'attn'):
            groups = [
                ('wqkv_a', ('wq_a.weight', 'wkv.weight')),
                ('wqkv_a_scale', ('wq_a.scale', 'wkv.scale')),
                ('wqkv_a_weight_scale_inv', ('wq_a.weight_scale_inv', 'wkv.weight_scale_inv')),
                ('wqkv_a_qweight', ('wq_a.qweight', 'wkv.qweight')),
                ('wqkv_a_qweight_type', ('wq_a.qweight_type', 'wkv.qweight_type')),
                ('compressor', ('compressor.wkv.weight', 'compressor.wgate.weight')),
                ('indexer_compressor', ('indexer.compressor.wkv.weight', 'indexer.compressor.wgate.weight')),
            ]
            if getattr(text, 'quantization_config', None) or getattr(config, 'quantization_config', None):
                # Quantized checkpoints carry wo_a.scale; SGLang dequantizes the pair in one load call.
                groups.append(('wo_a', ('wo_a.weight', 'wo_a.scale')))
            for key, members in groups:
                specs.append(
                    AtomicGroupSpec(f'{attention}_{key}', tuple(f'.{attention}.{member}' for member in members)))
    if getattr(text, 'q_lora_rank', None) is not None:
        for attention in ('self_attn', 'attn'):
            for suffix in ('weight', 'scale', 'weight_scale_inv', 'weight_scale'):
                specs.append(
                    AtomicGroupSpec(f'{attention}_q_lora_a_{suffix}',
                                    (f'.{attention}.q_a_proj.{suffix}', f'.{attention}.kv_a_proj_with_mqa.{suffix}')))
    return tuple(specs)


class AtomicUnitAssembler:
    """Holds fused weight members until all members of a group have arrived."""

    def __init__(self, specs: tuple[AtomicGroupSpec, ...]):
        self._specs = specs
        self._pending: dict[tuple[str, str], list[list[tuple[str, Any]] | None]] = {}

    def add(self, name: str, value: Any) -> list[tuple[str, Any]] | None:
        matches = []
        for spec in self._specs:
            for index, suffix in enumerate(spec.suffixes):
                if name.endswith(suffix):
                    matches.append((spec, index, name[:-len(suffix)]))
        if len(matches) > 1:
            raise ValueError(f'{name!r} matches multiple fused weight groups: '
                             f'{[spec.key for spec, _, _ in matches]}')
        if not matches:
            return [(name, value)]
        spec, index, prefix = matches[0]
        key = (spec.key, prefix)
        slots = self._pending.setdefault(key, [None] * len(spec.suffixes))
        if slots[index] is not None:
            raise ValueError(f'duplicate member {name!r} in fused weight group {key}')
        slots[index] = [(name, value)]
        if any(slot is None for slot in slots):
            return None
        del self._pending[key]
        return [item for slot in slots for item in slot]

    @property
    def pending(self) -> list[tuple[str, str]]:
        return sorted(self._pending)

    def finish(self) -> None:
        if self._pending:
            raise ValueError(f'incomplete fused weight groups in stream: {sorted(self._pending)}')


def assemble_atomic_units(items: Iterable[tuple[str, Any]], specs: tuple[AtomicGroupSpec,
                                                                         ...]) -> Iterator[list[tuple[str, Any]]]:
    """Yield named items as atomic units (fused pairs stay together; others pass through)."""
    assembler = AtomicUnitAssembler(specs)
    for name, value in items:
        unit = assembler.add(name, value)
        if unit is not None:
            yield unit
    assembler.finish()


async def assemble_atomic_units_async(items: AsyncIterable[tuple[str, Any]],
                                      specs: tuple[AtomicGroupSpec, ...]) -> AsyncIterator[list[tuple[str, Any]]]:
    assembler = AtomicUnitAssembler(specs)
    async for name, value in items:
        unit = assembler.add(name, value)
        if unit is not None:
            yield unit
    assembler.finish()


class WeightUpdateSession:
    """One SGLang begin/end weight-update session around a complete weight stream."""

    def __init__(self, manager: Any):
        self._manager = manager
        self._opened = False
        self._supported = (
            callable(getattr(manager, 'begin_weight_update', None))
            and callable(getattr(manager, 'end_weight_update', None)))

    async def open(self) -> None:
        if self._opened or not self._supported:
            return
        from sglang.srt.managers.io_struct import BeginWeightUpdateReqInput

        opened, message = await self._manager.begin_weight_update(BeginWeightUpdateReqInput(), None)
        if not opened:
            raise RuntimeError(f'sglang refused to open a weight-update session: {message}')
        self._opened = True

    async def close(self) -> None:
        if not self._opened:
            return
        from sglang.srt.managers.io_struct import EndWeightUpdateReqInput

        closed, message = await self._manager.end_weight_update(EndWeightUpdateReqInput(), None)
        if not closed:
            raise RuntimeError(f'sglang refused to close a weight-update session: {message}')
        self._opened = False
