# Copyright (c) ModelScope Contributors. All rights reserved.

import numpy as np
from typing import Any, Dict, List

from twinkle import DeviceMesh
from twinkle.utils import pad_and_stack_tensors


def _data_rank_order(outputs: List[Any], device_mesh: DeviceMesh) -> List[Any]:
    """Reassemble ``slice_dp`` outputs in DATA-RANK order -- the order dispatch assigned shards.

    ``get_collect_ranks()`` nominates one representative global rank per data rank (sorted by
    GLOBAL rank); an actor spans ``stride`` consecutive global ranks, so ``r // stride`` is its
    worker index. Selecting the nominated actors and sorting by data rank inverts the dispatch.
    """
    stride = max(1, device_mesh.world_size // len(outputs))
    actors = {r // stride for r in device_mesh.get_collect_ranks()}
    ordered = sorted(actors, key=lambda i: device_mesh.get_data_rank_from_global_rank(i * stride))
    return [outputs[i] for i in ordered if i < len(outputs)]


def _merge_vocab_shard_rows(outputs: List[Dict[str, Any]], sharded_field: str):
    from twinkle.utils.vocab_parallel import VocabParallelRow

    records = []
    for output in outputs:
        info = output.get('_vocab_parallel_logits') if isinstance(output, dict) else None
        if info is not None and info.get('field') == sharded_field:
            records.append((info, output.get(sharded_field)))
    if not records:
        return None
    tp_size = records[0][0]['tp_size']
    by_data_rank: Dict[int, Dict[int, Any]] = {}
    for info, rows in records:
        if info['tp_size'] != tp_size:
            raise ValueError(f'vocab-parallel collectors disagree on TP size: {info["tp_size"]} vs {tp_size}.')
        by_data_rank.setdefault(info['dp_rank'], {})[info['tp_rank']] = rows
    merged = []
    for data_rank in sorted(by_data_rank):
        ranks = by_data_rank[data_rank]
        expected = set(range(tp_size))
        if set(ranks) != expected:
            raise ValueError(
                f'vocab-parallel data rank {data_rank} has TP shards {sorted(ranks)}, expected {sorted(expected)}.')
        row_lists = [ranks[rank] for rank in range(tp_size)]
        lengths = {len(rows) for rows in row_lists}
        if len(lengths) != 1:
            raise ValueError(f'vocab-parallel TP shards disagree on row count: {sorted(lengths)}.')
        for row_index in range(next(iter(lengths))):
            merged.append(VocabParallelRow([rows[row_index] for rows in row_lists]))
    return merged


def tensor_dict(outputs: List[Dict[str, Any]], device_mesh: DeviceMesh) -> Dict[str, Any]:
    import torch
    if not outputs:
        return {}

    sharded_field = next((output.get('_vocab_parallel_logits', {}).get('field')
                          for output in outputs if isinstance(output, dict) and output.get('_vocab_parallel_logits')),
                         None)
    if sharded_field is not None:
        sharded_rows = _merge_vocab_shard_rows(outputs, sharded_field)
        cleaned = []
        for output in outputs:
            if isinstance(output, dict):
                cleaned.append({
                    key: value
                    for key, value in output.items() if key not in ('_vocab_parallel_logits', sharded_field)
                })
            else:
                cleaned.append(output)
        result = tensor_dict(cleaned, device_mesh)
        result[sharded_field] = sharded_rows
        return result

    if len(outputs) == 1:
        # A single output still carries the per-micro-batch list shape the multi-output path
        # flattens; merge it the same way so consumers see a tensor in every deployment shape.
        single = outputs[0]
        frames = single.get('field_frames') or {}
        return {
            key: (value if frames.get(key) == 'response' else
                  (pad_and_stack_tensors(value)
                   if isinstance(value, list) and value and isinstance(value[0], torch.Tensor) else value))
            for key, value in single.items()
        }

    all_keys = set()
    for d in outputs:
        all_keys.update(d.keys())

    outputs = _data_rank_order(outputs, device_mesh)
    frames = outputs[0].get('field_frames') or {}
    result = {}
    for key in all_keys:
        values = [d[key] for d in outputs if key in d]

        if not values or all([v is None for v in values]):
            continue

        if frames.get(key) == 'response':
            result[key] = [row for value in values for row in value]
            continue

        first_value = values[0]

        if isinstance(first_value, (list, torch.Tensor)):
            # A per-worker value may be a tensor OR a per-micro-batch list of tensors; flatten both
            # into one tensor list before pad_and_stack, preserving data-rank then micro-batch order.
            merged = []
            for v in values:
                if isinstance(v, list):
                    merged.extend(v)
                else:
                    merged.append(v)
            if merged and isinstance(merged[0], torch.Tensor):
                merged = pad_and_stack_tensors(merged)
            result[key] = merged

        elif isinstance(first_value, dict):
            result[key] = tensor_dict(values, device_mesh)

        elif isinstance(first_value, str):
            # Constant metadata (frame declarations, fingerprints): workers must agree, and the
            # merged value is the constant itself -- never a per-worker list of copies.
            if any(v != first_value for v in values):
                raise ValueError(f'output key {key!r} disagrees across workers: {sorted(set(values))}')
            result[key] = first_value

        elif isinstance(first_value, np.ndarray) and first_value.size > 1:
            raise NotImplementedError('Numpy array not supported for now.')

        else:
            # One surviving worker keeps the bare value; several keep the per-worker list.
            # Which quantity a scalar reports and how to fold it is the caller's business.
            result[key] = values[0] if len(values) == 1 else values

    return result


def dp_flatten(outputs: List[List[Any]], device_mesh: DeviceMesh) -> List[Any]:
    """Collect a ``slice_dp`` call whose per-worker result is a list: dedup by data rank, then flatten.

    TP/PP/ulysses peers of one data rank produce identical outputs, so only the representative
    ``get_collect_ranks()`` nominates is kept, flattened in DATA-RANK order (submission order).
    DP/FSDP need no dedup and pass through unchanged.
    """
    if not outputs:
        return []
    if len(outputs) == 1:
        return list(outputs[0])
    selected = _data_rank_order(outputs, device_mesh)
    return [item for sublist in selected for item in sublist]
