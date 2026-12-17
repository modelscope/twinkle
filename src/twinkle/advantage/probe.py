# Copyright (c) ModelScope Contributors. All rights reserved.
import os
import torch
from typing import TYPE_CHECKING, Any, Dict, List

from twinkle.utils.probe import ProbeFile

if TYPE_CHECKING:
    from twinkle.data_format import Trajectory
    from .base import Advantage

#: The summary probe: one line per row in ``<root>/advantage.<pid>.jsonl``.
ENV_VAR = 'TWINKLE_ADVANTAGE_PROBE'
#: A second directory that ALSO records the raw per-token targets in ``<root>/tokens.<pid>.jsonl``.
TOKEN_ENV_VAR = 'TWINKLE_ADVANTAGE_TOKEN_PROBE'
#: The token-level targets the raw probe records; a token-level estimator's oracle (rebuilding the
#: GAE recursion) needs every element, which the summaries deliberately do not carry.
_TOKEN_TARGETS = ('advantages', 'returns', 'old_values')


def _summarize(value: Any) -> Any:
    """A token-level target as ``len`` / ``sum`` / ``absmax``; anything else as it is.

    ``absmax`` is needed because cancelling entries can make a non-zero row sum to 0.
    """
    if isinstance(value, torch.Tensor):
        return {
            'len': value.numel(),
            'sum': float(value.sum()),
            'absmax': float(value.abs().max()) if value.numel() else 0.0
        }
    if isinstance(value, (list, tuple)):
        return {
            'len': len(value),
            'sum': float(sum(value)),
            'absmax': max((abs(element) for element in value), default=0.0)
        }
    return value


def record_probe(estimator: 'Advantage', global_step: int, trajs: List['Trajectory'], scores: List[Dict[str, Any]],
                 new_trajs: List['Trajectory']) -> None:
    """Append one line per trajectory: its score row, estimator inputs, and the targets it got.

    A no-op unless ``TWINKLE_ADVANTAGE_PROBE`` names a directory. Only columns the estimator ADDED
    are recorded; inputs come from its ``_probe_inputs`` hook.
    """
    suffix = f'{os.getpid()}.jsonl'
    with ProbeFile(ENV_VAR, f'advantage.{suffix}') as summary:
        if not summary.opened:
            return
        from twinkle.data_format import ground_truth

        # The token file is a second view of the same rows, so it opens only under a writable summary.
        with ProbeFile(TOKEN_ENV_VAR, f'tokens.{suffix}') as tokens:
            for index, (before, after) in enumerate(zip(trajs, new_trajs)):
                rewards = scores[index].get('rewards') or {}
                src_idx = ground_truth(before, 'src_idx')
                if src_idx is None:
                    src_idx = before.get('src_idx')
                summary.write({
                    'global_step': global_step,
                    'row': index,
                    'episode_id': before.get('episode_id'),
                    'src_idx': src_idx,
                    'orm': rewards.get('orm') or {},
                    **estimator._probe_inputs(before, scores[index]),
                    # Only what the estimator wrote: a column the row already carried is not a target.
                    'targets': {
                        field: _summarize(value)
                        for field, value in after.items() if field not in before
                    },
                })
                raw = {key: list(after[key]) for key in _TOKEN_TARGETS if isinstance(after.get(key), (list, tuple))}
                if raw:
                    tokens.write({
                        'global_step': global_step,
                        'row': index,
                        'episode_id': before.get('episode_id'),
                        'orm': rewards.get('orm') or {},
                        'response_length': len(before.get('response_token_ids') or []),
                        'tokens': raw,
                    })
