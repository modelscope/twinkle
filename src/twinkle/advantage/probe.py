# Copyright (c) ModelScope Contributors. All rights reserved.
"""Env-gated probe files for the advantage step: diagnostic JSON lines a user opts into when debugging a run.

The bad-score contract is per row -- an unscored member must land at exactly zero advantage while the
group statistics stay computed over the scored members only -- and the run's printed ``adv=`` /
``zero_adv=`` are batch aggregates that a polluted group mean can still reproduce. Pairing each row's
landed target against its own score row is what distinguishes those two cases.
"""
import json
import os
from typing import TYPE_CHECKING, Any, Dict, List

import torch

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

    A per-token list would spend the file on one row, and the sum alone cannot prove a row is all
    zeros (equal positive and negative entries cancel), which is exactly what the unscored-row
    contract asserts.
    """
    if isinstance(value, torch.Tensor):
        return {'len': value.numel(), 'sum': float(value.sum()),
                'absmax': float(value.abs().max()) if value.numel() else 0.0}
    if isinstance(value, (list, tuple)):
        return {'len': len(value), 'sum': float(sum(value)),
                'absmax': max((abs(element) for element in value), default=0.0)}
    return value


def record_probe(estimator: 'Advantage', global_step: int, trajs: List['Trajectory'],
                 scores: List[Dict[str, Any]], new_trajs: List['Trajectory']) -> None:
    """Append one line per trajectory: the score row and estimator inputs it was estimated from, and the targets it got.

    A no-op unless ``TWINKLE_ADVANTAGE_PROBE`` names a directory. Only the columns the estimator
    ADDED are recorded, so the probe reports the training targets rather than echoing the whole
    trajectory; the estimator's own inputs come from its ``_probe_inputs`` hook.
    """
    root = os.environ.get(ENV_VAR)
    if not root:
        return
    from twinkle.data_format import ground_truth

    os.makedirs(root, exist_ok=True)
    token_root = os.environ.get(TOKEN_ENV_VAR)
    if token_root:
        os.makedirs(token_root, exist_ok=True)
    with open(os.path.join(root, f'advantage.{os.getpid()}.jsonl'), 'a', encoding='utf-8') as handle:
        for index, (before, after) in enumerate(zip(trajs, new_trajs)):
            rewards = scores[index].get('rewards') or {}
            src_idx = ground_truth(before, 'src_idx')
            if src_idx is None:
                src_idx = before.get('src_idx')
            handle.write(json.dumps({
                'global_step': global_step,
                'row': index,
                'episode_id': before.get('episode_id'),
                'src_idx': src_idx,
                'orm': rewards.get('orm') or {},
                **estimator._probe_inputs(before, scores[index]),
                # Only what the estimator wrote: a column the row already carried is not a target.
                'targets': {field: _summarize(value) for field, value in after.items() if field not in before},
            }, default=str) + '\n')
            if token_root:
                tokens = {key: list(after[key]) for key in _TOKEN_TARGETS if isinstance(after.get(key), (list, tuple))}
                if tokens:
                    with open(os.path.join(token_root, f'tokens.{os.getpid()}.jsonl'), 'a', encoding='utf-8') as th:
                        th.write(json.dumps({
                            'global_step': global_step, 'row': index,
                            'episode_id': before.get('episode_id'),
                            'orm': rewards.get('orm') or {},
                            'response_length': len(before.get('response_token_ids') or []),
                            'tokens': tokens,
                        }, default=str) + '\n')
