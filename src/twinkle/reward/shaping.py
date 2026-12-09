# Copyright (c) ModelScope Contributors. All rights reserved.
from typing import Any, List, Literal, Optional, Sequence, Union


class RewardShape:
    """``r' = r - baseline - beta * KL``, per row (``'outcome'``) or per response token (``'token'``).

    ``rewards``: one scalar per row; ``baseline``: scalar or per-row; ``kl``: a KLEstimator lane
    (one value per row for 'outcome', per-token rows for 'token'). 'token' returns ``-beta * kl_t``
    per response token with ``r - baseline`` on the row's last token (terminal-reward form for GAE).
    An absent ``kl`` / ``baseline`` is an absent term.
    """

    def __call__(self,
                 rewards: Sequence[float],
                 kl: Optional[Sequence[Any]] = None,
                 baseline: Union[None, float, Sequence[float]] = None,
                 *,
                 beta: float = 0.0,
                 profile: Literal['outcome', 'token'] = 'outcome') -> List[Any]:
        if profile not in ('outcome', 'token'):
            raise ValueError(f"reward_shape profile {profile!r} not in ('outcome', 'token').")
        shaped = [float(reward) for reward in rewards]
        if baseline is not None:
            baselines = ([float(baseline)]
                         * len(shaped) if isinstance(baseline, (int, float)) else [float(value) for value in baseline])
            if len(baselines) != len(shaped):
                raise ValueError(f'{len(baselines)} baselines for {len(shaped)} rewards.')
            shaped = [reward - value for reward, value in zip(shaped, baselines)]
        if kl is not None and len(kl) != len(shaped):
            raise ValueError(f'{len(kl)} kl rows for {len(shaped)} rewards.')
        if profile == 'outcome':
            if kl is None:
                return shaped
            return [reward - beta * float(value) for reward, value in zip(shaped, kl)]
        if kl is None:
            raise ValueError("profile='token' needs the per-token kl lane: its rows give each row's response tokens.")
        rows = []
        for index, (reward, kl_row) in enumerate(zip(shaped, kl)):
            row = [-beta * float(value) for value in kl_row]
            if not row:
                raise ValueError(f'row {index} has no response token to carry its reward.')
            row[-1] += reward
            rows.append(row)
        return rows
