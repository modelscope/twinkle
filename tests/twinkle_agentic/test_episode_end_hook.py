# Copyright (c) ModelScope Contributors. All rights reserved.
"""The on_episode_end contract of MultiTurnRollout._finish: a {'scores': [...], 'evidence': {...}}
return folds its weighted score vector into rewards.env (plus the env.close score); any other
return is evidence only; a raising or malformed hook drops the WHOLE env reward (None, not 0)
with a warning. Oracle values are hand-computed sums."""
from __future__ import annotations

import pytest

import twinkle_agentic.rollout.multi_turn as multi_turn
from twinkle.data_format.sampling import SamplingParams
from twinkle_agentic.rollout.multi_turn import MultiTurnRollout, _Episode


class _Ledger:
    """The merge seam only: _finish reads turns and asks for the merged trajectory."""

    turns = 1

    def merge(self, traj, **fields):
        return {**traj, **fields}


class _Env:
    def __init__(self, close_score=None, order=None):
        self.close_score = close_score
        self.order = order if order is not None else []
        self.closed = []

    def close(self, episode_id):
        self.closed.append(episode_id)
        self.order.append('close')
        return self.close_score


def _finish(hook=None, weights=None, env=None, closed_rows=None, warnings=None):
    rollout = MultiTurnRollout(response_callback=lambda *a: None, template=None,
                               sampling_params=SamplingParams(), env=env,
                               on_episode_end=hook, episode_end_weights=weights)
    ep = _Episode('ep-1', {'messages': []}, SamplingParams())
    ep.ledger = _Ledger()
    ep.env_open = env is not None
    ep.closed_rows = list(closed_rows or [])
    if warnings is not None:
        original = multi_turn.logger.warning
        multi_turn.logger.warning = lambda msg, *a, **kw: warnings.append(str(msg))
        try:
            return rollout._finish(ep)
        finally:
            multi_turn.logger.warning = original
    return rollout._finish(ep)


def test_equal_weight_vector_folds_into_env_reward():
    """scores [0.5, 0.25] + env.close 0.1 = 0.85; the evidence lands on the row and in extra."""
    env = _Env(close_score=0.1)
    rows, status = _finish(hook=lambda t, e, i: {'scores': [0.5, 0.25], 'evidence': {'page_scored': True}}, env=env)
    traj = rows[-1]
    assert traj['rewards']['env'] == pytest.approx(0.85)
    assert traj['episode_end'] == {'page_scored': True}
    assert status.extra['page_scored'] is True
    assert status.env_reward == pytest.approx(0.85)
    assert env.closed == ['ep-1']


def test_weights_weigh_the_vector_slots():
    """weights [1.0, 0.5] over [0.5, 0.25] = 0.625, plus close 0.1 = 0.725 (an ignored weight
    would give 0.85; a misaligned zip would give 0.6)."""
    rows, _ = _finish(hook=lambda t, e, i: {'scores': [0.5, 0.25], 'evidence': {}},
                      weights=[1.0, 0.5], env=_Env(close_score=0.1))
    assert rows[-1]['rewards']['env'] == pytest.approx(0.725)


def test_tuple_scores_and_int_scores_are_numbers():
    rows, _ = _finish(hook=lambda t, e, i: {'scores': (1, 0.5)})
    assert rows[-1]['rewards']['env'] == pytest.approx(1.5)


def test_hook_score_without_env_session():
    """No env at all: the hook vector alone is the env reward (None + score must not crash)."""
    rows, _ = _finish(hook=lambda t, e, i: {'scores': [0.5]})
    assert rows[-1]['rewards']['env'] == pytest.approx(0.5)


def test_hook_score_with_unscored_env_close():
    """env.close returning None (local/agentenv do not score) still carries the hook score."""
    rows, _ = _finish(hook=lambda t, e, i: {'scores': [0.5]}, env=_Env(close_score=None))
    assert rows[-1]['rewards']['env'] == pytest.approx(0.5)


def test_env_close_score_without_hook_is_unchanged():
    rows, _ = _finish(env=_Env(close_score=0.4))
    assert rows[-1]['rewards']['env'] == pytest.approx(0.4)
    assert 'episode_end' not in rows[-1]


def test_evidence_only_dict_scores_nothing():
    """A dict without 'scores' (the cookbook env.episode_outcome shape) is evidence, not a vector."""
    rows, status = _finish(hook=lambda t, e, i: {'outcome': 'win'}, env=_Env(close_score=0.2))
    traj = rows[-1]
    assert traj['episode_end'] == {'outcome': 'win'}
    assert traj['rewards']['env'] == pytest.approx(0.2)  # the env's own score survives
    assert status.extra['outcome'] == 'win'


def test_non_dict_return_is_evidence_under_its_own_key():
    rows, status = _finish(hook=lambda t, e, i: 'done')
    assert rows[-1]['episode_end'] == 'done'
    assert status.extra['episode_end'] == 'done'
    assert 'env' not in rows[-1]['rewards']


def test_none_return_writes_nothing():
    rows, status = _finish(hook=lambda t, e, i: None)
    assert 'episode_end' not in rows[-1]
    assert 'env' not in rows[-1]['rewards']
    assert 'episode_end' not in status.extra


def test_raising_hook_drops_the_whole_env_reward_with_a_warning():
    """The hook fails AFTER env.close would score 0.9: the episode gets NO env reward (not 0.9,
    not 0), the session is still closed, and the warning names the dropped reward."""
    warnings = []

    def boom(traj, env, episode_id):
        raise RuntimeError('sandbox died')

    env = _Env(close_score=0.9)
    rows, status = _finish(hook=boom, env=env, warnings=warnings)
    assert 'env' not in rows[-1]['rewards']
    assert env.closed == ['ep-1']  # no session leak
    assert status.env_reward == 0.0  # the status scalar default; the row carries no reward
    assert any('episode_end scoring failed' in w and 'sandbox died' in w for w in warnings)


@pytest.mark.parametrize(
    'result, weights',
    [
        ({'scores': '0.5'}, None),  # not a list
        ({'scores': []}, None),  # empty vector
        ({'scores': [True]}, None),  # a bool is not a score
        ({'scores': ['0.5']}, None),  # a numeric string is not a number
        ({'scores': [0.5]}, [1.0, 1.0]),  # weights longer than the vector
        ({'scores': [0.5, 0.25]}, [1.0]),  # weights shorter than the vector
    ])
def test_malformed_vector_drops_the_env_reward(result, weights):
    warnings = []
    rows, _ = _finish(hook=lambda t, e, i: result, weights=weights, env=_Env(close_score=0.9), warnings=warnings)
    assert 'env' not in rows[-1]['rewards']
    assert any('episode_end scoring failed' in w for w in warnings)


def test_hook_runs_before_the_session_closes():
    """The workspace dies with the session: the hook must see it alive."""
    order = []
    env = _Env(close_score=0.0, order=order)

    def hook(traj, e, episode_id):
        order.append('hook')
        return {'scores': [1.0]}

    _finish(hook=hook, env=env)
    assert order == ['hook', 'close']


def test_closed_segment_rows_share_the_episode_reward():
    """Under segment_policy='collect' every frozen row carries the same env reward; a failed
    hook leaves none of them with an env key."""
    frozen = {'messages': [], 'rewards': {'orm': 0.3}}
    rows, _ = _finish(hook=lambda t, e, i: {'scores': [0.5]}, env=_Env(close_score=0.1), closed_rows=[frozen])
    assert rows[0]['rewards'] == {'orm': 0.3, 'env': pytest.approx(0.6)}
    assert rows[-1]['rewards']['env'] == pytest.approx(0.6)

    def boom(traj, env, episode_id):
        raise RuntimeError('no score')

    rows, _ = _finish(hook=boom, env=_Env(close_score=0.9), closed_rows=[{'messages': []}])
    assert all('env' not in row['rewards'] for row in rows)