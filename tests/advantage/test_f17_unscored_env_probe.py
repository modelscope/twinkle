# Copyright (c) ModelScope Contributors. All rights reserved.
"""F17 rows P01 (unscored rows land at exactly zero), 10-F-3 (env weight warn), 05-D-2 (probe columns).

Kills: P01 -- a NaN reward row used to poison the group statistics / train as a wrong answer.
Reverse: fold NaN as 0 into the group mean and the exactly-zero / hand-computed assertions go red.
Kills: 10-F-3 -- setting env_reward_weight with no env/check row used to raise at runtime.
Reverse: restore the raise and the warning assertion goes red.
Kills: 05-D-2 -- the probe used to write response_length / baseline_raw for EVERY estimator.
Reverse: restore the unconditional columns and the per-estimator column-set assertions go red.
"""
import json
import logging
import math

import pytest

from twinkle.advantage import ESTIMATORS, compute_advantages
from twinkle.advantage.grpo import GRPOAdvantage
from twinkle.advantage.opo import OPOAdvantage
from twinkle.advantage.probe import record_probe
from twinkle.advantage.remax import ReMaxAdvantage

SCALES = ('group', 'batch', 'none')


@pytest.mark.parametrize('estimator', sorted(ESTIMATORS))
@pytest.mark.parametrize('scale', SCALES)
def test_an_unscored_row_lands_at_exactly_zero_advantage(estimator, scale):
    rewards = [float('nan'), 1.0, 0.0, 2.0]
    advantages = compute_advantages(
        rewards, num_generations=4, advantage_estimator=estimator, scale_rewards=scale,
        reward_baselines=[0.5, 0.5, 0.5, 0.5], response_lengths=[1, 1, 1, 1])
    assert advantages[0] == 0.0, f'{estimator}/{scale}: unscored row got {advantages[0]}'
    assert all(math.isfinite(value) for value in advantages)


def test_grpo_none_scores_only_the_scored_members():
    # hand oracle: scored members [1, 0, 2] mean 1 -> [0, -1, +1]; the NaN row stays 0
    advantages = compute_advantages([float('nan'), 1.0, 0.0, 2.0], num_generations=4,
                                    advantage_estimator='grpo', scale_rewards='none')
    assert advantages == [0.0, 0.0, -1.0, 1.0]


@pytest.fixture
def twinkle_caplog(caplog):
    # twinkle's logger does not propagate to root; observe it directly.
    logger = logging.getLogger('twinkle')
    logger.addHandler(caplog.handler)
    caplog.set_level(logging.WARNING, logger='twinkle')
    try:
        yield caplog
    finally:
        logger.removeHandler(caplog.handler)


def test_env_weight_without_env_rows_warns_instead_of_raising(twinkle_caplog):
    estimator = GRPOAdvantage(env_reward_weight=0.5)
    trajs = [{'episode_id': 'e0', 'rewards': {'orm': {'a': 1.0}}}]
    keys, rows = estimator._env_family_rows(trajs)
    assert keys == [] and rows == [[]]
    assert any('went unread' in record.message for record in twinkle_caplog.records)


def test_env_weight_with_env_rows_stays_silent(twinkle_caplog):
    estimator = GRPOAdvantage(env_reward_weight=0.5)
    trajs = [{'episode_id': 'e0', 'rewards': {'env': 0.7}},
             {'episode_id': 'e1', 'rewards': {}}]
    keys, rows = estimator._env_family_rows(trajs)
    assert keys == ['env']
    assert rows == [[0.7], [None]]  # a missing entry stays None, not a shorter row
    assert not [r for r in twinkle_caplog.records if 'went unread' in r.message]


def _probe_row(estimator, tmp_path, monkeypatch, *, use_prm=False):
    monkeypatch.setenv('TWINKLE_ADVANTAGE_PROBE', str(tmp_path))
    monkeypatch.delenv('TWINKLE_ADVANTAGE_TOKEN_PROBE', raising=False)
    before = {'episode_id': 'e0', 'group_attempt': 2, 'group_key': 'g0', 'turns': 1,
              'response_token_ids': [5, 6, 7], 'input_ids': [5, 6, 7], 'labels': [5, 6, 7]}
    score = {'rewards': {'orm': {'a': 1.0}, 'baseline': {'greedy': 0.25}},
             'prm_segments': {'end_turns': [1], 'scores': {'p': [0.5]}}}
    after = {**before, 'advantages': [0.5]}
    record_probe(estimator, 3, [before], [score], [after])
    files = list(tmp_path.glob('advantage.*.jsonl'))
    assert len(files) == 1
    return json.loads(files[0].read_text().splitlines()[0])


def test_base_probe_records_only_the_shared_inputs(tmp_path, monkeypatch):
    row = _probe_row(GRPOAdvantage(), tmp_path, monkeypatch)
    assert row['group_attempt'] == 2 and row['group_key'] == 'g0' and row['turns'] == 1
    assert 'response_length' not in row
    assert 'baseline_raw' not in row
    assert 'prm_segments' not in row and 'turn_spans' not in row
    assert row['targets'] == {'advantages': {'len': 1, 'sum': 0.5, 'absmax': 0.5}}


def test_opo_probe_adds_the_response_length(tmp_path, monkeypatch):
    row = _probe_row(OPOAdvantage(), tmp_path, monkeypatch)
    assert row['response_length'] == 3
    assert 'baseline_raw' not in row


def test_remax_probe_adds_the_raw_baseline(tmp_path, monkeypatch):
    row = _probe_row(ReMaxAdvantage(), tmp_path, monkeypatch)
    assert row['baseline_raw'] == {'greedy': 0.25}
    assert 'response_length' not in row


def test_prm_estimator_probe_adds_segments_and_spans(tmp_path, monkeypatch):
    row = _probe_row(GRPOAdvantage(use_prm=True), tmp_path, monkeypatch)
    assert row['prm_segments'] == {'end_turns': [1], 'scores': {'p': [0.5]}}
    assert 'turn_spans' in row
