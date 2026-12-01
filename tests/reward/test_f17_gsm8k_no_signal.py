# Copyright (c) ModelScope Contributors. All rights reserved.
"""F17 row R-9: a math_verify scoring that reaches no verdict is NaN (no signal), never 0.

Kills: R-9 -- the hard timeout used to score the row 0, training a timed-out sample as a wrong
answer. Reverse: return False on timeout and the NaN / unscored_rows assertions go red.
Oracle: the no-signal contract (NaN + unscored count); verdicts checked against hand-known answers.
"""
import math

from twinkle.reward.gsm8k import MathVerifyAccuracyReward, _HardTimeoutMathScorer


def _traj(content, gt):
    return {'messages': [{'role': 'assistant', 'content': content}],
            'user_data': [('ground_truth', gt)]}


def test_hard_timeout_leaves_the_row_unscored():
    # timeout=0: poll(0) cannot wait for the freshly spawned child, so every call takes the
    # timeout path deterministically -- the real subprocess machinery runs, nothing is mocked.
    scorer = _HardTimeoutMathScorer(0.0, 6, True, 600)
    try:
        assert scorer.score('\\boxed{4}', '4') is None
    finally:
        scorer._kill_worker()


def test_timeout_rows_are_nan_and_counted_not_averaged():
    reward = MathVerifyAccuracyReward(timeout=0.0)
    try:
        rewards = reward([_traj('\\boxed{4}', '4')])
        assert len(rewards) == 1 and math.isnan(rewards[0])
        payload = reward.metric_payload([], rewards=[float('nan'), 1.0, 0.0])
        assert payload['accuracy_reward'] == 0.5
        assert payload['unscored_rows'] == 1
    finally:
        reward._scorer._kill_worker()


def test_real_verdicts_still_score_one_and_zero():
    reward = MathVerifyAccuracyReward(timeout=30.0)
    try:
        rewards = reward([_traj('\\boxed{4}', '4'), _traj('\\boxed{5}', '4')])
        assert rewards == [1.0, 0.0]
        payload = reward.metric_payload([], rewards=rewards)
        assert payload['accuracy_reward'] == 0.5
        assert 'unscored_rows' not in payload
    finally:
        reward._scorer._kill_worker()
