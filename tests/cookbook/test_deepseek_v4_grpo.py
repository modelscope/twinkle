# Copyright (c) ModelScope Contributors. All rights reserved.
import json
from unittest.mock import Mock, call

import pytest

from cookbook.rl.grpo.deepseek_v4_ascend import _pad_actor_rows, save_rollouts, sync_initial_weights, training_rows
from twinkle.advantage import GRPOAdvantage
from twinkle.data_format.sampling import SampledSequence, SampleResponse
from twinkle.reward import GSM8KAccuracyReward


@pytest.mark.parametrize('colocate', [False, True])
@pytest.mark.parametrize('resumed', [False, True])
def test_initial_weight_sync(colocate, resumed):
    roles = Mock()
    sync_initial_weights(roles.manager, roles.sampler, colocate=colocate, resumed=resumed)
    one_round = ([call.sampler.sleep(level=1)] if colocate else []) + [call.manager.sync_weights(merge_and_sync=False)]
    assert roles.mock_calls == one_round * (2 if resumed else 1)


def test_variable_length_rollouts_preserve_response_frame_through_grpo():
    sequences = []
    for tokens, text, reason in (([7], '#### 2', 'stop'), ([4, 5], '#### 3', 'length')):
        feat = dict(input_ids=[1, 2] + tokens, labels=[-100] + tokens + [-100],
                    completion_mask=[0] + [1] * len(tokens) + [0], ground_truth='2',
                    messages=[{'role': 'assistant', 'content': text}])
        sequences.append(SampledSequence(tokens=tokens, logprobs=[[(t, -3.5)] for t in tokens],
                                         stop_reason=reason, new_input_feature=feat))
    response = SampleResponse(sequences=sequences)
    rows = training_rows([response], 2, 1)
    rewards = GSM8KAccuracyReward()(rows)
    assert rewards == [1, 0]
    for row, value in zip(rows, rewards):
        row['rewards'] = {'orm': {'accuracy': value}}
    rows, _ = GRPOAdvantage(num_generations=2)(rows)
    assert rows[0]['advantages'][0] > 0 > rows[1]['advantages'][0]
    assert _pad_actor_rows(rows) == (3, 4)
    assert rows[0]['attention_mask'] == [1, 1, 1, 0]
    assert [row['truncated'] for row in rows] == [False, True]
    for row in rows:
        assert len(row['labels']) == len(row['input_ids']) == 4
        assert [row['labels'][i] for i in row['response_positions']] == row['response_token_ids']
        assert row['old_logps'] == [-3.5] * len(row['response_token_ids'])
    sequences[0].logprobs = [[(99, -3.5)]]
    with pytest.raises(RuntimeError, match='actor labels disagree'):
        training_rows([response], 2, 1)


def test_save_rollouts_keeps_complete_scored_samples_on_retry(tmp_path):
    messages = [{'role': 'user', 'content': '一加一？'}, {'role': 'assistant', 'content': '计算\n#### 2'}]
    row = dict(episode_id='0-0-0', group_key=0, messages=messages, user_data=[('ground_truth', '2')],
               rewards={'orm': {'accuracy': 1.0}}, stop_reason='stop', response_token_ids=[7], rollout_logps=[-0.2])
    truncated = dict(row, episode_id='0-0-1', stop_reason='length', response_token_ids=[3, 4],
                     messages=[messages[0], {'role': 'assistant', 'content': '还没算完'}],
                     rewards={'orm': {'accuracy': 0.0}}, rollout_logps=[-0.1, -0.3])
    path = save_rollouts(tmp_path, 1, 3, [row, truncated])
    assert path == tmp_path / 'rollouts' / 'step-1.jsonl'
    first, second = map(json.loads, path.read_text(encoding='utf-8').splitlines())
    assert first == dict(step=1, policy_version=3, episode_id='0-0-0', group_key=0, messages=messages,
                         ground_truth=2, reward=1.0, stop_reason='stop', response_token_ids=[7], rollout_logps=[-0.2])
    assert second['stop_reason'] == 'length' and second['reward'] == 0.0
    original = path.read_bytes()
    with pytest.raises(KeyError):
        save_rollouts(tmp_path, 1, 3, [truncated, {}])
    assert path.read_bytes() == original
    save_rollouts(tmp_path, 1, 3, [truncated])
    assert list(map(json.loads, path.read_text(encoding='utf-8').splitlines())) == [second]
