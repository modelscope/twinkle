from cookbook.rl.arq_ppo.mbpp_train import _prepare_grpo_rows


def test_grpo_scores_complete_group_before_filtering():
    rows = [
        {
            "response_token_ids": [index + 1],
            "rollout_logps": [[0.0]],
            "rewards": {"env": 1.0 if index < 3 else 0.0},
        }
        for index in range(4)
    ]

    class FakeAdvantage:
        def __call__(self, scored_rows):
            assert len(scored_rows) == 4
            assert [row["rewards"]["env"] for row in scored_rows] == [1.0, 1.0, 1.0, 0.0]
            return scored_rows, {"zero_advantage_rows": 0.0}

    trainable, summary = _prepare_grpo_rows(rows, FakeAdvantage())
    assert len(trainable) == 4
    assert summary["zero_advantage_rows"] == 0.0
