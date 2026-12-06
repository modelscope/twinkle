# Copyright (c) ModelScope Contributors. All rights reserved.
from twinkle.data_format import SampledSequence, turn_token_spans
from twinkle_agentic.rollout.ledger import TurnLedger


class _Template:
    max_length = 128
    tokenizer = None
    truncation_strategy = "delete"


def _shift(values, fill):
    shifted = list(values)[1:] + [fill]
    return shifted


def test_turn_ledger_tracks_one_reward_and_done_per_assistant_generation():
    opening = {
        "messages": [{"role": "user", "content": "start"}],
        "input_ids": [10, 11],
        "labels": [-100, -100],
        "completion_mask": [0, 0],
        "engine_input_ids": [10, 11],
    }
    in_labels = [-100, -100, 2, 3]
    in_mask = [0, 0, 1, 1]
    sampled = {
        "messages": opening["messages"] + [{"role": "assistant", "content": "act"}],
        "input_ids": [10, 11, 2, 3],
        "labels": _shift(in_labels, -100),
        "completion_mask": _shift(in_mask, 0),
        "engine_input_ids": [10, 11, 2, 3],
    }
    sequence = SampledSequence(
        stop_reason="stop",
        tokens=[2, 3],
        logprobs=[[(2, -0.1)], [(3, -0.2)]],
        new_input_feature=sampled,
    )

    ledger = TurnLedger(_Template(), label="arq-test")
    ledger.open(opening)
    ledger.record(sequence)
    ledger.record_turn_outcome(reward=1.5, done=False)
    ledger.mark_terminal(done=True)
    row = ledger.merge(opening)

    assert len(turn_token_spans(row)) == 1
    assert row["arq_turn_rewards"] == [1.5]
    assert row["arq_turn_dones"] == [True]


def test_recording_a_turn_outcome_before_generation_fails():
    ledger = TurnLedger(_Template(), label="arq-test")
    try:
        ledger.record_turn_outcome(reward=1.0)
    except RuntimeError as error:
        assert "before any generation" in str(error)
    else:
        raise AssertionError("expected record_turn_outcome to reject an empty ledger")


def test_continuation_extends_tokens_without_adding_a_turn_outcome():
    opening = {
        "messages": [{"role": "user", "content": "start"}],
        "input_ids": [10, 11],
        "labels": [-100, -100],
        "completion_mask": [0, 0],
        "engine_input_ids": [10, 11],
    }
    first = SampledSequence(
        stop_reason="length",
        tokens=[2, 3],
        logprobs=[[(2, -0.1)], [(3, -0.2)]],
        new_input_feature={
            "messages": opening["messages"] + [{"role": "assistant", "content": "a"}],
            "input_ids": [10, 11, 2, 3],
            "labels": [-100, 2, 3, -100],
            "completion_mask": [0, 1, 1, 0],
            "engine_input_ids": [10, 11, 2, 3],
        },
    )
    continuation = SampledSequence(
        stop_reason="stop",
        tokens=[4],
        logprobs=[[(4, -0.3)]],
        new_input_feature={
            "messages": opening["messages"]
            + [
                {"role": "assistant", "content": "a"},
                {"role": "assistant", "content": "b"},
            ],
            "input_ids": [10, 11, 2, 3, 4],
            "labels": [-100, 2, 3, 4, -100],
            "completion_mask": [0, 1, 1, 1, 0],
            "engine_input_ids": [10, 11, 2, 3, 4],
        },
    )

    ledger = TurnLedger(_Template(), label="arq-continuation")
    ledger.open(opening)
    ledger.record(first)
    ledger.record_turn_outcome(reward=1.5, done=False)
    ledger.record_continuation(continuation)
    row = ledger.merge(opening)

    assert row["response_token_ids"] == [2, 3, 4]
    assert len(turn_token_spans(row)) == 1
    assert row["arq_turn_rewards"] == [1.5]
    assert row["arq_turn_dones"] == [False]
    assert row["messages"][-1]["content"] == "ab"
