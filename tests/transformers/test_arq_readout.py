# Copyright (c) ModelScope Contributors. All rights reserved.
from dataclasses import dataclass

import pytest
import torch
from torch import nn

from twinkle.arq import (
    ARQConfig,
    build_turn_layout,
    readable_lm_head_weight_bias,
    readout_turn_values,
    selected_log_probs,
)
from twinkle.data_format import trainable_runs, turn_token_spans
from twinkle.model.base import TrainableModel
from twinkle.model.transformers.transformers import TransformersModel


def _encoded_actions(input_ids, action_positions):
    in_labels = [-100] * len(input_ids)
    in_mask = [0] * len(input_ids)
    for position in action_positions:
        in_labels[position] = input_ids[position]
        in_mask[position] = 1
    return in_labels[1:] + in_labels[:1], in_mask[1:] + in_mask[:1]


def test_turn_layout_uses_pre_action_v_and_post_action_q_positions():
    input_ids = [10, 11, 2, 3, 12, 13, 4, 14]
    labels, completion_mask = _encoded_actions(input_ids, [2, 3, 6])
    encoded = {
        "input_ids": input_ids,
        "labels": labels,
        "completion_mask": completion_mask,
    }
    layout = build_turn_layout(encoded)
    assert turn_token_spans(encoded) == [(0, 2), (2, 3)]
    assert [position for run in trainable_runs(encoded) for position in run] == [2, 3, 6]
    assert layout.policy_positions == (1, 2, 5)
    assert layout.target_token_ids == (2, 3, 4)
    assert layout.value_positions == (1, 5)
    assert layout.action_positions == (3, 6)


def test_readout_projects_only_two_value_rows_at_each_turn_boundary():
    hidden_size = 1
    input_ids = torch.tensor([[10, 11, 2, 3, 12, 13, 4, 14]])
    labels, completion_mask = _encoded_actions(input_ids[0].tolist(), [2, 3, 6])
    labels = torch.tensor([labels])
    completion_mask = torch.tensor([completion_mask])
    hidden = torch.arange(8, dtype=torch.float32).reshape(1, 8, hidden_size)
    lm_head = nn.Linear(hidden_size, 16, bias=False)
    with torch.no_grad():
        lm_head.weight.zero_()
        lm_head.weight[0, 0] = 1.0
        lm_head.weight[1, 0] = -1.0
    output = readout_turn_values(
        input_ids=input_ids,
        labels=labels,
        completion_mask=completion_mask,
        hidden_states=hidden,
        lm_head=lm_head,
        config=ARQConfig(0, 1, value_temperature=1.0, reward_max=1.0),
    )
    assert output["arq_v_values"][0].detach().tolist() == pytest.approx([0.9640276, 1.0], abs=1e-6)
    assert output["arq_q_values"][0].detach().tolist() == pytest.approx(
        torch.tanh(torch.tensor([6.0, 12.0])).tolist(), abs=1e-6
    )


def test_selected_log_probs_mask_both_value_tokens_and_backpropagate():
    hidden = torch.randn(1, 6, 4, requires_grad=True)
    head = nn.Linear(4, 12, bias=False)
    logps, entropy = selected_log_probs(
        hidden,
        [0, 0],
        [1, 4],
        [2, 5],
        head,
        excluded_token_ids=(0, 1),
        chunk_size=1,
        return_entropy=True,
    )
    assert logps.shape == (2,)
    assert entropy.shape == (2,)
    logps.sum().backward()
    assert hidden.grad is not None and hidden.grad.abs().sum() > 0
    assert head.weight.grad is not None and head.weight.grad.abs().sum() > 0


def test_selected_log_probs_reject_a_reserved_target_token():
    hidden = torch.randn(1, 6, 4)
    head = nn.Linear(4, 12, bias=False)
    with pytest.raises(ValueError, match="reserved value token"):
        selected_log_probs(
            hidden,
            [0],
            [1],
            [0],
            head,
            excluded_token_ids=(0, 1),
        )


def test_readable_head_gathers_sharded_parameters_once():
    weight = torch.randn(7, 3)
    bias = torch.randn(7)

    class Sharded:
        def __init__(self, tensor):
            self.tensor = tensor
            self.calls = 0

        def full_tensor(self):
            self.calls += 1
            return self.tensor

    class Head:
        pass

    head = Head()
    head.weight = Sharded(weight)
    head.bias = Sharded(bias)
    with readable_lm_head_weight_bias(head) as (read_weight, read_bias):
        assert read_weight is weight
        assert read_bias is bias
    assert head.weight.calls == 1
    assert head.bias.calls == 1


def test_selected_log_probs_align_hidden_to_the_head_dtype():
    hidden = torch.randn(1, 6, 4)
    head = nn.Linear(4, 12, bias=False).to(torch.float64)
    logps, _ = selected_log_probs(
        hidden,
        [0],
        [1],
        [2],
        head,
        excluded_token_ids=(0, 1),
    )
    assert logps.dtype == hidden.dtype
    assert torch.isfinite(logps).all()


@dataclass
class _ARQLossProbe:
    positive_token_id: int = 0
    negative_token_id: int = 1
    value_temperature: float = 1.0
    reward_max: float = 1.0
    require_logits: bool = True
    require_logps: bool = False
    require_values: bool = False
    require_arq_values: bool = True


def test_transformers_postprocess_emits_turn_framed_v_q():
    input_ids = torch.tensor([[10, 11, 2, 3, 12]])
    labels, completion_mask = _encoded_actions(input_ids[0].tolist(), [2, 3])
    labels = torch.tensor([labels])
    completion_mask = torch.tensor([completion_mask])
    hidden = torch.randn(1, 5, 4)
    head = nn.Linear(4, 12, bias=False)
    outputs = {"logits": hidden, "lm_head": head}
    TransformersModel._postprocess_forward_outputs(
        None,
        outputs,
        labels=labels,
        task="causal_lm",
        temperature=1.0,
        sampling_masks=None,
        return_logits=False,
        loss_instance=_ARQLossProbe(),
        inputs={
            "input_ids": input_ids,
            "labels": labels,
            "completion_mask": completion_mask,
        },
        output_fields=frozenset({"arq_v_values", "arq_q_values"}),
    )
    assert outputs["arq_v_values"][0].shape == (1,)
    assert outputs["arq_q_values"][0].shape == (1,)


def test_response_projection_keeps_variable_turn_rows_as_lists():
    labels = torch.tensor([[-100, 2, -100], [-100, 3, -100]])
    rows = [
        {"episode_id": "ep", "response_token_ids": [2]},
        {"episode_id": "ep2", "response_token_ids": [3]},
    ]
    projected = TrainableModel.project_response_frame(
        {
            "arq_v_values": [torch.tensor([0.1, 0.2]), torch.tensor([0.3])],
            "arq_q_values": [torch.tensor([0.4, 0.5]), torch.tensor([0.6])],
        },
        labels=labels,
        completion_mask=None,
        rows=rows,
        tokenizer=None,
    )
    assert projected["field_frames"]["arq_v_values"] == "turn"
    assert projected["arq_v_values"][0] == pytest.approx([0.1, 0.2])
    assert projected["arq_v_values"][1] == pytest.approx([0.3])


def test_arq_value_outputs_require_the_turn_framed_public_projection():
    with pytest.raises(ValueError, match='output_frame="response"'):
        TrainableModel.resolve_output_frame_request(
            {
                "output_fields": ("arq_v_values", "arq_q_values"),
                "output_frame": "sequence",
            }
        )
    frame, fields, task = TrainableModel.resolve_output_frame_request(
        {
            "output_fields": ("arq_v_values", "arq_q_values"),
            "output_frame": "response",
        }
    )
    assert frame == "response"
    assert fields == frozenset({"arq_v_values", "arq_q_values"})
    assert task == "causal_lm"
