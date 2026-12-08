# Copyright (c) ModelScope Contributors. All rights reserved.
import pytest
import torch
from torch import nn

from twinkle.arq import ARQConfig, readout_turn_values
from twinkle.loss.arq_ppo import ARQPPOLoss


def _encoded_actions(input_ids, action_positions):
    in_labels = [-100] * len(input_ids)
    in_mask = [0] * len(input_ids)
    for position in action_positions:
        in_labels[position] = input_ids[position]
        in_mask[position] = 1
    return in_labels[1:] + in_labels[:1], in_mask[1:] + in_mask[:1]


def _batch():
    input_ids = torch.tensor([[10, 11, 2, 3, 12, 13, 4, 14]])
    labels, completion_mask = _encoded_actions(input_ids[0].tolist(), [2, 3, 6])
    return input_ids, torch.tensor([labels]), torch.tensor([completion_mask])


def _outputs(input_ids, labels, completion_mask, *, requires_grad=True):
    hidden = torch.randn(input_ids.shape[0], input_ids.shape[1], 4, requires_grad=requires_grad)
    head = nn.Linear(4, 16, bias=False)
    readout = readout_turn_values(
        input_ids=input_ids,
        labels=labels,
        completion_mask=completion_mask,
        hidden_states=hidden,
        lm_head=head,
        config=ARQConfig(0, 1, value_temperature=1.0, reward_max=2.0),
    )
    return (
        hidden,
        head,
        {
            "logits": hidden,
            "lm_head": head,
            "arq_v_values": readout["arq_v_values"],
            "arq_q_values": readout["arq_q_values"],
        },
    )


def _kwargs():
    return {
        "old_logps": [[0.0, 0.0, 0.0]],
        "advantages": [[0.4, -0.3, 0.8]],
        "arq_old_v_values": [[0.05, -0.1]],
        "arq_old_q_values": [[0.2, 0.1]],
        "arq_v_targets": [[0.5, -0.2]],
        "arq_q_targets": [[0.1, 0.7]],
    }


def test_arq_loss_jointly_updates_policy_v_and_q():
    input_ids, labels, completion_mask = _batch()
    hidden, head, outputs = _outputs(input_ids, labels, completion_mask)
    loss_fn = ARQPPOLoss(
        0,
        1,
        epsilon=0.2,
        cliprange_value=0.2,
        reward_max=2.0,
    )
    result = loss_fn(
        {"input_ids": input_ids, "labels": labels, "completion_mask": completion_mask},
        outputs,
        **_kwargs(),
    )
    assert torch.isfinite(result["loss"])
    result["loss"].backward()
    assert hidden.grad is not None and torch.isfinite(hidden.grad).all()
    assert hidden.grad.abs().sum() > 0
    assert head.weight.grad is not None and torch.isfinite(head.weight.grad).all()
    assert head.weight.grad.abs().sum() > 0
    assert set(result["channel_loss"]) == {"policy", "v", "q"}
    assert all(stats.shape == (2,) for stats in result["channel_loss"].values())


def test_arq_policy_only_mode_is_valid_and_differentiable():
    input_ids, labels, completion_mask = _batch()
    hidden, head, outputs = _outputs(input_ids, labels, completion_mask)
    loss_fn = ARQPPOLoss(0, 1, vf_coef=0.0, q_loss_coef=0.0)
    result = loss_fn(
        {"input_ids": input_ids, "labels": labels, "completion_mask": completion_mask},
        outputs,
        **_kwargs(),
    )
    result["loss"].backward()
    assert hidden.grad is not None and hidden.grad.abs().sum() > 0
    assert head.weight.grad is not None and head.weight.grad.abs().sum() > 0


def test_arq_joint_loss_rejects_missing_policy_advantages():
    input_ids, labels, completion_mask = _batch()
    hidden, head, outputs = _outputs(input_ids, labels, completion_mask)
    loss_fn = ARQPPOLoss(0, 1, vf_coef=1.0, q_loss_coef=1.0)
    # Policy advantages are still required because ARQ-PPO is a joint objective.
    with pytest.raises(ValueError, match="advantages"):
        loss_fn(
            {"input_ids": input_ids, "labels": labels, "completion_mask": completion_mask},
            outputs,
            old_logps=[[0.0, 0.0, 0.0]],
            arq_old_v_values=[[0.0, 0.0]],
            arq_old_q_values=[[0.0, 0.0]],
            arq_v_targets=[[0.5, -0.2]],
            arq_q_targets=[[0.1, 0.7]],
        )


def test_arq_reference_kl_is_finite_and_differentiable():
    input_ids, labels, completion_mask = _batch()
    hidden, head, outputs = _outputs(input_ids, labels, completion_mask)
    loss_fn = ARQPPOLoss(0, 1, beta=0.1, reward_max=2.0)
    result = loss_fn(
        {"input_ids": input_ids, "labels": labels, "completion_mask": completion_mask},
        outputs,
        **{**_kwargs(), "ref_logps": [[-0.5, -0.2, -0.1]]},
    )
    assert torch.isfinite(result["loss"])
    result["loss"].backward()
    assert hidden.grad is not None and hidden.grad.abs().sum() > 0
    assert head.weight.grad is not None and head.weight.grad.abs().sum() > 0


def test_arq_micro_batch_scaling_matches_the_full_batch_objective():
    input_ids = torch.tensor(
        [
            [10, 11, 2, 3, 12, 13],
            [20, 21, 4, 22, 5, 23],
        ]
    )
    labels = []
    completion_mask = []
    for row, positions in zip(input_ids.tolist(), ([2, 3], [2, 4]), strict=True):
        row_labels, row_mask = _encoded_actions(row, positions)
        labels.append(row_labels)
        completion_mask.append(row_mask)
    labels = torch.tensor(labels)
    completion_mask = torch.tensor(completion_mask)

    hidden, head, outputs = _outputs(input_ids, labels, completion_mask)
    kwargs = {
        "old_logps": [[0.0, 0.0], [0.0, 0.0]],
        "advantages": [[0.4, -0.3], [-0.2, 0.6]],
        "arq_old_v_values": [[0.05], [0.2, -0.1]],
        "arq_old_q_values": [[0.2], [-0.1, 0.1]],
        "arq_v_targets": [[0.5], [0.3, -0.2]],
        "arq_q_targets": [[0.1], [0.4, 0.7]],
    }
    loss_fn = ARQPPOLoss(0, 1, reward_max=2.0)
    inputs = {"input_ids": input_ids, "labels": labels, "completion_mask": completion_mask}
    full = loss_fn(inputs, outputs, **kwargs)["loss"]

    total = full.new_zeros(())
    for index in (0, 1):
        micro_input = {
            "input_ids": input_ids[index : index + 1],
            "labels": labels[index : index + 1],
            "completion_mask": completion_mask[index : index + 1],
        }
        micro_hidden, micro_head, micro_outputs = _outputs(
            micro_input["input_ids"],
            micro_input["labels"],
            micro_input["completion_mask"],
        )
        # Reuse the full forward's row so the comparison isolates loss aggregation.
        micro_outputs["logits"] = hidden[index : index + 1]
        micro_outputs["lm_head"] = head
        micro_outputs["arq_v_values"] = [outputs["arq_v_values"][index]]
        micro_outputs["arq_q_values"] = [outputs["arq_q_values"][index]]
        micro_kwargs = {key: [value[index]] for key, value in kwargs.items()}
        total = total + loss_fn(micro_input, micro_outputs, **micro_kwargs)["loss"] * 0.5
    torch.testing.assert_close(total, full)


def test_arq_rejects_sequence_parallel_layout():
    input_ids, labels, completion_mask = _batch()
    hidden, head, outputs = _outputs(input_ids, labels, completion_mask)
    with pytest.raises(ValueError, match="padding-free"):
        ARQPPOLoss(0, 1)(
            {
                "input_ids": input_ids,
                "labels": labels,
                "completion_mask": completion_mask,
                "_sequence_layout": {"sharded": True},
            },
            outputs,
            **_kwargs(),
        )
