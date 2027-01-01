# Copyright (c) ModelScope Contributors. All rights reserved.
from unittest.mock import patch

import pytest
import torch

from tests.model.test_value_model import _tiny_model_dir
from twinkle.data_format import SamplingMask
from twinkle.loss import CrossEntropyLoss, GRPOLoss
from twinkle.model import TransformersModel
from twinkle.processor import InputProcessor
from twinkle.utils.torch_utils import replayed_selective_log_softmax


def trajectory(token):
    return dict(input_ids=[1, token, 4], labels=[token, 4, -100], completion_mask=[1, 1, 0],
                response_positions=[0, 1], response_token_ids=[token, 4],
                sampling_masks=SamplingMask(token_ids=[token, 5, 4], offsets=[0, 2, 3]))


def scorer(path, policy):
    model = TransformersModel(model_id=path, mixed_precision='no', fused_log_probs=True)
    if policy:
        from peft import LoraConfig
        model.add_adapter_to_model('default', LoraConfig(r=2, target_modules=['c_attn'], fan_in_fan_out=True))
    model.set_loss(GRPOLoss(enable_sampling_replay=True) if policy else CrossEntropyLoss())
    model.set_processor(InputProcessor(padding_free=False))
    model._lazy_wrap_model()
    return model


def score(model, rows, **kwargs):
    device = str(next(model.model.parameters()).device)
    with patch('twinkle.processor.base.Platform.get_local_device', return_value=device):
        return model.forward_only(inputs=rows, output_frame='response', output_fields=('logps',),
                                  temperature=0.7, compute_loss=False, **kwargs)['logps']


def test_old_shared_and_independent_reference_replay():
    path = _tiny_model_dir()
    policy, reference = scorer(path, True), scorer(path, False)
    rows = [trajectory(2), trajectory(3)]
    plain = [{k: v for k, v in row.items() if k != 'sampling_masks'} for row in rows]
    device = str(next(reference.model.parameters()).device)
    with patch('twinkle.processor.base.Platform.get_local_device', return_value=device):
        logits = reference.forward_only(inputs=plain, return_logits=True)['logits'].float().cpu() / 0.7
    expected = torch.tensor([[logits[i, 0, [token, 5]].log_softmax(0)[0], 0.] for i, token in enumerate([2, 3])])
    training_logits = logits[:, :2].detach().requires_grad_()
    labels = torch.tensor([row['response_token_ids'] for row in rows])
    current = replayed_selective_log_softmax(
        training_logits, labels, torch.ones_like(labels, dtype=torch.bool),
        [row['sampling_masks'] for row in rows], temperature=1.0)
    current.sum().backward()
    assert not training_logits.grad[:, 1].any()  # forced token
    assert not training_logits.grad[:, 0, 0].any()  # excluded token
    assert training_logits.grad[:, 0, 5].abs().min() > 0
    for model, disable_lora in [(policy, False), (policy, True), (reference, False)]:
        actual = torch.tensor(score(model, rows, disable_lora=disable_lora, micro_batch_size=1))
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close((current - actual).exp(), torch.ones_like(expected))
    full = torch.tensor(score(reference, plain))
    torch.testing.assert_close(full[:, 1], logits[:, 1, 4] - logits[:, 1].logsumexp(-1))
    assert (full[:, 1] < 0).all()


def test_replay_scoring_rejects_missing_or_misaligned_support():
    reference = scorer(_tiny_model_dir(), False)
    first, second = trajectory(2), trajectory(3)
    del second['sampling_masks']
    with pytest.raises(ValueError, match='sampling mask'):
        score(reference, [first, second], micro_batch_size=1)
    with pytest.raises(ValueError, match='sampling_masks'):
        score(scorer(_tiny_model_dir(), True), [second])
    with pytest.raises(ValueError, match="disagree"):
        score(reference, [first], sampling_masks=[trajectory(3)['sampling_masks']])
    second['sampling_masks'] = first['sampling_masks']
    with pytest.raises(ValueError, match='absent'):
        score(reference, [second])
    second['sampling_masks'] = SamplingMask([3, 4], [0, 2])
    with pytest.raises(ValueError, match='response tokens'):
        score(reference, [second])
    second['sampling_masks'] = SamplingMask([3, 4], [0, 1, 3])
    with pytest.raises(ValueError, match='offsets'):
        score(reference, [second])
