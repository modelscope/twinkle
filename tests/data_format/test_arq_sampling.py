# Copyright (c) ModelScope Contributors. All rights reserved.
import pytest
import torch

from twinkle.arq import ARQConfig, merge_logit_bias
from twinkle.data_format import SamplingParams
from twinkle.data_format.sampling import _StaticLogitBiasProcessor


def test_sampling_params_normalize_and_forward_logit_bias():
    params = SamplingParams(logit_bias={'3': -100, 4: -3.5})
    assert params.logit_bias == {3: -100.0, 4: -3.5}
    assert params.to_sglang()['logit_bias'] == {3: -100.0, 4: -3.5}


def test_sampling_params_reject_invalid_logit_bias():
    with pytest.raises(ValueError, match='non-negative'):
        SamplingParams(logit_bias={-1: -100})
    with pytest.raises(ValueError, match='numeric'):
        SamplingParams(logit_bias={1: 'bad'})
    with pytest.raises(ValueError, match='finite'):
        SamplingParams(logit_bias={1: float('nan')})


def test_transformers_logit_bias_processor_changes_only_selected_tokens():
    scores = torch.zeros(2, 6)
    processor = _StaticLogitBiasProcessor({1: -100.0, 4: float('-inf')})
    biased = processor(torch.zeros(2, 2, dtype=torch.long), scores)
    assert biased[0, 1] == -100.0
    assert biased[1, 4] == float('-inf')
    assert biased[0, 0] == 0.0
    assert biased[0, 5] == 0.0


def test_arq_config_masks_both_value_tokens_without_dropping_user_bias():
    config = ARQConfig(2, 3)
    params = SamplingParams(logit_bias={2: 1.0, 7: -2.0})
    masked = config.mask_sampling_params(params)
    assert masked.logit_bias[2] == -100.0
    assert masked.logit_bias[3] == -100.0
    assert masked.logit_bias[7] == -2.0
    assert params.logit_bias == {2: 1.0, 7: -2.0}


def test_merge_logit_bias_keeps_the_stronger_negative_bias():
    assert merge_logit_bias({1: -150.0}, [1, 2]) == {1: -150.0, 2: -100.0}


def test_arq_config_resolves_atomic_tokens_and_value_scaling():
    class Tokenizer:
        bos_token_id = 8
        eos_token_id = 9
        pad_token_id = 10
        _tokens = {'<pos>': 2, '<neg>': 3}

        def __len__(self):
            return 11

        def encode(self, text, add_special_tokens=False):
            return [self._tokens[text]]

        def decode(self, ids, **kwargs):
            return next(text for text, token_id in self._tokens.items() if token_id == ids[0])

    config = ARQConfig.from_tokenizer(
        Tokenizer(),
        positive_token='<pos>',
        negative_token='<neg>',
        value_temperature=0.5,
        reward_max=2.0,
    )
    assert config.value_token_ids == (2, 3)
    assert config.value_temperature == 0.5
    assert config.reward_max == 2.0
