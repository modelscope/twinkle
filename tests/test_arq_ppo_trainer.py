# Copyright (c) ModelScope Contributors. All rights reserved.
from types import SimpleNamespace

import pytest
import torch

from twinkle import ARQPPOConfig, ARQPPOTrainer
from twinkle.data_format import SamplingParams


class _Tokenizer:
    bos_token_id = 1
    eos_token_id = 2
    pad_token_id = 0

    def __init__(self):
        self._token_to_id = {"<positive>": 3, "<negative>": 4}
        self._id_to_token = {token_id: token for token, token_id in self._token_to_id.items()}

    def __len__(self):
        return 10

    def encode(self, text, add_special_tokens=False):
        return [self._token_to_id[text]]

    def decode(self, token_ids, **kwargs):
        return self._id_to_token[int(token_ids[0])]


class _Advantage:
    def __call__(self, trajectories, *, scores, value_out):
        rows = [dict(row, arq_turn_advantages=[1.0]) for row in trajectories]
        return rows, {
            "estimator": "fake",
            "scores": len(scores),
            "has_arq_v": "arq_v_values" in value_out,
        }


class _Policy:
    def __init__(self):
        self.processor = None
        self.loss = None
        self.forward_only_calls = []
        self.forward_backward_calls = []
        self.step_calls = 0
        self.adapter = None

    def add_adapter_to_model(self, adapter_name, config, **kwargs):
        self.adapter = (adapter_name, config, kwargs)

    def set_processor(self, processor_cls, **kwargs):
        self.processor = (processor_cls, kwargs)

    def set_loss(self, loss_cls, **kwargs):
        self.loss = (loss_cls, kwargs)

    def forward_only(self, **kwargs):
        self.forward_only_calls.append(kwargs)
        return {"arq_v_values": [[0.0]], "arq_q_values": [[0.0]]}

    def forward_backward(self, **kwargs):
        self.forward_backward_calls.append(kwargs)
        return {"loss": torch.tensor(0.5)}

    def clip_grad_and_step(self):
        self.step_calls += 1


def _trainer():
    tokenizer = _Tokenizer()
    return ARQPPOTrainer.from_tokenizer(
        tokenizer,
        positive_token="<positive>",
        negative_token="<negative>",
        reward_max=2.0,
        gamma=0.9,
        gae_lambda=0.8,
        advantage=_Advantage(),
    )


def test_from_tokenizer_builds_one_source_of_truth():
    trainer = _trainer()

    assert trainer.value_token_ids == (3, 4)
    assert trainer.config.reward_max == 2.0
    assert trainer.config.loss_kwargs()["reward_max"] == 2.0
    assert trainer.config.advantage_kwargs()["gamma"] == 0.9
    config = SimpleNamespace(
        tie_word_embeddings=True,
        text_config=SimpleNamespace(tie_word_embeddings=True),
    )
    assert trainer.vllm_hf_overrides(config) is config
    assert config.tie_word_embeddings is False
    assert config.text_config.tie_word_embeddings is False


def test_policy_advantage_is_configured_on_the_advantage_stage():
    trainer = ARQPPOTrainer.from_tokenizer(
        _Tokenizer(),
        positive_token="<positive>",
        negative_token="<negative>",
        policy_advantage="q_minus_v",
    )
    kwargs = trainer.config.advantage_kwargs()
    assert kwargs["policy_advantage"] == "q_minus_v"
    assert "policy_advantage" not in trainer.config.loss_kwargs()


def test_config_rejects_invalid_shared_knobs():
    with pytest.raises(ValueError, match="gae_lambda"):
        ARQPPOConfig(
            positive_token_id=3,
            negative_token_id=4,
            gae_lambda=1.5,
        )


def test_lora_config_always_keeps_trainable_lm_head():
    lora = _trainer().lora_config(["q_proj"], modules_to_save=["head"], head_module="output")

    assert set(lora.target_modules) == {"q_proj"}
    assert lora.modules_to_save == ["head", "output"]


def test_add_lora_hides_module_to_save_contract():
    trainer = _trainer()
    policy = _Policy()

    returned = trainer.add_lora(policy, ["q_proj"], adapter_name="arq")

    assert returned is policy
    assert policy.adapter[0] == "arq"
    assert policy.adapter[1].modules_to_save == ["lm_head"]
    assert policy.adapter[2] == {"gradient_accumulation_steps": 1}


def test_mask_sampling_params_merges_bias_and_enforces_single_rollout():
    trainer = _trainer()
    params = SamplingParams(
        max_tokens=8,
        num_samples=1,
        logit_bias={9: 1.0},
    )

    masked = trainer.mask_sampling_params(params)
    assert masked.logit_bias[9] == 1.0
    assert masked.logit_bias[3] == -100.0
    assert masked.logit_bias[4] == -100.0

    with pytest.raises(ValueError, match="num_samples=1"):
        trainer.mask_sampling_params(SamplingParams(max_tokens=8, num_samples=2))


def test_configure_policy_applies_processor_and_loss():
    trainer = _trainer()
    policy = _Policy()

    returned = trainer.configure_policy(policy)

    assert returned is policy
    assert policy.processor[1] == {"padding_free": False}
    assert policy.loss[0] == "ARQPPOLoss"
    assert policy.loss[1] == trainer.config.loss_kwargs()


def test_attach_binds_policy_and_applies_all_one_time_configuration():
    tokenizer = _Tokenizer()
    policy = _Policy()

    trainer = ARQPPOTrainer.attach(
        policy,
        tokenizer,
        positive_token="<positive>",
        negative_token="<negative>",
        reward_max=2.0,
        advantage=_Advantage(),
        lora_targets=["q_proj"],
        lora_kwargs={"r": 4},
    )

    assert trainer.policy is policy
    assert policy.adapter[0] == "default"
    assert policy.adapter[1].r == 4
    assert policy.adapter[1].modules_to_save == ["lm_head"]
    assert policy.processor[1] == {"padding_free": False}
    assert policy.loss[0] == "ARQPPOLoss"


def test_sampling_params_hides_single_rollout_contract():
    trainer = _trainer()

    params = trainer.sampling_params(max_tokens=16, temperature=0.7)

    assert params.num_samples == 1
    assert params.max_tokens == 16
    assert params.logit_bias[3] == -100.0
    assert params.logit_bias[4] == -100.0


def test_train_batch_hides_old_value_forward_and_advantage_flow():
    trainer = _trainer()
    policy = _Policy()
    trajectories = [{"episode_id": "episode-1"}]

    result = trainer.train_batch(
        policy,
        trajectories,
        epochs=2,
        micro_batch_size=1,
        shuffle=False,
    )

    assert policy.forward_only_calls == [
        {
            "inputs": trajectories,
            "output_frame": "response",
            "output_fields": ("arq_v_values", "arq_q_values"),
        }
    ]
    assert len(policy.forward_backward_calls) == 2
    assert policy.step_calls == 2
    assert result.advantage_summary["estimator"] == "fake"
    assert result.trajectories[0]["arq_turn_advantages"] == [1.0]
    assert result.losses == [0.5, 0.5]
    assert result.optimizer_steps == 2


def test_train_uses_policy_bound_by_attach():
    tokenizer = _Tokenizer()
    policy = _Policy()
    trainer = ARQPPOTrainer.attach(
        policy,
        tokenizer,
        positive_token="<positive>",
        negative_token="<negative>",
        advantage=_Advantage(),
    )

    result = trainer.train([{"episode_id": "episode-1"}], epochs=1)

    assert len(policy.forward_backward_calls) == 1
    assert result.optimizer_steps == 1


def test_train_without_bound_policy_is_rejected():
    with pytest.raises(RuntimeError, match="attach"):
        _trainer().train([{"episode_id": "episode-1"}])
