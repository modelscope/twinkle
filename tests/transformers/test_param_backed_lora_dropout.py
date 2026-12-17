# Copyright (c) ModelScope Contributors. All rights reserved.

"""peft routes fused-MoE expert targets to nn.Parameter (ParamWrapper), which rejects
lora_dropout>0; the guard asks peft's converter on a copy what the config will become.
Meta device only; each test builds its own model because get_peft_model injects in place."""

import pytest
import torch
from peft import LoraConfig, get_peft_model
from transformers import Qwen2Config, Qwen2ForCausalLM, Qwen3NextConfig, Qwen3NextForCausalLM

from twinkle.model.transformers.strategy.base import TransformerStrategyBase


def _config(dropout=0.05, **kwargs):
    return LoraConfig(r=8, lora_alpha=32, lora_dropout=dropout, target_modules="all-linear", **kwargs)


def _prepare(config, model):
    # The guard lives on the strategy base: every strategy (accelerate / deepspeed / FSDP2) shares it.
    return TransformerStrategyBase.prepare_adapter_config(None, config, model)


def _next_model():
    # Only model_type and module names matter to peft's converter; keep every dimension tiny.
    cfg = Qwen3NextConfig(
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=16,
        shared_expert_intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        vocab_size=64,
        num_experts=4,
        num_experts_per_tok=2,
    )
    with torch.device("meta"):
        return Qwen3NextForCausalLM(cfg)


def _dense_model():
    cfg = Qwen2Config(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=64,
    )
    with torch.device("meta"):
        return Qwen2ForCausalLM(cfg)


def test_fused_moe_default_dropout_injects():
    """The documented default path builds an adapter instead of raising."""
    model = _next_model()
    config = _config()
    assert _prepare(config, model) is config
    assert config.lora_dropout == 0.0
    get_peft_model(model, config, adapter_name="default")


def test_without_guard_param_wrapper_raises():
    """Reverse leg: expand all-linear FIRST -- peft runs its MoE converter before the
    expansion, so the raw sentinel would be char-split -- leaving the dropout guard as the
    only difference under test."""
    from peft.tuners.tuners_utils import _maybe_include_all_linear_layers
    model = _next_model()
    config = _maybe_include_all_linear_layers(_config(), model)
    with pytest.raises(ValueError, match="does not work with lora_dropout"):
        get_peft_model(model, config, adapter_name="reverse")


def test_explicit_zero_dropout_untouched():
    model = _next_model()
    config = _config(dropout=0.0)
    _prepare(config, model)
    assert config.lora_dropout == 0.0
    get_peft_model(model, config, adapter_name="zero")


def test_dense_model_keeps_requested_dropout():
    """A model with no fused-expert conversion must keep its dropout untouched."""
    config = _config()
    _prepare(config, _dense_model())
    assert config.lora_dropout == 0.05


def test_dense_early_return_still_pre_expands_all_linear():
    """The no-target_parameters exit returns before the dropout guard; peft 0.19 char-splits the
    raw 'all-linear' sentinel, so the expansion must happen on every exit, not only the last one."""
    from peft.utils import transformers_weight_conversion as _twc
    if hasattr(_twc, "_resolve_string_target_modules"):
        pytest.skip("peft >= 0.22 resolves the sentinel itself")
    config = _config()
    _prepare(config, _dense_model())
    assert config.target_modules != "all-linear"
    assert isinstance(config.target_modules, (set, list)) and config.target_modules


def test_explicit_target_parameters_follow_the_same_rule():
    """User-written target_parameters get the same policy as peft's implicit ones: dropped, not refused."""
    config = LoraConfig(r=8, lora_alpha=32, lora_dropout=0.05, target_parameters=["model.layers.0.mlp.experts.weight"])
    _prepare(config, _dense_model())
    assert config.lora_dropout == 0.0
    for refused in ({"use_dora": True}, {"lora_bias": True}):
        config = LoraConfig(r=8, target_parameters=["p"], lora_dropout=0.0, **refused)
        with pytest.raises(ValueError, match="ParamWrapper"):
            _prepare(config, _dense_model())
