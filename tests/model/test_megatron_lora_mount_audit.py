# Copyright (c) ModelScope Contributors. All rights reserved.

"""A18: LoRA mount audit fail-loudly guard on a REAL tiny fused-MoE Megatron model.

``MegatronModel._patch_adapter`` ends with a mount audit: on an ``all-linear`` request over a model
with fused experts (TEGroupedLinear) it must refuse an adapter whose expert expansion silently
mounted nothing (the attention-only silent miss). The positive case proves all-linear really covers
the MoE experts on a tiny Qwen3Moe checkpoint converted by mcore-bridge; the negative case sabotages
the target expansion (test-local monkeypatch, product code untouched), asserts the sabotage is
installed, and requires the ValueError. Restoring the expansion must turn the mount green again.

The oracle walks the built module tree and counts expert LoraParallelLinear wrappers both by the
``is_expert`` flag and by the ``.experts.`` module path, independent of the expansion function.
No forward pass is needed: the audit fires inside ``_patch_adapter``.
"""
import importlib.util
import logging
import re
import tempfile

import pytest
import torch

pytestmark = [
    pytest.mark.slow,
    pytest.mark.accel(1),
    pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a CUDA accelerator'),
    pytest.mark.skipif(importlib.util.find_spec('megatron.core') is None
                       or importlib.util.find_spec('mcore_bridge') is None,
                       reason='needs megatron-core and mcore-bridge'),
]


def _tiny_moe_dir():
    """A tiny Qwen3Moe checkpoint (every layer MoE, 4 experts) with saved random weights + tokenizer."""
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast, Qwen3MoeConfig, Qwen3MoeForCausalLM
    path = tempfile.mkdtemp()
    vocab = 64
    config = Qwen3MoeConfig(
        vocab_size=vocab, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=2, head_dim=16, max_position_embeddings=64,
        num_experts=4, num_experts_per_tok=2, moe_intermediate_size=64, decoder_sparse_step=1,
        mlp_only_layers=[], norm_topk_prob=True,
        bos_token_id=1, eos_token_id=2, pad_token_id=0, tie_word_embeddings=False)
    torch.manual_seed(0)
    Qwen3MoeForCausalLM(config).save_pretrained(path)
    tok = Tokenizer(WordLevel({f't{i}': i for i in range(vocab)}, unk_token='t0'))
    PreTrainedTokenizerFast(tokenizer_object=tok, unk_token='t0', pad_token='t0',
                            bos_token='t1', eos_token='t2').save_pretrained(path)
    return path


@pytest.fixture(scope='module')
def tiny_moe_dir():
    return _tiny_moe_dir()


@pytest.fixture(scope='module')
def local_mesh():
    import twinkle
    from twinkle import DeviceMesh
    twinkle.initialize(mode='local', global_device_mesh=DeviceMesh.from_sizes())
    yield
    twinkle.shutdown()


@pytest.fixture
def audit_lines():
    """Capture the audit log directly on the twinkle logger (propagate=False defeats caplog)."""
    import twinkle.model.megatron.megatron as mm
    lines = []

    class _Capture(logging.Handler):

        def emit(self, record):
            msg = record.getMessage()
            if 'LoRA mount audit' in msg:
                lines.append(msg)

    handler = _Capture(level=logging.INFO)
    mm.logger.addHandler(handler)
    yield lines
    mm.logger.removeHandler(handler)


def _build_model(tiny_moe_dir):
    from twinkle.model import MegatronModel
    return MegatronModel(model_id=tiny_moe_dir, load_weights=True, mixed_precision='bf16')


def _oracle(model):
    """Structural walk independent of the expansion function.

    Returns (total, expert_flag, expert_name, grouped_any, grouped_base): expert mounts counted by
    the is_expert flag AND by the '.experts.' module path; grouped_any mirrors the audit (any bare
    TEGroupedLinear counts), grouped_base is the stricter 'expert LoRA wraps a fused layer' signal.
    """
    from mcore_bridge.tuners.lora import LoraParallelLinear
    from megatron.core.extensions.transformer_engine import TEGroupedLinear
    total = expert_flag = expert_name = 0
    grouped_any = grouped_base = False
    for chunk in model.model:
        for name, module in chunk.named_modules():
            if isinstance(module, LoraParallelLinear):
                total += 1
                expert_flag += int(module.is_expert)
                expert_name += int('.experts.' in name)
                grouped_base = grouped_base or isinstance(module.base_layer, TEGroupedLinear)
            if isinstance(module, TEGroupedLinear):
                grouped_any = True
    return total, expert_flag, expert_name, grouped_any, grouped_base


def _parse_audit(line):
    m = re.search(r'total=(\d+) expert=(\d+) fused_moe_present=(True|False)', line)
    assert m, f'unparsable audit line: {line!r}'
    return int(m.group(1)), int(m.group(2)), m.group(3) == 'True'


def _raw_expert_grouped(model):
    from megatron.core.extensions.transformer_engine import TEGroupedLinear
    return [
        name for chunk in model.model for name, module in chunk.named_modules()
        if isinstance(module, TEGroupedLinear) and '.experts.' in name
    ]


def test_all_linear_lora_mounts_moe_experts(tiny_moe_dir, local_mesh, audit_lines):
    from peft import LoraConfig
    model = _build_model(tiny_moe_dir)
    # Precondition: the converted model really has fused experts, so the guard's trigger exists.
    assert _raw_expert_grouped(model), 'tiny MoE conversion produced no TEGroupedLinear experts'

    model.add_adapter_to_model('audit_pos', LoraConfig(r=4, lora_alpha=8, target_modules='all-linear'))

    total, expert_flag, expert_name, grouped_any, grouped_base = _oracle(model)
    assert expert_flag > 0 and expert_name > 0, f'all-linear missed the MoE experts: {_oracle(model)}'
    # Flag-based and path-based expert classification must agree (independent signals).
    assert expert_flag == expert_name, (expert_flag, expert_name)
    assert grouped_base, 'expert LoRA should wrap TEGroupedLinear base layers on a fused-MoE model'
    assert total > expert_flag, 'attention linears should also be mounted under all-linear'

    assert len(audit_lines) == 1 and 'adapter=audit_pos' in audit_lines[0], audit_lines
    log_total, log_expert, log_grouped = _parse_audit(audit_lines[0])
    assert (log_total, log_expert, log_grouped) == (total, expert_flag, grouped_any)
    assert log_expert > 0 and log_grouped is True


def test_all_linear_missing_experts_fails_loudly(tiny_moe_dir, local_mesh, audit_lines, monkeypatch):
    from peft import LoraConfig
    from twinkle.model import MegatronModel
    model = _build_model(tiny_moe_dir)
    assert _raw_expert_grouped(model), 'tiny MoE conversion produced no TEGroupedLinear experts'

    original = MegatronModel.get_target_modules
    real_expansion = original(model.model[0], 'all-linear')
    assert any('.experts.' in n for n in real_expansion), \
        f'baseline expansion already misses experts; sabotage would be vacuous: {sorted(real_expansion)}'

    def sabotage(module, target_modules, **kwargs):
        expanded = original(module, target_modules, **kwargs)
        if isinstance(expanded, str):
            return expanded
        return [n for n in expanded if '.experts.' not in n]

    monkeypatch.setattr(MegatronModel, 'get_target_modules', staticmethod(sabotage))

    # Control markers: the sabotage must be installed and actually strip expert targets,
    # otherwise a green raise below would prove nothing (EXIT=2 semantics).
    assert MegatronModel.get_target_modules is sabotage, 'sabotage not installed'
    sabotaged = MegatronModel.get_target_modules(model.model[0], 'all-linear')
    assert sabotaged and not any('.experts.' in n for n in sabotaged), sabotaged
    assert len(sabotaged) < len(real_expansion), (sabotaged, real_expansion)

    with pytest.raises(ValueError, match='no expert LoRA mounted'):
        model.add_adapter_to_model('audit_neg', LoraConfig(r=4, lora_alpha=8, target_modules='all-linear'))

    assert len(audit_lines) == 1 and 'adapter=audit_neg' in audit_lines[0], audit_lines
    log_total, log_expert, log_grouped = _parse_audit(audit_lines[0])
    assert log_expert == 0 and log_grouped is True and log_total > 0, audit_lines
    total, expert_flag, expert_name, grouped_any, grouped_base = _oracle(model)
    # Attention-only adapter mounted; the fused experts remain bare TEGroupedLinear (grouped_any).
    assert (total, expert_flag, expert_name, grouped_any, grouped_base) == (log_total, 0, 0, True, False)

    # Restore: with the real expansion back, the same all-linear request must mount experts again.
    monkeypatch.undo()
    assert MegatronModel.get_target_modules is original, 'sabotage not restored'
    audit_lines.clear()
    restored_model = _build_model(tiny_moe_dir)
    restored_model.add_adapter_to_model('audit_restore',
                                        LoraConfig(r=4, lora_alpha=8, target_modules='all-linear'))
    r_total, r_expert_flag, r_expert_name, r_grouped_any, r_grouped_base = _oracle(restored_model)
    assert r_expert_flag > 0 and r_expert_name == r_expert_flag and r_grouped_base, _oracle(restored_model)
    assert len(audit_lines) == 1 and 'adapter=audit_restore' in audit_lines[0], audit_lines
    assert _parse_audit(audit_lines[0]) == (r_total, r_expert_flag, r_grouped_any)