# Copyright (c) ModelScope Contributors. All rights reserved.
"""Unit tests for Qwen4-MoE / Qwen4-Exp LoRA training & vLLM-Ascend alignment."""
from __future__ import annotations
import importlib.util
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import json
import pytest
import torch
from peft import get_peft_model
from safetensors import safe_open
from torch import nn
from transformers import PretrainedConfig

from twinkle.model.host_embedding import HostEmbedding
from twinkle.patch.deepspeed_patches import _MOE_LEAF_MAP, DeepSpeedLeafModulesPatch
from twinkle.patch.gdn_padding_free import _find_gdn_class_pairs
from twinkle.template.mapping import get_template_for_model
from twinkle.utils.transformers_utils import GATED_DELTA_NET_CLASSES, is_gated_delta_net


def _load_qwen4_cookbook():
    cookbook_path = Path(__file__).resolve().parents[2] / 'cookbook' / 'transformers' / 'ep_fsdp2_lora_qwen4_moe.py'
    spec = importlib.util.spec_from_file_location('ep_fsdp2_lora_qwen4_moe', cookbook_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_qwen4_moe_gdn_detection_and_padding_free_skip_decoder():
    assert ('transformers.models.qwen4_moe.modeling_qwen4_moe', 'Qwen4MoeTextGatedDeltaNet') in GATED_DELTA_NET_CLASSES

    gdn_cls = type(
        'Qwen4MoeTextGatedDeltaNet',
        (nn.Module,),
        {'__module__': 'transformers.models.qwen4_moe.modeling_qwen4_moe'},
    )
    gdn = gdn_cls()
    assert is_gated_delta_net(gdn)

    class FakeQwen4MoeDecoderLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear_attn = gdn

    root = nn.Module()
    root.layer0 = FakeQwen4MoeDecoderLayer()
    pairs = _find_gdn_class_pairs(root, enable_sp=False)
    assert pairs == ((None, gdn_cls),)


def test_qwen4_deepspeed_leaf_map_and_template_mapping():
    assert _MOE_LEAF_MAP['qwen4_moe'] == (
        'transformers.models.qwen4_moe.modeling_qwen4_moe',
        'Qwen4MoeTextSparseMoeBlock',
    )
    assert _MOE_LEAF_MAP['qwen4_exp'] == (
        'transformers.models.qwen4_exp.modeling_qwen4_exp',
        'Qwen4ExpTextSparseMoeBlock',
    )
    assert get_template_for_model('Qwen/Qwen4-35B-A3B') == 'Qwen3_5Template'
    assert get_template_for_model('qwen4-35b-a3b-bf16') == 'Qwen3_5Template'

    class Qwen4MoeTextSparseMoeBlock(nn.Module):
        pass

    fake_mod = types.ModuleType('transformers.models.qwen4_moe.modeling_qwen4_moe')
    fake_mod.Qwen4MoeTextSparseMoeBlock = Qwen4MoeTextSparseMoeBlock

    class FakeModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.moe = Qwen4MoeTextSparseMoeBlock()

    old = sys.modules.get('transformers.models.qwen4_moe.modeling_qwen4_moe')
    sys.modules['transformers.models.qwen4_moe.modeling_qwen4_moe'] = fake_mod
    try:
        resolved = DeepSpeedLeafModulesPatch._resolve_leaf_modules(FakeModel(), 'qwen4_moe')
        assert resolved == [Qwen4MoeTextSparseMoeBlock]
    finally:
        if old is None:
            sys.modules.pop('transformers.models.qwen4_moe.modeling_qwen4_moe', None)
        else:
            sys.modules['transformers.models.qwen4_moe.modeling_qwen4_moe'] = old


@pytest.mark.parametrize('frozen', [True, False])
def test_host_embedding_pin_frozen_ple_embeddings(monkeypatch, frozen):
    monkeypatch.delenv('NGRAM_EMBEDDING_CPU_OFFLOAD', raising=False)
    monkeypatch.delenv('PLE_CPU_OFFLOAD', raising=False)

    model = nn.Module()
    layer = nn.Module()
    layer.ple = nn.Module()
    layer.ple.ple_embedding = nn.Module()
    emb = nn.Embedding(16, 4)
    emb.requires_grad_(not frozen)
    layer.ple.ple_embedding.ngram_embedding = emb
    model.layers = nn.ModuleList([layer])

    ids = torch.tensor([[1, 5, 2]])
    expected = emb(ids).detach().clone()

    pinned = HostEmbedding.pin_frozen_ple_embeddings(model)
    assert pinned == (1 if frozen else 0)
    actual = layer.ple.ple_embedding.ngram_embedding
    assert isinstance(actual, HostEmbedding) is frozen
    torch.testing.assert_close(actual(ids), expected)
    assert any('ngram_embedding' in k for k in model.state_dict()) is (not frozen)
    if frozen:
        # Calling again is idempotent and `.to('meta')` must leave the CPU table intact.
        assert HostEmbedding.pin_frozen_ple_embeddings(model) == 0
        model.to('meta')
        assert actual.weight.device.type == 'cpu'
        torch.testing.assert_close(actual(ids), expected)


def test_host_embedding_pin_env_overrides_and_meta_skip(monkeypatch):
    def _make_model(requires_grad: bool, device: str = 'cpu'):
        m = nn.Module()
        m.ple = nn.Module()
        m.ple.ple_embedding = nn.Module()
        emb = nn.Embedding(8, 4, device=device)
        emb.requires_grad_(requires_grad)
        m.ple.ple_embedding.ngram_embedding = emb
        return m

    # Explicit disable keeps frozen table unpinned.
    monkeypatch.setenv('NGRAM_EMBEDDING_CPU_OFFLOAD', '0')
    m_off = _make_model(requires_grad=False)
    assert HostEmbedding.pin_frozen_ple_embeddings(m_off) == 0
    assert not isinstance(m_off.ple.ple_embedding.ngram_embedding, HostEmbedding)

    # Explicit enable freezes and pins even a trainable table.
    monkeypatch.setenv('NGRAM_EMBEDDING_CPU_OFFLOAD', '1')
    m_force = _make_model(requires_grad=True)
    assert HostEmbedding.pin_frozen_ple_embeddings(m_force) == 1
    assert isinstance(m_force.ple.ple_embedding.ngram_embedding, HostEmbedding)
    assert not m_force.ple.ple_embedding.ngram_embedding.weight.requires_grad

    # Meta tensors are skipped cleanly without raising.
    m_meta = _make_model(requires_grad=False, device='meta')
    assert HostEmbedding.pin_frozen_ple_embeddings(m_meta) == 0
    assert not isinstance(m_meta.ple.ple_embedding.ngram_embedding, HostEmbedding)


def test_vllm_moe_loader_unwraps_qwen4_vl_and_preserves_native_loader():
    from twinkle.patch.vllm_moe_loader import SUPPORTED_MOE_MODELS, VLLMMoEWeights, _resolve_moe_weight_owner

    def native_loader(p, loaded):
        return None

    def experts_loader(p, loaded):
        return None

    class FakeRoutedExperts(nn.Module):
        def __init__(self):
            super().__init__()
            self.w13_weight = nn.Parameter(torch.zeros(2, 4, 4))
            self.w2_weight = nn.Parameter(torch.zeros(2, 4, 4))
            self.w2_weight.weight_loader = native_loader

        def weight_loader(self, p, loaded):
            return experts_loader(p, loaded)

    class FakeMoERunner(nn.Module):
        def __init__(self):
            super().__init__()
            self.routed_experts = FakeRoutedExperts()

    class FakeLoRAWrapper(nn.Module):
        def __init__(self):
            super().__init__()
            self.base_layer = FakeMoERunner()

    class FakeQwen4VL(nn.Module):
        def __init__(self):
            super().__init__()
            layer = nn.Module()
            layer.mlp = nn.Module()
            layer.mlp.experts = FakeLoRAWrapper()
            text_model = nn.Module()
            text_model.layers = nn.ModuleList([layer])
            lang = nn.Module()
            lang.model = text_model
            self.language_model = lang

    model = FakeQwen4VL()
    assert _resolve_moe_weight_owner(model.language_model.model.layers[0].mlp.experts) is (
        model.language_model.model.layers[0].mlp.experts.base_layer.routed_experts
    )

    SUPPORTED_MOE_MODELS.append(FakeQwen4VL)
    try:
        VLLMMoEWeights()(model)
        routed = model.language_model.model.layers[0].mlp.experts.base_layer.routed_experts
        assert routed.w13_weight.weight_loader == routed.weight_loader
        assert routed.w2_weight.weight_loader is native_loader
    finally:
        SUPPORTED_MOE_MODELS.remove(FakeQwen4VL)


class _ToyQwen4MoeForConditionalGeneration(nn.Module):
    """Minimal full-topology Qwen4-MoE module tree matching HF transformers naming."""

    def __init__(self, hidden: int = 16, num_experts: int = 4, moe_inter: int = 8):
        super().__init__()
        self.config = PretrainedConfig(model_type='qwen4_moe', tie_word_embeddings=False)
        self.model = nn.Module()
        # Frozen multimodal branch
        self.model.visual = nn.Module()
        self.model.visual.patch_proj = nn.Linear(hidden, hidden, bias=False)
        self.model.visual.merger = nn.Module()
        self.model.visual.merger.linear_fc1 = nn.Linear(hidden, hidden, bias=False)

        # Language model with layer 0 = GDN + PLE + MoE + HC, layer 1 = QSA + Indexer + MoE + HC
        self.model.language_model = nn.Module()
        self.model.language_model.embed_tokens = nn.Embedding(32, hidden)

        layer0 = nn.Module()
        layer0.linear_attn = nn.Module()
        layer0.linear_attn.in_proj_qkv = nn.Linear(hidden, hidden, bias=False)
        layer0.linear_attn.in_proj_z = nn.Linear(hidden, hidden, bias=False)
        layer0.linear_attn.in_proj_b = nn.Linear(hidden, 4, bias=False)
        layer0.linear_attn.in_proj_a = nn.Linear(hidden, 4, bias=False)
        layer0.linear_attn.out_proj = nn.Linear(hidden, hidden, bias=False)
        layer0.linear_attn.conv1d = nn.Conv1d(hidden, hidden, kernel_size=4, groups=hidden, bias=False)
        layer0.ple = nn.Module()
        layer0.ple.ple_embedding = nn.Module()
        layer0.ple.ple_embedding.ngram_embedding = nn.Embedding(32, hidden)
        layer0.ple.key_proj = nn.Linear(hidden, hidden, bias=False)
        layer0.ple.value_proj = nn.Linear(hidden, hidden, bias=False)
        layer0.attn_hyper_connection = self._make_hc(hidden)
        layer0.mlp_hyper_connection = self._make_hc(hidden)
        layer0.mlp = self._make_moe(hidden, num_experts, moe_inter)

        layer1 = nn.Module()
        layer1.self_attn = nn.Module()
        layer1.self_attn.q_proj = nn.Linear(hidden, hidden * 2, bias=False)
        layer1.self_attn.k_proj = nn.Linear(hidden, hidden, bias=False)
        layer1.self_attn.v_proj = nn.Linear(hidden, hidden, bias=False)
        layer1.self_attn.o_proj = nn.Linear(hidden, hidden, bias=False)
        layer1.self_attn.indexer = nn.Module()
        layer1.self_attn.indexer.index_qk_proj = nn.Linear(hidden, hidden, bias=False)
        layer1.attn_hyper_connection = self._make_hc(hidden)
        layer1.mlp_hyper_connection = self._make_hc(hidden)
        layer1.mlp = self._make_moe(hidden, num_experts, moe_inter)

        self.model.language_model.layers = nn.ModuleList([layer0, layer1])
        self.mtp = nn.Module()
        self.mtp.proj = nn.Linear(hidden, hidden, bias=False)
        self.lm_head = nn.Linear(hidden, 32, bias=False)

    @staticmethod
    def _make_hc(hidden: int) -> nn.Module:
        hc = nn.Module()
        hc.input_mix_weight_down = nn.Linear(hidden, 4, bias=False)
        hc.input_mix_weight_up = nn.Linear(4, hidden, bias=False)
        hc.block_inject_weight = nn.Linear(hidden, 4, bias=False)
        return hc

    @staticmethod
    def _make_moe(hidden: int, num_experts: int, moe_inter: int) -> nn.Module:
        class _ToyQwen4MoeExperts(nn.Module):
            def __init__(self):
                super().__init__()
                self.gate_up_proj = nn.Parameter(torch.randn(num_experts, 2 * moe_inter, hidden) * 0.02)
                self.down_proj = nn.Parameter(torch.randn(num_experts, hidden, moe_inter) * 0.02)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                # Apply all experts symmetrically so every expert slice receives gradients.
                out = torch.zeros_like(x)
                for e in range(self.gate_up_proj.shape[0]):
                    g, u = torch.nn.functional.linear(x, self.gate_up_proj[e]).chunk(2, dim=-1)
                    out = out + torch.nn.functional.linear(torch.nn.functional.silu(g) * u, self.down_proj[e])
                return out / self.gate_up_proj.shape[0]

        mlp = nn.Module()
        mlp.gate = nn.Linear(hidden, num_experts, bias=False)
        mlp.experts = _ToyQwen4MoeExperts()
        mlp.shared_expert = nn.Module()
        mlp.shared_expert.gate_proj = nn.Linear(hidden, moe_inter, bias=False)
        mlp.shared_expert.up_proj = nn.Linear(hidden, moe_inter, bias=False)
        mlp.shared_expert.down_proj = nn.Linear(moe_inter, hidden, bias=False)
        mlp.shared_expert_gate = nn.Linear(hidden, 1, bias=False)
        return mlp

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        l0, l1 = self.model.language_model.layers
        h = l0.linear_attn.out_proj(l0.linear_attn.in_proj_qkv(x) + l0.linear_attn.in_proj_z(x))
        b_gate = l0.linear_attn.in_proj_b(x).sum(dim=-1, keepdim=True)
        a_gate = l0.linear_attn.in_proj_a(x).sum(dim=-1, keepdim=True)
        h = h + b_gate + a_gate
        h = h + l0.mlp.shared_expert.down_proj(
            torch.nn.functional.silu(l0.mlp.shared_expert.gate_proj(h)) * l0.mlp.shared_expert.up_proj(h)
        )
        # Exercise 3D ParamWrapper forward on layer 0 experts.
        h = h + l0.mlp.experts(h)

        q, gate = l1.self_attn.q_proj(h).chunk(2, dim=-1)
        h = l1.self_attn.o_proj(q * torch.sigmoid(gate) + l1.self_attn.k_proj(h) + l1.self_attn.v_proj(h))
        h = h + l1.mlp.shared_expert.down_proj(
            torch.nn.functional.silu(l1.mlp.shared_expert.gate_proj(h)) * l1.mlp.shared_expert.up_proj(h)
        )
        h = h + l1.mlp.experts(h)
        return self.lm_head(h)


def test_qwen4_cookbook_lora_targets_exclusions_train_and_vllm_key_alignment(tmp_path):
    cookbook = _load_qwen4_cookbook()
    base = _ToyQwen4MoeForConditionalGeneration()
    lora_cfg = cookbook._build_lora_config(lora_r=4, lora_alpha=16, enable_ep=True)
    peft_model = get_peft_model(base, lora_cfg)

    # Pin frozen PLE table on CPU after LoRA wrapping.
    assert HostEmbedding.pin_frozen_ple_embeddings(peft_model) == 1
    assert isinstance(
        peft_model.base_model.model.model.language_model.layers[0].ple.ple_embedding.ngram_embedding,
        HostEmbedding,
    )

    trainable = [name for name, p in peft_model.named_parameters() if p.requires_grad]
    assert trainable, 'Expected trainable LoRA parameters'

    # Zero leaks into excluded high-risk / frozen branches.
    forbidden_tokens = (
        '.visual.',
        '.merger.',
        '.ple.',
        '.indexer.',
        'hyper_connection',
        'input_mix_weight',
        'block_inject_weight',
        '.shared_expert_gate.',
        '.mlp.gate.',
        '.mtp.',
        '.conv1d.',
    )
    leaked = [n for n in trainable if any(tok in n for tok in forbidden_tokens)]
    assert not leaked, f'Unexpected LoRA parameters on excluded Qwen4 branches: {leaked}'

    # Real forward + backward step produces finite non-zero gradients on all trainable LoRA adapters.
    x = torch.randn(2, 3, 16)
    loss = peft_model(x).square().mean()
    loss.backward()
    assert torch.isfinite(loss)
    zero_grad = [
        n
        for n, p in peft_model.named_parameters()
        if p.requires_grad and (p.grad is None or p.grad.abs().sum() == 0)
    ]
    # lora_A has zero grad at step 0 because lora_B initializes to 0; check lora_B all got non-zero grads.
    lora_b_zero = [n for n in zero_grad if 'lora_B' in n]
    assert not lora_b_zero, f'Expected non-zero step-1 grads on all lora_B adapters, missing: {lora_b_zero}'

    # Export PEFT checkpoint and verify 100% key alignment with vLLM Qwen4ExpForConditionalGeneration contract.
    save_dir = tmp_path / 'qwen4_lora_ckpt'
    peft_model.save_pretrained(str(save_dir))
    cfg_json = json.loads((save_dir / 'adapter_config.json').read_text(encoding='utf-8'))
    assert cfg_json['target_parameters'] == ['mlp.experts.gate_up_proj', 'mlp.experts.down_proj']

    # Mirror vLLM Qwen4ExpForConditionalGeneration.hf_to_vllm_mapper & packed_modules_mapping.
    vllm_packed = {
        'qkv_proj': ('q_proj', 'k_proj', 'v_proj'),
        'gate_up_proj': ('gate_proj', 'up_proj'),
        'in_proj_qkvz': ('in_proj_qkv', 'in_proj_z'),
        'in_proj_ba': ('in_proj_b', 'in_proj_a'),
    }
    valid_leaf_targets = {
        'q_proj', 'k_proj', 'v_proj', 'o_proj',
        'in_proj_qkv', 'in_proj_z', 'in_proj_b', 'in_proj_a', 'out_proj',
        'gate_proj', 'up_proj', 'down_proj',
        'experts', 'base_layer',
    }
    with safe_open(str(save_dir / 'adapter_model.safetensors'), framework='pt', device='cpu') as f:
        keys = list(f.keys())
        assert keys, 'Saved adapter_model.safetensors is empty'
        moe_expert_keys = sorted(k for k in keys if '.mlp.experts.' in k)
        # PEFT ParamWrapper packs fused 3D expert LoRA tensors into 2D per-layer weights:
        # `experts.base_layer.{lora_A,lora_B}` (gate_up_proj) and `experts.{lora_A,lora_B}` (down_proj),
        # matching vLLM LoRAModel.from_local_checkpoint's ParamWrapper format.
        assert len(moe_expert_keys) == 8
        l0_exp = 'base_model.model.model.language_model.layers.0.mlp.experts'
        # Verify E*r = 4*4 = 16 packing across both PEFT 0.18 (E, in, out) and PEFT 0.19+ (E, out, in) ParamWrapper.
        assert tuple(f.get_tensor(f'{l0_exp}.base_layer.lora_A.weight').shape) == (16, 16)
        assert tuple(f.get_tensor(f'{l0_exp}.base_layer.lora_B.weight').shape) == (16, 16)
        down_a_shape = tuple(f.get_tensor(f'{l0_exp}.lora_A.weight').shape)
        down_b_shape = tuple(f.get_tensor(f'{l0_exp}.lora_B.weight').shape)
        assert down_a_shape in {(16, 8), (16, 16)}
        assert down_b_shape == (16, 16) if down_a_shape == (16, 8) else down_b_shape in {(8, 16), (16, 8)}
        for k in keys:
            assert k.startswith('base_model.model.model.language_model.layers.'), f'Unexpected prefix: {k}'
            stripped = k.removeprefix('base_model.model.')
            mapped = stripped.replace('model.language_model.', 'language_model.model.', 1)
            assert mapped.startswith('language_model.model.layers.')
            mod_path = mapped.rsplit('.lora_', 1)[0]
            leaf = mod_path.rsplit('.', 1)[-1]
            assert leaf in valid_leaf_targets, f'Unmapped Qwen4 LoRA leaf {leaf!r} from {k}'
    assert set(vllm_packed['qkv_proj']) <= valid_leaf_targets
    assert set(vllm_packed['in_proj_qkvz']) <= valid_leaf_targets
    assert set(vllm_packed['in_proj_ba']) <= valid_leaf_targets
    assert set(vllm_packed['gate_up_proj']) <= valid_leaf_targets


def test_qwen4_cookbook_preflight_fails_fast_when_transformers_missing_qwen4(monkeypatch, tmp_path):
    cookbook = _load_qwen4_cookbook()
    (tmp_path / 'config.json').write_text(json.dumps({'model_type': 'qwen4_moe'}), encoding='utf-8')
    from transformers.models.auto import configuration_auto

    monkeypatch.setattr(configuration_auto, 'CONFIG_MAPPING', {})
    with pytest.raises(RuntimeError, match='qwen4_moe'):
        cookbook._ensure_qwen4_transformers_support(str(tmp_path))
