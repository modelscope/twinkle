# Copyright (c) ModelScope Contributors. All rights reserved.
"""Unit and distributed CPU lifecycle tests for Qwen4-MoE / Qwen4-Exp LoRA & PLE host pinning."""

from __future__ import annotations

import importlib.util
import json
import os
import pytest
import sys
import time
import torch
import types
from datetime import timedelta
from pathlib import Path
from peft import get_peft_model
from safetensors import safe_open
from torch import nn
from transformers import PretrainedConfig
from types import SimpleNamespace
from unittest.mock import patch

from twinkle.model.host_embedding import HostEmbedding
from twinkle.model.transformers.strategy.native_fsdp import NativeFSDPStrategy
from twinkle.model.transformers.transformers import OptimizerGroup, TransformersModel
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
        (nn.Module, ),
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
    assert pairs == ((None, gdn_cls), )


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
        model.language_model.model.layers[0].mlp.experts.base_layer.routed_experts)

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
        mlp.top_k = 2
        mlp.num_experts = num_experts
        mlp.gate = nn.Linear(hidden, num_experts, bias=False)
        mlp.experts = _ToyQwen4MoeExperts()
        mlp.shared_expert = nn.Module()
        mlp.shared_expert.gate_proj = nn.Linear(hidden, moe_inter, bias=False)
        mlp.shared_expert.up_proj = nn.Linear(hidden, moe_inter, bias=False)
        mlp.shared_expert.down_proj = nn.Linear(moe_inter, hidden, bias=False)
        mlp.shared_expert_gate = nn.Linear(hidden, 1, bias=False)
        return mlp

    def forward(self, x: torch.Tensor, input_ids: torch.Tensor | None = None) -> torch.Tensor:
        l0, l1 = self.model.language_model.layers
        if input_ids is None:
            input_ids = torch.arange(x.shape[0] * x.shape[1], device=x.device).view(x.shape[:2]) % 32
        ple_rows = l0.ple.ple_embedding.ngram_embedding(input_ids)
        x = x + l0.ple.value_proj(ple_rows)
        h = l0.linear_attn.out_proj(l0.linear_attn.in_proj_qkv(x) + l0.linear_attn.in_proj_z(x))
        b_gate = l0.linear_attn.in_proj_b(x).sum(dim=-1, keepdim=True)
        a_gate = l0.linear_attn.in_proj_a(x).sum(dim=-1, keepdim=True)
        h = h + b_gate + a_gate
        h = h + l0.mlp.shared_expert.down_proj(
            torch.nn.functional.silu(l0.mlp.shared_expert.gate_proj(h)) * l0.mlp.shared_expert.up_proj(h))
        # Exercise 3D ParamWrapper forward on layer 0 experts.
        h = h + l0.mlp.experts(h)

        q, gate = l1.self_attn.q_proj(h).chunk(2, dim=-1)
        h = l1.self_attn.o_proj(q * torch.sigmoid(gate) + l1.self_attn.k_proj(h) + l1.self_attn.v_proj(h))
        h = h + l1.mlp.shared_expert.down_proj(
            torch.nn.functional.silu(l1.mlp.shared_expert.gate_proj(h)) * l1.mlp.shared_expert.up_proj(h))
        h = h + l1.mlp.experts(h)
        return self.lm_head(h)


def test_qwen4_cookbook_lora_targets_exclusions_train_and_vllm_key_alignment(tmp_path):
    cookbook = _load_qwen4_cookbook()
    assert cookbook.MEMORY_EFFICIENT_INIT is True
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
    assert not leaked, f"Unexpected LoRA parameters on excluded Qwen4 branches: {leaked}"

    # Real forward + backward step produces finite non-zero gradients on all trainable LoRA adapters.
    x = torch.randn(2, 3, 16)
    loss = peft_model(x).square().mean()
    loss.backward()
    assert torch.isfinite(loss)
    zero_grad = [
        n for n, p in peft_model.named_parameters() if p.requires_grad and (p.grad is None or p.grad.abs().sum() == 0)
    ]
    # lora_A has zero grad at step 0 because lora_B initializes to 0; check lora_B all got non-zero grads.
    lora_b_zero = [n for n in zero_grad if 'lora_B' in n]
    assert not lora_b_zero, f"Expected non-zero step-1 grads on all lora_B adapters, missing: {lora_b_zero}"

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
        'q_proj',
        'k_proj',
        'v_proj',
        'o_proj',
        'in_proj_qkv',
        'in_proj_z',
        'in_proj_b',
        'in_proj_a',
        'out_proj',
        'gate_proj',
        'up_proj',
        'down_proj',
        'experts',
        'base_layer',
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
        assert tuple(f.get_tensor(f"{l0_exp}.base_layer.lora_A.weight").shape) == (16, 16)
        assert tuple(f.get_tensor(f"{l0_exp}.base_layer.lora_B.weight").shape) == (16, 16)
        down_a_shape = tuple(f.get_tensor(f"{l0_exp}.lora_A.weight").shape)
        down_b_shape = tuple(f.get_tensor(f"{l0_exp}.lora_B.weight").shape)
        assert down_a_shape in {(16, 8), (16, 16)}
        assert down_b_shape == (16, 16) if down_a_shape == (16, 8) else down_b_shape in {(8, 16), (16, 8)}
        for k in keys:
            assert k.startswith('base_model.model.model.language_model.layers.'), f"Unexpected prefix: {k}"
            stripped = k.removeprefix('base_model.model.')
            mapped = stripped.replace('model.language_model.', 'language_model.model.', 1)
            assert mapped.startswith('language_model.model.layers.')
            mod_path = mapped.rsplit('.lora_', 1)[0]
            leaf = mod_path.rsplit('.', 1)[-1]
            assert leaf in valid_leaf_targets, f"Unmapped Qwen4 LoRA leaf {leaf!r} from {k}"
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


def _make_transformers_harness(
    model: nn.Module,
    strategy: NativeFSDPStrategy,
    *,
    adapter_name: str = '',
    enable_ep: bool = False,
):
    """Build a minimal real TransformersModel instance sharing its actual lifecycle methods."""
    wrapper = object.__new__(TransformersModel)
    nn.Module.__init__(wrapper)
    wrapper.model = model
    wrapper.strategy = strategy
    wrapper.device_mesh = strategy.device_mesh
    wrapper.hf_config = getattr(model, 'config', SimpleNamespace(tie_word_embeddings=False))
    wrapper.model_arch = {'language_model': [], 'vision_tower': [], 'aligner': []}
    wrapper._model_wrapped = False
    wrapper._model_loader = None
    wrapper._enable_expert_parallel = enable_ep
    wrapper._expert_parallel_applied = False
    wrapper._expert_parallel_config = {'enabled': enable_ep} if enable_ep else None
    wrapper._enable_sp = False
    wrapper.sp_strategy = None
    wrapper.active_group = adapter_name
    group = OptimizerGroup()
    group.adapter_name = adapter_name
    wrapper.optimizer_group = {adapter_name: group}
    wrapper._ensure_optimizer_dp_groups = lambda: None
    wrapper._ensure_sp_strategy = lambda: None
    wrapper._ensure_gdn_padding_free_patch = lambda: None
    wrapper.register_mm_forward_hook = lambda _group: None
    return wrapper


def _get_ple_ngram_module(model: nn.Module) -> nn.Module:
    inner = model.base_model.model if hasattr(model, 'base_model') else model
    return inner.model.language_model.layers[0].ple.ple_embedding.ngram_embedding


@pytest.mark.parametrize('env_var', ['NGRAM_EMBEDDING_CPU_OFFLOAD', 'PLE_CPU_OFFLOAD'])
def test_transformers_lifecycle_ple_offload_env_set_optimizer_and_rebind(monkeypatch, env_var):
    """Full lifecycle: TransformersModel.set_optimizer -> _lazy_wrap_model -> wrap_model -> _rebind_optimizer."""
    from twinkle import DeviceMesh, Platform

    monkeypatch.delenv('NGRAM_EMBEDDING_CPU_OFFLOAD', raising=False)
    monkeypatch.delenv('PLE_CPU_OFFLOAD', raising=False)
    monkeypatch.setenv(env_var, '1')

    torch.manual_seed(7)
    model = _ToyQwen4MoeForConditionalGeneration()
    ple_before = _get_ple_ngram_module(model).weight.detach().clone()
    assert _get_ple_ngram_module(model).weight.requires_grad

    mesh = DeviceMesh.from_sizes(fsdp_size=1, device_type='cpu')
    strategy = NativeFSDPStrategy(device_mesh=mesh, mixed_precision='no', enable_ep=False)
    wrapper = _make_transformers_harness(model, strategy, adapter_name='')

    with patch.object(Platform, 'get_local_device', return_value='cpu'):
        # 1) set_optimizer runs BEFORE _lazy_wrap_model (exact production ordering).
        wrapper.set_optimizer('AdamW', lr=1e-2, foreach=False)
        opt = wrapper.optimizer_group[''].optimizer
        recorded_names = [n for g in opt.param_groups for n in g['param_names']]
        assert not any('ngram_embedding' in n for n in recorded_names)
        assert not _get_ple_ngram_module(wrapper.model).weight.requires_grad

        # 2) _lazy_wrap_model pins PLE into HostEmbedding and rebinds optimizer cleanly.
        wrapper._lazy_wrap_model()

    host_emb = _get_ple_ngram_module(wrapper.model)
    assert isinstance(host_emb, HostEmbedding)
    assert host_emb.weight.device.type == 'cpu'
    torch.testing.assert_close(host_emb.weight, ple_before, rtol=0, atol=0)

    # 3) Real forward/backward/step exercises HostEmbedding lookup & proves gradient isolation.
    val_proj_before = wrapper.model.model.language_model.layers[0].ple.value_proj.weight.detach().clone()
    ids = torch.tensor([[1, 7, 3], [4, 2, 9]], dtype=torch.long)
    torch.testing.assert_close(host_emb(ids), torch.nn.functional.embedding(ids, ple_before), rtol=0, atol=0)

    x = torch.randn(2, 3, 16)
    loss = wrapper.model(x, input_ids=ids).square().mean()
    loss.backward()
    assert host_emb.weight.grad is None
    wrapper.optimizer_group[''].optimizer.step()

    # Downstream value_proj updated; host-pinned PLE table stays bit-for-bit untouched.
    assert not torch.equal(wrapper.model.model.language_model.layers[0].ple.value_proj.weight, val_proj_before)
    torch.testing.assert_close(host_emb.weight, ple_before, rtol=0, atol=0)


def test_rebind_optimizer_drops_host_pinned_ple_and_rejects_missing_trainable(monkeypatch):
    """_rebind_optimizer must prune newly pinned HostEmbedding names without masking real missing params."""
    from twinkle import DeviceMesh, Platform

    monkeypatch.delenv('NGRAM_EMBEDDING_CPU_OFFLOAD', raising=False)
    monkeypatch.delenv('PLE_CPU_OFFLOAD', raising=False)

    torch.manual_seed(11)
    model = _ToyQwen4MoeForConditionalGeneration()
    mesh = DeviceMesh.from_sizes(fsdp_size=1, device_type='cpu')
    strategy = NativeFSDPStrategy(device_mesh=mesh, mixed_precision='no', enable_ep=False)
    wrapper = _make_transformers_harness(model, strategy, adapter_name='')

    # Build optimizer BEFORE env override is enabled so ngram_embedding.weight IS recorded in param_names.
    wrapper.set_optimizer('AdamW', lr=1e-2, foreach=False)
    opt = wrapper.optimizer_group[''].optimizer
    before_names = [n for g in opt.param_groups for n in g['param_names']]
    assert any(n.endswith('ple_embedding.ngram_embedding.weight') for n in before_names)

    # Now enable offload before lazy wrap — wrap_model pins ngram_embedding and _rebind_optimizer must not crash.
    monkeypatch.setenv('NGRAM_EMBEDDING_CPU_OFFLOAD', '1')
    with patch.object(Platform, 'get_local_device', return_value='cpu'):
        wrapper._lazy_wrap_model()

    rebound_opt = wrapper.optimizer_group[''].optimizer
    assert isinstance(_get_ple_ngram_module(wrapper.model), HostEmbedding)
    for group in rebound_opt.param_groups:
        assert len(group['params']) == len(group['param_names'])
        assert not any('ngram_embedding' in n for n in group['param_names'])

    # Step succeeds cleanly after pruning.
    x = torch.randn(2, 3, 16)
    wrapper.model(x).square().mean().backward()
    rebound_opt.step()

    # Negative check: a genuinely missing trainable parameter must STILL raise RuntimeError.
    broken_model = _ToyQwen4MoeForConditionalGeneration()
    first_param = next(iter(broken_model.parameters()))
    broken_opt = torch.optim.AdamW(
        [{
            'params': [first_param],
            'param_names': ['model.language_model.layers.0.missing_trainable.weight']
        }],
        lr=1e-3,
        foreach=False,
    )
    broken_strategy = NativeFSDPStrategy(device_mesh=mesh, mixed_precision='no', enable_ep=False)
    with patch.object(Platform, 'get_local_device', return_value='cpu'):
        with pytest.raises(RuntimeError, match='missing_trainable'):
            broken_strategy.wrap_model(broken_model, broken_opt)


def _distributed_ple_lifecycle_worker(rank: int, tmpdir: str, memory_efficient_init: bool, mode: str, use_shm: bool):
    import torch.distributed as dist
    from accelerate import init_empty_weights

    from twinkle import DeviceGroup, DeviceMesh, Platform, initialize
    from twinkle.model.transformers.strategy import native_fsdp
    from twinkle.utils.framework import Torch

    os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE='2', LOCAL_WORLD_SIZE='2', TWINKLE_MODE='local')
    os.environ.pop('NGRAM_EMBEDDING_CPU_OFFLOAD', None)
    os.environ.pop('PLE_CPU_OFFLOAD', None)
    os.environ['TWINKLE_PLE_SHM'] = '1' if use_shm else '0'
    if mode == 'full_offload':
        os.environ['NGRAM_EMBEDDING_CPU_OFFLOAD'] = '1'

    dist.init_process_group(
        'gloo',
        init_method=f"file://{tmpdir}/pg",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=45),
    )
    try:
        mesh = DeviceMesh.from_sizes(world_size=2, fsdp_size=2, device_type='cpu')
        with (
                patch.object(Platform, 'get_local_device', return_value='cpu'),
                patch.object(Platform, 'device_backend', return_value='gloo'),
                patch.object(Torch, '_device_module', return_value=None),
        ):
            initialize(
                mode='local',
                global_device_mesh=mesh,
                groups=[DeviceGroup(name='default', ranks=[0, 1], device_type='cpu')],
            )
            torch.manual_seed(123)
            if memory_efficient_init and rank != 0:
                with init_empty_weights(include_buffers=False):
                    base = _ToyQwen4MoeForConditionalGeneration()
            else:
                base = _ToyQwen4MoeForConditionalGeneration()

            expected_ple = [_get_ple_ngram_module(base).weight.detach().cpu().clone() if rank == 0 else None]
            dist.broadcast_object_list(expected_ple, src=0)
            ple_ref = expected_ple[0]

            if mode == 'lora':
                cookbook = _load_qwen4_cookbook()
                lora_cfg = cookbook._build_lora_config(lora_r=4, lora_alpha=16, enable_ep=False)
                torch.manual_seed(55 + rank)
                model: nn.Module = get_peft_model(base, lora_cfg)
                adapter_name = 'default'
            else:
                model = base
                adapter_name = ''

            if memory_efficient_init and rank != 0:
                assert _get_ple_ngram_module(model).weight.is_meta

            strategy = NativeFSDPStrategy(
                device_mesh=mesh,
                mixed_precision='no',
                memory_efficient_init=memory_efficient_init,
                enable_ep=False,
            )
            wrapper = _make_transformers_harness(model, strategy, adapter_name=adapter_name)

            # Real TransformersModel.set_optimizer BEFORE _lazy_wrap_model.
            wrapper.set_optimizer('AdamW', lr=1e-2, foreach=False)
            opt_before = wrapper.optimizer_group[adapter_name].optimizer
            names_before = [n for g in opt_before.param_groups for n in g['param_names']]
            if mode in ('lora', 'full_offload'):
                assert not any('ngram_embedding' in n for n in names_before)
            else:
                # Late env override: PLE weight WAS recorded in optimizer before wrap_model().
                assert any('ngram_embedding' in n for n in names_before)
                os.environ['PLE_CPU_OFFLOAD'] = '1'

            # Spy on _broadcast_sharded_state_dict to prove PLE tables NEVER enter FSDP/HBM broadcast.
            seen_broadcast_keys: list[str] = []
            orig_broadcast = native_fsdp._broadcast_sharded_state_dict

            def _spy_broadcast(mod, *args, **kwargs):
                seen_broadcast_keys.extend(mod.state_dict().keys())
                return orig_broadcast(mod, *args, **kwargs)

            with patch.object(native_fsdp, '_broadcast_sharded_state_dict', side_effect=_spy_broadcast):
                wrapper._lazy_wrap_model()

            # Zero PLE keys ever reached _broadcast_sharded_state_dict (0 bytes HBM).
            assert not any('ngram_embedding' in k for k in seen_broadcast_keys)
            # Zero leaked /dev/shm temporary files.
            if os.path.isdir('/dev/shm'):
                assert not [p for p in os.listdir('/dev/shm') if p.startswith('twinkle_ple_')]

            # Both ranks hold a materialized CPU HostEmbedding identical to rank 0's table.
            host_emb = _get_ple_ngram_module(wrapper.model)
            assert isinstance(host_emb, HostEmbedding)
            assert not host_emb.weight.is_meta
            assert host_emb.weight.device.type == 'cpu'
            assert not host_emb.weight.requires_grad
            torch.testing.assert_close(host_emb.weight, ple_ref, rtol=0, atol=0)

            opt = wrapper.optimizer_group[adapter_name].optimizer
            for group in opt.param_groups:
                assert len(group['params']) == len(group['param_names'])
                assert not any('ngram_embedding' in n for n in group['param_names'])
                assert all(not p.is_meta for p in group['params'])

            # Real forward + backward + optimizer.step() on FSDP2-wrapped model with HostEmbedding.
            ids = torch.tensor([[rank, 5, 11], [3, 8, 2]], dtype=torch.long)
            torch.testing.assert_close(host_emb(ids), torch.nn.functional.embedding(ids, ple_ref), rtol=0, atol=0)

            torch.manual_seed(99 + rank)
            x = torch.randn(2, 3, 16)
            loss = wrapper.model(x, input_ids=ids).square().mean()
            assert torch.isfinite(loss)
            loss.backward()
            assert host_emb.weight.grad is None

            trainable_before = {
                n: (p.to_local().detach().clone() if hasattr(p, 'to_local') else p.detach().clone())
                for n, p in wrapper.model.named_parameters() if p.requires_grad
            }
            opt.step()
            opt.zero_grad(set_to_none=True)

            # At least one trainable parameter updated, while HostEmbedding stays frozen and bit-exact.
            updated = any(not torch.equal(
                p.to_local().detach() if hasattr(p, 'to_local') else p.detach(),
                trainable_before[n],
            ) for n, p in wrapper.model.named_parameters() if p.requires_grad)
            assert updated
            torch.testing.assert_close(host_emb.weight, ple_ref, rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


def _spawn_2rank(fn, args, timeout_s: int = 90):
    context = torch.multiprocessing.spawn(fn, args=args, nprocs=2, join=False)
    try:
        deadline = time.monotonic() + timeout_s
        while not context.join(timeout=1):
            if time.monotonic() >= deadline:
                pytest.fail(f"2-rank distributed test {fn.__name__} timed out after {timeout_s}s")
    finally:
        for process in context.processes:
            if process.is_alive():
                process.terminate()
            process.join(timeout=5)


@pytest.mark.parametrize(
    'memory_efficient_init,mode,use_shm',
    [
        (True, 'lora', True),
        (True, 'full_offload', False),
        (False, 'full_late_env', True),
    ],
    ids=['use_meta_lora_shm', 'use_meta_full_offload_gloo_fallback', 'non_meta_late_ple_offload_rebind'],
)
def test_distributed_fsdp2_ple_host_pin_lifecycle(tmp_path, memory_efficient_init, mode, use_shm):
    _spawn_2rank(_distributed_ple_lifecycle_worker, (str(tmp_path), memory_efficient_init, mode, use_shm))


def _distributed_ep_param_wrapper_sync_worker(rank: int, tmpdir: str):
    import torch.distributed as dist
    from accelerate import init_empty_weights

    from twinkle import DeviceGroup, DeviceMesh, Platform, initialize
    from twinkle.model.transformers.moe import apply_expert_parallel
    from twinkle.utils.framework import Torch

    os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE='2', LOCAL_WORLD_SIZE='2', TWINKLE_MODE='local')
    os.environ.pop('NGRAM_EMBEDDING_CPU_OFFLOAD', None)
    os.environ.pop('PLE_CPU_OFFLOAD', None)

    dist.init_process_group(
        'gloo',
        init_method=f"file://{tmpdir}/pg",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=45),
    )
    try:
        mesh = DeviceMesh.from_sizes(world_size=2, fsdp_size=2, ep_size=2, ep_fsdp_size=1, device_type='cpu')
        with (
                patch.object(Platform, 'get_local_device', return_value='cpu'),
                patch.object(Platform, 'device_backend', return_value='gloo'),
                patch.object(Torch, '_device_module', return_value=None),
        ):
            initialize(
                mode='local',
                global_device_mesh=mesh,
                groups=[DeviceGroup(name='default', ranks=[0, 1], device_type='cpu')],
            )
            torch.manual_seed(77)
            if rank == 0:
                base = _ToyQwen4MoeForConditionalGeneration(hidden=16, num_experts=4, moe_inter=8)
                orig_gate_up = base.model.language_model.layers[0].mlp.experts.gate_up_proj.detach().clone()
                orig_down = base.model.language_model.layers[0].mlp.experts.down_proj.detach().clone()
                orig_ple = _get_ple_ngram_module(base).weight.detach().clone()
            else:
                with init_empty_weights(include_buffers=False):
                    base = _ToyQwen4MoeForConditionalGeneration(hidden=16, num_experts=4, moe_inter=8)
                orig_gate_up = orig_down = orig_ple = None

            ref_holder = [orig_gate_up, orig_down, orig_ple]
            dist.broadcast_object_list(ref_holder, src=0)
            orig_gate_up, orig_down, orig_ple = ref_holder

            strategy = NativeFSDPStrategy(
                device_mesh=mesh,
                mixed_precision='no',
                memory_efficient_init=True,
                enable_ep=True,
                ep_size=2,
            )
            # Capture pre-EP full weights on rank 0, apply EP (2 experts/rank), then add ParamWrapper LoRA.
            strategy.capture_pre_ep_state_if_needed(base, enable_ep=True)
            apply_expert_parallel(
                base,
                mesh,
                config={
                    'enabled': True,
                    'router_dtype': 'fp32',
                    'keep_router_logits': False
                },
                ep_fsdp_device_mesh=strategy.ep_fsdp_device_mesh,
            )

            cookbook = _load_qwen4_cookbook()
            lora_cfg = cookbook._build_lora_config(lora_r=4, lora_alpha=16, enable_ep=True)
            torch.manual_seed(200 + rank)
            peft_model = get_peft_model(base, lora_cfg)

            wrapper = _make_transformers_harness(peft_model, strategy, adapter_name='default', enable_ep=True)
            wrapper._expert_parallel_applied = True
            wrapper.set_optimizer('AdamW', lr=1e-3, foreach=False)
            wrapper._lazy_wrap_model()

            # Verify PLE stayed host-pinned on CPU alongside EP + memory_efficient_init=True!
            host_emb = _get_ple_ngram_module(wrapper.model)
            assert isinstance(host_emb, HostEmbedding)
            assert host_emb.weight.device.type == 'cpu'
            torch.testing.assert_close(host_emb.weight, orig_ple, rtol=0, atol=0)
            # Pre-EP snapshot was released after wrap_model() to prevent rank-0 CPU RAM leak.
            assert strategy._rank0_pre_ep_full_state_dict is None

            # Populate deterministic non-zero rank-distinct lora_B values on EP-sharded ParamWrapper experts.
            l0_exp = wrapper.model.base_model.model.model.language_model.layers[0].mlp.experts
            with torch.no_grad():
                l0_exp.base_layer.lora_A['default'].weight.fill_(0.5 + 0.1 * rank)
                l0_exp.base_layer.lora_B['default'].weight.fill_(1.0 + rank)
                l0_exp.lora_A['default'].weight.fill_(0.25 + 0.1 * rank)
                l0_exp.lora_B['default'].weight.fill_(2.0 + rank)

            # 1) LoRA-only online sync (_get_weight_generator): EP ParamWrapper tensors must be full E*r, not E/2*r!
            local_down_a_shape = tuple(l0_exp.lora_A['default'].weight.shape)
            local_down_b_shape = tuple(l0_exp.lora_B['default'].weight.shape)
            lora_synced = dict(
                wrapper._get_weight_generator(adapter_name='default', base_sync_done=True, merge_and_sync=False))
            prefix = 'model.language_model.layers.0.mlp.experts'
            # 4 total experts * r=4 => 16 along the expert-packed dimension (dim 0 for lora_A, dim 1 for lora_B).
            assert tuple(lora_synced[f"{prefix}.base_layer.lora_A.weight"].shape) == (16, 16)
            assert tuple(lora_synced[f"{prefix}.base_layer.lora_B.weight"].shape) == (16, 16)
            assert tuple(lora_synced[f"{prefix}.lora_A.weight"].shape) == (
                local_down_a_shape[0] * 2,
                local_down_a_shape[1],
            )
            assert tuple(lora_synced[f"{prefix}.lora_B.weight"].shape) == (
                local_down_b_shape[0],
                local_down_b_shape[1] * 2,
            )
            assert lora_synced[f"{prefix}.lora_A.weight"].shape[0] == 16
            assert lora_synced[f"{prefix}.lora_B.weight"].shape[1] == 16
            # Verify rank 0 and rank 1 slices landed in the two halves cleanly for both gate_up_proj and down_proj.
            torch.testing.assert_close(lora_synced[f"{prefix}.base_layer.lora_A.weight"][:8], torch.full((8, 16), 0.5))
            torch.testing.assert_close(lora_synced[f"{prefix}.base_layer.lora_A.weight"][8:], torch.full((8, 16), 0.6))
            torch.testing.assert_close(lora_synced[f"{prefix}.base_layer.lora_B.weight"][:, :8], torch.full((16, 8),
                                                                                                            1.0))
            torch.testing.assert_close(lora_synced[f"{prefix}.base_layer.lora_B.weight"][:, 8:], torch.full((16, 8),
                                                                                                            2.0))
            torch.testing.assert_close(lora_synced[f"{prefix}.lora_A.weight"][:8], torch.full(local_down_a_shape, 0.25))
            torch.testing.assert_close(lora_synced[f"{prefix}.lora_A.weight"][8:], torch.full(local_down_a_shape, 0.35))
            torch.testing.assert_close(lora_synced[f"{prefix}.lora_B.weight"][:, :8],
                                       torch.full(local_down_b_shape, 2.0))
            torch.testing.assert_close(lora_synced[f"{prefix}.lora_B.weight"][:, 8:],
                                       torch.full(local_down_b_shape, 3.0))

            # 2) Merged online sync (_get_weight_generator): EP base experts must be full num_experts=4
            # with merged LoRA deltas.
            merged_synced = dict(
                wrapper._get_weight_generator(adapter_name='default', base_sync_done=True, merge_and_sync=True))
            assert tuple(merged_synced[f"{prefix}.gate_up_proj"].shape) == tuple(orig_gate_up.shape)
            assert tuple(merged_synced[f"{prefix}.down_proj"].shape) == tuple(orig_down.shape)
            assert not torch.allclose(merged_synced[f"{prefix}.gate_up_proj"], orig_gate_up)
            assert not torch.allclose(merged_synced[f"{prefix}.down_proj"], orig_down)
    finally:
        dist.destroy_process_group()


def test_distributed_ep_param_wrapper_online_weight_sync(tmp_path):
    _spawn_2rank(_distributed_ep_param_wrapper_sync_worker, (str(tmp_path), ))
