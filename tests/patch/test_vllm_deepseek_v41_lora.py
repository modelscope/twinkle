# Copyright (c) ModelScope Contributors. All rights reserved.
"""Behavioral CPU unit tests for DeepSeek-V4.1 LoRA <-> vLLM-Ascend Phase 1 bridge."""
import asyncio
import contextlib
import importlib.util
import os
import socket
import sys
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType, SimpleNamespace

import json
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn

REPO_ROOT = Path(__file__).resolve().parents[2]


def _install_fake_vllm_lora_modules(monkeypatch, *, peft_helper_cls, lora_model_cls, manager_cls):
    """Install minimal fake vllm.lora modules in sys.modules for isolated CPU testing."""
    vllm_mod = ModuleType('vllm')
    vllm_lora = ModuleType('vllm.lora')
    worker_manager_mod = ModuleType('vllm.lora.worker_manager')
    worker_manager_mod.LRUCacheWorkerLoRAManager = manager_cls
    lora_model_mod = ModuleType('vllm.lora.lora_model')
    lora_model_mod.LoRAModel = lora_model_cls
    models_mod = ModuleType('vllm.lora.models')
    models_mod.LoRAModel = lora_model_cls
    utils_mod = ModuleType('vllm.lora.utils')
    utils_mod.get_adapter_absolute_path = lambda path: path
    peft_helper_mod = ModuleType('vllm.lora.peft_helper')
    peft_helper_mod.PEFTHelper = peft_helper_cls
    tok_group_mod = ModuleType('vllm.transformers_utils.tokenizer_group')

    class _FakeTokenizerGroup:

        def get_lora_tokenizer(self, lora_request):
            return None

    tok_group_mod.TokenizerGroup = _FakeTokenizerGroup

    monkeypatch.setitem(sys.modules, 'vllm', vllm_mod)
    monkeypatch.setitem(sys.modules, 'vllm.lora', vllm_lora)
    monkeypatch.setitem(sys.modules, 'vllm.lora.worker_manager', worker_manager_mod)
    monkeypatch.setitem(sys.modules, 'vllm.lora.lora_model', lora_model_mod)
    monkeypatch.setitem(sys.modules, 'vllm.lora.models', models_mod)
    monkeypatch.setitem(sys.modules, 'vllm.lora.utils', utils_mod)
    monkeypatch.setitem(sys.modules, 'vllm.lora.peft_helper', peft_helper_mod)
    monkeypatch.setitem(sys.modules, 'vllm.transformers_utils.tokenizer_group', tok_group_mod)


# ---------------------------------------------------------------------------
# W1a: TensorLoRARequest compatibility & patched_load_adapter
# ---------------------------------------------------------------------------


def test_tensor_lora_request_supports_msgspec_dataclass_and_object_bases():
    msgspec = pytest.importorskip('msgspec')
    from twinkle.patch.vllm_lora_weights import _build_tensor_lora_request_cls

    class NewMsgspecLoRARequest(msgspec.Struct, omit_defaults=True, array_like=True):
        lora_name: str
        lora_int_id: int
        lora_path: str = ''
        load_inplace: bool = False
        is_3d_lora_weight: bool = False

    class LegacyMsgspecLoRARequest(msgspec.Struct, omit_defaults=True, array_like=True):
        lora_name: str
        lora_int_id: int
        lora_path: str = ''

    class MidMsgspecLoRARequest(msgspec.Struct, omit_defaults=True, array_like=True):
        lora_name: str
        lora_int_id: int
        lora_path: str = ''
        load_inplace: bool = False

    @dataclass
    class LegacyDataclassLoRARequest:
        lora_name: str
        lora_int_id: int
        lora_path: str = ''

    @dataclass
    class DataclassLoRARequest:
        lora_name: str
        lora_int_id: int
        lora_path: str = ''
        load_inplace: bool = False

    for base_cls in (
        NewMsgspecLoRARequest,
        MidMsgspecLoRARequest,
        LegacyMsgspecLoRARequest,
        DataclassLoRARequest,
        LegacyDataclassLoRARequest,
        object,
    ):
        req_cls = _build_tensor_lora_request_cls(base_cls)
        req_default = req_cls(
            lora_name='adapter',
            lora_int_id=1,
            lora_path='/tmp/adapter',
            peft_config={'r': 8},
            lora_tensors={'w': torch.zeros(2, 2)},
            load_inplace=True,
        )
        assert isinstance(req_default, base_cls)
        assert req_default.load_inplace is True
        assert req_default.is_3d_lora_weight is False
        assert req_default.config == {'r': 8}
        assert req_default.embeddings is None

        req_3d = req_cls(
            lora_name='adapter_3d',
            lora_int_id=2,
            lora_path='/tmp/adapter_3d',
            peft_config={'r': 8},
            lora_tensors={'w': torch.zeros(2, 8, 4)},
            load_inplace=True,
            is_3d_lora_weight=True,
        )
        assert isinstance(req_3d, base_cls)
        assert req_3d.load_inplace is True
        assert req_3d.is_3d_lora_weight is True

        req_minimal = req_cls(lora_name='minimal', lora_int_id=4, lora_path='/tmp/min')
        assert req_minimal.load_inplace is False
        assert req_minimal.is_3d_lora_weight is False

    # Also verify the live module-level TensorLoRARequest bound against the installed LoRARequest.
    from twinkle.patch.vllm_lora_weights import LoRARequest, TensorLoRARequest

    live_req = TensorLoRARequest(
        lora_name='live',
        lora_int_id=3,
        lora_path='/tmp/live',
        peft_config={'r': 8},
        lora_tensors={'w': torch.zeros(2, 8, 4)},
        load_inplace=True,
        is_3d_lora_weight=True,
    )
    assert isinstance(live_req, LoRARequest)
    assert live_req.is_3d_lora_weight is True


def test_patched_load_adapter_forwards_deepseek_v41_fields_and_validates_3d(monkeypatch):
    from twinkle.patch.vllm_lora_weights import TensorLoRARequest, VLLMLoraWeights

    captured = {}
    validated_states = []

    class FakePEFTHelper:

        @classmethod
        def from_dict(cls, cfg):
            captured['peft_config'] = dict(cfg)
            return SimpleNamespace(validate_legal=lambda lora_cfg: captured.setdefault('validated_legal', True))

        @classmethod
        def from_local_dir(cls, lora_path, max_pos):
            captured['local_dir_args'] = (lora_path, max_pos)
            return SimpleNamespace(validate_legal=lambda lora_cfg: captured.setdefault('validated_legal', True))

    class ModernLoRAModel:

        @classmethod
        def from_lora_tensors(
            cls,
            *,
            lora_model_id,
            tensors,
            peft_helper,
            device='cpu',
            dtype=None,
            model_vocab_size=None,
            weights_mapper=None,
            skip_prefixes=None,
            expected_lora_modules=None,
            moe_ep_spec=None,
            unsupported_lora_modules=None,
        ):
            captured['from_lora_tensors'] = {
                'lora_model_id': lora_model_id,
                'tensors': tensors,
                'weights_mapper': weights_mapper,
                'skip_prefixes': skip_prefixes,
                'expected_lora_modules': expected_lora_modules,
                'moe_ep_spec': moe_ep_spec,
                'unsupported_lora_modules': unsupported_lora_modules,
            }
            return SimpleNamespace(is_3d_lora_weight=False)

        @classmethod
        def from_local_checkpoint(
            cls,
            lora_dir,
            expected_lora_modules,
            *,
            peft_helper,
            lora_model_id=None,
            device='cpu',
            dtype=None,
            model_vocab_size=None,
            weights_mapper=None,
            skip_prefixes=None,
            moe_ep_spec=None,
            unsupported_lora_modules=None,
        ):
            captured['from_local_checkpoint'] = {
                'lora_dir': lora_dir,
                'expected_lora_modules': expected_lora_modules,
                'weights_mapper': weights_mapper,
                'skip_prefixes': skip_prefixes,
                'moe_ep_spec': moe_ep_spec,
                'unsupported_lora_modules': unsupported_lora_modules,
            }
            return SimpleNamespace(is_3d_lora_weight=False)

    class FakeManager:

        def _load_adapter(self, lora_request):
            raise AssertionError('original _load_adapter should be replaced')

    _install_fake_vllm_lora_modules(
        monkeypatch,
        peft_helper_cls=FakePEFTHelper,
        lora_model_cls=ModernLoRAModel,
        manager_cls=FakeManager,
    )
    VLLMLoraWeights()(None)

    renamed_mapper = object()
    unstacked_mapper = object()

    class DualMapper:

        def get_rename_mapper(self):
            return renamed_mapper

        def get_unstacked_mapper(self):
            return unstacked_mapper

    ep_spec = object()
    unsupported_mods = {'language_model.model.layers.0.self_attn.wo_a'}
    fake_model = SimpleNamespace(
        hf_to_vllm_mapper=DualMapper(),
        lora_skip_prefixes=['vision.', 'aligner.'],
    )
    manager = FakeManager()
    manager._lora_model_cls = ModernLoRAModel
    manager.max_position_embeddings = 32768
    manager.vocab_size = 128000
    manager.lora_config = SimpleNamespace(lora_dtype=torch.bfloat16)
    manager._adapter_manager = SimpleNamespace(
        supported_lora_modules=['wq_a', 'gate_up_proj', 'experts'],
        packed_modules_mapping={
            'gate_up_proj': ['gate_proj', 'up_proj'],
            'experts': ['gate_proj', 'up_proj', 'down_proj'],
        },
        model=fake_model,
        moe_ep_load_spec=ep_spec,
        unsupported_lora_modules=unsupported_mods,
        _validate_moe_lora_format=lambda lora: validated_states.append(lora.is_3d_lora_weight),
    )

    caller_peft_cfg = {'r': 8, 'lora_alpha': 32}
    tensor_req = TensorLoRARequest(
        lora_name='dsv41_3d',
        lora_int_id=111,
        lora_path='twinkle_lora_path',
        peft_config=caller_peft_cfg,
        lora_tensors={'model.layers.0.mlp.experts.lora_A.weight': torch.zeros(4, 8, 16)},
        load_inplace=True,
        is_3d_lora_weight=True,
    )
    loaded = manager._load_adapter(tensor_req)

    assert 'vllm_max_position_embeddings' not in caller_peft_cfg
    assert captured['peft_config']['vllm_max_position_embeddings'] == 32768
    call = captured['from_lora_tensors']
    assert call['weights_mapper'] is renamed_mapper
    assert call['skip_prefixes'] == ['vision.', 'aligner.']
    assert isinstance(call['expected_lora_modules'], set)
    assert 'experts' in call['expected_lora_modules']
    assert {'gate_proj', 'up_proj', 'down_proj', 'wq_a'}.issubset(call['expected_lora_modules'])
    assert call['moe_ep_spec'] is ep_spec
    assert call['unsupported_lora_modules'] == unsupported_mods
    assert loaded.is_3d_lora_weight is True
    assert validated_states == [True]

    # Also verify non-TensorLoRARequest (disk checkpoint) path + get_unstacked_mapper fallback.
    fake_model.hf_to_vllm_mapper = SimpleNamespace(get_unstacked_mapper=lambda: unstacked_mapper)
    disk_req = SimpleNamespace(lora_int_id=112, lora_path='/adapters/dsv41', is_3d_lora_weight=True)
    loaded_disk = manager._load_adapter(disk_req)
    disk_call = captured['from_local_checkpoint']
    assert disk_call['lora_dir'] == '/adapters/dsv41'
    assert 'experts' in disk_call['expected_lora_modules']
    assert disk_call['weights_mapper'] is unstacked_mapper
    assert disk_call['skip_prefixes'] == ['vision.', 'aligner.']
    assert disk_call['moe_ep_spec'] is ep_spec
    assert disk_call['unsupported_lora_modules'] == unsupported_mods
    assert loaded_disk.is_3d_lora_weight is True
    assert validated_states == [True, True]

    # Explicit vllm_max_position_embeddings in peft_config is preserved.
    explicit_req = TensorLoRARequest(
        lora_name='explicit_pos',
        lora_int_id=113,
        lora_path='twinkle_lora_path',
        peft_config={'r': 8, 'vllm_max_position_embeddings': 4096},
        lora_tensors={'model.layers.0.self_attn.wq_a.lora_A.weight': torch.zeros(8, 16)},
        load_inplace=True,
        is_3d_lora_weight=False,
    )
    loaded_explicit = manager._load_adapter(explicit_req)
    assert captured['peft_config']['vllm_max_position_embeddings'] == 4096
    assert loaded_explicit.is_3d_lora_weight is False
    assert validated_states == [True, True, False]


def test_patched_load_adapter_omits_unsupported_kwargs_on_legacy_vllm(monkeypatch):
    from twinkle.patch.vllm_lora_weights import TensorLoRARequest, VLLMLoraWeights

    calls = []

    class FakePEFTHelper:

        @classmethod
        def from_dict(cls, cfg):
            return SimpleNamespace(validate_legal=lambda _: None)

        @classmethod
        def from_local_dir(cls, lora_path, max_pos):
            return SimpleNamespace(validate_legal=lambda _: None)

    class LegacyLoRAModel:

        @classmethod
        def from_lora_tensors(
            cls,
            *,
            lora_model_id,
            tensors,
            peft_helper,
            device='cpu',
            dtype=None,
            model_vocab_size=None,
            weights_mapper=None,
        ):
            calls.append(('tensors', lora_model_id))
            return SimpleNamespace()

        @classmethod
        def from_local_checkpoint(
            cls,
            lora_dir,
            expected_lora_modules,
            *,
            peft_helper,
            lora_model_id=None,
            device='cpu',
            dtype=None,
            model_vocab_size=None,
            weights_mapper=None,
        ):
            calls.append(('checkpoint', lora_dir, set(expected_lora_modules)))
            return SimpleNamespace()

    class FakeManager:

        def _load_adapter(self, lora_request):
            raise AssertionError('original _load_adapter should be replaced')

    _install_fake_vllm_lora_modules(
        monkeypatch,
        peft_helper_cls=FakePEFTHelper,
        lora_model_cls=LegacyLoRAModel,
        manager_cls=FakeManager,
    )
    VLLMLoraWeights()(None)

    manager = FakeManager()
    manager._lora_model_cls = LegacyLoRAModel
    manager.max_position_embeddings = 8192
    manager.vocab_size = 32000
    manager.lora_config = SimpleNamespace(lora_dtype=torch.bfloat16)
    manager._adapter_manager = SimpleNamespace(
        supported_lora_modules=['wq_a', 'experts'],
        packed_modules_mapping={'experts': ['gate_proj', 'up_proj', 'down_proj']},
        model=SimpleNamespace(hf_to_vllm_mapper=None, lora_skip_prefixes=['vision.', 'aligner.']),
        moe_ep_load_spec=object(),
        unsupported_lora_modules={'wo_a'},
    )

    tensor_req = TensorLoRARequest(
        lora_name='legacy_tensor',
        lora_int_id=5,
        lora_path='twinkle_lora_path',
        peft_config={'r': 8},
        lora_tensors={'a': torch.zeros(2, 2)},
        load_inplace=True,
        is_3d_lora_weight=True,
    )
    loaded_tensor = manager._load_adapter(tensor_req)
    assert loaded_tensor.is_3d_lora_weight is True

    disk_req = SimpleNamespace(lora_int_id=6, lora_path='/adapters/legacy', is_3d_lora_weight=False)
    loaded_disk = manager._load_adapter(disk_req)
    assert loaded_disk.is_3d_lora_weight is False
    assert calls[0] == ('tensors', 5)
    assert calls[1][0] == 'checkpoint'
    assert 'experts' in calls[1][2]


# ---------------------------------------------------------------------------
# W1b: VLLMMoEWeights nested VL wrapper unwrapping
# ---------------------------------------------------------------------------


def test_vllm_moe_weights_unwraps_deepseek_v41_vl_wrapper(monkeypatch):
    from twinkle.patch import vllm_moe_loader
    from twinkle.patch.vllm_moe_loader import VLLMMoEWeights

    class FakeExperts(nn.Module):

        def __init__(self):
            super().__init__()
            self.w13_weight = nn.Parameter(torch.zeros(4, 8, 4))
            self.w2_weight = nn.Parameter(torch.zeros(4, 4, 4))
            self.weight_loader = lambda param, loaded: None

    class FakeLayer(nn.Module):

        def __init__(self):
            super().__init__()
            self.mlp = nn.Module()
            self.mlp.experts = FakeExperts()

    class FakeBackbone(nn.Module):

        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([FakeLayer(), FakeLayer()])

    class FakeAscendDeepseekV41LLMForCausalLM(nn.Module):

        def __init__(self):
            super().__init__()
            self.model = FakeBackbone()

    class FakeAscendDeepseekV41ForCausalLM(nn.Module):

        def __init__(self):
            super().__init__()
            self.language_model = FakeAscendDeepseekV41LLMForCausalLM()

    monkeypatch.setattr(
        vllm_moe_loader,
        'SUPPORTED_MOE_MODELS',
        [*vllm_moe_loader.SUPPORTED_MOE_MODELS, FakeAscendDeepseekV41ForCausalLM],
    )

    vl_model = FakeAscendDeepseekV41ForCausalLM()
    VLLMMoEWeights()(vl_model)

    for layer in vl_model.language_model.model.layers:
        expected_loader = layer.mlp.experts.weight_loader
        assert layer.mlp.experts.w13_weight.weight_loader is expected_loader
        assert layer.mlp.experts.w2_weight.weight_loader is expected_loader

    # Also verify ACLGraphWrapper-wrapped VL model unwraps cleanly.
    class FakeACLGraphWrapper:

        def __init__(self, runnable):
            self.runnable = runnable

    wrapped_vl = FakeACLGraphWrapper(FakeAscendDeepseekV41ForCausalLM())
    VLLMMoEWeights()(wrapped_vl)
    for layer in wrapped_vl.runnable.language_model.model.layers:
        expected_loader = layer.mlp.experts.weight_loader
        assert layer.mlp.experts.w13_weight.weight_loader is expected_loader
        assert layer.mlp.experts.w2_weight.weight_loader is expected_loader


# ---------------------------------------------------------------------------
# W2: infer_is_3d_lora_weight, worker extension, VLLMEngine._load_lora & guardrails
# ---------------------------------------------------------------------------


def test_infer_is_3d_lora_weight_rules(tmp_path):
    from twinkle.patch.vllm_lora_weights import infer_is_3d_lora_weight

    # Explicit boolean takes precedence over target_parameters / 3D tensors.
    assert infer_is_3d_lora_weight(
        peft_config={'is_3d_lora_weight': False, 'target_parameters': ['mlp.experts.gate_up_proj']},
        lora_tensors={'model.layers.0.mlp.experts.lora_A.weight': torch.zeros(4, 8, 16)},
    ) is False
    assert infer_is_3d_lora_weight(peft_config={'is_3d_lora_weight': True}) is True

    # target_parameters targeting experts -> True.
    assert infer_is_3d_lora_weight(
        peft_config={'target_parameters': ['mlp.experts.gate_up_proj', 'mlp.experts.down_proj']},
    ) is True

    # 3D tensor or PEFT ParamWrapper base_layer expert key -> True.
    assert infer_is_3d_lora_weight(
        lora_tensors={'model.layers.0.mlp.experts.lora_A.weight': torch.zeros(4, 8, 16)},
    ) is True
    assert infer_is_3d_lora_weight(
        lora_tensors={'model.layers.0.mlp.experts.base_layer.lora_A.weight': torch.zeros(32, 16)},
    ) is True

    # Disk adapter_config.json detection.
    dir_3d = tmp_path / 'adapter_3d'
    dir_3d.mkdir()
    (dir_3d / 'adapter_config.json').write_text(
        json.dumps({'r': 8, 'target_parameters': ['mlp.experts.gate_up_proj', 'mlp.experts.down_proj']}),
        encoding='utf-8',
    )
    assert infer_is_3d_lora_weight(lora_path=str(dir_3d)) is True

    dir_2d = tmp_path / 'adapter_2d'
    dir_2d.mkdir()
    (dir_2d / 'adapter_config.json').write_text(
        json.dumps({'r': 8, 'target_modules': ['wq_a', 'gate_proj', 'up_proj', 'down_proj']}),
        encoding='utf-8',
    )
    assert infer_is_3d_lora_weight(lora_path=str(dir_2d)) is False

    # 2D per-expert or dense LoRA tensors must stay False.
    assert infer_is_3d_lora_weight(
        peft_config={'target_modules': ['wq_a', 'gate_proj']},
        lora_tensors={
            'model.layers.0.self_attn.wq_a.lora_A.weight': torch.zeros(8, 16),
            'model.layers.0.mlp.experts.0.gate_proj.lora_A.weight': torch.zeros(8, 16),
        },
    ) is False

    # Non-MoE 3D Conv1d LoRA tensors (e.g. GatedDeltaNet / Qwen3.5 conv1d) must NOT be misclassified as 3D MoE.
    assert infer_is_3d_lora_weight(
        peft_config={'target_modules': ['conv1d']},
        lora_tensors={'model.layers.0.linear_attn.conv1d.lora_A.weight': torch.zeros(4, 16, 4)},
    ) is False


def test_worker_extension_load_weights_stamps_is_3d_lora_weight():
    from twinkle.sampler.vllm_sampler.vllm_worker_extension import TwinkleWorkerExtension

    added = []
    worker = object.__new__(TwinkleWorkerExtension)
    worker.add_lora = added.append

    worker._load_weights(
        weights=[
            ('model.layers.0.mlp.experts.base_layer.lora_A.default.weight', torch.zeros(4, 8, 16)),
            ('model.layers.0.mlp.experts.base_layer.lora_B.default.weight', torch.zeros(4, 32, 8)),
        ],
        peft_config={'r': 8, 'target_parameters': ['mlp.experts.gate_up_proj', 'mlp.experts.down_proj']},
        base_sync_done=True,
    )
    worker._load_weights(
        weights=[('model.layers.0.self_attn.wq_a.lora_A.default.weight', torch.zeros(8, 16))],
        peft_config={'r': 8, 'target_modules': ['wq_a']},
        base_sync_done=True,
    )

    assert len(added) == 2
    assert added[0].is_3d_lora_weight is True
    assert 'model.layers.0.mlp.experts.base_layer.lora_A.weight' in added[0].lora_tensors
    assert added[1].is_3d_lora_weight is False


def test_vllm_engine_load_lora_passes_is_3d_when_supported_and_omits_on_legacy(tmp_path, monkeypatch):
    from twinkle.sampler.vllm_sampler.vllm_engine import VLLMEngine

    adapter_3d = tmp_path / 'adapter_3d'
    adapter_3d.mkdir()
    (adapter_3d / 'adapter_config.json').write_text(
        json.dumps({'r': 8, 'target_parameters': ['mlp.experts.gate_up_proj', 'mlp.experts.down_proj']}),
        encoding='utf-8',
    )
    adapter_2d = tmp_path / 'adapter_2d'
    adapter_2d.mkdir()
    (adapter_2d / 'adapter_config.json').write_text(
        json.dumps({'r': 8, 'target_modules': ['wq_a']}),
        encoding='utf-8',
    )

    class ModernLoRARequest:

        def __init__(self, lora_name, lora_int_id, lora_path='', is_3d_lora_weight=False):
            self.lora_name = lora_name
            self.lora_int_id = lora_int_id
            self.lora_path = lora_path
            self.is_3d_lora_weight = is_3d_lora_weight

    class LegacyLoRARequest:

        def __init__(self, lora_name, lora_int_id, lora_path=''):
            self.lora_name = lora_name
            self.lora_int_id = lora_int_id
            self.lora_path = lora_path

    added = []

    async def fake_add_lora(req):
        added.append(req)

    def _make_engine():
        eng = VLLMEngine.__new__(VLLMEngine)
        eng._next_lora_id = 1
        eng.engine = SimpleNamespace(add_lora=fake_add_lora)
        return eng

    vllm_mod = ModuleType('vllm')
    vllm_lora = ModuleType('vllm.lora')
    req_mod = ModuleType('vllm.lora.request')
    monkeypatch.setitem(sys.modules, 'vllm', vllm_mod)
    monkeypatch.setitem(sys.modules, 'vllm.lora', vllm_lora)
    monkeypatch.setitem(sys.modules, 'vllm.lora.request', req_mod)

    req_mod.LoRARequest = ModernLoRARequest
    engine = _make_engine()
    req_3d = asyncio.run(engine._load_lora(str(adapter_3d)))
    req_2d = asyncio.run(engine._load_lora(str(adapter_2d)))
    assert req_3d.is_3d_lora_weight is True
    assert req_2d.is_3d_lora_weight is False

    req_mod.LoRARequest = LegacyLoRARequest
    legacy_engine = _make_engine()
    req_legacy = asyncio.run(legacy_engine._load_lora(str(adapter_3d)))
    assert isinstance(req_legacy, LegacyLoRARequest)
    assert req_legacy.lora_path == str(adapter_3d)


def test_ascend_lora_engine_config_guardrails():
    from twinkle.sampler.vllm_sampler.vllm_engine import _check_ascend_lora_engine_config

    # Silent on non-NPU or when LoRA is disabled.
    assert _check_ascend_lora_engine_config(
        {
            'enable_lora': True,
            'enable_expert_parallel': True,
            'data_parallel_size': 2,
            'enforce_eager': False,
            'compilation_config': {'cudagraph_mode': 'FULL_DECODE_ONLY'},
        },
        is_npu=False,
        env={},
    ) == []
    assert _check_ascend_lora_engine_config(
        {'enable_lora': False, 'enable_expert_parallel': True, 'data_parallel_size': 2},
        is_npu=True,
        env={},
    ) == []

    # Emits all three targeted warnings on misconfigured Ascend NPU LoRA engine.
    warnings = _check_ascend_lora_engine_config(
        {
            'enable_lora': True,
            'enable_expert_parallel': True,
            'additional_config': {'enable_fused_mc2': 1},
            'enforce_eager': False,
            'compilation_config': {'cudagraph_mode': 'FULL_DECODE_ONLY'},
            'data_parallel_size': 2,
        },
        is_npu=True,
        env={'VLLM_USE_BREAKABLE_CUDAGRAPH': '0'},
    )
    assert len(warnings) == 3
    assert any('enable_fused_mc2' in msg for msg in warnings)
    assert any('VLLM_USE_BREAKABLE_CUDAGRAPH' in msg for msg in warnings)
    assert any('data_parallel_size=2' in msg for msg in warnings)

    # Compliant Ascend NPU LoRA config produces zero warnings.
    assert _check_ascend_lora_engine_config(
        {
            'enable_lora': True,
            'enable_expert_parallel': True,
            'additional_config': {'enable_fused_mc2': 0},
            'enforce_eager': False,
            'compilation_config': {'cudagraph_mode': 'FULL_DECODE_ONLY'},
            'data_parallel_size': 1,
        },
        is_npu=True,
        env={'VLLM_USE_BREAKABLE_CUDAGRAPH': '1'},
    ) == []


# ---------------------------------------------------------------------------
# W3: TransformersModel & MultiLoraTransformersModel send_weights LoRA-only sync
# ---------------------------------------------------------------------------


def test_transformers_send_weights_lora_only_uses_strategy_ep_gathered_state():
    from twinkle.model.transformers.transformers import TransformersModel

    gathered_expert_a = torch.arange(4 * 2 * 4, dtype=torch.float32).reshape(4, 2, 4)
    linear_a = torch.ones(2, 4, dtype=torch.float32)

    class FakeStrategy:

        def __init__(self):
            self.called_with = []

        def unwrap_model(self, m):
            return m

        def params_for_read(self, model, params):
            return contextlib.nullcontext()

        def get_adapter_state_dict(self, model, adapter_name):
            self.called_with.append(adapter_name)
            return {
                f'base_model.model.model.layers.0.self_attn.wq_a.lora_A.{adapter_name}.weight': linear_a,
                f'base_model.model.model.layers.0.mlp.experts.base_layer.lora_A.{adapter_name}.weight':
                    gathered_expert_a,
            }

    sent = {}

    class FakeCheckpointEngine:

        rank = 0

        async def send_weights(self, gen):
            for name, tensor in gen:
                sent[name] = tensor.clone()

    strategy = FakeStrategy()
    instance = object.__new__(TransformersModel)
    instance.strategy = strategy
    instance.__dict__['model'] = nn.Linear(4, 4)
    instance._get_or_create_checkpoint_engine = lambda: FakeCheckpointEngine()

    TransformersModel.send_weights.__wrapped__(
        instance,
        adapter_name='default',
        base_sync_done=True,
        merge_and_sync=False,
    )

    assert strategy.called_with == ['default']
    assert set(sent.keys()) == {
        'model.layers.0.self_attn.wq_a.lora_A.weight',
        'model.layers.0.mlp.experts.base_layer.lora_A.weight',
    }
    assert torch.equal(sent['model.layers.0.mlp.experts.base_layer.lora_A.weight'], gathered_expert_a)


def test_multi_lora_transformers_send_weights_includes_and_ep_gathers_3d_target_parameters(monkeypatch):
    from peft import LoraConfig

    from twinkle.model.multi_lora import MultiLora
    from twinkle.model.transformers.multi_lora_transformers import MultiLoraTransformersModel

    class FakeExperts(nn.Module):

        def __init__(self):
            super().__init__()
            self.is_transposed = False
            self.gate_up_proj = nn.Parameter(torch.randn(2, 4, 12))
            self.down_proj = nn.Parameter(torch.randn(2, 6, 4))
            self._ep_local_start = 0
            self._ep_local_end = 2

    class FakeModel(nn.Module):

        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([nn.Module()])
            self.layers[0].self_attn = nn.Module()
            self.layers[0].self_attn.wq_a = nn.Linear(4, 4, bias=False)
            self.layers[0].mlp = nn.Module()
            self.layers[0].mlp.experts = FakeExperts()

    linear_cfg = LoraConfig(r=4, lora_alpha=8, target_modules=['wq_a'])
    tenant_cfg = LoraConfig(
        r=2,
        lora_alpha=4,
        target_modules=['wq_a'],
        target_parameters=['mlp.experts.gate_up_proj', 'mlp.experts.down_proj'],
    )
    fake_model = FakeModel()
    multi_lora = MultiLora(max_loras=2, max_r=4)
    peft_model = multi_lora.patch(fake_model, target_modules=['wq_a'], lora_config=linear_cfg)
    multi_lora.patch_target_parameters(peft_model, tenant_cfg.target_parameters)
    multi_lora.acquire_lora('tenant_a', tenant_cfg)

    with torch.no_grad():
        for idx, (_, param) in enumerate(multi_lora.target_parameter_manager.named_slot_parameters('tenant_a')):
            param.fill_(float(idx + 1))

    class FakeEPDim:

        def size(self):
            return 2

        def get_group(self):
            return 'fake_ep_group'

    def fake_all_gather(output_list, input_tensor, group=None):
        assert group == 'fake_ep_group'
        output_list[0].copy_(input_tensor)
        output_list[1].copy_(input_tensor + 100.0)

    monkeypatch.setattr(torch.distributed, 'all_gather', fake_all_gather)
    from twinkle import Platform
    monkeypatch.setattr(Platform, 'get_local_device', staticmethod(lambda *a, **kw: 'cpu'))

    sent = {}

    class FakeCheckpointEngine:

        rank = 0

        async def send_weights(self, gen):
            for name, tensor in gen:
                sent[name] = tensor.clone()

    instance = object.__new__(MultiLoraTransformersModel)
    instance.multi_adapter = multi_lora
    instance.strategy = SimpleNamespace(
        unwrap_model=lambda m: m,
        params_for_read=lambda *_a, **_kw: contextlib.nullcontext(),
        ep_fsdp_device_mesh={'ep': FakeEPDim()},
    )
    instance.__dict__['model'] = peft_model
    instance._get_or_create_checkpoint_engine = lambda: FakeCheckpointEngine()

    MultiLoraTransformersModel.send_weights.__wrapped__(
        instance,
        adapter_name='tenant_a',
        base_sync_done=True,
        merge_and_sync=False,
    )

    expected_keys = {
        'layers.0.self_attn.wq_a.lora_A.weight',
        'layers.0.self_attn.wq_a.lora_B.weight',
        'layers.0.mlp.experts.base_layer.lora_A.weight',
        'layers.0.mlp.experts.base_layer.lora_B.weight',
        'layers.0.mlp.experts.lora_A.weight',
        'layers.0.mlp.experts.lora_B.weight',
    }
    assert set(sent.keys()) == expected_keys
    # Linear LoRA is rank-sliced to tenant r=2.
    assert sent['layers.0.self_attn.wq_a.lora_A.weight'].shape == (2, 4)
    assert sent['layers.0.self_attn.wq_a.lora_B.weight'].shape == (4, 2)
    # EP=2 with 2 local experts per rank -> gathered dim 0 has 4 experts.
    # For is_transposed=False, TargetParameterLoraWrapper swaps in/out:
    # gate_up_proj (2, 4, 12) -> lora_A (4, 2, 12), lora_B (4, 4, 2)
    # down_proj (2, 6, 4) -> lora_A (4, 2, 4), lora_B (4, 6, 2)
    assert sent['layers.0.mlp.experts.base_layer.lora_A.weight'].shape == (4, 2, 12)
    assert sent['layers.0.mlp.experts.base_layer.lora_B.weight'].shape == (4, 4, 2)
    assert sent['layers.0.mlp.experts.lora_A.weight'].shape == (4, 2, 4)
    assert sent['layers.0.mlp.experts.lora_B.weight'].shape == (4, 6, 2)
    assert torch.equal(
        sent['layers.0.mlp.experts.base_layer.lora_A.weight'][2:],
        sent['layers.0.mlp.experts.base_layer.lora_A.weight'][:2] + 100.0,
    )


# ---------------------------------------------------------------------------
# W3b: DeepSeek-V4.1 cookbook _build_lora_config contract
# ---------------------------------------------------------------------------


def test_deepseek_v41_cookbook_build_lora_config_contract(monkeypatch):
    from peft.tuners.tuners_utils import _ExcludedModule, check_target_module_exists

    cookbook_path = REPO_ROOT / 'cookbook' / 'transformers' / 'ep_fsdp2_lora_deepseek_v41.py'
    spec = importlib.util.spec_from_file_location('ep_fsdp2_lora_deepseek_v41', cookbook_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    logged_warnings = []
    monkeypatch.setattr(mod.logger, 'warning', lambda msg, *args: logged_warnings.append(msg % args if args else msg))

    assert mod.EXCLUDE_WO_A is True

    cfg_default = mod._build_lora_config(lora_r=8, lora_alpha=32, enable_ep=True)
    assert logged_warnings == []
    assert cfg_default.r == 8
    assert cfg_default.lora_alpha == 32
    assert cfg_default.target_parameters == ['mlp.experts.gate_up_proj', 'mlp.experts.down_proj']

    # Vision/aligner (both raw and transformers names), auxiliary non-rollout blocks,
    # and grouped o_a_proj/wo_a stay frozen by default.
    for frozen_key in (
        'vision.blocks.0.attn.qkv',
        'model.vision.patch_embed.proj',
        'model.vision_tower.patch_embed',
        'model.vision_tower.layers.0.self_attn.qkv_proj',
        'aligner.w1',
        'model.aligner.fc1',
        'model.multi_modal_projector.linear_1',
        'model.multi_modal_projector.linear_2',
        'model.language_model.layers.1.self_attn.compressor.kv_proj',
        'model.language_model.layers.1.self_attn.compressor.gate_proj',
        'model.language_model.layers.1.self_attn.indexer.q_b_proj',
        'model.language_model.layers.1.self_attn.indexer.weights_proj',
        'model.language_model.layers.1.self_attn.indexer.k_proj',
        'model.language_model.layers.1.ple.kv_proj',
        'model.layers.1.engram.wkv',
        'model.layers.0.self_attn.wo_a',
        'model.language_model.layers.0.self_attn.o_a_proj',
    ):
        assert isinstance(check_target_module_exists(cfg_default, frozen_key), _ExcludedModule)

    for trainable_key in (
        'model.layers.0.self_attn.wq_a',
        'model.layers.0.self_attn.wq_b',
        'model.layers.0.self_attn.wkv',
        'model.layers.0.self_attn.wo_b',
        'model.language_model.layers.0.self_attn.q_a_proj',
        'model.language_model.layers.0.self_attn.q_b_proj',
        'model.language_model.layers.0.self_attn.kv_proj',
        'model.language_model.layers.0.self_attn.o_b_proj',
        'model.layers.0.mlp.shared_experts.gate_proj',
        'model.language_model.layers.0.mlp.shared_experts.gate_proj',
        'model.language_model.layers.0.mlp.shared_experts.up_proj',
        'model.language_model.layers.0.mlp.shared_experts.down_proj',
    ):
        assert not isinstance(check_target_module_exists(cfg_default, trainable_key), _ExcludedModule)

    # Explicit exclude_wo_a=False re-enables wo_a / o_a_proj while keeping multimodal/auxiliary frozen.
    cfg_with_wo_a = mod._build_lora_config(lora_r=16, lora_alpha=32, enable_ep=False, exclude_wo_a=False)
    assert cfg_with_wo_a.target_parameters is None
    assert not isinstance(check_target_module_exists(cfg_with_wo_a, 'model.layers.0.self_attn.wo_a'), _ExcludedModule)
    assert not isinstance(
        check_target_module_exists(cfg_with_wo_a, 'model.language_model.layers.0.self_attn.o_a_proj'),
        _ExcludedModule,
    )
    assert isinstance(check_target_module_exists(cfg_with_wo_a, 'vision.blocks.0.proj'), _ExcludedModule)
    assert isinstance(check_target_module_exists(cfg_with_wo_a, 'model.vision_tower.patch_embed'), _ExcludedModule)
    assert isinstance(
        check_target_module_exists(cfg_with_wo_a, 'model.multi_modal_projector.linear_1'),
        _ExcludedModule,
    )
    assert not isinstance(check_target_module_exists(cfg_with_wo_a, 'model.layers.0.self_attn.wo_b'), _ExcludedModule)
    assert not isinstance(check_target_module_exists(cfg_with_wo_a, 'model.layers.0.self_attn.wq_a'), _ExcludedModule)

    # Non-Ascend rank triggers a clear warning.
    mod._build_lora_config(lora_r=12, lora_alpha=24, enable_ep=True, exclude_wo_a=True)
    assert len(logged_warnings) == 1
    assert 'max_lora_rank' in logged_warnings[0]


# ---------------------------------------------------------------------------
# Expert review hardening & regression tests (1.1, 1.3, 1.4, 1.5, 1.6 + 3 items)
# ---------------------------------------------------------------------------


def test_patched_load_adapter_invokes_v032_and_v034_validators_in_order_and_propagates_errors(monkeypatch):
    from twinkle.patch.vllm_lora_weights import TensorLoRARequest, VLLMLoraWeights

    class FakePEFTHelper:

        @classmethod
        def from_dict(cls, cfg):
            return SimpleNamespace(validate_legal=lambda _: None)

        @classmethod
        def from_local_dir(cls, lora_path, max_pos):
            return SimpleNamespace(validate_legal=lambda _: None)

    class FakeLoRAModel:

        @classmethod
        def from_lora_tensors(cls, *, lora_model_id, tensors, peft_helper, device='cpu', dtype=None,
                              model_vocab_size=None, weights_mapper=None):
            return SimpleNamespace(lora_model_id=lora_model_id, is_3d_lora_weight=False)

        @classmethod
        def from_local_checkpoint(cls, lora_dir, expected_lora_modules, *, peft_helper, lora_model_id=None,
                                  device='cpu', dtype=None, model_vocab_size=None, weights_mapper=None):
            return SimpleNamespace(lora_model_id=lora_model_id, is_3d_lora_weight=False)

    class FakeManager:

        def _load_adapter(self, lora_request):
            raise AssertionError('original _load_adapter should be replaced')

    _install_fake_vllm_lora_modules(
        monkeypatch,
        peft_helper_cls=FakePEFTHelper,
        lora_model_cls=FakeLoRAModel,
        manager_cls=FakeManager,
    )
    VLLMLoraWeights()(None)

    def _make_manager(adapter_manager):
        mgr = FakeManager()
        mgr._lora_model_cls = FakeLoRAModel
        mgr.max_position_embeddings = 8192
        mgr.vocab_size = 32000
        mgr.lora_config = SimpleNamespace(lora_dtype=torch.bfloat16)
        mgr._adapter_manager = adapter_manager
        return mgr

    req = TensorLoRARequest(
        lora_name='adapter_val',
        lora_int_id=21,
        lora_path='twinkle_lora_path',
        peft_config={'r': 8},
        lora_tensors={'a': torch.zeros(2, 2)},
        load_inplace=True,
        is_3d_lora_weight=True,
    )

    # vLLM 0.32 validator set and exact call order.
    v032_events = []
    mgr_032 = _make_manager(
        SimpleNamespace(
            supported_lora_modules=['wq_a'],
            packed_modules_mapping={},
            model=SimpleNamespace(hf_to_vllm_mapper=None),
            _validate_moe_lora_format=lambda lora: v032_events.append(('moe', lora.is_3d_lora_weight)),
            _validate_modules_to_save=lambda lora: v032_events.append(('modules_to_save', lora.lora_model_id)),
            _validate_token_classification_lora=lambda lora: v032_events.append(('token_cls', lora.lora_model_id)),
        ))
    mgr_032._load_adapter(req)
    assert v032_events == [('moe', True), ('modules_to_save', 21), ('token_cls', 21)]

    # vLLM 0.34 consolidated classification-head validator order.
    v034_events = []
    mgr_034 = _make_manager(
        SimpleNamespace(
            supported_lora_modules=['wq_a'],
            packed_modules_mapping={},
            model=SimpleNamespace(hf_to_vllm_mapper=None),
            _validate_moe_lora_format=lambda lora: v034_events.append(('moe', lora.is_3d_lora_weight)),
            _validate_classification_head_lora=lambda lora: v034_events.append(('cls_head', lora.lora_model_id)),
        ))
    mgr_034._load_adapter(req)
    assert v034_events == [('moe', True), ('cls_head', 21)]

    # Validation errors propagate loudly from each validator.
    for failing_attr in (
        '_validate_modules_to_save',
        '_validate_token_classification_lora',
        '_validate_classification_head_lora',
    ):
        def _boom(_lora, attr=failing_attr):
            raise ValueError(f'failed:{attr}')

        mgr_fail = _make_manager(
            SimpleNamespace(
                supported_lora_modules=['wq_a'],
                packed_modules_mapping={},
                model=SimpleNamespace(hf_to_vllm_mapper=None),
                **{failing_attr: _boom},
            ))
        with pytest.raises(ValueError, match=f'failed:{failing_attr}'):
            mgr_fail._load_adapter(req)

    # Older vLLM (e.g. 0.23.0) without any validator methods skips cleanly.
    mgr_legacy = _make_manager(
        SimpleNamespace(
            supported_lora_modules=['wq_a'],
            packed_modules_mapping={},
            model=SimpleNamespace(hf_to_vllm_mapper=None),
        ))
    loaded = mgr_legacy._load_adapter(req)
    assert loaded.is_3d_lora_weight is True


def test_vllm_moe_weights_handles_moe_runner_lora_wrapper_and_preserves_native_loaders(monkeypatch):
    from twinkle.patch import vllm_moe_loader
    from twinkle.patch.vllm_moe_loader import VLLMMoEWeights

    class FakeRoutedExperts(nn.Module):
        """Mirrors vLLM 0.32/0.34 RoutedExperts: owns w13_weight, w2_weight, and weight_loader."""

        def __init__(self, *, preattach_w13_loader=None):
            super().__init__()
            self.w13_weight = nn.Parameter(torch.zeros(4, 8, 4))
            self.w2_weight = nn.Parameter(torch.zeros(4, 4, 4))
            if preattach_w13_loader is not None:
                self.w13_weight.weight_loader = preattach_w13_loader

        def weight_loader(self, param, loaded_weight, weight_name, shard_id, expert_id):
            return True

    class FakeMoERunner(nn.Module):
        """Mirrors vLLM 0.32/0.34 MoERunner / AscendMoERunner: no weight_loader, delegates to routed_experts."""

        def __init__(self, routed_experts):
            super().__init__()
            self.routed_experts = routed_experts

        def load_weights(self, weights):
            return iter(())

    class FakeFusedMoE023(nn.Module):
        """Mirrors vLLM 0.23 FusedMoE: owns w13_weight, w2_weight, and weight_loader directly."""

        def __init__(self):
            super().__init__()
            self.w13_weight = nn.Parameter(torch.zeros(4, 8, 4))
            self.w2_weight = nn.Parameter(torch.zeros(4, 4, 4))

        def weight_loader(self, param, loaded_weight, weight_name, shard_id, expert_id):
            return True

    class FakeFusedMoEWithLoRA(nn.Module):
        """Mirrors FusedMoEWithLoRA / AscendFusedMoEWithLoRA: wraps base_layer without exposing weight_loader."""

        def __init__(self, base_layer):
            super().__init__()
            self.base_layer = base_layer
            self.lora_a_stacked = nn.Parameter(torch.zeros(4, 2, 4))

    class FakeDecoderLayer(nn.Module):

        def __init__(self, experts):
            super().__init__()
            self.mlp = nn.Module()
            self.mlp.experts = experts

    class FakeDeepseekV41VLModel(nn.Module):

        def __init__(self, layers):
            super().__init__()
            self.language_model = nn.Module()
            self.language_model.model = nn.Module()
            self.language_model.model.layers = nn.ModuleList(layers)

    monkeypatch.setattr(
        vllm_moe_loader,
        'SUPPORTED_MOE_MODELS',
        [*vllm_moe_loader.SUPPORTED_MOE_MODELS, FakeDeepseekV41VLModel],
    )

    custom_native_loader = lambda *args, **kwargs: 'native'  # noqa: E731
    routed_plain = FakeRoutedExperts()
    routed_lora = FakeRoutedExperts(preattach_w13_loader=custom_native_loader)
    fused_023_lora = FakeFusedMoE023()

    model = FakeDeepseekV41VLModel([
        FakeDecoderLayer(FakeMoERunner(routed_plain)),
        FakeDecoderLayer(FakeFusedMoEWithLoRA(FakeMoERunner(routed_lora))),
        FakeDecoderLayer(FakeFusedMoEWithLoRA(fused_023_lora)),
    ])

    assert not hasattr(model.language_model.model.layers[0].mlp.experts, 'weight_loader')
    assert not hasattr(model.language_model.model.layers[1].mlp.experts, 'weight_loader')
    assert not hasattr(model.language_model.model.layers[2].mlp.experts, 'weight_loader')

    VLLMMoEWeights()(model)

    # Layer 0: vLLM 0.32/0.34 MoERunner -> RoutedExperts
    assert routed_plain.w13_weight.weight_loader == routed_plain.weight_loader
    assert routed_plain.w2_weight.weight_loader == routed_plain.weight_loader

    # Layer 1: vLLM 0.32/0.34 FusedMoEWithLoRA -> MoERunner -> RoutedExperts; preserves native loader on w13_weight
    assert routed_lora.w13_weight.weight_loader is custom_native_loader
    assert routed_lora.w2_weight.weight_loader == routed_lora.weight_loader

    # Layer 2: vLLM 0.23 FusedMoEWithLoRA -> FusedMoE
    assert fused_023_lora.w13_weight.weight_loader == fused_023_lora.weight_loader
    assert fused_023_lora.w2_weight.weight_loader == fused_023_lora.weight_loader


def test_vllm_moe_weights_early_exit_for_non_moe_bert_and_error_for_malformed_moe(monkeypatch):
    from twinkle.patch import vllm_moe_loader
    from twinkle.patch.vllm_moe_loader import VLLMMoEWeights

    class FakeBertModel(nn.Module):

        def __init__(self):
            super().__init__()
            self.embeddings = nn.Embedding(16, 8)
            self.encoder = nn.Linear(8, 8)

    class MalformedSupportedMoEModel(nn.Module):

        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(8, 8)

    monkeypatch.setattr(
        vllm_moe_loader,
        'SUPPORTED_MOE_MODELS',
        [*vllm_moe_loader.SUPPORTED_MOE_MODELS, MalformedSupportedMoEModel],
    )

    # Non-MoE embedding/BERT model with neither .model nor .language_model exits cleanly without raising.
    bert = FakeBertModel()
    assert VLLMMoEWeights()(bert) is None

    # Registered MoE model missing both .model and .language_model still fails loudly.
    with pytest.raises(ValueError, match="valid 'model' or 'language_model'"):
        VLLMMoEWeights()(MalformedSupportedMoEModel())


def test_register_moe_models_warns_and_skips_non_import_errors(monkeypatch):
    from twinkle.patch import vllm_moe_loader

    before = list(vllm_moe_loader.SUPPORTED_MOE_MODELS)
    warnings = []
    monkeypatch.setattr(
        vllm_moe_loader.logger,
        'warning',
        lambda msg, *args: warnings.append(msg % args if args else msg),
    )

    def _boom(module_name):
        if module_name == 'broken.runtime.mod':
            raise RuntimeError('Failed to load backend extension: torch_npu')
        raise ImportError(f'No module named {module_name}')

    monkeypatch.setattr(vllm_moe_loader, 'import_module', _boom)

    vllm_moe_loader._register_moe_models('missing.optional.mod', ('FakeMoE',))
    assert warnings == []

    vllm_moe_loader._register_moe_models('broken.runtime.mod', ('FakeMoE',))
    assert len(warnings) == 1
    assert 'broken.runtime.mod' in warnings[0]
    assert 'RuntimeError' in warnings[0]
    assert vllm_moe_loader.SUPPORTED_MOE_MODELS == before


def test_ascend_lora_engine_config_guardrails_strict_mode():
    from twinkle.sampler.vllm_sampler.vllm_engine import _check_ascend_lora_engine_config

    bad_cfg = {
        'enable_lora': True,
        'enable_expert_parallel': True,
        'additional_config': {'enable_fused_mc2': 1},
        'enforce_eager': False,
        'compilation_config': {'cudagraph_mode': 'FULL_DECODE_ONLY'},
        'data_parallel_size': 2,
    }
    good_cfg = {
        'enable_lora': True,
        'enable_expert_parallel': True,
        'additional_config': {'enable_fused_mc2': 0},
        'enforce_eager': False,
        'compilation_config': {'cudagraph_mode': 'FULL_DECODE_ONLY'},
        'data_parallel_size': 1,
    }

    # Default strict=False warns and returns messages without raising.
    msgs = _check_ascend_lora_engine_config(bad_cfg, is_npu=True, env={'VLLM_USE_BREAKABLE_CUDAGRAPH': '0'})
    assert len(msgs) == 3

    # strict=True raises ValueError listing all three hard Ascend constraints.
    with pytest.raises(ValueError) as exc_info:
        _check_ascend_lora_engine_config(bad_cfg, is_npu=True, env={'VLLM_USE_BREAKABLE_CUDAGRAPH': '0'}, strict=True)
    err = str(exc_info.value)
    assert 'enable_fused_mc2' in err
    assert 'VLLM_USE_BREAKABLE_CUDAGRAPH' in err
    assert 'data_parallel_size=2' in err

    # strict=True passes cleanly on compliant config, non-NPU, and LoRA-disabled configs.
    assert _check_ascend_lora_engine_config(
        good_cfg, is_npu=True, env={'VLLM_USE_BREAKABLE_CUDAGRAPH': '1'}, strict=True
    ) == []
    assert _check_ascend_lora_engine_config(bad_cfg, is_npu=False, env={}, strict=True) == []
    assert _check_ascend_lora_engine_config({'enable_lora': False, 'data_parallel_size': 4}, is_npu=True,
                                            env={}, strict=True) == []


def test_gather_ep_target_parameter_state_async_cpu_snapshot_isolation(monkeypatch):
    from twinkle import Platform
    from twinkle.model.transformers.multi_lora_transformers import MultiLoraTransformersModel

    class FakeEPDim:

        def __init__(self, size):
            self._size = size

        def size(self):
            return self._size

        def get_group(self):
            return 'fake_ep_group'

    # Case 1: ep_size == 1 (live CPU tensor must be copied, not aliased).
    live_cpu_a = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32)
    expected_cpu_a = live_cpu_a.clone()

    inst_ep1 = object.__new__(MultiLoraTransformersModel)
    inst_ep1.strategy = SimpleNamespace(ep_fsdp_device_mesh={'ep': FakeEPDim(1)})
    inst_ep1.multi_adapter = SimpleNamespace(target_parameter_manager=None)

    snap_ep1 = inst_ep1._gather_ep_target_parameter_state({'k': live_cpu_a})
    assert snap_ep1['k'].data_ptr() != live_cpu_a.data_ptr()
    live_cpu_a.fill_(999.0)
    assert torch.equal(snap_ep1['k'], expected_cpu_a)

    # Case 2: ep_size == 2 (both non-EP and EP-gathered CPU tensors must be isolated from live mutations).
    live_dense = torch.tensor([[5.0, 6.0]], dtype=torch.float32)
    expected_dense = live_dense.clone()
    live_ep_a = torch.ones(2, 2, 4, dtype=torch.float32)
    live_ep_b = torch.full((2, 4, 2), 2.0, dtype=torch.float32)
    expected_ep_a = torch.cat([live_ep_a, live_ep_a + 10.0], dim=0)
    expected_ep_b = torch.cat([live_ep_b, live_ep_b + 10.0], dim=0)

    def fake_all_gather(output_list, input_tensor, group=None):
        output_list[0].copy_(input_tensor)
        output_list[1].copy_(input_tensor + 10.0)

    monkeypatch.setattr(dist, 'all_gather', fake_all_gather)
    monkeypatch.setattr(Platform, 'get_local_device', staticmethod(lambda *a, **kw: 'cpu'))

    ep_wrapper = SimpleNamespace(
        record=SimpleNamespace(module=SimpleNamespace(_ep_local_start=0)),
        peft_key_prefix='base_model.model.layers.0.mlp.experts',
    )
    inst_ep2 = object.__new__(MultiLoraTransformersModel)
    inst_ep2.strategy = SimpleNamespace(ep_fsdp_device_mesh={'ep': FakeEPDim(2)})
    inst_ep2.multi_adapter = SimpleNamespace(
        target_parameter_manager=SimpleNamespace(
            wrappers=[ep_wrapper],
            tenant_to_slot={'tenant_a': 'lora_0'},
        ))

    snap_ep2 = inst_ep2._gather_ep_target_parameter_state({
        'base_model.model.layers.0.self_attn.wq_a.lora_A.weight': live_dense,
        'base_model.model.layers.0.mlp.experts.lora_A.weight': live_ep_a,
        'base_model.model.layers.0.mlp.experts.lora_B.weight': live_ep_b,
    })
    assert snap_ep2['base_model.model.layers.0.self_attn.wq_a.lora_A.weight'].data_ptr() != live_dense.data_ptr()
    live_dense.fill_(999.0)
    live_ep_a.fill_(999.0)
    live_ep_b.fill_(999.0)
    assert torch.equal(snap_ep2['base_model.model.layers.0.self_attn.wq_a.lora_A.weight'], expected_dense)
    assert torch.equal(snap_ep2['base_model.model.layers.0.mlp.experts.lora_A.weight'], expected_ep_a)
    assert torch.equal(snap_ep2['base_model.model.layers.0.mlp.experts.lora_B.weight'], expected_ep_b)


def test_gather_ep_target_parameter_state_fails_fast_on_missing_ep_keys_and_respects_multitenant(monkeypatch):
    from twinkle import Platform
    from twinkle.model.transformers.multi_lora_transformers import MultiLoraTransformersModel

    class FakeEPDim:

        def size(self):
            return 2

        def get_group(self):
            return 'fake_ep_group'

    def fake_all_gather(output_list, input_tensor, group=None):
        output_list[0].copy_(input_tensor)
        output_list[1].copy_(input_tensor + 5.0)

    monkeypatch.setattr(dist, 'all_gather', fake_all_gather)
    monkeypatch.setattr(Platform, 'get_local_device', staticmethod(lambda *a, **kw: 'cpu'))

    ep_wrapper = SimpleNamespace(
        record=SimpleNamespace(module=SimpleNamespace(_ep_local_start=0)),
        peft_key_prefix='base_model.model.layers.0.mlp.experts',
    )
    non_ep_wrapper = SimpleNamespace(
        record=SimpleNamespace(module=SimpleNamespace()),
        peft_key_prefix='base_model.model.layers.0.mlp.dense_param',
    )
    instance = object.__new__(MultiLoraTransformersModel)
    instance.strategy = SimpleNamespace(ep_fsdp_device_mesh={'ep': FakeEPDim()})
    instance.multi_adapter = SimpleNamespace(
        target_parameter_manager=SimpleNamespace(
            wrappers=[ep_wrapper, non_ep_wrapper],
            tenant_to_slot={'tenant_ep': 'lora_0'},
        ))

    # Mismatched/normalized EP key (e.g. stripped base_model.model. prefix) fails fast instead of silently
    # exporting rank-local ungathered expert shards.
    with pytest.raises(KeyError, match='Expected EP-sharded target-parameter LoRA keys missing'):
        instance._gather_ep_target_parameter_state({
            'layers.0.mlp.experts.lora_A.weight': torch.ones(2, 2, 4),
            'layers.0.mlp.experts.lora_B.weight': torch.ones(2, 4, 2),
        })

    # Missing lora_B half of an EP pair also fails fast with explicit adapter_name.
    with pytest.raises(KeyError, match='lora_B.weight'):
        instance._gather_ep_target_parameter_state(
            {'base_model.model.layers.0.mlp.experts.lora_A.weight': torch.ones(2, 2, 4)},
            adapter_name='tenant_ep',
        )

    # Multi-tenant plain linear adapter (not in tenant_to_slot) does NOT false-positive.
    plain_state = instance._gather_ep_target_parameter_state(
        {'base_model.model.layers.0.self_attn.wq_a.lora_A.weight': torch.ones(2, 4)},
        adapter_name='tenant_linear_only',
    )
    assert plain_state['base_model.model.layers.0.self_attn.wq_a.lora_A.weight'].shape == (2, 4)

    # Matching EP keys gather cleanly; non-EP wrapper does not require presence.
    gathered = instance._gather_ep_target_parameter_state(
        {
            'base_model.model.layers.0.mlp.experts.lora_A.weight': torch.ones(2, 2, 4),
            'base_model.model.layers.0.mlp.experts.lora_B.weight': torch.full((2, 4, 2), 2.0),
        },
        adapter_name='tenant_ep',
    )
    assert gathered['base_model.model.layers.0.mlp.experts.lora_A.weight'].shape == (4, 2, 4)
    assert gathered['base_model.model.layers.0.mlp.experts.lora_B.weight'].shape == (4, 4, 2)


def _ep_fsdp_2rank_worker(rank: int, world_size: int, port: int) -> None:
    from peft import LoraConfig
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import Shard, distribute_tensor

    from twinkle import Platform
    from twinkle.model.multi_lora import MultiLora
    from twinkle.model.transformers.multi_lora_transformers import MultiLoraTransformersModel

    os.environ['MASTER_ADDR'] = '127.0.0.1'
    os.environ['MASTER_PORT'] = str(port)
    dist.init_process_group(backend='gloo', rank=rank, world_size=world_size)
    original_get_local_device = Platform.get_local_device
    try:
        Platform.get_local_device = staticmethod(lambda *a, **kw: 'cpu')

        ep_fsdp_mesh = init_device_mesh('cpu', (world_size, 1), mesh_dim_names=('ep', 'fsdp'))
        fsdp_mesh = init_device_mesh('cpu', (world_size,), mesh_dim_names=('fsdp',))

        class MiniExperts(nn.Module):

            def __init__(self, local_rank: int):
                super().__init__()
                self.is_transposed = False
                self.gate_up_proj = nn.Parameter(torch.zeros(2, 4, 12))
                self.down_proj = nn.Parameter(torch.zeros(2, 6, 4))
                self._ep_local_start = local_rank * 2
                self._ep_local_end = (local_rank + 1) * 2

        class MiniModel(nn.Module):

            def __init__(self, local_rank: int):
                super().__init__()
                self.layers = nn.ModuleList([nn.Module()])
                self.layers[0].self_attn = nn.Module()
                self.layers[0].self_attn.wq_a = nn.Linear(4, 4, bias=False)
                self.layers[0].mlp = nn.Module()
                self.layers[0].mlp.experts = MiniExperts(local_rank)

        linear_cfg = LoraConfig(r=4, lora_alpha=8, target_modules=['wq_a'])
        tenant_cfg = LoraConfig(
            r=2,
            lora_alpha=4,
            target_modules=['wq_a'],
            target_parameters=['mlp.experts.gate_up_proj', 'mlp.experts.down_proj'],
        )
        multi_lora = MultiLora(max_loras=2, max_r=4)
        peft_model = multi_lora.patch(MiniModel(rank), target_modules=['wq_a'], lora_config=linear_cfg)
        multi_lora.patch_target_parameters(peft_model, tenant_cfg.target_parameters)
        multi_lora.acquire_lora('tenant_a', tenant_cfg)

        # Populate deterministic rank-specific expert slices so real dist.all_gather verifies exact values.
        with torch.no_grad():
            for idx, (_, param) in enumerate(multi_lora.target_parameter_manager.named_slot_parameters('tenant_a')):
                param.fill_(float(rank * 100 + idx + 1))

        raw_state = multi_lora.get_state_dict('tenant_a')
        dense_key = next(k for k in raw_state if k.endswith('wq_a.lora_A.weight'))
        dense_b_key = next(k for k in raw_state if k.endswith('wq_a.lora_B.weight'))
        full_dense = torch.arange(8, dtype=torch.float32).reshape(2, 4)

        # Build a realistic mixed state: FSDP-sharded DTensor for dense LoRA + DTensor-wrapped EP local experts.
        dtensor_state = {}
        for key, tensor in raw_state.items():
            if key == dense_key:
                dtensor_state[key] = distribute_tensor(full_dense.clone(), fsdp_mesh, [Shard(0)])
            elif 'mlp.experts' in key:
                dtensor_state[key] = distribute_tensor(tensor.clone(), ep_fsdp_mesh['fsdp'], [Shard(0)])
            else:
                dtensor_state[key] = tensor.clone()

        instance = object.__new__(MultiLoraTransformersModel)
        instance.multi_adapter = multi_lora
        instance.strategy = SimpleNamespace(ep_fsdp_device_mesh=ep_fsdp_mesh)

        gathered = instance._gather_ep_target_parameter_state(dtensor_state, adapter_name='tenant_a')

        # Dense DTensor must be unsharded identically on both ranks.
        assert torch.equal(gathered[dense_key], full_dense)

        # Every EP-sharded 3D expert LoRA tensor must be gathered across real gloo EP ranks into [4, ...].
        wrappers = multi_lora.target_parameter_manager.wrappers
        assert len(wrappers) == 2
        expected_shapes = [
            (f'{wrappers[0].peft_key_prefix}.lora_A.weight', (4, 2, 12)),
            (f'{wrappers[0].peft_key_prefix}.lora_B.weight', (4, 4, 2)),
            (f'{wrappers[1].peft_key_prefix}.lora_A.weight', (4, 2, 4)),
            (f'{wrappers[1].peft_key_prefix}.lora_B.weight', (4, 6, 2)),
        ]
        for idx, (key, shape) in enumerate(expected_shapes):
            tensor = gathered[key]
            assert tensor.device.type == 'cpu'
            assert tensor.shape == shape
            assert torch.all(tensor[:2] == float(idx + 1))
            assert torch.all(tensor[2:] == float(100 + idx + 1))

        # Mutating rank-local CPU tensors in-place after export must not alter the snapshot.
        expected_dense_b = dtensor_state[dense_b_key].clone()
        dtensor_state[dense_b_key].fill_(777.0)
        assert torch.equal(gathered[dense_b_key], expected_dense_b)
    finally:
        Platform.get_local_device = original_get_local_device
        if dist.is_initialized():
            dist.destroy_process_group()


def test_gather_ep_target_parameter_state_real_2rank_distributed_dtensor_ep_fsdp():
    if not dist.is_available():
        pytest.skip('torch.distributed is not available')
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    prev_pythonpath = os.environ.get('PYTHONPATH')
    extra_paths = [str(REPO_ROOT), str(REPO_ROOT / 'src')]
    existing = prev_pythonpath.split(os.pathsep) if prev_pythonpath else []
    os.environ['PYTHONPATH'] = os.pathsep.join(extra_paths + [p for p in existing if p and p not in extra_paths])
    try:
        mp.spawn(_ep_fsdp_2rank_worker, args=(2, port), nprocs=2, join=True)
    finally:
        if prev_pythonpath is None:
            os.environ.pop('PYTHONPATH', None)
        else:
            os.environ['PYTHONPATH'] = prev_pythonpath


def test_deepseek_v41_cookbook_preflight_transformers_support(tmp_path, monkeypatch):
    import transformers.models.auto.configuration_auto as cfg_auto
    import transformers.models.auto.modeling_auto as model_auto

    cookbook_path = REPO_ROOT / 'cookbook' / 'transformers' / 'ep_fsdp2_lora_deepseek_v41.py'
    spec = importlib.util.spec_from_file_location('ep_fsdp2_lora_deepseek_v41_preflight', cookbook_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # 1. Missing native registration + checkpoint without auto_map -> actionable RuntimeError.
    monkeypatch.setattr(cfg_auto, 'CONFIG_MAPPING', {})
    monkeypatch.setattr(model_auto, 'MODEL_FOR_CAUSAL_LM_MAPPING_NAMES', {})
    no_automap_dir = tmp_path / 'dsv41_no_automap'
    no_automap_dir.mkdir()
    (no_automap_dir / 'config.json').write_text(json.dumps({'model_type': 'deepseek_v41'}), encoding='utf-8')
    with pytest.raises(RuntimeError, match=r'deepseek_v41.*auto_map.*add-deepseek-v41'):
        mod._ensure_deepseek_v41_transformers_support(str(no_automap_dir))

    # Incomplete auto_map (missing AutoModelForCausalLM) is still rejected.
    partial_dir = tmp_path / 'dsv41_partial_automap'
    partial_dir.mkdir()
    (partial_dir / 'config.json').write_text(
        json.dumps({'model_type': 'deepseek_v41', 'auto_map': {'AutoConfig': 'cfg.DeepseekV41Config'}}),
        encoding='utf-8',
    )
    with pytest.raises(RuntimeError, match='deepseek_v41'):
        mod._ensure_deepseek_v41_transformers_support(str(partial_dir))

    # 2. Local config.json providing both AutoConfig + AutoModelForCausalLM auto_map -> passes.
    automap_dir = tmp_path / 'dsv41_with_automap'
    automap_dir.mkdir()
    (automap_dir / 'config.json').write_text(
        json.dumps({
            'model_type': 'deepseek_v41',
            'auto_map': {
                'AutoConfig': 'configuration_deepseek_v41.DeepseekV41Config',
                'AutoModelForCausalLM': 'modeling_deepseek_v41.DeepseekV41ForCausalLM',
            },
        }),
        encoding='utf-8',
    )
    mod._ensure_deepseek_v41_transformers_support(str(automap_dir))

    # 3. Native registration in both CONFIG_MAPPING and MODEL_FOR_CAUSAL_LM_MAPPING_NAMES -> passes.
    monkeypatch.setattr(cfg_auto, 'CONFIG_MAPPING', {'deepseek_v41': object()})
    monkeypatch.setattr(model_auto, 'MODEL_FOR_CAUSAL_LM_MAPPING_NAMES', {'deepseek_v41': 'DeepseekV41ForCausalLM'})
    mod._ensure_deepseek_v41_transformers_support('/nonexistent/remote-or-hub-id')


def test_adapt_deepseek_v41_lora_loading_bridges_hf_and_raw_keys():
    from twinkle.patch.vllm_lora_weights import _adapt_deepseek_v41_lora_loading

    @dataclass
    class FakeWeightsMapper:
        orig_to_new_prefix: dict[str, str]
        orig_to_new_substr: dict[str, str]
        orig_to_new_suffix: dict[str, str]

        def map_name(self, key: str) -> str:
            for src, dst in self.orig_to_new_substr.items():
                if src in key:
                    key = key.replace(src, dst, 1)
            for src, dst in self.orig_to_new_prefix.items():
                if key.startswith(src):
                    key = key.replace(src, dst, 1)
            for src, dst in self.orig_to_new_suffix.items():
                if key.endswith(src):
                    key = dst.join(key.rsplit(src, 1))
            return key

    def _parse(raw_key: str, mapper: FakeWeightsMapper) -> str:
        stripped = raw_key.removeprefix('base_model.model.')
        mapped = mapper.map_name(stripped)
        parts = mapped.split('.')
        assert parts[-2] in ('lora_A', 'lora_B') and parts[-1] == 'weight'
        return '.'.join(parts[:-2])

    class AscendDeepseekV41ForCausalLM:
        pass

    base_mapper = FakeWeightsMapper(
        orig_to_new_prefix={
            'model.layers.': 'language_model.model.layers.',
            'layers.': 'language_model.model.layers.',
            'lm_head.': 'language_model.lm_head.',
        },
        orig_to_new_substr={
            '.attn.': '.self_attn.',
            '.ffn.': '.mlp.',
            '.w1.': '.gate_proj.',
            '.w2.': '.down_proj.',
            '.w3.': '.up_proj.',
        },
        orig_to_new_suffix={'.w1': '.gate_proj', '.w2': '.down_proj', '.w3': '.up_proj'},
    )
    original_prefixes = dict(base_mapper.orig_to_new_prefix)
    original_substrs = dict(base_mapper.orig_to_new_substr)
    original_skips = ['vision.', 'aligner.']

    adapted_mapper, adapted_skips = _adapt_deepseek_v41_lora_loading(
        AscendDeepseekV41ForCausalLM(),
        base_mapper,
        original_skips,
    )
    # Original mapper and skip list are never mutated in place.
    assert base_mapper.orig_to_new_prefix == original_prefixes
    assert base_mapper.orig_to_new_substr == original_substrs
    assert original_skips == ['vision.', 'aligner.']
    assert adapted_skips == ['vision.', 'aligner.', 'vision_tower.', 'multi_modal_projector.']

    # All HuggingFace DeepseekV41ForCausalLM keys AND legacy raw keys resolve to vLLM-Ascend modules.
    expected_mappings = [
        (
            'base_model.model.model.language_model.layers.0.self_attn.q_a_proj.lora_A.weight',
            'language_model.model.layers.0.self_attn.wq_a',
        ),
        (
            'base_model.model.model.language_model.layers.0.self_attn.q_b_proj.lora_B.weight',
            'language_model.model.layers.0.self_attn.wq_b',
        ),
        (
            'base_model.model.model.language_model.layers.0.self_attn.kv_proj.lora_A.weight',
            'language_model.model.layers.0.self_attn.wkv',
        ),
        (
            'base_model.model.model.language_model.layers.0.self_attn.o_a_proj.lora_A.weight',
            'language_model.model.layers.0.self_attn.wo_a',
        ),
        (
            'base_model.model.model.language_model.layers.0.self_attn.o_b_proj.lora_B.weight',
            'language_model.model.layers.0.self_attn.wo_b',
        ),
        (
            'base_model.model.model.language_model.layers.0.mlp.shared_experts.gate_proj.lora_A.weight',
            'language_model.model.layers.0.mlp.shared_experts.gate_proj',
        ),
        (
            'base_model.model.model.language_model.layers.0.mlp.experts.base_layer.lora_A.weight',
            'language_model.model.layers.0.mlp.experts.base_layer',
        ),
        (
            'base_model.model.model.language_model.layers.0.mlp.experts.lora_B.weight',
            'language_model.model.layers.0.mlp.experts',
        ),
        (
            'base_model.model.lm_head.lora_A.weight',
            'language_model.lm_head',
        ),
        (
            'base_model.model.model.layers.3.attn.wq_a.lora_A.weight',
            'language_model.model.layers.3.self_attn.wq_a',
        ),
        (
            'base_model.model.model.layers.5.ffn.experts.12.w1.lora_A.weight',
            'language_model.model.layers.5.mlp.experts.12.gate_proj',
        ),
    ]
    for raw_key, expected_module in expected_mappings:
        assert _parse(raw_key, adapted_mapper) == expected_module

    # Idempotent when rules are already present.
    second_mapper, second_skips = _adapt_deepseek_v41_lora_loading(
        AscendDeepseekV41ForCausalLM(),
        adapted_mapper,
        adapted_skips,
    )
    assert second_mapper is adapted_mapper
    assert second_skips is adapted_skips

    # Text-only DeepseekV41 wrapper (no language_model prefix) maps to model.layers.*
    class AscendDeepseekV41LLMForCausalLM:
        pass

    text_mapper = FakeWeightsMapper(orig_to_new_prefix={}, orig_to_new_substr={}, orig_to_new_suffix={})
    adapted_text_mapper, _ = _adapt_deepseek_v41_lora_loading(AscendDeepseekV41LLMForCausalLM(), text_mapper, None)
    assert (
        _parse(
            'base_model.model.model.language_model.layers.1.self_attn.q_a_proj.lora_A.weight',
            adapted_text_mapper,
        )
        == 'model.layers.1.self_attn.wq_a'
    )

    # Non-DeepSeek-V4.1 models are untouched.
    class Qwen2ForCausalLM:
        pass

    untouched_mapper, untouched_skips = _adapt_deepseek_v41_lora_loading(
        Qwen2ForCausalLM(),
        base_mapper,
        original_skips,
    )
    assert untouched_mapper is base_mapper
    assert untouched_skips is original_skips


def test_export_vllm_ascend_lora_checkpoint_rewrites_72_tensors_and_config_non_destructively(tmp_path):
    from safetensors import safe_open
    from safetensors.torch import save_file

    from twinkle.patch.vllm_lora_weights import export_vllm_ascend_lora_checkpoint

    src_dir = tmp_path / 'hf_peft_ckpt'
    dst_dir = tmp_path / 'vllm_ascend_ckpt'
    src_dir.mkdir()

    attn_map = {
        'q_a_proj': 'wq_a',
        'q_b_proj': 'wq_b',
        'kv_proj': 'wkv',
        'o_b_proj': 'wo_b',
    }
    shared_projs = ('gate_proj', 'up_proj', 'down_proj')

    src_tensors: dict[str, torch.Tensor] = {}
    expected_key_map: dict[str, str] = {}
    idx = 0
    for layer in range(4):
        hf_prefix = f'base_model.model.model.language_model.layers.{layer}'
        ascend_prefix = f'base_model.model.model.layers.{layer}'
        for hf_leaf, ascend_leaf in attn_map.items():
            for ab, shape in (('lora_A', (8, 16)), ('lora_B', (16, 8))):
                src_key = f'{hf_prefix}.self_attn.{hf_leaf}.{ab}.weight'
                dst_key = f'{ascend_prefix}.self_attn.{ascend_leaf}.{ab}.weight'
                src_tensors[src_key] = torch.arange(
                    idx * 128, (idx + 1) * 128, dtype=torch.bfloat16
                ).reshape(shape)
                expected_key_map[src_key] = dst_key
                idx += 1
        for proj in shared_projs:
            for ab, shape in (('lora_A', (8, 16)), ('lora_B', (16, 8))):
                src_key = f'{hf_prefix}.mlp.shared_experts.{proj}.{ab}.weight'
                dst_key = f'{ascend_prefix}.mlp.shared_experts.{proj}.{ab}.weight'
                src_tensors[src_key] = torch.arange(
                    idx * 128, (idx + 1) * 128, dtype=torch.bfloat16
                ).reshape(shape)
                expected_key_map[src_key] = dst_key
                idx += 1
        for expert_suffix in ('mlp.experts', 'mlp.experts.base_layer'):
            for ab, shape in (('lora_A', (4, 8, 16)), ('lora_B', (4, 16, 8))):
                src_key = f'{hf_prefix}.{expert_suffix}.{ab}.weight'
                dst_key = f'{ascend_prefix}.{expert_suffix}.{ab}.weight'
                src_tensors[src_key] = torch.arange(
                    idx * 512, (idx + 1) * 512, dtype=torch.float32
                ).reshape(shape)
                expected_key_map[src_key] = dst_key
                idx += 1

    assert len(src_tensors) == 72

    src_weights_path = src_dir / 'adapter_model.safetensors'
    save_file(src_tensors, str(src_weights_path), metadata={'format': 'pt', 'producer': 'twinkle-test'})

    src_config = {
        'peft_type': 'LORA',
        'r': 8,
        'lora_alpha': 32,
        'target_modules': ['q_a_proj', 'q_b_proj', 'kv_proj', 'o_b_proj', 'gate_proj', 'up_proj', 'down_proj'],
        'target_parameters': ['mlp.experts.gate_up_proj', 'mlp.experts.down_proj'],
    }
    src_config_path = src_dir / 'adapter_config.json'
    src_config_bytes = (json.dumps(src_config, indent=2) + '\n').encode('utf-8')
    src_config_path.write_bytes(src_config_bytes)
    src_weights_bytes = src_weights_path.read_bytes()

    exported = export_vllm_ascend_lora_checkpoint(src_dir, dst_dir)
    assert exported == dst_dir

    # Standard HF PEFT checkpoint must be untouched (0 mutation).
    assert src_weights_path.read_bytes() == src_weights_bytes
    assert src_config_path.read_bytes() == src_config_bytes

    dst_weights_path = dst_dir / 'adapter_model.safetensors'
    dst_config_path = dst_dir / 'adapter_config.json'
    assert dst_weights_path.is_file()
    assert dst_config_path.is_file()

    with safe_open(str(dst_weights_path), framework='pt', device='cpu') as reader:
        assert reader.metadata() == {'format': 'pt', 'producer': 'twinkle-test'}
        exported_keys = set(reader.keys())
        assert len(exported_keys) == 72
        assert exported_keys == set(expected_key_map.values())
        assert not any('model.language_model.' in k for k in exported_keys)
        assert not any(
            leaf in k for k in exported_keys for leaf in ('q_a_proj', 'q_b_proj', 'kv_proj', 'o_b_proj')
        )
        for src_key, dst_key in expected_key_map.items():
            exported_tensor = reader.get_tensor(dst_key)
            original_tensor = src_tensors[src_key]
            assert exported_tensor.dtype == original_tensor.dtype
            assert exported_tensor.shape == original_tensor.shape
            assert torch.equal(exported_tensor, original_tensor)

    exported_config = json.loads(dst_config_path.read_text(encoding='utf-8'))
    assert exported_config['target_modules'] == [
        'wq_a',
        'wq_b',
        'wkv',
        'wo_b',
        'gate_proj',
        'up_proj',
        'down_proj',
    ]
    assert exported_config['target_parameters'] == ['mlp.experts.gate_up_proj', 'mlp.experts.down_proj']
    assert exported_config['r'] == 8
    assert exported_config['lora_alpha'] == 32

    # Refuses in-place overwrite of standard HF PEFT checkpoint.
    with pytest.raises(ValueError, match='different directory'):
        export_vllm_ascend_lora_checkpoint(src_dir, src_dir)


def test_export_vllm_ascend_lora_checkpoint_edge_cases_and_cookbook_opt_in(tmp_path):
    from safetensors import safe_open
    from safetensors.torch import save_file

    cookbook_path = REPO_ROOT / 'cookbook' / 'transformers' / 'ep_fsdp2_lora_deepseek_v41.py'
    spec = importlib.util.spec_from_file_location('ep_fsdp2_lora_deepseek_v41_export', cookbook_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # Opt-in env resolution: disabled by default, enabled by explicit dir or flag.
    assert mod._resolve_vllm_ascend_export_dir('/out/checkpoint-final', export_dir=None, export_keys=False) is None
    assert (
        mod._resolve_vllm_ascend_export_dir('/out/checkpoint-final', export_dir='/out/custom-ascend', export_keys=False)
        == '/out/custom-ascend'
    )
    assert (
        mod._resolve_vllm_ascend_export_dir('/out/checkpoint-final', export_dir=None, export_keys=True)
        == '/out/checkpoint-final-vllm-ascend'
    )

    # Cookbook re-exports helper, preserves 'all-linear', and handles o_a_proj + dotted target_modules.
    src_dir = tmp_path / 'src_all_linear'
    dst_dir = tmp_path / 'dst_all_linear'
    src_dir.mkdir()
    save_file(
        {
            'base_model.model.model.language_model.layers.0.self_attn.o_a_proj.lora_A.weight': torch.ones(4, 8),
        },
        str(src_dir / 'adapter_model.safetensors'),
    )
    (src_dir / 'adapter_config.json').write_text(
        json.dumps({'r': 4, 'target_modules': 'all-linear'}),
        encoding='utf-8',
    )
    mod.export_vllm_ascend_lora_checkpoint(src_dir, dst_dir)
    with safe_open(str(dst_dir / 'adapter_model.safetensors'), framework='pt', device='cpu') as reader:
        assert list(reader.keys()) == ['base_model.model.model.layers.0.self_attn.wo_a.lora_A.weight']
    assert json.loads((dst_dir / 'adapter_config.json').read_text(encoding='utf-8'))['target_modules'] == 'all-linear'

    # Collision check: refusing to silently overwrite when two source keys map to the same target key.
    collision_src = tmp_path / 'src_collision'
    collision_dst = tmp_path / 'dst_collision'
    collision_src.mkdir()
    save_file(
        {
            'base_model.model.model.language_model.layers.0.self_attn.q_a_proj.lora_A.weight': torch.ones(4, 8),
            'base_model.model.model.layers.0.self_attn.wq_a.lora_A.weight': torch.zeros(4, 8),
        },
        str(collision_src / 'adapter_model.safetensors'),
    )
    (collision_src / 'adapter_config.json').write_text(json.dumps({'r': 4}), encoding='utf-8')
    with pytest.raises(ValueError, match='collision'):
        mod.export_vllm_ascend_lora_checkpoint(collision_src, collision_dst)
