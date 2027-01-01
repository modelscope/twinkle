# Copyright (c) ModelScope Contributors. All rights reserved.
"""Tests for language_model_only: keep and freeze the visual path, skip the text-only dummy."""
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from twinkle.data_format import LANGUAGE_MODEL_ONLY_FLAG
from twinkle.model.transformers.frozen_tower import (
    lora_excludes_for_language_model_only, mark_language_model_only, visual_linear_module_names)
from twinkle.template import Template as _Template
from twinkle.template.utils import get_inputs_embeds_hf


class _Leaf(nn.Module):

    def __init__(self, features: int = 4):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(features, features))


class _VisionTower(nn.Module):

    def __init__(self, features: int = 4):
        super().__init__()
        self.blocks = nn.ModuleList([_Leaf(features) for _ in range(2)])
        self.merger = _Leaf(features=8)


class _Tower(nn.Module):
    """A plain module; detection keys on the attribute name (``visual``), not the class."""


class _TextTemplate(_Template):

    def __init__(self, *args, **kwargs):
        pass


class _MultimodalTemplate(_Template):
    media_types = frozenset({"image", "video"})

    def __init__(self, *args, **kwargs):
        pass


class _Group:

    def __init__(self, template):
        self.template = template


def _host(model, model_arch, templates=()):
    """A TransformersModel with only the state the language_model_only path reads."""
    from twinkle.model.transformers.transformers import TransformersModel

    host = object.__new__(TransformersModel)
    nn.Module.__init__(host)  # object.__new__ skips the Module ctor that sets up _modules
    host.model = model
    host.model_arch = {role: list(model_arch.get(role) or [])
                       for role in ("language_model", "vision_tower", "aligner")}
    host.optimizer_group = {f"a{i}": _Group(tpl) for i, tpl in enumerate(templates)}
    host.strategy = SimpleNamespace(unwrap_model=lambda model: model)
    host.mixed_precision = 'no'
    return host


def _apply_language_model_only(host):
    mark_language_model_only(host.model, host.model_arch)
    host._apply_parameter_freezes(freeze_towers={'vision_tower': True, 'aligner': True})


def _text_model():
    model = nn.Module()
    model.model = nn.Module()
    model.model.language_model = _Leaf()
    return model


def test_apply_freezes_the_tower_and_keeps_it():
    model = _text_model()
    model.model.visual = _VisionTower()
    host = _host(model, {"vision_tower": ["model.visual"], "aligner": ["model.visual.merger"]})

    _apply_language_model_only(host)

    assert hasattr(model.model, "visual"), "the tower must stay in the model"
    assert all(not parameter.requires_grad for parameter in model.model.visual.parameters())
    assert getattr(model.model.visual, LANGUAGE_MODEL_ONLY_FLAG, False) is True
    assert getattr(model, LANGUAGE_MODEL_ONLY_FLAG, False) is True


def test_freezing_runs_an_image_forward_without_autograd():
    model = _text_model()
    model.visual = nn.Linear(4, 4)
    host = _host(model, {"vision_tower": ["visual"]})
    _apply_language_model_only(host)

    out = model.visual(torch.ones(2, 4))

    assert out.requires_grad is False


def test_apply_raises_when_model_arch_names_no_tower_but_model_has_one():
    model = _text_model()
    model.model.visual = _Tower()
    host = _host(model, {"language_model": ["model.language_model"]})

    with pytest.raises(ValueError, match="needs model_arch"):
        _apply_language_model_only(host)
    assert hasattr(model.model, "visual")


def test_genuine_text_checkpoint_is_allowed():
    model = _text_model()
    host = _host(model, {"language_model": ["model.language_model"]})

    _apply_language_model_only(host)

    assert getattr(model, LANGUAGE_MODEL_ONLY_FLAG, False) is True


class _RecordingTower(nn.Module):

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(2, 2))
        self.calls = 0

    @property
    def dtype(self):
        return self.weight.dtype

    def forward(self, pixel_values, grid_thw=None):
        self.calls += 1
        return torch.zeros(pixel_values.shape[0], 4)


class _ImageProcessor:

    merge_size = 1

    def __call__(self, images=None, return_tensors=None):
        return {
            "pixel_values": torch.zeros(1, 3, 2, 2),
            "image_grid_thw": torch.tensor([[1, 2, 2]]),
        }


class _Processor:
    image_processor = _ImageProcessor()


def _text_inputs(length=3):
    return {"input_ids": torch.zeros(2, length, dtype=torch.long)}


def test_text_only_frozen_tower_skips_the_dummy_forward():
    tower = _RecordingTower()
    tower.weight.requires_grad_(False)
    setattr(tower, LANGUAGE_MODEL_ONLY_FLAG, True)
    inputs_embeds = torch.randn(2, 3, 8)

    out = get_inputs_embeds_hf(
        inputs_embeds, _text_inputs(), tower, processor=None, config=SimpleNamespace())

    assert out is inputs_embeds
    assert tower.calls == 0


def test_text_only_trainable_visual_keeps_the_dummy_forward():
    tower = _RecordingTower()
    tower.weight.requires_grad_(True)
    setattr(tower, LANGUAGE_MODEL_ONLY_FLAG, True)
    inputs_embeds = torch.randn(2, 3, 8)

    out = get_inputs_embeds_hf(
        inputs_embeds, _text_inputs(), tower, processor=_Processor(), config=SimpleNamespace())

    assert tower.calls == 1
    assert torch.equal(out, inputs_embeds)


def test_default_text_only_behavior_still_uses_the_dummy():
    tower = _RecordingTower()
    tower.weight.requires_grad_(False)
    inputs_embeds = torch.randn(2, 3, 8)

    get_inputs_embeds_hf(
        inputs_embeds, _text_inputs(), tower, processor=_Processor(), config=SimpleNamespace())

    assert tower.calls == 1


def test_image_input_still_uses_the_frozen_tower():
    tower = _RecordingTower()
    tower.weight.requires_grad_(False)
    setattr(tower, LANGUAGE_MODEL_ONLY_FLAG, True)
    inputs_embeds = torch.randn(1, 2, 8)
    inputs = {
        "input_ids": torch.zeros(1, 2, dtype=torch.long),
        "pixel_values": torch.zeros(1, 3, 2, 2),
        "image_grid_thw": torch.tensor([[1, 2, 2]]),
    }

    get_inputs_embeds_hf(
        inputs_embeds, inputs, tower, processor=_Processor(), config=SimpleNamespace(image_token_id=999))

    assert tower.calls == 1


class _GCTower(nn.Module):

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(1))
        self.enable_calls = 0
        self.disable_calls = 0

    def gradient_checkpointing_enable(self, **kwargs):
        self.enable_calls += 1

    def gradient_checkpointing_disable(self):
        self.disable_calls += 1


def test_frozen_vision_tower_skips_vit_gradient_checkpointing(caplog):
    tower = _GCTower()
    tower.weight.requires_grad_(False)
    model = nn.Module()
    model.model = nn.Module()
    model.model.visual = tower
    host = _host(model, {"vision_tower": ["model.visual"]})

    with caplog.at_level("INFO"):
        host._configure_vit_gradient_checkpointing(True, None, ["model.visual"])

    assert tower.enable_calls == 0
    assert tower.disable_calls == 1
    assert any("the tower is frozen" in record.getMessage() for record in caplog.records)


def test_trainable_vision_tower_still_gets_vit_gradient_checkpointing():
    tower = _GCTower()
    tower.weight.requires_grad_(True)
    model = nn.Module()
    model.model = nn.Module()
    model.model.visual = tower
    host = _host(model, {"vision_tower": ["model.visual"]})

    host._configure_vit_gradient_checkpointing(True, None, ["model.visual"])

    assert tower.enable_calls == 1
    assert tower.disable_calls == 0


def test_refresh_vit_gradient_checkpointing_after_vision_lora():
    tower = _GCTower()
    tower.weight.requires_grad_(False)
    model = nn.Module()
    model.model = nn.Module()
    model.model.visual = tower
    host = _host(model, {"vision_tower": ["model.visual"]})
    host._vit_gradient_checkpointing_config = (True, None)

    host._refresh_vit_gradient_checkpointing()
    assert tower.enable_calls == 0
    assert tower.disable_calls == 1

    tower.weight.requires_grad_(True)  # a vision adapter attached after construction
    host._refresh_vit_gradient_checkpointing()
    assert tower.enable_calls == 1


def test_multi_lora_resolve_target_modules():
    from peft import LoraConfig

    from twinkle.model.multi_lora import MultiLora

    assert MultiLora.resolve_target_modules('all-linear', None) == 'all-linear'
    assert MultiLora.resolve_target_modules('all-linear', {'target_modules': ['language.0']}) == ['language.0']
    config = LoraConfig(r=2, target_modules=['language.0'])
    assert MultiLora.resolve_target_modules('all-linear', config) == {'language.0'}


def test_multi_lora_language_model_only_keeps_visual_out_of_slots():
    from peft.tuners.lora import LoraLayer

    from twinkle.model.multi_lora import MultiLora
    from twinkle.model.transformers.multi_lora_transformers import MultiLoraTransformersModel

    model = nn.Module()
    model.language = nn.Sequential(nn.Linear(4, 4))
    model.visual = nn.Sequential(nn.Linear(4, 4))
    model.aligner = nn.Sequential(nn.Linear(4, 4))
    host = object.__new__(MultiLoraTransformersModel)
    nn.Module.__init__(host)
    host.model = model
    host.model_arch = {
        'language_model': ['language'],
        'vision_tower': ['visual'],
        'aligner': ['aligner'],
    }

    assert visual_linear_module_names(model, host.model_arch) == ['visual.0', 'aligner.0']
    excluded = lora_excludes_for_language_model_only(model, host.model_arch, 'all-linear')
    assert excluded == ['visual.0', 'aligner.0']

    manager = MultiLora(max_loras=2, max_r=2)
    wrapped = manager.patch(model, target_modules='all-linear', exclude_modules=excluded)
    adapted = [name for name, layer in wrapped.named_modules() if isinstance(layer, LoraLayer)]
    assert adapted, 'the language model must still get LoRA slots'
    assert all('visual' not in name and 'aligner' not in name for name in adapted)
    assert any(name.endswith('language.0') for name in adapted)

    manager.reset_adapter_status()
    visual_slots = [name for name, _ in wrapped.named_parameters()
                    if '.visual.' in name and '.lora_' in name]
    aligner_slots = [name for name, _ in wrapped.named_parameters()
                     if '.aligner.' in name and '.lora_' in name]
    assert visual_slots == []
    assert aligner_slots == []


def test_multi_lora_language_model_only_rejects_explicit_visual_targets():
    from twinkle.model.transformers.multi_lora_transformers import MultiLoraTransformersModel

    model = nn.Module()
    model.language = nn.Sequential(nn.Linear(4, 4))
    model.visual = nn.Sequential(nn.Linear(4, 4))
    host = object.__new__(MultiLoraTransformersModel)
    nn.Module.__init__(host)
    host.model = model
    host.model_arch = {'language_model': ['language'], 'vision_tower': ['visual'], 'aligner': []}

    with pytest.raises(ValueError, match='does not allow vision target_modules'):
        lora_excludes_for_language_model_only(model, host.model_arch, ['0'])


def test_set_template_allows_a_multimodal_template():
    from twinkle.model.transformers.transformers import TransformersModel

    host = _host(_text_model(), {}, templates=[_TextTemplate()])
    host.language_model_only = True
    host.tokenizer_id = "stub"
    host._get_default_group = lambda: "a0"

    TransformersModel.set_template(host, _MultimodalTemplate())

    assert isinstance(host.optimizer_group["a0"].template, _MultimodalTemplate)


def _save_host(model, language_model_only=True):
    """A TransformersModel wired just enough to reach the save path."""
    from twinkle.model.transformers.transformers import TransformersModel

    host = object.__new__(TransformersModel)
    nn.Module.__init__(host)
    object.__setattr__(host, "language_model_only", language_model_only)
    object.__setattr__(host, "optimizer_group", {"": type("G", (), {"cur_step": 0})()})
    object.__setattr__(host, "model", model)
    object.__setattr__(host, "strategy", type("S", (), {"unwrap_model": lambda self, m: m})())
    object.__setattr__(host, "_lazy_wrap_model", lambda: None)
    return host


def test_save_does_not_refuse_language_model_only(tmp_path):
    host = _save_host(nn.Module(), language_model_only=True)
    # A plain nn.Module is not a full HF model, so the save may fail later; the opt-in must not
    # be the thing that rejects it.
    try:
        host.save("ckpt", output_dir=str(tmp_path))
    except ValueError as exc:
        assert "language_model_only" not in str(exc)
    except Exception:
        pass


# --- real-model check (tiny, randomly initialized Qwen3.5 on CPU) -----------------------------


def _tiny_qwen3_5():
    transformers = pytest.importorskip("transformers")
    if not hasattr(transformers, "Qwen3_5Config"):
        pytest.skip("this transformers build has no Qwen3.5")
    cfg = transformers.Qwen3_5Config(
        text_config=dict(hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                         num_attention_heads=2, num_key_value_heads=2, vocab_size=64),
        vision_config=dict(depth=1, hidden_size=8, intermediate_size=16, num_heads=2,
                           out_hidden_size=16, num_position_embeddings=16),
    )
    return transformers.Qwen3_5ForConditionalGeneration(cfg)


def _tower_params(model):
    return sum(p.numel() for name, p in model.named_parameters() if name.startswith("model.visual"))


def test_real_qwen3_5_tower_is_kept_frozen_and_still_forwards():
    model = _tiny_qwen3_5()
    before = _tower_params(model)
    assert before > 0, "the tiny Qwen3.5 should carry a vision tower"

    host = _host(model, {"vision_tower": ["model.visual"], "aligner": ["model.visual.merger"]})
    _apply_language_model_only(host)

    assert hasattr(model.model, "visual")
    assert _tower_params(model) == before
    assert not any(parameter.requires_grad for parameter in model.model.visual.parameters())
    assert getattr(model, LANGUAGE_MODEL_ONLY_FLAG, False) is True

    model.eval()
    with torch.no_grad():
        out = model(input_ids=torch.randint(1, 64, (2, 8)), use_cache=False)
    assert out.logits.shape == (2, 8, 64)


def test_real_qwen3_5_without_model_arch_is_reported_not_silently_kept():
    model = _tiny_qwen3_5()
    host = _host(model, {"language_model": ["model.language_model"]})
    with pytest.raises(ValueError, match=r"model\.visual"):
        _apply_language_model_only(host)
    assert hasattr(model.model, "visual")
