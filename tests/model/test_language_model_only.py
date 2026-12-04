# Copyright (c) ModelScope Contributors. All rights reserved.
"""Unit tests for the language_model_only opt-in (vision module stripping)."""

import pytest
import torch
import torch.nn as nn

from twinkle.utils.transformers_utils import strip_vision_modules


class _Leaf(nn.Module):
    def __init__(self, features: int = 4):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(features, features))


class _VisionTower(nn.Module):
    def __init__(self, features: int = 4):
        super().__init__()
        self.blocks = nn.ModuleList([_Leaf(features) for _ in range(2)])
        self.merger = _Leaf(features=8)


def _build_model(features: int = 4) -> nn.Module:
    model = nn.Module()
    model.model = nn.Module()
    model.model.language_model = _Leaf()
    model.model.visual = _VisionTower(features)
    model.visual = _VisionTower(features)
    model.lm_head = _Leaf()
    return model


def test_strips_declared_tower_and_aligner_prefixes():
    model = _build_model()
    model_arch = {
        "language_model": ["model.language_model"],
        "vision_tower": ["visual"],
        "aligner": ["model.visual.merger"],
    }
    removed = dict(strip_vision_modules(model, model_arch))
    assert set(removed) == {"visual", "model.visual.merger"}
    assert removed["visual"] > 0
    assert not hasattr(model, "visual")
    assert not hasattr(model.model.visual, "merger")
    # language model and lm_head stay untouched
    assert isinstance(model.model.language_model, _Leaf)
    assert isinstance(model.lm_head, _Leaf)
    # declared roles are cleared so downstream vision logic sees a text model
    assert model_arch["vision_tower"] == []
    assert model_arch["aligner"] == []
    assert model_arch["language_model"] == ["model.language_model"]


def test_tolerates_text_only_checkpoint_with_multimodal_declaration():
    model = _build_model()
    delattr(model, "visual")
    delattr(model.model, "visual")
    model_arch = {"language_model": [], "vision_tower": ["visual"], "aligner": ["model.visual.merger"]}
    assert strip_vision_modules(model, model_arch) == []
    assert model_arch["vision_tower"] == []
    assert model_arch["aligner"] == []


def test_missing_intermediate_prefix_does_not_raise():
    model = _build_model()
    delattr(model, "visual")
    model_arch = {"language_model": [], "vision_tower": ["visual.tower"], "aligner": []}
    assert strip_vision_modules(model, model_arch) == []


def test_string_role_value_is_not_expected_here():
    # strip_vision_modules runs after the role normalization (str -> [str]); a bare string would
    # iterate characters, so the helper must simply find nothing rather than corrupt the model.
    model = _build_model()
    model_arch = {"language_model": [], "vision_tower": "visual", "aligner": []}
    assert strip_vision_modules(model, model_arch) == []
    assert hasattr(model, "visual")


@pytest.mark.parametrize("features", [4, 8])
def test_param_counts_match_removed_modules(features):
    model = _build_model(features)
    expected = sum(p.numel() for p in model.visual.parameters())
    model_arch = {"language_model": [], "vision_tower": ["visual"], "aligner": []}
    removed = dict(strip_vision_modules(model, model_arch))
    assert removed["visual"] == expected == (2 * features * features + 8 * 8)


# --- model-level guards (see review on #436) -------------------------------------------------
#
# `strip_vision_modules` cannot tell "text-only checkpoint" from "the caller forgot model_arch",
# and it knows nothing about the template. `TransformersModel` decides both; these tests drive the
# real call sites so the wiring (not just the helper) is covered.


class _Tower(nn.Module):
    """A plain module; the guard keys on the attribute name (``visual``), not the class."""


from twinkle.template import Template as _Template


class _TextTemplate(_Template):
    # ``is_multimodal`` derives from ``media_types``; the base Template declares none.
    def __init__(self, *args, **kwargs):
        pass


class _MultimodalTemplate(_Template):
    # Mimics Qwen3_5Template: multimodal media types make ``is_multimodal`` True.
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
    return host


def _text_model():
    model = nn.Module()
    model.model = nn.Module()
    model.model.language_model = _Leaf()
    return model


def test_raises_when_model_arch_names_no_tower_but_model_has_one():
    # Review #2: without model_arch the opt-in used to be a silent no-op that still set the SP
    # marker and logged "nothing to remove" while the tower stayed resident.
    model = _text_model()
    model.model.visual = _Tower()
    host = _host(model, {"language_model": ["model.language_model"]})
    with pytest.raises(ValueError, match="could not remove any vision module"):
        host._apply_language_model_only()
    assert hasattr(model.model, "visual")
    assert not getattr(model, "_twinkle_language_model_only", False)


def test_genuine_text_checkpoint_is_allowed_and_leaves_no_marker():
    model = _text_model()
    host = _host(model, {"language_model": ["model.language_model"]})
    host._apply_language_model_only()
    assert not getattr(model, "_twinkle_language_model_only", False)


def test_strip_sets_sp_marker_and_clears_roles():
    model = _text_model()
    model.visual = _Leaf()
    host = _host(model, {"vision_tower": ["visual"], "aligner": []})
    host._apply_language_model_only()
    assert not hasattr(model, "visual")
    assert model._twinkle_language_model_only is True
    assert host.model_arch["vision_tower"] == []


def test_template_check_runs_before_anything_is_stripped():
    # A failing precondition must not leave a half-stripped model behind.
    model = _text_model()
    model.visual = _Leaf()
    host = _host(model, {"vision_tower": ["visual"]}, templates=[_MultimodalTemplate()])
    with pytest.raises(ValueError, match="multimodal"):
        host._apply_language_model_only()
    assert hasattr(model, "visual")
    assert not getattr(model, "_twinkle_language_model_only", False)


def test_set_template_refuses_a_multimodal_template_after_the_strip():
    # Review #1: Qwen3_5Template._post_encode reads base_model.model.visual on every forward, even
    # for a text batch. The template only arrives after construction, so set_template must refuse it.
    from twinkle.model.transformers.transformers import TransformersModel

    model = _text_model()
    model.visual = _Leaf()
    host = _host(model, {"vision_tower": ["visual"]}, templates=[_TextTemplate()])
    host.language_model_only = True
    host._apply_language_model_only()
    assert not hasattr(model, "visual")

    host.tokenizer_id = "stub"
    host._get_default_group = lambda: "a0"
    with pytest.raises(ValueError, match="multimodal"):
        TransformersModel.set_template(host, _MultimodalTemplate())
    assert isinstance(host.optimizer_group["a0"].template, _TextTemplate)


def test_set_template_allows_a_text_only_template_after_the_strip():
    from twinkle.model.transformers.transformers import TransformersModel

    model = _text_model()
    model.visual = _Leaf()
    host = _host(model, {"vision_tower": ["visual"]}, templates=[_TextTemplate()])
    host.language_model_only = True
    host._apply_language_model_only()

    host.tokenizer_id = "stub"
    host._get_default_group = lambda: "a0"
    TransformersModel.set_template(host, _TextTemplate())
    assert isinstance(host.optimizer_group["a0"].template, _TextTemplate)


def test_set_template_is_unaffected_without_the_opt_in():
    from twinkle.model.transformers.transformers import TransformersModel

    host = _host(_text_model(), {}, templates=[_TextTemplate()])
    host.language_model_only = False
    host.tokenizer_id = "stub"
    host._get_default_group = lambda: "a0"
    TransformersModel.set_template(host, _MultimodalTemplate())
    assert isinstance(host.optimizer_group["a0"].template, _MultimodalTemplate)


def _save_host(model, language_model_only=True):
    """A TransformersModel wired just enough to reach the save guard."""
    from twinkle.model.transformers.transformers import TransformersModel

    host = object.__new__(TransformersModel)
    nn.Module.__init__(host)
    object.__setattr__(host, "language_model_only", language_model_only)
    object.__setattr__(host, "optimizer_group", {"": type("G", (), {"cur_step": 0})()})
    object.__setattr__(host, "model", model)
    object.__setattr__(host, "strategy", type("S", (), {"unwrap_model": lambda self, m: m})())
    object.__setattr__(host, "_lazy_wrap_model", lambda: None)
    return host


def test_full_model_save_is_refused_even_when_the_host_is_a_peft_model(tmp_path):
    # Review #3, the subtle half: what ``save`` writes is decided by the adapter NAME, not by
    # ``isinstance(model, PeftModel)``. A LoRA host whose tenant is the default group writes the full
    # model, so a guard keyed on ``is_peft`` would let it through and emit a checkpoint with no tower.
    peft = pytest.importorskip("peft")
    model = _tiny_qwen3_5()
    stripped = _host(model, {"vision_tower": ["model.visual"], "aligner": ["model.visual.merger"]})
    stripped._apply_language_model_only()
    wrapped = peft.get_peft_model(
        model, peft.LoraConfig(r=2, target_modules=["gate_proj", "up_proj", "down_proj"],
                               task_type="CAUSAL_LM"))
    assert isinstance(wrapped, peft.PeftModel)  # the trap: is_peft is True here

    host = _save_host(wrapped)
    with pytest.raises(ValueError, match="cannot save a full-model checkpoint"):
        host.save("ckpt", output_dir=str(tmp_path))
    assert not (tmp_path / "ckpt").exists(), "nothing should be written"


def test_save_without_the_opt_in_is_not_refused_by_this_guard(tmp_path):
    host = _save_host(nn.Module(), language_model_only=False)
    # A plain nn.Module is not a full HF model, so the save fails later -- what matters is that the
    # language_model_only guard is not the thing that fires.
    try:
        host.save("ckpt", output_dir=str(tmp_path))
    except ValueError as exc:
        assert "language_model_only" not in str(exc)
    except Exception:
        pass


# --- real-model check (tiny, randomly initialized Qwen3.5 on CPU) -----------------------------
#
# The stubs above assert the wiring; this asserts the feature against the model family it exists
# for. Qwen3.5's tower class is ``Qwen3_5VisionModel`` and its attribute is ``model.visual``, which
# is why the guard keys on the attribute name rather than on a list of class names.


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


def test_real_qwen3_5_tower_is_removed_and_still_forwards():
    import torch

    model = _tiny_qwen3_5()
    before = _tower_params(model)
    assert before > 0, "the tiny Qwen3.5 should carry a vision tower"

    host = _host(model, {"vision_tower": ["model.visual"], "aligner": ["model.visual.merger"]})
    host._apply_language_model_only()

    assert not hasattr(model.model, "visual")
    assert _tower_params(model) == 0
    assert model._twinkle_language_model_only is True

    model.eval()
    with torch.no_grad():
        out = model(input_ids=torch.randint(1, 64, (2, 8)), use_cache=False)
    assert out.logits.shape == (2, 8, 64)


def test_real_qwen3_5_without_model_arch_is_reported_not_silently_kept():
    # Its tower class is Qwen3_5VisionModel; an allowlist of class names missed it and the opt-in
    # silently kept the tower. Keyed on the attribute name, the model is found and reported.
    model = _tiny_qwen3_5()
    host = _host(model, {"language_model": ["model.language_model"]})
    with pytest.raises(ValueError, match=r"model\.visual"):
        host._apply_language_model_only()
    assert hasattr(model.model, "visual")
