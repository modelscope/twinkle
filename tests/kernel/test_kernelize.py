import sys
import types

import pytest
import torch
import torch.nn as nn

from twinkle.kernel.core import HubRef, kernelize


class _SrcLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        return x


class _DstLayer(nn.Module):
    def forward(self, x):
        return x + 100


def test_kernelize_class_to_class_replacement():
    parent = nn.Sequential(_SrcLayer(), _SrcLayer())
    out = kernelize(parent, {_SrcLayer: _DstLayer})
    assert out is parent
    assert type(parent[0]) is _DstLayer
    assert type(parent[1]) is _DstLayer


def test_kernelize_empty_mapping_returns_model():
    m = _SrcLayer()
    assert kernelize(m, {}) is m
    assert type(m) is _SrcLayer


def test_kernelize_string_key_calls_setattr():
    mod_name = 'tests.kernel._tmp_kernelize_str'
    mod = types.ModuleType(mod_name)
    mod.target_fn = lambda x: x
    sys.modules[mod_name] = mod
    try:
        new_fn = lambda x: x * 3  # noqa: E731
        kernelize(nn.Linear(1, 1), {f'{mod_name}.target_fn': new_fn})
        assert mod.target_fn is new_fn
    finally:
        sys.modules.pop(mod_name, None)


def test_kernelize_rejects_unknown_key_type():
    with pytest.raises(TypeError, match='Unsupported mapping target'):
        kernelize(nn.Linear(1, 1), {42: _DstLayer})


def test_kernelize_no_mapping_applies_default_config(monkeypatch, caplog):
    """kernelize(model) with no mapping applies DEFAULT_KERNEL_CONFIG.

    With every backend unavailable, the model stays unchanged and the default
    config path emits no WARNING-level noise. Backend resolution is mocked so
    the test is deterministic even when optional kernels are installed.
    """
    import logging

    from twinkle.kernel import core

    resolved = []

    def unavailable(op, backends, **kwargs):
        resolved.append((op, backends, kwargs))
        return None, None

    monkeypatch.setattr(core, 'resolve_impl', unavailable)

    parent = nn.Sequential(_SrcLayer())
    with caplog.at_level(logging.WARNING):
        out = kernelize(parent)
    assert out is parent
    assert type(parent[0]) is _SrcLayer
    assert resolved
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


def test_kernelize_loads_hub_ref(monkeypatch):
    # Stand in for HF kernels: patch _load_hub_ref to return _DstLayer
    from twinkle.kernel import core as _core
    monkeypatch.setattr(_core, '_load_hub_ref', lambda ref: _DstLayer)

    parent = nn.Sequential(_SrcLayer())
    ref = HubRef('org/repo', 'X', revision='main')
    kernelize(parent, {_SrcLayer: ref})
    assert type(parent[0]) is _DstLayer


def test_worker_resolves_serialized_mapping(monkeypatch):
    from twinkle.kernel.core import build_kernel_mapping

    def resolve(op, backends, **kwargs):
        assert op.name == 'rms_norm' and backends == ('liger', 'npu')
        # The factory selects family-specific adapters from the defining module, even for an alias.
        assert kwargs['target'] == f'{nn.LayerNorm.__module__}.{nn.LayerNorm.__qualname__}'
        return _DstLayer, 'liger'

    def load(ref):
        assert ref == HubRef('org/repo', 'Layer', version=2)
        return _DstLayer

    monkeypatch.setattr('twinkle.kernel.core.resolve_impl', resolve)
    monkeypatch.setattr('twinkle.kernel.core._load_hub_ref', load)

    target = f'{__name__}._SrcLayer'
    mapping = build_kernel_mapping({
        target: f'{__name__}:_DstLayer',
        'torch.nn.LayerNorm': {'op': 'rms_norm', 'backends': ['liger', 'npu']},
        'torch.nn.Linear': {'hub': 'org/repo:Layer', 'version': '2'},
    })
    model = nn.ModuleList([_SrcLayer(), nn.LayerNorm(1), nn.Linear(1, 1)])
    kernelize(model, mapping)
    assert all(type(layer) is _DstLayer for layer in model)
    assert model[0](1) == 101


def test_worker_merges_before_kernelize():
    from twinkle.kernel import DEFAULT_KERNEL_CONFIG, build_kernel_mapping

    assert build_kernel_mapping() == {}
    assert build_kernel_mapping('default') == build_kernel_mapping(['default']) == DEFAULT_KERNEL_CONFIG
    liger = build_kernel_mapping(use_liger_kernel=True, liger_kernel_config={'rotary': False})
    assert set(liger) == {k for k, v in DEFAULT_KERNEL_CONFIG.items() if 'liger' in v.backends and v.op != 'rotary'}
    assert all(v.backends == ('liger', ) for v in liger.values())
    target = next(k for k, v in liger.items() if v.op == 'rms_norm')
    mapping = build_kernel_mapping({target: f'{__name__}:_DstLayer'}, True, {'rotary': False})
    assert mapping == {**liger, target: _DstLayer}
    named = build_kernel_mapping(['fla', 'rms_norm'], True, {'fla': False})
    assert named['fla'] == DEFAULT_KERNEL_CONFIG['fla']
    assert named[target] == DEFAULT_KERNEL_CONFIG[target]


def test_worker_rejects_class_chain_before_installation():
    from twinkle.kernel import build_kernel_mapping

    model = _SrcLayer()
    mapping = build_kernel_mapping({
        f'{__name__}._SrcLayer': f'{__name__}:_DstLayer',
        f'{__name__}._DstLayer': 'torch.nn:Identity',
    })
    with pytest.raises(ValueError, match='another target'):
        kernelize(model, mapping)
    assert type(model) is _SrcLayer


def _policy_forward(self, x):
    return x + self.w + 1


def _install_mapping(model, mapping):
    from twinkle.model.transformers import TransformersModel

    TransformersModel._apply_kernels(types.SimpleNamespace(model=model), mapping, False, None)


def test_worker_method_is_trainable_and_isolated():
    policy, reference = _SrcLayer(), _SrcLayer()
    target = f'{__name__}._SrcLayer.forward'
    _install_mapping(policy, {target: f'{__name__}:_policy_forward'})
    assert reference(0) == _SrcLayer()(0) == 0
    policy(torch.zeros(1)).square().sum().backward()
    torch.testing.assert_close(policy.w.grad, torch.tensor([2.0]))


def test_method_install_preserves_accelerate_hook():
    from accelerate.hooks import ModelHook, add_hook_to_module

    layer = _SrcLayer()
    add_hook_to_module(layer, ModelHook())
    with pytest.raises(ValueError, match='forward'):
        _install_mapping(layer, {f'{__name__}._SrcLayer.forward': f'{__name__}:_policy_forward'})
    assert layer(0) == 0


@pytest.mark.parametrize('target,op,reason', [
    ('torch.nn.Identity', 'sdpa_attention', 'own installer'),
    ('transformers.models.qwen3.modeling_qwen3.Qwen3MLP.forward', 'rms_norm', 'expected op'),
    ('torch.nn.functional.relu', 'swiglu', 'shared across models'),
])
def test_worker_rejects_invalid_target(target, op, reason):
    from twinkle.kernel.core import build_kernel_mapping

    with pytest.raises(ValueError, match=reason):
        build_kernel_mapping({target: {'op': op, 'backends': ['npu']}})


def _custom_linear(self, x):
    return nn.functional.linear(x, self.weight, self.bias) + 1


class _ScaledHead(nn.Linear):

    def forward(self, x):
        return 2 * super().forward(x)


@pytest.mark.parametrize('target,impl', [
    ('torch.nn.Linear.forward', '_custom_linear'),
    ('torch.nn.Linear', '_ScaledHead'),
])
def test_fused_loss_preserves_custom_output_head(target, impl):
    from twinkle.loss import LigerFusedLinearCrossEntropyLoss
    from twinkle.model.transformers.transformers import _fused_lm_head_context

    class Model(nn.Module):

        def __init__(self):
            super().__init__()
            self.lm_head = nn.Linear(4, 8)

        def forward(self, x):
            return {'logits': self.lm_head(x)}

    model = Model()
    x = torch.randn(2, 4)
    original = model(x)['logits']
    _install_mapping(model, {target: f'{__name__}:{impl}'})
    expected = model(x)['logits']
    assert not torch.equal(original, expected)
    labels = torch.tensor([1, 3])
    criterion = LigerFusedLinearCrossEntropyLoss(reduction='mean')
    with _fused_lm_head_context(model, criterion, labels, False):
        outputs = model(x)
        assert 'lm_head' not in outputs
        torch.testing.assert_close(outputs['logits'], expected)
        loss = criterion({'labels': labels}, outputs)['loss']
        torch.testing.assert_close(loss, nn.functional.cross_entropy(expected, labels))
        loss.backward()
    assert model.lm_head.weight.grad is not None
