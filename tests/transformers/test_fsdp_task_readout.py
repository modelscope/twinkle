# Copyright (c) ModelScope Contributors. All rights reserved.
import copy
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
from packaging.version import Version

from twinkle.model.tasks import get_task_spec_obj
from twinkle.model.transformers.strategy.base import TransformerStrategyBase
from twinkle.model.transformers.transformers import TransformersModel
from twinkle.module.head import SeqClsHead


class _Classifier(torch.nn.Module):
    def __init__(self, attached):
        super().__init__()
        self.backbone = torch.nn.Linear(32, 32)
        if attached:
            self.task_head = SeqClsHead(32, 1, squeeze_single=True)
        else:
            self.score = torch.nn.Linear(32, 1, bias=False)

    def forward(self, inputs_embeds, **kwargs):
        hidden = self.backbone(inputs_embeds)
        if hasattr(self, 'task_head'):
            return SimpleNamespace(hidden_states=(hidden,))
        return {'logits': self.score(hidden)[:, -1]}


def _value_forward(model, inputs):
    # Exercise both the legacy per-token patch and the attached-head readout
    # through the same entry point that TransformersModel's value task uses.
    wrapper = SimpleNamespace(model=model)
    wrapper._strip_encoder_position_ids = TransformersModel._strip_encoder_position_ids.__get__(wrapper)
    wrapper._clamp_padded_position_ids = TransformersModel._clamp_padded_position_ids.__get__(wrapper)
    # 8913eb64 routed every forward through strategy.readout_forward; bind the REAL base method
    # (its default body ignores self) so the double exercises product code, not a re-implementation.
    wrapper.strategy = SimpleNamespace(readout_forward=TransformerStrategyBase.readout_forward.__get__(wrapper))
    with get_task_spec_obj('value').transformers_context(model):
        return TransformersModel._forward_with_task_readout(
            wrapper, model, 'value', {'inputs_embeds': inputs})['logits']


@pytest.mark.parametrize('attached', [False, True], ids=['score', 'attached-head'])
def test_value_readout_is_visible_to_existing_post_forward_hooks(attached):
    model = _Classifier(attached)
    observed = []
    handle = model.register_forward_hook(lambda module, args, output: observed.append(output))
    try:
        output = _value_forward(model, torch.randn(1, 8, 32))
        assert observed[0]['logits'] is output
        assert output.shape == (1, 8)
        assert len(model._forward_hooks) == 1  # Only the caller's hook remains.
    finally:
        handle.remove()


def _fsdp_value_backward(rank, directory, attached):
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

    torch.set_num_threads(1)
    dist.init_process_group('gloo', init_method=f'file://{directory}/pg', rank=rank, world_size=2,
                            timeout=timedelta(seconds=30))
    try:
        torch.manual_seed(42)
        model = _Classifier(attached)
        reference = copy.deepcopy(model)
        mesh = init_device_mesh('cpu', (2,))
        policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32,
                                      output_dtype=torch.bfloat16)
        fully_shard(model.backbone, mesh=mesh, mp_policy=policy, reshard_after_forward=True)
        fully_shard(model, mesh=mesh, mp_policy=policy, reshard_after_forward=True)

        # PPO obtains old values in eval mode before the critic's first update.
        model.eval()
        with torch.no_grad():
            assert _value_forward(model, torch.randn(1, 8, 32)).shape == (1, 8)
        model.train()
        torch.manual_seed(100 + rank)
        for _ in range(4):
            inputs = torch.randn(1, 8, 32)
            output = _value_forward(model, inputs)
            (output.float().square().mean() / 4).backward()
            with torch.autocast('cpu', dtype=torch.bfloat16):
                expected_output = _value_forward(reference, inputs)
            torch.testing.assert_close(output, expected_output)
            (expected_output.float().square().mean() / 4).backward()

        # Catch missing head/backbone reductions as well as the zero-storage crash.
        expected_params = dict(reference.named_parameters())
        for name, parameter in model.named_parameters():
            expected_grad = expected_params[name].grad
            assert expected_grad is not None, name
            dist.all_reduce(expected_grad)
            expected_grad /= 2
            assert parameter.grad is not None, name
            actual_grad = parameter.grad.full_tensor()
            assert torch.isfinite(actual_grad).all(), name
            torch.testing.assert_close(actual_grad, expected_grad, rtol=2e-2, atol=2e-3)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(Version(torch.__version__.split('+')[0]) < Version('2.11'),
                    reason='CPU FSDP2 execution requires PyTorch 2.11 or newer')
@pytest.mark.parametrize('attached', [False, True], ids=['score', 'attached-head'])
def test_fsdp_value_readout_backward_after_inference(tmp_path, attached):
    torch.multiprocessing.spawn(_fsdp_value_backward, args=(str(tmp_path), attached), nprocs=2)


def test_task_forward_receives_active_adapter_head():
    seen = []

    class _TaskForwardHost(torch.nn.Module):
        def __init__(self, heads):
            super().__init__()
            self.task_forward = self.forward
            if heads is not None:
                self.task_heads = heads

        def forward(self, **kwargs):
            seen.append(dict(kwargs))
            return {'head': kwargs.get('decision_head')}

    head_a = torch.nn.Linear(4, 2)
    head_b = torch.nn.Linear(4, 2)
    host = _TaskForwardHost({'a': head_a, 'b': head_b})
    wrapper = SimpleNamespace(model=host)
    wrapper._strip_encoder_position_ids = TransformersModel._strip_encoder_position_ids.__get__(wrapper)
    wrapper._clamp_padded_position_ids = TransformersModel._clamp_padded_position_ids.__get__(wrapper)
    wrapper.strategy = SimpleNamespace(readout_forward=TransformerStrategyBase.readout_forward.__get__(wrapper))

    sample = {'input_ids': torch.ones(1, 2, dtype=torch.long)}
    out_a = TransformersModel._forward_with_task_readout(wrapper, host, 'decision', sample, adapter_name='a')
    out_b = TransformersModel._forward_with_task_readout(wrapper, host, 'decision', sample, adapter_name='b')
    assert out_a['head'] is head_a
    assert out_b['head'] is head_b
    assert 'decision_head' not in sample
    with pytest.raises(ValueError, match='missing'):
        TransformersModel._forward_with_task_readout(wrapper, host, 'decision', sample, adapter_name='missing')

    plain_host = _TaskForwardHost(None)
    wrapper.model = plain_host
    seen.clear()
    out_plain = TransformersModel._forward_with_task_readout(wrapper, plain_host, 'decision', sample)
    assert out_plain['head'] is None
    assert 'decision_head' not in seen[0]


def test_save_scoring_head_sidecar_uses_active_adapter_head(tmp_path):
    calls = []

    class _StubHead(torch.nn.Module):
        def __init__(self, tag):
            super().__init__()
            self.tag = tag

        def save_pretrained(self, save_dir, save_weights=True):
            calls.append((self.tag, save_weights))

    inner = torch.nn.Module()
    inner.scoring_head = _StubHead('base')
    host = torch.nn.Module()
    host.base_model = inner
    host.task_heads = {'default': _StubHead('default'), 'alt': _StubHead('alt')}

    tm = TransformersModel.__new__(TransformersModel)
    torch.nn.Module.__init__(tm)
    tm.model = host
    tm.optimizer_group = {'default': SimpleNamespace(), 'alt': SimpleNamespace()}
    tm.active_group = 'default'
    tm.strategy = SimpleNamespace(unwrap_model=lambda m: m)
    tm._task_head_is_master = lambda: True

    assert tm.save_scoring_head_sidecar(str(tmp_path / 'c1')) is True
    assert tm.save_scoring_head_sidecar(str(tmp_path / 'c2'), adapter_name='alt') is True
    assert tm.save_scoring_head_sidecar(str(tmp_path / 'c3'), save_weights=True, adapter_name='alt') is True
    assert calls == [('default', False), ('alt', False), ('alt', True)]

    host.task_heads['linear'] = torch.nn.Linear(4, 2)
    assert tm.save_scoring_head_sidecar(str(tmp_path / 'c4'), adapter_name='linear') is False


def test_build_task_head_respects_backend_builder_protocol(monkeypatch):
    import sys
    import types
    from twinkle.model.megatron.megatron import MegatronModel

    class _FakeLoader:

        @classmethod
        def build_task_head(cls, model_dir, config, processor):
            return ('transformers', model_dir)

        @classmethod
        def megatron_build_task_head(cls, model_dir, config, processor):
            raise NotImplementedError('Transformers-only family')

    mod = types.ModuleType('_fake_decision_loader_mod')
    mod._FakeLoader = _FakeLoader
    monkeypatch.setitem(sys.modules, '_fake_decision_loader_mod', mod)

    tm = TransformersModel.__new__(TransformersModel)
    tm._default_tokenizer = object()
    tm.hf_config = object()
    tm.model_id = '/tmp/model'
    assert tm._build_task_head('decision', ('_fake_decision_loader_mod', '_FakeLoader')) == (
        'transformers',
        '/tmp/model',
    )

    mm = MegatronModel.__new__(MegatronModel)
    mm._default_tokenizer = object()
    mm.hf_config = object()
    mm._model_path = '/tmp/model'
    with pytest.raises(NotImplementedError, match='Transformers-only'):
        mm._build_task_head('decision', ('_fake_decision_loader_mod', '_FakeLoader'))
