# Copyright (c) ModelScope Contributors. All rights reserved.
"""ZeRO-2 world_size=1 must reproduce plain-torch loss/gradients/post-step weights
(fp32, CPU); the oracle is computed independently here."""
import os

import pytest

torch = pytest.importorskip('torch')
deepspeed = pytest.importorskip('deepspeed')


@pytest.fixture(autouse=True)
def _isolated_deepspeed_state(monkeypatch):
    """Isolate Accelerate and Transformers even if a failing test keeps the plugin alive."""
    from accelerate.state import AcceleratorState
    from transformers.integrations import deepspeed as hf_deepspeed

    env_before = dict(os.environ)
    AcceleratorState._reset_state(reset_partial_state=True)
    monkeypatch.setattr(hf_deepspeed, '_hf_deepspeed_config_weak_ref', None)
    yield
    AcceleratorState._reset_state(reset_partial_state=True)
    os.environ.clear()
    os.environ.update(env_before)


@pytest.fixture(autouse=True, scope='module')
def _deepspeed_process_group():
    """Share one real Gloo group across engines, including DeepSpeed's cached subgroups."""
    import torch.distributed as dist
    from deepspeed.accelerator import real_accelerator
    from deepspeed.comm import comm
    from deepspeed.utils import groups as ds_groups

    with pytest.MonkeyPatch.context() as patch:
        for key, value in (('RANK', '0'), ('WORLD_SIZE', '1'), ('LOCAL_RANK', '0')):
            patch.setenv(key, value)
        patch.setenv('CUDA_VISIBLE_DEVICES', '')
        patch.setenv('DS_ACCELERATOR', 'cpu')
        # ACCELERATE_USE_CPU selects plain DDP and bypasses the DeepSpeed plugin.
        patch.setenv('ACCELERATE_USE_CPU', 'false')
        patch.setenv('ACCELERATE_TORCH_DEVICE', 'cpu')
        patch.setattr(real_accelerator, 'ds_accelerator', None)
        # A GPU import omits this optional CPU extension from DeepSpeed's op registry.
        patch.setitem(deepspeed.ops.__compatible_ops__, 'deepspeed_shm_comm', False)
        patch.setattr(comm, 'cdb', None)
        for name in ('_WORLD_GROUP', '_TENSOR_MODEL_PARALLEL_GROUP', '_DATA_PARALLEL_GROUP', '_MODEL_PARALLEL_GROUP'):
            patch.setattr(ds_groups, name, None)
        owns_group = not dist.is_initialized()
        if owns_group:
            dist.init_process_group('gloo', store=dist.HashStore(), rank=0, world_size=1)
        try:
            deepspeed.init_distributed('gloo', auto_mpi_discovery=False)
            yield
        finally:
            if owns_group:
                dist.destroy_process_group()


def _model():
    torch.manual_seed(7)
    return torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.ReLU(), torch.nn.Linear(8, 8))


def test_zero2_world1_matches_plain_torch_numerics():
    from twinkle.model.transformers.strategy.deepspeed import DeepSpeedStrategy
    x = torch.randn(2, 8)
    ref, ds = _model(), _model()
    ref_opt = torch.optim.AdamW(ref.parameters(), lr=1e-3)
    ref_loss = ref(x).square().mean()
    ref_loss.backward()
    ref_grads = [p.grad.detach().clone() for p in ref.parameters()]
    ref_opt.step()

    ds = _model()
    captured = {}
    for name, param in ds.named_parameters():
        param.register_hook(lambda grad, name=name: captured.__setitem__(name, grad.detach().clone()))
    strategy = DeepSpeedStrategy(mixed_precision='no', deepspeed_config={
        'zero_optimization': {'stage': 2}, 'fp16': {'enabled': False},
        'train_micro_batch_size_per_gpu': 2, 'gradient_accumulation_steps': 1})
    ds_opt = torch.optim.AdamW(ds.parameters(), lr=1e-3)
    strategy.fill_auto(2, 1)
    engine, ds_opt = strategy.accelerator.prepare(ds, ds_opt)
    assert engine.device.type == 'cpu'
    assert engine.zero_optimization_stage() == 2
    ds_loss = engine(x).square().mean()
    strategy.accelerator.backward(ds_loss)
    ds_grads = [captured[name] for name, _ in ds.named_parameters()]
    ds_opt.step()
    ds_opt.zero_grad()

    assert float(ds_loss.detach()) == pytest.approx(float(ref_loss.detach()), rel=1e-5)
    for a, b in zip(ref_grads, ds_grads):
        assert torch.allclose(a, b, atol=1e-6)
    for a, b in zip(ref.parameters(), ds.parameters()):
        assert torch.allclose(a.detach(), b.detach(), atol=1e-6)


def test_reverse_doubled_lr_moves_the_update():
    from twinkle.model.transformers.strategy.deepspeed import DeepSpeedStrategy
    x = torch.randn(2, 8)
    ref = _model()
    ref_opt = torch.optim.AdamW(ref.parameters(), lr=1e-3)
    ref(x).square().mean().backward()
    ref_opt.step()

    ds = _model()
    strategy = DeepSpeedStrategy(mixed_precision='no', deepspeed_config={
        'zero_optimization': {'stage': 2}, 'fp16': {'enabled': False},
        'train_micro_batch_size_per_gpu': 2, 'gradient_accumulation_steps': 1})
    ds_opt = torch.optim.AdamW(ds.parameters(), lr=2e-3)  # single-point perturbation
    strategy.fill_auto(2, 1)
    engine, ds_opt = strategy.accelerator.prepare(ds, ds_opt)
    strategy.accelerator.backward(engine(x).square().mean())
    ds_opt.step()
    ds_opt.zero_grad()
    assert any(not torch.allclose(a.detach(), b.detach(), atol=1e-6)
               for a, b in zip(ref.parameters(), ds.parameters()))


@pytest.mark.parametrize('stage, options, partitioned', [
    pytest.param(2, {}, False, id='2-None-False'),
    pytest.param(3, {}, True, id='3-None-True'),
    pytest.param(3, {'zero3_init': False}, False, id='3-false-False'),
])
def test_pretrained_partition_timing(stage, options, partitioned):
    from transformers.integrations.deepspeed import is_deepspeed_zero3_enabled
    from twinkle.model.transformers.strategy.deepspeed import DeepSpeedStrategy

    strategy = DeepSpeedStrategy(mixed_precision='no', deepspeed_config={
        'zero_optimization': {'stage': stage}, 'train_micro_batch_size_per_gpu': 2,
        'gradient_accumulation_steps': 1}, **options)
    with strategy.pretrained_load_context():
        assert is_deepspeed_zero3_enabled() == partitioned
        model = _model()
    assert all(hasattr(p, 'ds_id') == partitioned for p in model.parameters())

    if stage == 3 and not partitioned:
        with pytest.raises(ValueError, match='load failed'):
            with strategy.pretrained_load_context():
                raise ValueError('load failed')
        assert is_deepspeed_zero3_enabled()
        expected = _model()
        strategy.wrap_model(model, torch.optim.AdamW(model.parameters()))
        for param, ref in zip(model.parameters(), expected.parameters()):
            assert param.numel() == 0
            torch.testing.assert_close(param.ds_tensor, ref.detach().flatten())
