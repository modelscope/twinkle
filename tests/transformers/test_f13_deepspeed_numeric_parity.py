# Copyright (c) ModelScope Contributors. All rights reserved.
"""F13 (gap_20261129) — Q07-2 (U3_report.md:17): ZeRO-2 world_size=1 numeric parity.

Twin of ms-swift ``tests/v5/feature/sft/test_f13_deepspeed_numeric.py`` at the report's twinkle
landing point: the REAL ``DeepSpeedStrategy`` (accelerate + DeepSpeed ZeRO-2) must reproduce the
plain-torch loss / gradients / post-step weights on the same initial weights, input and client
optimizer (fp32, CPU, world_size=1). Oracle: the non-DeepSpeed path, computed independently here.
Reverse: a doubled learning rate on the ZeRO side must move the post-step weights.
"""
import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('deepspeed')


def _dist_env(monkeypatch):
    for key, value in (('MASTER_ADDR', '127.0.0.1'), ('MASTER_PORT', '29614'),
                       ('RANK', '0'), ('WORLD_SIZE', '1'), ('LOCAL_RANK', '0')):
        monkeypatch.setenv(key, value)
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '')


def _model():
    torch.manual_seed(7)
    return torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.ReLU(), torch.nn.Linear(8, 8))


def test_zero2_world1_matches_plain_torch_numerics(monkeypatch):
    from twinkle.model.transformers.strategy.deepspeed import DeepSpeedStrategy
    _dist_env(monkeypatch)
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


def test_reverse_doubled_lr_moves_the_update(monkeypatch):
    from twinkle.model.transformers.strategy.deepspeed import DeepSpeedStrategy
    _dist_env(monkeypatch)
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
