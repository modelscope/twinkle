# Copyright (c) ModelScope Contributors. All rights reserved.
"""ZeRO-2 world_size=1 must reproduce plain-torch loss/gradients/post-step weights
(fp32, CPU); the oracle is computed independently here."""
import os

import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('deepspeed')


@pytest.fixture(autouse=True)
def _isolated_deepspeed_state(monkeypatch):
    """Undo DeepSpeedStrategy's process-global leftovers: the default torch process group
    and ``ACCELERATE_USE_DEEPSPEED`` in os.environ. The group is torn down once per MODULE,
    not per test: deepspeed caches its parallel groups, so destroying it between tests
    leaves the next engine broadcasting over a dead group."""
    from accelerate.state import AcceleratorState
    env_before = dict(os.environ)
    AcceleratorState._reset_state(reset_partial_state=True)
    # get_accelerator() caches its first choice in real_accelerator.ds_accelerator; clear the
    # cache so the DS_ACCELERATOR=cpu pin below is honored even after a GPU-visible earlier test.
    from deepspeed.accelerator import real_accelerator
    monkeypatch.setattr(real_accelerator, 'ds_accelerator', None)
    yield monkeypatch
    AcceleratorState._reset_state(reset_partial_state=True)
    os.environ.clear()
    os.environ.update(env_before)


@pytest.fixture(autouse=True, scope='module')
def _release_deepspeed_process_group():
    """After the LAST test of this module, release the default process group and the cached
    deepspeed parallel groups so the next file starts from a clean process."""
    yield
    import torch.distributed as dist
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()
    from deepspeed.utils import groups as ds_groups
    ds_groups._TENSOR_MODEL_PARALLEL_GROUP = None
    ds_groups._DATA_PARALLEL_GROUP = None
    ds_groups._MODEL_PARALLEL_GROUP = None


def _dist_env(monkeypatch):
    for key, value in (('MASTER_ADDR', '127.0.0.1'), ('MASTER_PORT', '29614'),
                       ('RANK', '0'), ('WORLD_SIZE', '1'), ('LOCAL_RANK', '0')):
        monkeypatch.setenv(key, value)
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '')
    # CVD='' alone does not guarantee CPU once torch.cuda cached a device count; DS_ACCELERATOR
    # and ACCELERATE_USE_CPU pin the CPU accelerator and accelerate's PartialState CPU branch.
    monkeypatch.setenv('DS_ACCELERATOR', 'cpu')
    monkeypatch.setenv('ACCELERATE_USE_CPU', 'true')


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


@pytest.mark.parametrize('stage, flag, partitioned', [(2, None, False), (3, None, True), (3, 'false', False)])
def test_pretrained_partition_timing(monkeypatch, stage, flag, partitioned):
    from transformers.integrations.deepspeed import is_deepspeed_zero3_enabled
    from twinkle.model.transformers.strategy.deepspeed import DeepSpeedStrategy

    # ZeRO-3 zero.Init on the CPU accelerator drives DeepSpeed's shared-memory comm op
    # (deepspeed_shm_comm). When that extension is not built in this environment the op cannot
    # load, so skip the zero3 cases rather than fail on a missing optional backend.
    if stage == 3:
        from deepspeed.git_version_info import installed_ops
        if not installed_ops.get('deepspeed_shm_comm', False):
            pytest.skip('deepspeed CPU shm_comm op (deepspeed_shm_comm) is not built in this environment')

    _dist_env(monkeypatch)
    if flag is None:
        monkeypatch.delenv('ACCELERATE_DEEPSPEED_ZERO3_INIT', raising=False)
    else:
        monkeypatch.setenv('ACCELERATE_DEEPSPEED_ZERO3_INIT', flag)
    strategy = DeepSpeedStrategy(mixed_precision='no', deepspeed_config={
        'zero_optimization': {'stage': stage}, 'train_micro_batch_size_per_gpu': 2,
        'gradient_accumulation_steps': 1})
    with strategy.pretrained_load_context():
        assert is_deepspeed_zero3_enabled() == partitioned
        model = _model()
    assert all(hasattr(p, 'ds_id') == partitioned for p in model.parameters())

    if flag == 'false':
        with pytest.raises(ValueError, match='load failed'):
            with strategy.pretrained_load_context():
                raise ValueError('load failed')
        assert is_deepspeed_zero3_enabled()
        expected = _model()
        strategy.wrap_model(model, torch.optim.AdamW(model.parameters()))
        for param, ref in zip(model.parameters(), expected.parameters()):
            assert param.numel() == 0
            torch.testing.assert_close(param.ds_tensor, ref.detach().flatten())
