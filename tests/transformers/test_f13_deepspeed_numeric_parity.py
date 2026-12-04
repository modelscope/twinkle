# Copyright (c) ModelScope Contributors. All rights reserved.
"""F13 (gap_20261129) — Q07-2 (U3_report.md:17): ZeRO-2 world_size=1 numeric parity.

Twin of ms-swift ``tests/v5/feature/sft/test_f13_deepspeed_numeric.py`` at the report's twinkle
landing point: the REAL ``DeepSpeedStrategy`` (accelerate + DeepSpeed ZeRO-2) must reproduce the
plain-torch loss / gradients / post-step weights on the same initial weights, input and client
optimizer (fp32, CPU, world_size=1). Oracle: the non-DeepSpeed path, computed independently here.
Reverse: a doubled learning rate on the ZeRO side must move the post-step weights.
"""
import os

import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('deepspeed')


@pytest.fixture(autouse=True)
def _isolated_deepspeed_state(monkeypatch):
    """Undo what the REAL DeepSpeedStrategy leaves process-global after each test.

    ``deepspeed.initialize`` initializes the DEFAULT torch process group and accelerate sets
    ``ACCELERATE_USE_DEEPSPEED=true`` in ``os.environ`` (accelerate/accelerator.py:362). The
    suite-wide ``AcceleratorState`` reset (tests/conftest.py) undoes neither. Measured downstream
    damage in the gap_20261129 CPU tier (tw_cpu_tier_final.log, HEAD b16f8919): f17 / ep_sgd /
    task_head_buffers die with "trying to initialize the default process group twice!",
    ``_save_mcore_optimizer`` flips to async_save=True because megatron.py:2111 reads
    ``dist.is_initialized()``, and plain ``Accelerator()`` constructions inherit a phantom
    DeepSpeed plugin (test_padding_free_forward_only). Same teardown contract as
    test_adapter_persistent_buffers.py::isolated_accelerator_state.

    The process group itself is torn down once per MODULE (below), not per test: deepspeed caches
    its data-parallel groups in deepspeed.utils.groups globals and _init_tp_mesh_device
    early-returns while they are set, so destroying the group between two tests in this file
    leaves the second engine broadcasting over a dead group (measured: torch get_global_rank
    ValueError). Within the module the second test reuses the first test's live group, exactly
    as the original passing CPU-tier run did.
    """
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
    # The declared contract is fp32/CPU/world1. CVD='' alone does not guarantee the CPU
    # accelerator once torch.cuda has cached a positive device count on a GPU-visible host;
    # DS_ACCELERATOR pins it (deepspeed/accelerator/real_accelerator.py:59), and ACCELERATE_USE_CPU
    # pins accelerate's PartialState CPU branch (state.py:876), which otherwise still sees CUDA.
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
