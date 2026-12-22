# Copyright (c) ModelScope Contributors. All rights reserved.
import os
import socket

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn

from twinkle.utils.grad_clip import normalize_and_clip_grad_norm


def _free_port() -> int:
    # TCPStore's server socket binds the wildcard address, so the probe must bind the same scope:
    # a loopback-only probe can return a port occupied on another interface (EADDRINUSE at init).
    with socket.socket() as sock:
        sock.bind(('', 0))
        return sock.getsockname()[1]



def _parameter(grad_value):
    parameter = nn.Parameter(torch.tensor([0.0]))
    parameter.grad = torch.tensor([float(grad_value)])
    return parameter


class TestNormalizeAndClipGradNorm:

    @pytest.mark.parametrize('divisor, tokens, expert_grad, dense_grad', [(4, 2, 24, 8), (1, 2, 6, 8), (4, 0, 12, 4)])
    def test_ep_clip_only_updates_the_requested_parameters(self, monkeypatch, divisor, tokens, expert_grad, dense_grad):
        from twinkle import Platform

        monkeypatch.setattr(Platform, 'get_local_device', lambda: 'cpu')
        expert, dense = _parameter(expert_grad), _parameter(dense_grad)
        other_expert, other_dense = _parameter(12), _parameter(16)
        groups = {'ep': [expert, other_expert], 'non_ep': [dense, other_dense]}
        norm = normalize_and_clip_grad_norm(
            [expert, dense], num_tokens=tokens, max_grad_norm=2.5, norm_type=2,
            ep_param_groups=groups, ep_grad_divisor=divisor)

        assert norm == pytest.approx(5.0)
        assert expert.grad.item() == pytest.approx(1.5)
        assert dense.grad.item() == pytest.approx(2.0)
        assert other_expert.grad.item() == 12
        assert other_dense.grad.item() == 16

    def test_grads_are_divided_by_num_tokens(self):
        parameters = [_parameter(3.0), _parameter(4.0)]
        norm = normalize_and_clip_grad_norm(
            parameters, num_tokens=2, max_grad_norm=10.0, norm_type=2.0)
        # 3/2 and 4/2 -> L2 norm 2.5, below the clip bound.
        assert norm == pytest.approx(2.5)
        assert parameters[0].grad.item() == pytest.approx(1.5)
        assert parameters[1].grad.item() == pytest.approx(2.0)

    def test_norm_is_reported_before_clipping(self):
        parameters = [_parameter(3.0), _parameter(4.0)]
        norm = normalize_and_clip_grad_norm(
            parameters, num_tokens=1, max_grad_norm=0.5, norm_type=2.0)
        assert norm == pytest.approx(5.0)

    def test_clipping_scales_grads_to_the_bound(self):
        parameters = [_parameter(3.0), _parameter(4.0)]
        normalize_and_clip_grad_norm(parameters, num_tokens=2, max_grad_norm=1.25, norm_type=2.0)
        # coefficient = 1.25 / 2.5 = 0.5
        assert parameters[0].grad.item() == pytest.approx(0.75)
        assert parameters[1].grad.item() == pytest.approx(1.0)

    def test_inf_norm_clips_by_max_abs(self):
        parameters = [_parameter(3.0), _parameter(4.0)]
        norm = normalize_and_clip_grad_norm(
            parameters, num_tokens=2, max_grad_norm=10.0, norm_type=float('inf'))
        assert norm == pytest.approx(2.0)

    def test_non_positive_num_tokens_is_treated_as_one(self):
        parameters = [_parameter(4.0)]
        norm = normalize_and_clip_grad_norm(
            parameters, num_tokens=0, max_grad_norm=10.0, norm_type=2.0)
        assert norm == pytest.approx(4.0)

    def test_parameters_without_grads_are_skipped(self):
        plain = nn.Parameter(torch.tensor([1.0]))
        with_grad = _parameter(4.0)
        norm = normalize_and_clip_grad_norm(
            [plain, with_grad], num_tokens=2, max_grad_norm=10.0, norm_type=2.0)
        assert norm == pytest.approx(2.0)
        assert plain.grad is None

    def test_no_grads_at_all_returns_zero(self):
        plain = nn.Parameter(torch.tensor([1.0]))
        assert normalize_and_clip_grad_norm(
            [plain], num_tokens=2, max_grad_norm=1.0, norm_type=2.0) == 0.0


# DDP backward allreduce already replicates grads, so the local norm IS the global norm: a SUM
# over identical per-rank square sums inflates the norm (and over-clips) by sqrt(world_size).
def _ddp_worker(rank: int, world: int, port: int, out) -> None:
    os.environ['MASTER_ADDR'] = '127.0.0.1'
    os.environ['MASTER_PORT'] = str(port)
    dist.init_process_group('gloo', rank=rank, world_size=world)
    try:
        # Identical grads on every rank == the state after a DDP backward allreduce.
        grads = [torch.tensor([3.0, 4.0]), torch.tensor([12.0])]
        parameters = [nn.Parameter(torch.zeros(2)), nn.Parameter(torch.zeros(1))]
        for param, grad in zip(parameters, grads):
            param.grad = grad.clone()
        norm = normalize_and_clip_grad_norm(
            parameters, num_tokens=2, max_grad_norm=1e9, norm_type=2.0,
            group=dist.group.WORLD)
        out[rank] = float(norm)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize('world', [2, 4])
def test_ddp_replicated_grads_not_sum_reduced(world):
    manager = mp.Manager()
    out = manager.dict()
    mp.spawn(_ddp_worker, args=(world, _free_port(), out), nprocs=world, join=True)
    # (9+16)/4 + 144/4 = 42.25 -> sqrt = 6.5; a SUM reduce would return sqrt(world * 42.25).
    expected = 42.25 ** 0.5
    for rank in range(world):
        assert out[rank] == pytest.approx(expected), (
            f'rank {rank}: norm {out[rank]} != {expected} (SUM-reduced by sqrt({world})?)')
