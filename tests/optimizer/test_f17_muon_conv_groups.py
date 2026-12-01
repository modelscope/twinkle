# Copyright (c) ModelScope Contributors. All rights reserved.
"""F17 row 17-D-3: Muon param grouping sends conv kernels (ndim != 2) to the AdamW bucket.

Kills: 17-D-3 -- the grouping test was ``ndim < 2`` while the step applies ``ndim == 2``, so 3D/4D
conv kernels were counted as Muon matrices but never orthogonalised. Reverse: restore ``< 2``
and the Conv2d/Conv3d role assertions go red.
"""
import torch
from torch import nn

from twinkle.module.optimizer import MuonConfig, create_muon_param_groups


class _ConvModel(nn.Module):

    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(8, 8, bias=True)
        self.conv2d = nn.Conv2d(2, 2, kernel_size=3)   # 4-D kernel
        self.conv3d = nn.Conv3d(2, 2, kernel_size=3)   # 5-D kernel
        self.conv1d = nn.Conv1d(2, 2, kernel_size=3)   # 3-D kernel
        self.norm = nn.LayerNorm(8)


def _groups(model):
    named = list(model.named_parameters())
    return [{'params': [p for _, p in named], 'param_names': [n for n, _ in named],
             'lr': 1e-3, 'weight_decay': 0.1}]


def _roles(model):
    roles = {}
    for group in create_muon_param_groups(_groups(model), MuonConfig(), model):
        role = 'qk' if group.get('is_qk') else ('muon' if group['apply_muon'] else 'rest')
        for name in group['param_names']:
            roles[name] = role
    return roles


def test_conv_kernels_of_every_rank_land_in_the_adamw_bucket():
    roles = _roles(_ConvModel())
    assert roles['conv2d.weight'] == 'rest'
    assert roles['conv3d.weight'] == 'rest'
    assert roles['conv1d.weight'] == 'rest'
    assert roles['proj.weight'] == 'muon'
    assert roles['proj.bias'] == 'rest'
    assert roles['norm.weight'] == 'rest'


def test_grouping_matches_the_step_criterion_exactly():
    model = _ConvModel()
    roles = _roles(model)
    for name, param in model.named_parameters():
        if name.endswith('bias') or 'norm' in name:
            continue
        # the step orthogonalises exactly the 2-D non-excluded matrices
        expected = 'muon' if param.ndim == 2 else 'rest'
        assert roles[name] == expected, name


def test_every_parameter_is_kept_exactly_once():
    model = _ConvModel()
    groups = create_muon_param_groups(_groups(model), MuonConfig(), model)
    seen = [name for group in groups for name in group['param_names']]
    assert sorted(seen) == sorted(n for n, _ in model.named_parameters())
