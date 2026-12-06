# Copyright (c) ModelScope Contributors. All rights reserved.
import torch
from torch import nn

from twinkle.model.transformers.transformers import TransformersModel
from twinkle.utils.torch_utils import bits_fingerprint


class DigestHarness:
    _digest_parameters = TransformersModel._digest_parameters
    # ``_shard`` is a ``staticmethod``; a bare assignment would rebind it as an instance method and
    # hand ``self`` to its ``tensor`` parameter.
    _shard = staticmethod(TransformersModel._shard)

    def __init__(self, model):
        self.model = model


def model_with(**shapes):
    module = nn.Module()
    for name, tensor in shapes.items():
        module.register_parameter(name, nn.Parameter(tensor, requires_grad=True))
    return module


def test_entries_carry_an_identity_field():
    digest = DigestHarness(model_with(a=torch.arange(6, dtype=torch.float32).reshape(2, 3),
                                      b=torch.ones(4, dtype=torch.float32)))._digest_parameters('param')
    assert set(digest) == {'a', 'b'}
    for name, entry in digest.items():
        assert isinstance(entry, dict), f'{name} is a bare aggregate, so it has no identity criterion'
        assert len(entry['agg']) == 3
        assert len(entry['bits']) == 2
        assert all(isinstance(value, int) for value in entry['bits'])
    assert digest['a']['numel'] == 6
    assert digest['b']['agg'] == [4.0, 1.0, 2.0]


def test_a_change_below_aggregate_resolution_still_moves_the_fingerprint():
    # A one-ulp change to a small element stays below the float64 aggregates' resolution when
    # one element dominates them; perturbing the dominant element would move every aggregate.
    base = torch.full((4096,), 1e-5, dtype=torch.float32)
    base[0] = 1e6
    moved = base.clone()
    moved[2048] = torch.nextafter(moved[2048], torch.tensor(float('inf'), dtype=torch.float32))
    assert moved[2048] != base[2048]

    before = DigestHarness(model_with(w=base))
    after = DigestHarness(model_with(w=moved))
    entry_before = before._digest_parameters('param')['w']
    entry_after = after._digest_parameters('param')['w']
    assert entry_before['agg'] == entry_after['agg'], 'the aggregates were expected to miss this'
    assert entry_before['bits'] != entry_after['bits']


def test_a_parameter_without_a_gradient_is_absent_from_the_grad_digest():
    module = model_with(trained=torch.ones(3), untrained=torch.ones(3))
    module.untrained.grad = None
    module.trained.grad = torch.full((3,), 2.0)
    digest = DigestHarness(module)._digest_parameters('grad')
    assert set(digest) == {'trained'}
    # The aggregate is taken over a float64 cast, so the expected norm has to be the float64 one:
    # ``torch.tensor(12.0).sqrt()`` is float32 and differs in the eighth digit.
    assert digest['trained']['agg'] == [6.0, 2.0, 12.0 ** 0.5]


def test_frozen_parameters_are_not_digested():
    module = model_with(trainable=torch.ones(3))
    module.register_parameter('frozen', nn.Parameter(torch.ones(3), requires_grad=False))
    assert set(DigestHarness(module)._digest_parameters('param')) == {'trainable'}


def test_an_empty_local_shard_keeps_its_key_and_digests_as_zeros():
    digest = DigestHarness(model_with(empty=torch.zeros(0), whole=torch.ones(2)))._digest_parameters('param')
    assert set(digest) == {'empty', 'whole'}
    assert digest['empty'] == {'agg': [0.0, 0.0, 0.0], 'bits': [0, 0], 'numel': 0, 'dtype': 'torch.float32'}


def test_a_narrow_dtype_parameter_is_fingerprinted_in_its_own_dtype():
    value = torch.tensor([1.5, -2.25, 3.0], dtype=torch.bfloat16)
    entry = DigestHarness(model_with(w=value))._digest_parameters('param')['w']
    assert entry['bits'] == bits_fingerprint(value.flatten())
    assert entry['agg'][0] == float(value.double().sum())
    assert entry['dtype'] == 'torch.bfloat16'


def test_the_fingerprint_does_not_depend_on_element_order():
    values = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32)
    permuted = values[torch.tensor([3, 1, 0, 2])]
    first = DigestHarness(model_with(w=values))._digest_parameters('param')['w']
    second = DigestHarness(model_with(w=permuted))._digest_parameters('param')['w']
    assert first['bits'] == second['bits']
    assert first['agg'][0] == second['agg'][0]
    assert first['agg'][1] == second['agg'][1]
