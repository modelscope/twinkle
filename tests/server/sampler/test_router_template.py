# Copyright (c) ModelScope Contributors. All rights reserved.
"""The shared-sampler router's SwiftTemplate gate: the engine allowlist (vllm/sglang, sync/async)
must admit only a fully-validated template spec, so widening it to sglang cannot pass under-validated
specs through. Mirrors the schema the model application's _bind_swift_template_spec enforces."""
from types import SimpleNamespace

import pytest

from twinkle.protocol.types.sampler import SamplerSetTemplateRequest
from twinkle_server.exceptions import RequestRejectedError
from twinkle_server.sampler.pool.router import _check_template_request

ENGINES = ['vllm', 'vllm_async', 'sglang', 'sglang_async']
MODEL = 'org/deployed'


def _args(sampler_type):
    return SimpleNamespace(sampler_type=sampler_type, model_id=MODEL)


def _body(spec, **extra):
    return SamplerSetTemplateRequest(template_cls='SwiftTemplate', init_kwargs={'template_spec': spec, **extra})


def _valid_spec():
    return {'model': {'model_id_or_dir': MODEL}, 'model_info': {'model_type': 'qwen2'}}


@pytest.mark.parametrize('sampler_type', ENGINES)
def test_swift_full_schema_spec_accepted_on_every_engine(sampler_type):
    """A spec carrying the deployed model id AND a model_info dict passes on all four engines."""
    _check_template_request(_body(_valid_spec()), _args(sampler_type), MODEL)


@pytest.mark.parametrize('sampler_type', ENGINES)
@pytest.mark.parametrize(
    'spec',
    [
        {'model': {'model_id_or_dir': MODEL}},  # missing model_info
        {'model': {'model_id_or_dir': MODEL}, 'model_info': 'not-a-dict'},  # model_info not a dict
        {'model': {'model_id_or_dir': 123}, 'model_info': {}},  # model id not a string
        {'model': {'model_id_or_dir': 'org/other'}, 'model_info': {}},  # not the deployed model
        {'model': 'not-a-dict', 'model_info': {}},  # model not a dict
        'not-a-dict',  # spec not a dict
        None,  # no spec
    ])
def test_swift_under_validated_spec_rejected_on_every_engine(sampler_type, spec):
    """Each under-validated spec is refused on sglang exactly as on vllm (no silent admission)."""
    with pytest.raises(RequestRejectedError, match='Swift sampling requires'):
        _check_template_request(_body(spec), _args(sampler_type), MODEL)


@pytest.mark.parametrize('sampler_type', ENGINES)
def test_swift_extra_init_kwarg_rejected(sampler_type):
    """Only template_spec is accepted; an extra construction argument is refused."""
    with pytest.raises(RequestRejectedError, match='Swift sampling requires'):
        _check_template_request(_body(_valid_spec(), padding_free=True), _args(sampler_type), MODEL)


@pytest.mark.parametrize('sampler_type', ENGINES + ['mock', 'torch'])
def test_per_adapter_template_rejected(sampler_type):
    """A shared sampler template cannot be changed per adapter, whatever the engine."""
    body = SamplerSetTemplateRequest(
        template_cls='SwiftTemplate', adapter_name='a', init_kwargs={'template_spec': _valid_spec()})
    with pytest.raises(RequestRejectedError, match='per adapter'):
        _check_template_request(body, _args(sampler_type), MODEL)