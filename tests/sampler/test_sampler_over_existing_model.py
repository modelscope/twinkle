# Copyright (c) ModelScope Contributors. All rights reserved.
"""TransformersSampler(model=...) is a facade over an existing model: it forwards generation
instead of loading a second copy of the weights, and refuses methods that would lie in facade mode."""
import pytest


class FakeModel:
    """Stands in for a ``TransformersModel`` handle -- only the methods the facade reaches for."""

    def __init__(self):
        self.calls = []

    def generate(self, inputs, **kwargs):
        self.calls.append(('generate', inputs, kwargs))
        return ['response']

    def generate_stream(self, inputs, **kwargs):
        self.calls.append(('generate_stream', inputs, kwargs))
        yield ('hello', None)
        yield ('', 'stop')

    def set_template(self, template_cls, **kwargs):
        self.calls.append(('set_template', template_cls, kwargs))


def _facade(model=None):
    from twinkle.sampler.transformers_sampler import TransformersSampler
    return TransformersSampler(model=model or FakeModel())


def test_a_sampler_needs_either_a_model_id_or_a_model():
    """Neither is unusable and both is ambiguous, so both are refused at construction."""
    from twinkle.sampler.transformers_sampler import TransformersSampler
    with pytest.raises(ValueError, match='not both and not neither'):
        TransformersSampler()
    with pytest.raises(ValueError, match='not both and not neither'):
        TransformersSampler('Qwen/Qwen3-0.6B', model=FakeModel())


def test_sampling_is_forwarded_to_the_model_whole():
    """Every argument reaches the model; adapter grouping and chunking live on the model's side."""
    sampler = _facade()
    result = sampler.sample(
        ['prompt'], sampling_params={'max_tokens': 8}, adapter_name='a', adapter_path='/tmp/a', strict=False)

    assert result == ['response']
    (kind, inputs, kwargs), = sampler.model.calls
    assert kind == 'generate' and inputs == ['prompt']
    assert kwargs['sampling_params'] == {'max_tokens': 8}
    assert kwargs['adapter_name'] == 'a' and kwargs['adapter_path'] == '/tmp/a'
    assert kwargs['strict'] is False


def test_streaming_is_forwarded_and_stays_a_generator():
    sampler = _facade()
    assert list(sampler.sample_stream('prompt')) == [('hello', None), ('', 'stop')]
    assert sampler.model.calls[0][0] == 'generate_stream'


def test_a_facade_builds_no_engine_of_its_own():
    """The whole point: no second copy of the weights."""
    assert _facade().engine is None


@pytest.mark.parametrize('method, args', [('sleep', ()), ('wake_up', ()), ('get_state_keys', ())])
def test_memory_controls_refuse_rather_than_pretend(method, args):
    """Memory controls must refuse in facade mode: silently succeeding would leave the device occupied."""
    sampler = _facade()
    with pytest.raises(RuntimeError, match='no engine here to control'):
        getattr(sampler, method)(*args)


def test_the_template_is_set_on_the_model():
    """The template is set on the model: encoding happens where generation happens, and the
    facade has no model_id to build one from."""
    sampler = _facade()
    sampler.set_template('qwen')
    assert sampler.model.calls == [('set_template', 'qwen', {})]


def test_megatron_refuses_to_generate_in_place():
    """Refused, not approximated: TP/PP-sharded weights under Megatron names are not what an engine reads."""
    from twinkle.model.megatron.megatron import MegatronModel
    model = object.__new__(MegatronModel)
    with pytest.raises(NotImplementedError, match='sharded across TP/PP'):
        model.generate(['prompt'])
    with pytest.raises(NotImplementedError, match='sharded across TP/PP'):
        model.generate_stream(['prompt'])
