# Copyright (c) ModelScope Contributors. All rights reserved.
"""Sampler lifecycle and generation guards: eager sleep/wake_up collect, the generation gate on
every generation entry, and streaming that re-raises generate failures."""
import ast
import asyncio
import threading
from pathlib import Path

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordPiece

import twinkle
from twinkle.data_format.sampling import SamplingParams
from twinkle.sampler.base import _GenerationGate
from twinkle.sampler.transformers_sampler.transformers_engine import TransformersEngine

SAMPLER_DIR = Path(twinkle.__file__).parent / 'sampler'
# vLLM and SGLang samplers share the generation and sleep/wake_up entries of ``_EngineSampler``.
SAMPLER_FILES = {
    'sglang': (SAMPLER_DIR / 'base.py', '_EngineSampler'),
    'vllm': (SAMPLER_DIR / 'base.py', '_EngineSampler'),
    'transformers': (SAMPLER_DIR / 'transformers_sampler' / 'transformers_sampler.py', None),
}
GENERATION_ENTRIES = ('sample', 'encode', 'sample_stream')


def _methods(path, class_name, names):
    """``(name, FunctionDef)`` for every top-level method called ``names`` in the parsed source."""
    tree = ast.parse(path.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and class_name in (None, node.name):
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name in names:
                    yield item.name, item


@pytest.mark.parametrize('backend', sorted(SAMPLER_FILES))
@pytest.mark.parametrize('method', ['sleep', 'wake_up'])
def test_sleep_and_wake_up_collect_eagerly(backend, method):
    """sleep/wake_up must collect eagerly (lazy_collect=False) so ray worker exceptions are not lost."""
    found = dict(_methods(*SAMPLER_FILES[backend], (method, )))
    assert method in found, f'{backend}: no {method} method'
    decorators = [d for d in found[method].decorator_list if isinstance(d, ast.Call)]
    eager = [
        any(k.arg == 'lazy_collect' and isinstance(k.value, ast.Constant) and k.value.value is False
            for k in d.keywords) for d in decorators
    ]
    assert eager and all(eager), f'{backend}.{method} is not decorated with remote_function(lazy_collect=False)'


@pytest.mark.parametrize('backend', sorted(SAMPLER_FILES))
def test_every_generation_entry_holds_the_generation_gate(backend):
    """Every engine call of a generation entry must sit INSIDE the with self._gate().read() block,
    not merely have such a block somewhere in the method."""
    checked = []
    for name, method in _methods(*SAMPLER_FILES[backend], GENERATION_ENTRIES):
        outside = _engine_calls_outside_the_gate(method)
        assert outside == [], f'{backend}.{name} reaches the engine outside the gate: {outside}'
        assert any(_is_gate(node) for node in ast.walk(method)), \
            f'{backend}.{name} does not hold the generation gate'
        checked.append(name)
    assert 'sample' in checked, f'{backend}: no sample method found (the guard lost its subject)'


def _is_gate(node):
    return isinstance(node, ast.With) and any(
        isinstance(item.context_expr, ast.Call) and ast.unparse(item.context_expr) == 'self._gate().read()'
        for item in node.items)


def _engine_calls_outside_the_gate(method):
    """``self.model.x(...)`` / ``self.engine.x(...)`` calls that no gate block encloses."""
    enclosed = {id(inner) for gate in (n for n in ast.walk(method) if _is_gate(n)) for stmt in gate.body
                for inner in ast.walk(stmt)}
    outside = []
    for call in (n for n in ast.walk(method) if isinstance(n, ast.Call)):
        func = call.func
        if (isinstance(func, ast.Attribute) and isinstance(func.value, ast.Attribute)
                and isinstance(func.value.value, ast.Name) and func.value.value.id == 'self'
                and func.value.attr in ('model', 'engine') and id(call) not in enclosed):
            outside.append(ast.unparse(call))
    return outside


def test_generation_gate_blocks_new_readers_until_resumed():
    """pause closes the gate (new readers wait), resume reopens it, and the in-flight reader
    is never interrupted."""
    gate = _GenerationGate()
    entered, release = threading.Event(), threading.Event()
    errors = []

    def reader():
        try:
            with gate.read():
                entered.set()
                release.wait(5)
        except BaseException as exc:  # pragma: no cover -- surfaced through ``errors``
            errors.append(exc)

    in_flight = threading.Thread(target=reader, daemon=True)
    in_flight.start()
    assert entered.wait(5)

    paused = threading.Thread(target=gate.pause, daemon=True)  # waits for the in-flight reader to leave
    paused.start()
    paused.join(0.2)
    assert paused.is_alive()  # pause does not cut off a running generation

    entered.clear()
    blocked = threading.Thread(target=reader, daemon=True)
    blocked.start()
    blocked.join(0.3)
    assert blocked.is_alive() and not entered.is_set()  # closed: the new reader waits

    release.set()
    paused.join(5)
    assert not paused.is_alive() and not entered.is_set()  # still closed after the in-flight reader left

    gate.resume()
    blocked.join(5)
    assert not blocked.is_alive()
    release.set()
    assert not errors


class _FailingGenerate(torch.nn.Module):

    def __init__(self):
        super().__init__()
        self.emb = torch.nn.Embedding(16, 4)

    # TransformersEngine.__init__ widens the vocab through the HF embedding interface.
    def get_input_embeddings(self):
        return self.emb

    def generate(self, *args, **kwargs):
        raise RuntimeError('boom')


def test_stream_re_raises_a_generate_failure_to_its_consumer():
    """generate_stream must re-raise a model.generate failure to its consumer, not end the
    stream normally as an empty completion."""
    from transformers import PreTrainedTokenizerFast

    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordPiece({'[PAD]': 0, '[EOS]': 1, 'a': 2, 'b': 3}, unk_token='[PAD]')),
        pad_token='[PAD]', eos_token='[EOS]')
    engine = TransformersEngine('x', model=_FailingGenerate(), tokenizer=tokenizer)

    async def consume():
        return [delta async for delta, _ in engine.generate_stream([2, 3], SamplingParams(max_tokens=4))]

    with pytest.raises(RuntimeError, match='boom'):
        asyncio.run(consume())
