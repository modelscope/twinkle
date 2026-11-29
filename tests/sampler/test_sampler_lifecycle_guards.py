# Copyright (c) ModelScope Contributors. All rights reserved.
"""T05-1 / T05-2 / T05-3: the samplers' lifecycle and generation guards.

- sleep / wake_up collect eagerly (``lazy_collect=False``): under ray a lazy collect leaves a worker's
  exception inside an ObjectRef nobody reads, so a failed sleep looks like a success.
- Every generation entry (``sample``, ``encode``, ``sample_stream``) holds the generation gate, so a paused
  sampler (weights being swapped underneath) admits no new engine call.
- The transformers streaming path re-raises a ``model.generate`` failure to its consumer instead of ending
  the stream as if generation had completed.
"""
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

SAMPLER_FILES = {
    'sglang': Path(twinkle.__file__).parent / 'sampler' / 'sglang_sampler' / 'sglang_sampler.py',
    'vllm': Path(twinkle.__file__).parent / 'sampler' / 'vllm_sampler' / 'vllm_sampler.py',
    'transformers': Path(twinkle.__file__).parent / 'sampler' / 'transformers_sampler' / 'transformers_sampler.py',
}
GENERATION_ENTRIES = ('sample', 'encode', 'sample_stream')


def _methods(source, names):
    """``(name, FunctionDef)`` for every top-level method called ``names`` in the parsed source."""
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name in names:
                    yield item.name, item


@pytest.mark.parametrize('backend', sorted(SAMPLER_FILES))
@pytest.mark.parametrize('method', ['sleep', 'wake_up'])
def test_sleep_and_wake_up_collect_eagerly(backend, method):
    """T05-1: ``sleep`` / ``wake_up`` on the SGLang and transformers samplers lacked ``lazy_collect=False``,
    so under ray a worker's exception stayed in an ObjectRef the caller never reads -- offload / wake-up
    failures were silently lost.

    Kills: the keyword dropped from either decorator. Reverse: remove ``lazy_collect=False`` -> red.
    """
    found = dict(_methods(SAMPLER_FILES[backend].read_text(), (method, )))
    assert method in found, f'{backend}: no {method} method'
    decorators = [d for d in found[method].decorator_list if isinstance(d, ast.Call)]
    eager = [
        any(k.arg == 'lazy_collect' and isinstance(k.value, ast.Constant) and k.value.value is False
            for k in d.keywords) for d in decorators
    ]
    assert eager and all(eager), f'{backend}.{method} is not decorated with remote_function(lazy_collect=False)'


@pytest.mark.parametrize('backend', sorted(SAMPLER_FILES))
def test_every_generation_entry_holds_the_generation_gate(backend):
    """T05-2: only ``sample`` held the gate; ``encode`` and ``sample_stream`` entered the engine while it was
    paused (a weight sync or an offload in progress). Every engine call (``self.model.*`` / ``self.engine.*``)
    of a generation entry must sit INSIDE the ``with self._gate().read():`` block -- not merely have such a
    block somewhere in the method.

    Kills: a generation entry that no longer enters through the gate, or one that keeps the gate but reaches
    the engine outside it. Reverse: drop the ``with`` from ``SGLangSampler.encode`` -> red; move one engine
    call above the ``with`` -> red.
    """
    checked = []
    for name, method in _methods(SAMPLER_FILES[backend].read_text(), GENERATION_ENTRIES):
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
    """The gate's contract the samplers rely on: ``pause`` closes it (new readers wait), ``resume`` reopens
    it, and the in-flight reader is never interrupted.

    Kills: ``pause`` not blocking (the thread enters the engine), or ``resume`` not releasing it.
    """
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

    def generate(self, *args, **kwargs):
        raise RuntimeError('boom')


def test_stream_re_raises_a_generate_failure_to_its_consumer():
    """T05-3: ``generate_stream`` runs ``model.generate`` in a thread; an exception raised there was never
    re-raised on the consumer's side, which saw the stream end normally with no text -- a failed generation
    read as an empty completion.

    Kills: the parked failure not re-raised after the stream drained. Reverse: delete the
    ``if failure: raise failure[0]`` -> the consumer gets ``[]`` instead of the error.
    """
    from transformers import PreTrainedTokenizerFast

    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordPiece({'[PAD]': 0, '[EOS]': 1, 'a': 2, 'b': 3}, unk_token='[PAD]')),
        pad_token='[PAD]', eos_token='[EOS]')
    engine = TransformersEngine('x', model=_FailingGenerate(), tokenizer=tokenizer)

    async def consume():
        return [delta async for delta, _ in engine.generate_stream([2, 3], SamplingParams(max_tokens=4))]

    with pytest.raises(RuntimeError, match='boom'):
        asyncio.run(consume())
