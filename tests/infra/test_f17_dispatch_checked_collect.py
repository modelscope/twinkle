# Copyright (c) ModelScope Contributors. All rights reserved.
"""F17 rows 04-F-1 (checked empty slice), 04-F-2 (collect nested handles), C09 (named collectors).

Kills: 04-F-1 -- a slice plan handing a worker zero elements used to reach the workers and hang
their collective. Reverse: drop the ``checked`` guard and the ValueError assertion goes red.
Kills: 04-F-2 -- a handle nested in a batch payload used to ride through unmaterialised.
Reverse: make ``collect`` non-recursive and the nested-value assertion goes red.
Kills: C09 -- a named collector without ``device_mesh`` in its signature breaks the collect
contract. Reverse: rename the parameter in a collector and the AST scan goes red.
"""
import ast
import pathlib
from concurrent.futures import Future

import pytest
import torch

from twinkle.infra.dispatch import _dispatch_args
from twinkle.utils import collect

SRC_ROOTS = [
    pathlib.Path(__file__).resolve().parents[2] / 'src' / 'twinkle',
    pathlib.Path(__file__).resolve().parents[2] / 'src' / 'twinkle_agentic',
]


def test_slice_dispatch_refuses_a_plan_that_starves_a_worker():
    with pytest.raises(ValueError, match=r'worker\(s\) \[2\]'):
        _dispatch_args(['w0', 'w1', 'w2'], 'slice', 'all', None, ([10, 20],), {})


def test_slice_dispatch_refuses_starvation_through_kwargs_too():
    with pytest.raises(ValueError, match='no element'):
        _dispatch_args(['w0', 'w1', 'w2'], 'slice', 'all', None, (), {'rows': [1, 2]})


def test_slice_dispatch_with_enough_elements_splits_evenly():
    parts = _dispatch_args(['w0', 'w1'], 'slice', 'all', None, ([10, 20, 30, 40],), {})
    assert [args[0] for _, args, _ in parts] == [[10, 20], [30, 40]]


def test_all_dispatch_replicates_and_never_starves():
    parts = _dispatch_args(['w0', 'w1', 'w2'], 'all', 'all', None, ([10, 20],), {})
    assert [args[0] for _, args, _ in parts] == [[10, 20]] * 3


def _resolved(value):
    future = Future()
    future.set_result(value)
    return future


def test_collect_materialises_handles_nested_in_containers():
    inner = _resolved(torch.tensor([9, 9, 1, 2]))
    payload = {'a': [inner, {'b': (_resolved(3.0),)}], 'plain': 7}
    out = collect(payload)
    assert isinstance(out['a'][0], torch.Tensor)
    torch.testing.assert_close(out['a'][0], torch.tensor([9, 9, 1, 2]))
    assert out['a'][1]['b'] == (3.0,)
    assert out['plain'] == 7
    assert isinstance(out['a'], list) and isinstance(out['a'][1]['b'], tuple)


def test_collect_raises_the_workers_exception_at_the_consumer():
    failed = Future()
    failed.set_exception(RuntimeError('boom'))
    with pytest.raises(RuntimeError, match='boom'):
        collect({'a': [failed]})


def test_collect_passes_plain_values_through():
    value = {'x': [1, 2]}
    assert collect(value) == value


def _named_collector_sites():
    sites = []
    for root in SRC_ROOTS:
        for path in sorted(root.rglob('*.py')):
            tree = ast.parse(path.read_text(), filename=str(path))
            functions = {node.name: node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue
                func = node.func
                name = func.id if isinstance(func, ast.Name) else getattr(func, 'attr', None)
                if name != 'remote_function':
                    continue
                for keyword in node.keywords:
                    if keyword.arg == 'collect' and isinstance(keyword.value, ast.Name):
                        sites.append((path, node.lineno, keyword.value.id, functions.get(keyword.value.id)))
    return sites


def test_every_named_collector_declares_device_mesh():
    sites = _named_collector_sites()
    # The scan must not be vacuous: model/base.py wires two named collectors today.
    assert len(sites) >= 2
    for path, lineno, collector, definition in sites:
        assert definition is not None, f'{path}:{lineno} collect={collector} does not resolve in its module'
        params = [a.arg for a in definition.args.args + definition.args.kwonlyargs]
        assert 'device_mesh' in params, f'{path}:{lineno} collector {collector} lacks device_mesh: {params}'
