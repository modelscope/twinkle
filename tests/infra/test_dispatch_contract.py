# Copyright (c) ModelScope Contributors. All rights reserved.

"""The two contracts ``remote_class`` / ``remote_function`` keep with Ray (19-D-1, 19-D-2).

Ray reads an actor method off the class it serialises: its signature from ``inspect.unwrap(method)``
and its return count from that same object (``ray/actor.py``). Both tests pin the driver side of
that contract on CPU, without a cluster.
"""
import functools
import inspect

from twinkle import remote_class, remote_function
from twinkle.infra.dispatch import _remote_iterator


@remote_class()
class Batches:
    @remote_function(dispatch='slice', collect='mean', lazy_collect=False, stash=True)
    def __iter__(self):
        return iter([])

    def __next__(self):
        raise StopIteration


def test_iterator_contract_is_built_once_off_the_user_declaration():
    declared = Batches.__dict__['__iter__']
    pair = _remote_iterator(Batches)
    assert _remote_iterator(Batches) is pair
    assert Batches.__iter_origin__ is declared
    actor_iter, actor_next, driver_iter, driver_next = pair
    # Actor side: two refs per call, so the driver can read the stop flag next to the batch.
    assert inspect.unwrap(actor_next).__ray_num_returns__ == 2
    assert '_dispatch_context' in inspect.signature(inspect.unwrap(actor_next)).parameters
    assert '_dispatch_context' in inspect.signature(inspect.unwrap(actor_iter)).parameters
    # Driver side: the declared contract, not a re-read of our own wrapper.
    assert (driver_iter._dispatch, driver_iter._collect) == ('slice', 'none')
    assert (driver_next._dispatch, driver_next._collect, driver_next._lazy_collect) == ('slice', 'mean', False)
    # What the driver installs after the workers exist is what Ray saw before they existed.
    Batches.__iter__, Batches.__next__ = pair[:2]
    Batches.__iter__, Batches.__next__ = _remote_iterator(Batches)[2:]
    assert Batches.__iter__ is driver_iter and Batches.__next__ is driver_next


def _body(self, x, **kwargs):
    return x


def _timed(func):
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        return func(*args, **kwargs)
    return wrapper


def test_signature_pin_reaches_ray_without_touching_the_user_function():
    wrapper = remote_function()(_body)
    # Ray validates against the innermost object of the wrapper's chain: it declares the context.
    assert '_dispatch_context' in inspect.signature(inspect.unwrap(wrapper)).parameters
    # The user's function itself is untouched, and ``__wrapped__`` still runs the body.
    assert '_dispatch_context' not in inspect.signature(_body).parameters
    assert not hasattr(_body, '__wrapped__')
    assert wrapper.__wrapped__(None, 7) == 7


def test_signature_pin_sits_behind_an_intermediate_decorator():
    def body(self, x):
        return x

    timed = _timed(body)
    wrapper = remote_function()(timed)
    assert inspect.unwrap(wrapper) is not body
    assert '_dispatch_context' in inspect.signature(inspect.unwrap(wrapper)).parameters
    assert '_dispatch_context' not in inspect.signature(body).parameters
    assert wrapper.__wrapped__ is timed and wrapper.__wrapped__(None, 8) == 8


def test_body_declaring_the_context_keeps_its_own_chain():
    def body(self, x, _dispatch_context=None):
        return x

    wrapper = remote_function()(body)
    assert inspect.unwrap(wrapper) is body
