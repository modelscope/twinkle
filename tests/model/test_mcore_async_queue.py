# Copyright (c) ModelScope Contributors. All rights reserved.
"""MegatronModel's async-save queue on Megatron-Core >= 0.20 (async checkpointing moved to nvidia-resiliency-ext)."""
import sys
import types
import unittest
from unittest import mock


def _queue_method():
    try:
        from twinkle.model.megatron.megatron import MegatronModel
    except Exception as e:  # pragma: no cover - needs the megatron stack importable
        raise unittest.SkipTest(f'megatron backend not importable: {e}') from e
    method = MegatronModel._mcore_async_calls_queue
    return getattr(method, '__wrapped__', method)


class _Holder:
    _mcore_async_queue = None


class TestMcoreAsyncQueue(unittest.TestCase):

    def test_falls_back_to_nvidia_resiliency_ext(self):
        method = _queue_method()
        created = []

        class FakeQueue:

            def __init__(self, persistent):
                created.append(persistent)

        fake = types.ModuleType('nvidia_resiliency_ext.checkpointing.async_ckpt.core')
        fake.AsyncCallsQueue = FakeQueue
        modules = {
            'megatron.core.dist_checkpointing.strategies.async_utils': None,  # removed in 0.20: import fails
            'nvidia_resiliency_ext': types.ModuleType('nvidia_resiliency_ext'),
            'nvidia_resiliency_ext.checkpointing': types.ModuleType('nvidia_resiliency_ext.checkpointing'),
            'nvidia_resiliency_ext.checkpointing.async_ckpt':
            types.ModuleType('nvidia_resiliency_ext.checkpointing.async_ckpt'),
            'nvidia_resiliency_ext.checkpointing.async_ckpt.core': fake,
        }
        holder = _Holder()
        with mock.patch.dict(sys.modules, modules):
            queue = method(holder)
        self.assertIsInstance(queue, FakeQueue)
        self.assertEqual(created, [False])
        self.assertIs(method(holder), queue)  # created once per model

    def test_clear_error_without_either(self):
        method = _queue_method()
        modules = {'megatron.core.dist_checkpointing.strategies.async_utils': None,
                   'nvidia_resiliency_ext.checkpointing.async_ckpt.core': None}
        with mock.patch.dict(sys.modules, modules), self.assertRaisesRegex(ImportError, 'nvidia-resiliency-ext'):
            method(_Holder())


if __name__ == '__main__':
    unittest.main()
