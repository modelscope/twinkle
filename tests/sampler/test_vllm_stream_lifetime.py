# Copyright (c) ModelScope Contributors. All rights reserved.
"""The stream iterator owns its engine task until actual completion.

PLAN
| case | input | expected | failure it kills |
| early close stops the generator | 6-step generator, consumer takes 1 item then closes | generator finalises right away (fewer than 6 steps produced, close returns well before the 0.3 s the full run needs) and the awaited cleanup inside its ``finally`` has completed when close returns | the old unbounded drain: ``drained.result()`` waited for the natural end, so an engine's abort / lock release never ran mid-generation (review 18-D-1 / 18-S-1) |
| awaited cleanup is not cut short | the generator's ``finally`` awaits 0.05 s | close returns only after that await finished | a cancel that keeps re-cancelling the finalising generator |
| normal completion | consumer drains every item | every item in order; close after exhaustion is a no-op | a cancel issued on an already-finished task turning a complete stream into a cancelled one |
| generator error | generator raises ValueError after one item | the consumer sees ValueError | the cancellation path swallowing the generator's real exception |
"""
import ast
import asyncio
import queue
import threading
import time
from pathlib import Path
from types import SimpleNamespace


def _load_iter_in_loop():
    # Execute the repository method without constructing a GPU-backed engine.
    path = Path('src/twinkle/sampler/base.py')
    tree = ast.parse(path.read_text())
    method = next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == '_iter_in_loop')
    namespace = {'asyncio': asyncio, 'queue': queue}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), 'exec'), namespace)
    return namespace['_iter_in_loop']


class _Loop:
    """A private event loop on a thread, standing in for ``Sampler._async_loop``."""

    def __init__(self):
        self.loop = asyncio.new_event_loop()
        running = threading.Event()

        def run():
            asyncio.set_event_loop(self.loop)
            running.set()
            self.loop.run_forever()

        self.thread = threading.Thread(target=run)
        self.thread.start()
        assert running.wait(1)

    def sampler(self):
        return SimpleNamespace(_async_loop=self.loop)

    def close(self):
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.thread.join(2)
        self.loop.close()


def test_stream_iterator_close_stops_the_generator_and_joins_its_cleanup():
    iter_in_loop = _load_iter_in_loop()
    background = _Loop()
    steps, step_time = 6, 0.05
    produced, finalizing, finalized = [], threading.Event(), threading.Event()

    async def generation():
        try:
            for index in range(steps):
                produced.append(index)
                await asyncio.sleep(step_time)
                yield index
        finally:
            finalizing.set()
            await asyncio.sleep(step_time)
            finalized.set()

    iterator = iter_in_loop(background.sampler(), generation())
    try:
        assert next(iterator) == 0
        started = time.monotonic()
        iterator.close()
        elapsed = time.monotonic() - started
        assert finalizing.is_set() and finalized.is_set()
        # The awaited cleanup (one step_time) ran before close returned; the remaining steps did not.
        assert step_time * 0.5 <= elapsed < steps * step_time * 0.75, elapsed
        assert len(produced) < steps, produced
    finally:
        background.close()


def test_stream_iterator_drains_to_completion_and_surfaces_errors():
    iter_in_loop = _load_iter_in_loop()
    background = _Loop()

    async def complete():
        for index in range(3):
            await asyncio.sleep(0.01)
            yield index

    async def failing():
        yield 0
        raise ValueError('engine failed')

    try:
        assert list(iter_in_loop(background.sampler(), complete())) == [0, 1, 2]
        try:
            list(iter_in_loop(background.sampler(), failing()))
        except ValueError as exc:
            assert str(exc) == 'engine failed'
        else:
            raise AssertionError('the generator error did not surface')
    finally:
        background.close()
