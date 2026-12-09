# Copyright (c) ModelScope Contributors. All rights reserved.
"""sleep/wake_up must collect eagerly (``_lazy_collect is False``) so a worker exception
reaches the caller even under the global lazy-collect default."""
import shutil
import tempfile
from types import SimpleNamespace

import pytest

# Starts a real local Ray cluster: the daily tier, not the PR tier.
pytestmark = pytest.mark.slow
import ray

import twinkle.infra as infra
from twinkle.sampler.sglang_sampler.sglang_sampler import SGLangSampler
from twinkle.sampler.transformers_sampler.transformers_sampler import TransformersSampler
from twinkle.sampler.vllm_sampler.vllm_sampler import vLLMSampler


@pytest.mark.parametrize('cls', [SGLangSampler, vLLMSampler, TransformersSampler],
                         ids=['sglang', 'vllm', 'transformers'])
@pytest.mark.parametrize('method', ['wake_up', 'sleep'])
def test_sleep_wake_up_declare_eager_collect(cls, method):
    assert getattr(cls, method)._lazy_collect is False, (
        f'{cls.__name__}.{method} follows the global lazy-collect default; a worker failure '
        'would not reach the colocate weight-sync caller')


@ray.remote
class ProgressWorker:
    """A replica whose sleep/wake_up fail the way a real engine OOM / memory-saver fault would."""

    def sleep(self, level=1, **kwargs):
        raise RuntimeError('boom')

    def wake_up(self, tags=None, **kwargs):
        raise RuntimeError('boom')


@pytest.fixture(scope='module')
def workers():
    owns_runtime = not ray.is_initialized()
    if owns_runtime:
        # Ray's plasma socket path must stay under the 107-byte AF_UNIX limit; a long TMPDIR
        # would push session_<ts>_<pid>/sockets/plasma_store past it, so use /dev/shm.
        ray_dir = tempfile.mkdtemp(prefix='f16a', dir='/dev/shm')
        ray.init(address='local', num_cpus=2, include_dashboard=False, log_to_driver=False,
                 _temp_dir=ray_dir)
    else:
        ray_dir = None
    actors = [ProgressWorker.remote() for _ in range(2)]
    try:
        yield actors
    finally:
        for actor in actors:
            ray.kill(actor, no_restart=True)
        if owns_runtime:
            ray.shutdown()
        if ray_dir is not None:
            shutil.rmtree(ray_dir, ignore_errors=True)


@pytest.mark.parametrize('method', ['wake_up', 'sleep'])
def test_unbound_sglang_entry_raises_worker_exception_at_caller(workers, monkeypatch, method):
    monkeypatch.setattr(infra, '_mode', 'ray')
    # The global default is lazy: only the entry's OWN eager declaration may force the collect.
    monkeypatch.setattr(infra, '_lazy_collect', True)
    driver = SimpleNamespace(_actors=workers, _max_concurrency=None, device_mesh=None)
    with pytest.raises(RuntimeError, match='boom'):
        getattr(SGLangSampler, method)(driver)
