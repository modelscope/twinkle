# Copyright (c) ModelScope Contributors. All rights reserved.
"""F16(a) / T05-1: sleep/wake_up must collect EAGERLY so a worker exception reaches the caller.

U4_report.md T05-1 (gap_20261129): the three backends' sleep/wake_up were lazy under the global
``infra._lazy_collect=True`` default, so a colocate weight-sync's sleep/wake_up handed back an
uncollected handle and a worker-side failure surfaced only at some later, unrelated read.

Oracle (independent of the dispatch implementation):
  (a) the declared contract -- ``method._lazy_collect is False`` on all six entries;
  (b) behaviour -- a ray worker whose wake_up/sleep raises ``RuntimeError('boom')`` must make the
      UNBOUND ``SGLangSampler.wake_up(driver)`` call raise at the caller, even with the global
      lazy-collect default True. The exception type/message is the oracle, not a second product path.

Reverse control: force ``_call_replicas`` to ignore the declared flag (follow the global) -> the
caller receives a lazy handle instead of the exception -> RED; restore -> GREEN.
"""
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
        # Ray's plasma socket path must stay under the 107-byte AF_UNIX limit. Deriving _temp_dir from
        # tmp_path_factory puts it under the caller's TMPDIR, and a long one (e.g. a /dev/shm/<tag>
        # sandbox) pushes session_<ts>_<pid>/sockets/plasma_store past the limit and errors at setup.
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
