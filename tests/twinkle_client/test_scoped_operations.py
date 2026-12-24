# Copyright (c) ModelScope Contributors. All rights reserved.
import os
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import json
import pytest
import requests
from pydantic import ValidationError

from twinkle_client.exceptions import TaskFailedError, TwinkleHTTPError
from twinkle_client.http import ClientContext, ClientTransport
from twinkle_client.manager import TwinkleClient
from twinkle_client.resources import RolloutResources


class Response:
    url = 'http://unit-test'
    text = 'rejected'

    def __init__(self, body, status=200):
        self.body, self.status_code = body, status
        self.ok = status < 400

    def json(self):
        return self.body


class Session:
    def __init__(self):
        self.calls, self.closed, self.failure = [], False, None
        self.step_started, self.step_release = threading.Event(), threading.Event()
        self.sample_barrier = None
        self.block_step = False

    def post(self, url, **kwargs):
        endpoint = url.rsplit('/', 1)[-1]
        self.calls.append(endpoint)
        if endpoint == 'create':
            return Response({'training_handles': True})
        result = None
        if endpoint == 'add_adapter_to_model':
            result = {'training_id': 'training-1', 'adapter_name': 'slot'}
        if endpoint == 'sample':
            self.sample_barrier.wait(timeout=5)
            # One response per input, each sequence carrying a complete new_input_feature.
            inputs = json.loads(kwargs['data'])['inputs']
            result = {'samples': [
                {'sequences': [{'stop_reason': 'stop', 'tokens': [], 'new_input_feature': dict(item)}]}
                for item in inputs]}
        if endpoint in ('forward_backward', 'calculate_metric'):
            result = {'result': {'loss': 0.1}}
        if endpoint == 'save':
            result = {'twinkle_path': 'twinkle://saved-policy'}
        if endpoint == 'retrieve_future' and self.failure == 'poll_rejected':
            return Response({'detail': 'polling rejected'}, 401)
        if endpoint == 'clip_grad_and_step':
            self.step_started.set()
            if self.block_step:
                assert self.step_release.wait(timeout=5)
            if self.failure == 'timeout':
                raise requests.Timeout('reply lost')
            if self.failure == 'rejected':
                return Response({'detail': 'request rejected'}, 400)
            if self.failure == 'request_timeout':
                return Response({'detail': 'upstream timed out'}, 408)
            if self.failure == 'failed_task':
                return Response({'request_id': 'step-1', 'status': 'failed',
                    'error': {'error': 'backend failed', 'category': 'server', 'error_code': 500,
                              'request_id': 'step-1'}})
            if self.failure == 'poll_rejected':
                return Response({'request_id': 'step-1', 'status': 'running'})
        return Response({'request_id': endpoint, 'status': 'completed', 'result': result})

    def close(self):
        assert not self.block_step or self.step_release.is_set()
        self.closed = True


def client_for(session):
    transport = ClientTransport(ClientContext(base_url='http://unit-test', api_key='unit-test-key'), session=session)
    return TwinkleClient(transport=transport)


def test_clip_grad_and_step_return_metrics_round_trip():
    class MetricsSession(Session):

        def __init__(self):
            super().__init__()
            self.clip_body = None

        def post(self, url, **kwargs):
            if url.endswith('/clip_grad_and_step'):
                self.clip_body = json.loads(kwargs['data'])
                return Response({'request_id': 'step', 'status': 'completed', 'result': {'result': {'loss': '0.1'}}})
            return super().post(url, **kwargs)

    session = MetricsSession()
    model = client_for(session).model('model')
    model.add_adapter_to_model('slot')
    response = model.clip_grad_and_step(max_grad_norm=1.0, return_metrics=True)
    assert session.clip_body['return_metrics'] is True
    assert response.result == {'loss': '0.1'}


@pytest.mark.parametrize('value', ['false', '0', '', 0, 1])
def test_invalid_return_metrics_is_rejected_before_step(value):
    session = Session()
    with client_for(session) as client:
        model = client.model('model')
        model.add_adapter_to_model('slot')
        with pytest.raises(ValidationError, match='return_metrics'):
            model.clip_grad_and_step(return_metrics=value)
        assert 'clip_grad_and_step' not in session.calls


def test_step_can_collect_metrics_without_a_second_request():
    class TrainingSession(Session):
        def post(self, url, **kwargs):
            response = super().post(url, **kwargs)
            if url.endswith('/clip_grad_and_step'):
                body = json.loads(kwargs['data'])
                if self.calls.count('clip_grad_and_step') == 1:
                    assert 'return_metrics' not in body
                else:
                    assert body['return_metrics'] is True
                    response.body['result'] = {'result': {'loss': 0.1}}
            return response

    session = TrainingSession()
    with client_for(session) as client:
        model = client.model('model')
        model.add_adapter_to_model('slot')
        assert model.clip_grad_and_step() is None
        assert model.clip_grad_and_step(return_metrics=True).result == {'loss': 0.1}
        assert model.completed_step_calls == 2
        assert session.calls[-2:] == ['clip_grad_and_step'] * 2


def test_native_close_submits_all_releases_before_polling_a_slow_one():
    class SlowRelease(Session):
        def post(self, url, **kwargs):
            endpoint = url.rsplit('/', 1)[-1]
            if endpoint == 'add_adapter_to_model':
                name = json.loads(kwargs['data'])['adapter_name']
                return Response({'request_id': name, 'status': 'completed',
                                 'result': {'training_id': f'training-{name}', 'adapter_name': name}})
            if endpoint == 'remove_adapter':
                training_id = json.loads(kwargs['data'])['training_id']
                self.calls.append(training_id)
                assert 0 < kwargs['timeout'].total <= 1
                status = 'running' if training_id == 'training-saving' else 'completed'
                return Response({'request_id': training_id, 'status': status})
            if endpoint == 'retrieve_future':
                self.calls.append(endpoint)
                assert 0 < kwargs['timeout'].total <= 5
                raise requests.Timeout('checkpoint still saving')
            return super().post(url, **kwargs)

    session = SlowRelease()
    client = client_for(session)
    model = client.model('model')
    model.add_adapter_to_model('saving')
    model.add_adapter_to_model('idle')
    client.close()
    client.close()
    assert session.calls == ['create', 'training-saving', 'training-idle', 'retrieve_future']
    assert model._training_ids == {'saving': 'training-saving'}
    assert session.closed


def test_native_close_does_not_wait_for_an_inflight_create():
    started, reply = threading.Event(), threading.Event()

    class DelayedCreate(Session):
        def post(self, url, **kwargs):
            if url.endswith('/add_adapter_to_model'):
                started.set()
                assert reply.wait(5)
            return super().post(url, **kwargs)

    session = DelayedCreate()
    client = client_for(session)
    model = client.model('model')
    with ThreadPoolExecutor(1) as pool:
        creating = pool.submit(model.add_adapter_to_model, 'slot')
        try:
            assert started.wait(5)
            client.close()
        finally:
            reply.set()
        with pytest.raises(RuntimeError, match='server lease will expire'):
            creating.result(5)
    assert 'remove_adapter' not in session.calls


@pytest.mark.parametrize('fork_child', [False, pytest.param(
    True, marks=pytest.mark.skipif(not hasattr(os, 'fork'), reason='requires fork'))])
def test_native_script_exit_releases_training_over_http(fork_child):
    releases = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            action = self.path.rsplit('/', 1)[-1]
            replies = {
                'create_session': {'session_id': 'script-session'},
                'session_heartbeat': {},
                'create': {'training_handles': True},
                'add_adapter_to_model': {'request_id': 'create', 'status': 'completed',
                                         'result': {'training_id': 'script-training', 'adapter_name': 'slot'}},
                'remove_adapter': {'request_id': 'release', 'status': 'completed'},
            }
            if action == 'remove_adapter':
                releases.append((self.headers['X-Twinkle-Session-Id'], body['training_id']))
            data = json.dumps(replies[action]).encode()
            self.send_response(200)
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    with ThreadingHTTPServer(('127.0.0.1', 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            script = (
                'from twinkle_client import init_twinkle_client\n'
                f"client = init_twinkle_client(base_url='http://127.0.0.1:{server.server_port}', api_key='test')\n"
                "client.model('model').add_adapter_to_model('slot')\n"
            )
            if fork_child:
                script += (
                    'import os, sys\n'
                    'pid = os.fork()\n'
                    'if pid == 0:\n'
                    '    client.close()\n'
                    '    sys.exit(0)\n'
                    'assert os.waitpid(pid, 0)[1] == 0\n'
                )
            result = subprocess.run([sys.executable, '-c', script], capture_output=True, text=True, timeout=30)
        finally:
            server.shutdown()
            thread.join()
    assert result.returncode == 0, result.stderr
    assert releases == [('script-session', 'script-training')]


@pytest.mark.parametrize('failure,error_type', [
    ('timeout', requests.Timeout), ('failed_task', TaskFailedError), ('poll_rejected', TwinkleHTTPError),
    ('request_timeout', TwinkleHTTPError),
])
def test_unconfirmed_remote_operation_retains_resources_and_is_not_retried(failure, error_type):
    session = Session()
    client = client_for(session)
    resources = RolloutResources(lambda: client)
    closed = []
    with pytest.raises(error_type) as caught:
        with resources:
            resources.own_environment(SimpleNamespace(ensure_idle=lambda: None, close=lambda: closed.append('env')))
            model = client.model('model')
            model.add_adapter_to_model('slot')
            session.failure = failure
            model.clip_grad_and_step()
    assert not session.closed and not closed
    assert resources.client is client and resources._environments
    assert 'unconfirmed' in '\n'.join(caught.value.__notes__)
    assert model.completed_step_calls == 0
    assert session.calls.count('clip_grad_and_step') == 1
    with pytest.raises(RuntimeError, match='stopped'):
        model.clip_grad_and_step()
    with pytest.raises(BaseExceptionGroup) as close_error:
        client.close()
    assert 'unconfirmed' in str(close_error.value.exceptions[0])
    assert 'remove_adapter' not in session.calls
    assert session.calls.count('clip_grad_and_step') == 1


@pytest.mark.parametrize('reject_locally', [False, True])
def test_known_rejection_does_not_quarantine_settled_client(reject_locally):
    session = Session()
    with pytest.raises(TypeError if reject_locally else TwinkleHTTPError):
        with RolloutResources(lambda: client_for(session)) as resources:
            model = resources.client.model('model')
            model.add_adapter_to_model('slot')
            session.failure = 'rejected'
            model.clip_grad_and_step(**({'seq_id': 8} if reject_locally else {}))
    assert session.closed
    assert not resources._operation_scope.uncertain_errors
    assert session.calls.count('clip_grad_and_step') == (0 if reject_locally else 1)
    assert session.calls[-1] == 'remove_adapter'


@pytest.mark.parametrize('lose_response', [False, True], ids=['rejected', 'response-lost'])
def test_scope_releases_other_handles_and_retains_failed_release_until_retry(lose_response):
    class FailFirstRelease(Session):
        def __init__(self):
            super().__init__()
            self.releases = []
            self.reject = True

        def post(self, url, **kwargs):
            endpoint = url.rsplit('/', 1)[-1]
            if endpoint == 'add_adapter_to_model':
                label = json.loads(kwargs['data'])['adapter_name']
                return Response({'request_id': label, 'status': 'completed',
                                 'result': {'training_id': f'training-{label}', 'adapter_name': label}})
            if endpoint == 'remove_adapter':
                training_id = json.loads(kwargs['data'])['training_id']
                self.releases.append(training_id)
                if self.reject and training_id == 'training-a':
                    if lose_response:
                        raise requests.Timeout('release response lost')
                    return Response({'detail': 'release temporarily rejected'}, 429)
            return super().post(url, **kwargs)

    session = FailFirstRelease()
    resources = RolloutResources(lambda: client_for(session))
    with pytest.raises(BaseExceptionGroup, match='resource cleanup'):
        with resources:
            model = resources.client.model('model')
            assert model.add_adapter_to_model('a') == 'training-a'
            assert model.add_adapter_to_model('b') == 'training-b'
    assert session.releases == ['training-a', 'training-b']
    assert model._training_ids == {'a': 'training-a'} and not session.closed
    session.reject = False
    resources.close()
    assert session.releases == ['training-a', 'training-b', 'training-a']
    assert not model._training_ids and session.closed


class ExpiredSession(Session):
    def post(self, url, **kwargs):
        if url.rsplit('/', 1)[-1] == 'remove_adapter':
            self.calls.append('remove_adapter')
            return Response({
                'error': 'Training handle expired',
                'category': 'user',
                'error_code': 404,
                'request_id': 'release-expired',
            }, 404)
        return super().post(url, **kwargs)


def test_expired_training_handle_does_not_prevent_close():
    session = ExpiredSession()
    with RolloutResources(lambda: client_for(session)) as resources:
        model = resources.client.model('model')
        model.add_adapter_to_model('slot')

    assert session.closed
    assert not model._training_ids
    assert session.calls.count('remove_adapter') == 1
    resources.close()


def test_explicit_expired_release_forgets_scope_before_raising():
    session = ExpiredSession()
    with RolloutResources(lambda: client_for(session)) as resources:
        model = resources.client.model('model')
        model.add_adapter_to_model('slot')
        with pytest.raises(TwinkleHTTPError) as caught:
            model.remove_adapter()

    assert caught.value.status_code == 404
    assert session.closed
    assert not model._training_ids
    assert session.calls.count('remove_adapter') == 1


def test_route_not_found_does_not_settle_training_release():
    class RouteMissingSession(Session):
        missing = True

        def post(self, url, **kwargs):
            if url.rsplit('/', 1)[-1] == 'remove_adapter' and self.missing:
                self.calls.append('remove_adapter')
                return Response({'detail': 'Not Found'}, 404)
            return super().post(url, **kwargs)

    session = RouteMissingSession()
    resources = RolloutResources(lambda: client_for(session))
    with pytest.raises(BaseExceptionGroup, match='resource cleanup'):
        with resources:
            model = resources.client.model('model')
            model.add_adapter_to_model('slot')

    assert not session.closed
    assert model._training_ids == {'slot': 'training-1'}
    session.missing = False
    resources.close()
    assert session.closed and not model._training_ids


def test_sampling_remains_concurrent_while_a_guarded_training_call_is_blocked():
    session = Session()
    session.sample_barrier = threading.Barrier(2)
    with RolloutResources(lambda: client_for(session)) as resources:
        model = resources.client.model('model')
        model.add_adapter_to_model('slot')
        sampler = resources.client.sampler('model')
        session.block_step = True
        with ThreadPoolExecutor(3) as pool:
            train = pool.submit(model.clip_grad_and_step)
            try:
                assert session.step_started.wait(timeout=5)
                samples = [pool.submit(sampler.sample, [{'input_ids': [1]}]) for _ in range(2)]
                results = [future.result(timeout=5) for future in samples]
                # One complete-Trajectory response per input; both calls must have completed
                # (the barrier above) while the guarded step is still blocked.
                assert [[seq.new_input_feature['input_ids'] for response in result for seq in response.sequences]
                        for result in results] == [[[1]], [[1]]]
                assert not train.done()
            finally:
                session.step_release.set()
            train.result(timeout=5)
        assert model.completed_step_calls == 1
    assert session.closed


def test_scopes_do_not_stop_another_clients_operations():
    a, b = Session(), Session()
    with RolloutResources(lambda: client_for(b)) as other:
        model_b = other.client.model('model')
        model_b.add_adapter_to_model('slot')
        with pytest.raises(requests.Timeout):
            with RolloutResources(lambda: client_for(a)) as cancelled:
                model_a = cancelled.client.model('model')
                model_a.add_adapter_to_model('slot')
                a.failure = 'timeout'
                model_a.clip_grad_and_step()
        model_b.clip_grad_and_step()
        assert model_b.completed_step_calls == 1 and model_a.completed_step_calls == 0
        assert not b.closed
    assert b.closed and not a.closed


def test_direct_client_close_waits_for_the_active_operation():
    session = Session()
    with RolloutResources(lambda: client_for(session)) as resources:
        client = resources.client
        model = client.model('model')
        model.add_adapter_to_model('slot')
        session.block_step = True
        closing = threading.Event()

        def close():
            closing.set()
            client.close()

        with ThreadPoolExecutor(2) as pool:
            train = pool.submit(model.clip_grad_and_step)
            try:
                assert session.step_started.wait(timeout=5)
                stopped = pool.submit(close)
                assert closing.wait(timeout=5)
                assert not stopped.done() and not session.closed
            finally:
                session.step_release.set()
            train.result(timeout=5)
            stopped.result(timeout=5)
        assert model.completed_step_calls == 1 and session.closed


def test_interrupt_after_enqueue_before_future_return_keeps_result_registration():
    session = Session()
    client = client_for(session)
    with pytest.raises(KeyboardInterrupt, match='after enqueue'):
        with RolloutResources(lambda: client) as resources:
            model = client.model('model')
            model.add_adapter_to_model('slot')
            submit = resources.operations._executor.submit

            def interrupted_submit(*args, **kwargs):
                submit(*args, **kwargs)
                raise KeyboardInterrupt('after enqueue')

            resources.operations._executor.submit = interrupted_submit
            model.clip_grad_and_step()
    assert model.completed_step_calls == 1
    assert session.calls.count('clip_grad_and_step') == 1
    assert session.closed


def test_streaming_driver_condition_releases_lock_if_acquire_is_interrupted(monkeypatch):
    from twinkle_agentic.async_rl.streaming_driver import StreamingDriver

    driver = StreamingDriver([], object(), batch_size=1)
    condition = driver._lock
    origin_enter = threading.Condition.__enter__

    def interrupted_enter(self):
        origin_enter(self)
        raise KeyboardInterrupt

    monkeypatch.setattr(threading.Condition, '__enter__', interrupted_enter)
    with pytest.raises(KeyboardInterrupt):
        with condition:
            pytest.fail('an interrupted acquire must not enter the body')
    assert not condition._is_owned()


def test_a_second_scope_cannot_close_or_stop_an_already_owned_client():
    session = Session()
    client = client_for(session)
    with RolloutResources(lambda: client):
        with pytest.raises(ValueError, match='already belongs'):
            with RolloutResources(lambda: client):
                pytest.fail('client ownership cannot be transferred')
        assert not session.closed
        model = client.model('model')
        model.add_adapter_to_model('slot')
        model.clip_grad_and_step()
        assert model.completed_step_calls == 1
    assert session.closed


def test_client_checkpoint_manager_restores_version_then_republishes():
    from twinkle_client.rollout import ClientCheckpointManager

    class _Model:
        def __init__(self):
            self.saved = []

        def save(self, name, *, is_sampler, save_optimizer):
            self.saved.append((name, is_sampler, save_optimizer))
            return SimpleNamespace(twinkle_path=f'twinkle://run/sampler_weights/live_{len(self.saved)}')

    source_sampler = SimpleNamespace(adapter_path=None)
    source = ClientCheckpointManager(_Model(), source_sampler)
    source.sync_weights()
    source.sync_weights()
    state = source.state_dict()

    restored_model = _Model()
    restored_sampler = SimpleNamespace(adapter_path=None)
    restored = ClientCheckpointManager(restored_model, restored_sampler)
    restored.load_state_dict({**state, 'adapter_path': source_sampler.adapter_path})

    assert restored.version() == 2
    assert restored_sampler.adapter_path is None
    with pytest.raises(RuntimeError, match='sync_weights'):
        with restored_sampler.adapter_lease(None):
            pytest.fail('No restored policy has been published')
    assert restored_model.saved == []
    restored.sync_weights()
    assert restored.version() == 3
    assert restored_sampler.adapter_path == 'twinkle://run/sampler_weights/live_1'
    assert restored_model.saved == [(None, True, False)]
    with pytest.raises(ValueError, match='state version'):
        restored.load_state_dict({'format': 'twinkle.client-checkpoint-manager.v1', 'version': -1})



def test_client_checkpoint_publish_waits_for_captured_adapter_uris(monkeypatch):
    from twinkle_client.rollout import ClientCheckpointManager

    saved = []
    publishing = threading.Event()
    sampler = SimpleNamespace(adapter_path=None)

    def save(**kwargs):
        uri = f'twinkle://run/sampler_weights/live_{len(saved)}'
        saved.append(uri)
        return SimpleNamespace(twinkle_path=uri)

    checkpoints = ClientCheckpointManager(SimpleNamespace(save=save), sampler)
    checkpoints.sync_weights()
    wait_for = checkpoints._publication.wait_for

    def observe_wait(predicate):
        if checkpoints._publishing and threading.current_thread() is not threading.main_thread():
            publishing.set()
        return wait_for(predicate)

    monkeypatch.setattr(checkpoints._publication, 'wait_for', observe_wait)
    with ThreadPoolExecutor(2) as pool:
        with sampler.adapter_lease(None) as first, sampler.adapter_lease(None) as concurrent:
            assert first == concurrent == saved[0]
            next_version = pool.submit(checkpoints.sync_weights)
            assert publishing.wait(5)
            assert saved == [first]
        next_version.result(5)
    with sampler.adapter_lease(None) as next_uri:
        assert next_uri == saved[1] != first


def test_recipe_trains_and_publishes_through_real_sdk_methods():
    from cookbook.client.async_rl.streaming_multi_turn_grpo import train_batch
    from twinkle.advantage import GRPOAdvantage
    from twinkle_client.rollout import ClientCheckpointManager

    rows = [
        {'input_ids': [1, 10], 'labels': [10, -100], 'response_token_ids': [10], 'response_positions': [0],
         'rollout_logps': [-0.1], 'group_key': 'deal', 'episode_id': str(index), 'rewards': {'env': reward}}
        for index, reward in enumerate((1, -1))
    ]
    session = Session()
    sampler = SimpleNamespace(adapter_path=None)
    advantage = GRPOAdvantage(num_generations=2, scale_rewards='none')

    def check_advantage(rows, **kwargs):
        updated, summary = advantage(rows, **kwargs)
        assert [row['advantages'] for row in updated] == [[1.0], [-1.0]]
        return updated, summary

    with RolloutResources(lambda: client_for(session)) as resources:
        model = resources.client.model('model')
        model.add_adapter_to_model('slot')
        checkpoints = ClientCheckpointManager(model, sampler)
        assert train_batch(model, checkpoints, check_advantage, rows)
        assert model.completed_step_calls == checkpoints.version() == 1
        assert sampler.adapter_path == model.last_checkpoint.twinkle_path == 'twinkle://saved-policy'
    assert session.calls == ['create', 'add_adapter_to_model', 'forward_backward',
                             'clip_grad_and_step', 'save', 'calculate_metric', 'remove_adapter']
    assert session.closed


@pytest.mark.parametrize('endpoint', [
    'add_adapter_to_model', 'clip_grad_and_step', 'save', 'poll', 'sampler_create', 'sampler_template', 'legacy',
    'streaming_rollout', 'batch_rollout',
])
def test_real_http_and_repeated_sigint_record_outcome_before_cleanup(endpoint):
    # Signals go to a child, so pytest and the user's terminal are never interrupted.
    # streaming_rollout cold-starts a Ray actor; allow headroom under host load. A real deadlock
    # still fails fast via the scenario's internal 5s waits, so this only bounds cold-start latency.
    result = subprocess.run([sys.executable, str(Path(__file__).resolve()), endpoint],
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    observed = json.loads(result.stdout)
    assert observed == {'endpoint': endpoint, 'calls': 1, 'released': True, 'closed': True}


def signal_scenario(endpoint):
    started, release, draining = threading.Event(), threading.Event(), threading.Event()
    waiting = threading.Event()
    target = {'poll': 'retrieve_future', 'legacy': 'clip_grad_and_step',
              'sampler_template': 'set_template'}.get(endpoint, endpoint)
    rollout_probe = endpoint in ('streaming_rollout', 'batch_rollout')
    calls = []
    if rollout_probe:
        from twinkle.data_format.sampling import SampledSequence, SampleResponse
        from twinkle_agentic.async_rl import StreamingDriver
        from twinkle_agentic.envs import Env, StepResult
        from twinkle_agentic.rollout import MultiTurnRollout

        if endpoint == 'streaming_rollout':
            # Target repeated-interrupt cleanup, not the lock-acquisition interrupt covered above.
            # Wait until the driver is inside its condition wait before sending the first SIGINT.
            _origin_wait_for_batch = StreamingDriver._wait_for_batch

            def _wait_for_batch(self):
                waiting.set()
                return _origin_wait_for_batch(self)

            StreamingDriver._wait_for_batch = _wait_for_batch

        class DelayedEnv(Env):
            def _open(self, trajectory):
                calls.append(endpoint)
                started.set()
                assert release.wait(timeout=5)
                return None, StepResult(observation='ready')

            def _step(self, state, name, arguments):
                raise AssertionError('the policy makes no tool calls')

            def _close(self, state):
                calls.append('env.close')

        def sample(*args, **kwargs):
            return [SampleResponse(sequences=[SampledSequence(tokens=[], stop_reason='stop', decoded='finished')])]

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            action = self.path.rsplit('/', 1)[-1]
            if action == 'create' and '/sampler/' in self.path:
                action = 'sampler_create'
            calls.append(action)
            if action == target and endpoint != 'legacy':
                started.set()
                assert release.wait(timeout=5)
            result = None
            if action in ('create', 'sampler_create'):
                body = {'training_handles': True}
            elif action == 'set_template':
                body = {'status': 'ok'}
            else:
                if action == 'add_adapter_to_model':
                    result = {'training_id': 'training-1', 'adapter_name': 'slot'}
                elif action == 'save':
                    result = {'twinkle_path': 'twinkle://saved-policy'}
                body = {'request_id': action, 'status': 'completed', 'result': result}
                if endpoint == 'poll' and action == 'clip_grad_and_step':
                    body = {'request_id': 'step-1', 'status': 'running'}
            data = json.dumps(body).encode()
            self.send_response(200)
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()
    client = TwinkleClient(transport=ClientTransport(
        ClientContext(base_url=f'http://127.0.0.1:{server.server_port}', api_key='unit-test-key')))

    def interrupt():
        assert started.wait(timeout=5)
        if endpoint == 'streaming_rollout':
            assert waiting.wait(timeout=5)
        os.kill(os.getpid(), signal.SIGINT)
        if endpoint == 'streaming_rollout':
            # Cleanup start can lag under host load; a real deadlock still fails fast via the
            # scenario's internal waits and the subprocess timeout.
            assert draining.wait(timeout=30)
        else:
            time.sleep(0.05)
        os.kill(os.getpid(), signal.SIGINT)
        time.sleep(0.05)
        release.set()

    signal_thread = None
    try:
        try:
            with RolloutResources(lambda: client) as resources:
                model = client.model('model')
                if endpoint != 'add_adapter_to_model':
                    model.add_adapter_to_model('slot')
                if endpoint == 'sampler_template':
                    sampler = client.sampler('model')
                if rollout_probe:
                    env = resources.own_environment(DelayedEnv())
                    rollout = resources.own_rollout(MultiTurnRollout(sampler=SimpleNamespace(sample=sample), env=env))
                    rows = [{'messages': [{'role': 'user', 'content': 'hello'}]}]
                    if endpoint == 'streaming_rollout':
                        driver = resources.own_rollout(StreamingDriver([rows], rollout, batch_size=1))
                        close = driver.close

                        def observed_close():
                            draining.set()
                            close()

                        driver.close = observed_close
                if endpoint != 'legacy':
                    signal_thread = threading.Thread(target=interrupt, daemon=True)
                    signal_thread.start()
                if endpoint == 'streaming_rollout':
                    next(iter(driver))
                elif endpoint == 'batch_rollout':
                    resources.operations.run(rollout, rows)
                elif endpoint == 'add_adapter_to_model':
                    model.add_adapter_to_model('slot')
                elif endpoint == 'save':
                    model.save('policy-1')
                elif endpoint == 'legacy':
                    resources.operations.run(model.clip_grad_and_step)
                elif endpoint == 'sampler_create':
                    client.sampler('model')
                elif endpoint == 'sampler_template':
                    # The wire contract validates template_cls as a registered class name
                    # (identifier), not a source path; the stub server accepts any name.
                    sampler.set_template('UnitTemplate')
                else:
                    model.clip_grad_and_step()
                assert endpoint == 'legacy', 'expected KeyboardInterrupt after remote success'
        except KeyboardInterrupt:
            assert endpoint != 'legacy'
        assert not model._training_ids
        assert calls.count('remove_adapter') == 1 and calls[-1] == 'remove_adapter'
        if rollout_probe:
            assert calls.count('env.close') == 1 and not env._sessions
        assert model.completed_step_calls == (1 if endpoint in ('clip_grad_and_step', 'legacy', 'poll') else 0)
        if endpoint == 'save':
            assert model.last_checkpoint.twinkle_path == 'twinkle://saved-policy'
        assert client.transport.closed
        assert 'cancel' not in calls
        print(json.dumps({  # noqa: T201 - subprocess result
            'endpoint': endpoint, 'calls': calls.count(target), 'released': True, 'closed': True}))
    finally:
        if endpoint == 'streaming_rollout':
            StreamingDriver._wait_for_batch = _origin_wait_for_batch
        release.set()
        if signal_thread is not None:
            signal_thread.join(timeout=5)
        server.shutdown()
        server.server_close()
        server_thread.join(timeout=5)


if __name__ == '__main__':
    signal_scenario(sys.argv[1])
