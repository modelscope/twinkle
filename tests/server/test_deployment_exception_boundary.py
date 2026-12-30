# Copyright (c) ModelScope Contributors. All rights reserved.

from fastapi import FastAPI
from fastapi.testclient import TestClient

from twinkle_server.deployment import build_deployment_app


def test_deployment_app_catches_unhandled_route_exception_and_keeps_serving(monkeypatch):

    class _ReplicaId:
        unique_id = 'replica-test'

    class _Context:
        replica_id = _ReplicaId()

    from twinkle_server import deployment

    monkeypatch.setattr(deployment.serve, 'get_replica_context', lambda: _Context())
    calls = {'health': 0}

    def register_routes(app: FastAPI, _get_self):

        @app.get('/healthz')
        async def healthz():
            calls['health'] += 1
            return {'ok': True, 'health_calls': calls['health']}

        @app.get('/boom')
        async def boom():
            raise RuntimeError('boom with replica header')

    app = build_deployment_app('Test', register_routes, attach_replica_id_header=True)
    client = TestClient(app)

    response = client.get('/boom', headers={'x-request-id': 'boundary-test'})
    assert response.status_code == 500
    assert response.headers['X-Twinkle-Replica-Id'] == 'replica-test'
    # Unhandled exceptions now return the unified ErrorPayload (Server category
    # keeps the traceback) instead of the legacy {'detail': <traceback>} shape.
    body = response.json()
    assert body['category'] == 'server'
    assert body['error_code'] == 500
    assert body['error'] == 'boom with replica header'
    assert 'Traceback' in body['traceback']
    assert 'RuntimeError: boom with replica header' in body['traceback']

    response = client.get('/healthz')
    assert response.status_code == 200
    assert response.json() == {'ok': True, 'health_calls': 1}


def test_deployment_app_bounds_overlong_unhandled_error(monkeypatch):

    class _ReplicaId:
        unique_id = 'replica-test'

    class _Context:
        replica_id = _ReplicaId()

    from twinkle_server import deployment

    monkeypatch.setattr(deployment.serve, 'get_replica_context', lambda: _Context())

    def register_routes(app: FastAPI, _get_self):

        @app.get('/boom')
        async def boom():
            raise RuntimeError(f'first line {"X" * 2048}\nsecond line')

    client = TestClient(build_deployment_app('Test', register_routes))
    response = client.get('/boom', headers={'x-request-id': 'long-error'})

    assert response.status_code == 500
    body = response.json()
    assert len(body['error']) == 1024
    assert '\n' not in body['error']
    assert len(body['traceback']) <= 65536
    assert body['traceback'].endswith('second line\n')
    assert body['request_id'] == 'long-error'


def test_deployment_app_summarizes_ray_task_error_by_its_cause(monkeypatch):
    """A RayTaskError's first line is the actor header; the user must see the real failure."""
    from ray.exceptions import RayTaskError

    from twinkle_server import deployment

    monkeypatch.setattr(deployment.serve, 'get_replica_context', lambda: None)
    cause = ValueError('Input length 300 exceeds max_length 256')
    wrapped = RayTaskError('DataLoader.__next__', 'Traceback ...\nValueError: Input length 300', cause,
                           proctitle='ray::DataLoader.__next__()', pid=1, ip='10.0.0.1').as_instanceof_cause()
    assert 'ray::DataLoader.__next__()' in str(wrapped).splitlines()[0]

    def register_routes(app: FastAPI, _get_self):

        @app.get('/boom')
        async def boom():
            raise wrapped

    response = TestClient(build_deployment_app('Test', register_routes)).get('/boom', headers={'x-request-id': 'r'})

    assert response.status_code == 500
    body = response.json()
    assert body['error'] == 'ValueError: Input length 300 exceeds max_length 256'
    assert body['category'] == 'server'
    assert 'Traceback' in body['traceback']


def test_deployment_app_keeps_the_death_reason_of_a_dead_actor(monkeypatch):
    """RayActorError puts the reason (e.g. OOM) after its first line; the summary must keep it."""
    from ray.core.generated.common_pb2 import ActorDiedErrorContext
    from ray.exceptions import ActorDiedError

    from twinkle_server import deployment

    monkeypatch.setattr(deployment.serve, 'get_replica_context', lambda: None)
    reason = 'The actor is dead because its worker process has died. Worker exit type: NODE_OUT_OF_MEMORY'
    context = ActorDiedErrorContext(class_name='DataLoader', actor_id=bytes(16), pid=7, error_message=reason)
    died = ActorDiedError(context)
    assert reason not in str(died).splitlines()[0]

    def register_routes(app: FastAPI, _get_self):

        @app.get('/boom')
        async def boom():
            raise died

    response = TestClient(build_deployment_app('Test', register_routes)).get('/boom', headers={'x-request-id': 'r'})

    assert response.status_code == 500
    summary = response.json()['error']
    assert summary.startswith('ActorDiedError: The actor died unexpectedly before finishing this task.')
    assert 'class_name: DataLoader' in summary and summary.endswith(reason)
    assert '\n' not in summary
