# Copyright (c) ModelScope Contributors. All rights reserved.

from __future__ import annotations

from pathlib import Path
from threading import get_ident

import pytest
from fastapi import FastAPI
from starlette.requests import Request

import twinkle.protocol.types as types
from twinkle_server.exceptions import RequestRejectedError
from twinkle_server.model.data_plane_inputs import model_result_rows
from twinkle_server.model.twinkle_handlers import _register_model_twinkle_routes


def test_model_result_rows_keeps_one_output_row_per_sample() -> None:
    assert model_result_rows(
        {
            'logps': [[-1.0], [-2.0]],
            'loss': 0.25
        },
        batch_size=2,
    ) == [
        {
            'logps': [-1.0],
            'loss': 0.25
        },
        {
            'logps': [-2.0],
            'loss': 0.25
        },
    ]


class _SchedulingManagement:

    def __init__(self):
        self.data_world_size = 2
        self.scheduled = []
        self.model_calls = []
        self.model = self
        self.data_plane = self
        self.rows = {
            'data-a': [{
                'train_input': {
                    'input_ids': [index]
                },
                'sampled_logprobs': [-0.1],
                'advantage': 1.0,
            } for index in range(4)],
            'data-b': [{
                'train_input': {
                    'input_ids': [index]
                },
                'sampled_logprobs': [-0.2],
                'advantage': -1.0,
            } for index in range(4, 8)],
        }

    async def _on_request_start(self, _request):
        return 'token'

    def assert_resource_exists(self, _adapter_name):
        return None

    def resolve_model_adapter_name(self, adapter_name):
        return adapter_name

    def forward_backward(self, *, inputs, adapter_name, **kwargs):
        self.model_calls.append((inputs, adapter_name, kwargs))
        return {'loss': 1.0}

    def checkpoint_io(self, op, *args, **kwargs):
        return getattr(self, op)(*args, **kwargs)

    async def get(self, ref, *, fields=None):
        rows = self.rows[ref.ref_id]
        if fields is None:
            return rows
        return [{field: row[field] for field in fields} for row in rows]

    async def submit_and_peek(self, coro_factory, *, model_id=None, token=None, task_type=None, **schedule_kwargs):
        self.scheduled.append(schedule_kwargs)
        result = await coro_factory()
        from twinkle.protocol.types.lifecycle import TaskEnvelope
        return TaskEnvelope(request_id='req-test', status='completed', result=result)

    async def call_backend(self, fn, /, *args, admit=True, fence_on_error=False, wait_on_cancel=False, **kwargs):
        return fn(*args, **kwargs)


@pytest.mark.asyncio
@pytest.mark.parametrize('mode', ['legacy', 'metrics', 'metric_failure'])
async def test_step_and_metrics_share_one_task_and_training_handle(mode):
    from unittest.mock import AsyncMock

    from tests.server.state.fake_backend import FakeBackend
    from twinkle_server.state import ServerState

    management = _SchedulingManagement()
    calls = []
    management.clip_grad_and_step = lambda **kwargs: calls.append(('step', kwargs))

    def metrics(**kwargs):
        calls.append(('metric', kwargs))
        if mode == 'metric_failure':
            raise RuntimeError('metric failed')
        return {'loss': 1.25}

    management.calculate_metric = metrics
    app = FastAPI()
    _register_model_twinkle_routes(app, lambda: management)
    route = next(r for r in app.routes if getattr(r, 'path', None) == '/twinkle/clip_grad_and_step')
    request = Request({'type': 'http', 'headers': []})
    request.state.session_id = 'session'

    class LegacyStep(types.ClipGradNormRequest):
        optim_params: dict | None = types.backend_kwarg(default=None)

    kwargs = dict(training_id='owned', adapter_name='label', optim_params={'lr': 0.01})
    if mode == 'legacy':
        body = LegacyStep(**kwargs)
    else:
        body = types.ClipGradAndStepRequest(
            **kwargs, return_metrics=True, seq_id=7 if mode == 'metric_failure' else None)

    if mode == 'metric_failure':
        management.state = ServerState(backend=FakeBackend())
        management.sequence_retention_s = 3600
        management.state.get_future = AsyncMock(return_value={'status': 'failed'})
        management._peek_terminal = AsyncMock(return_value='prior failure')
        with pytest.raises(RuntimeError, match='metric failed'):
            await route.endpoint(request, body, management)
        assert await route.endpoint(request, body, management) == 'prior failure'
    else:
        response = await route.endpoint(request, body, management)
        assert response.result == (None if mode == 'legacy' else {'result': {'loss': 1.25}})
    expected = [('step', dict(adapter_name='owned', max_grad_norm=1.0, norm_type=2, optim_params={'lr': 0.01}))]
    if mode != 'legacy':
        expected.append(('metric', dict(adapter_name='owned', is_training=True)))
    assert calls == expected
    assert len(management.scheduled) == 1


@pytest.mark.asyncio
async def test_forward_only_does_not_shard_output_field_names():
    from twinkle.infra.dispatch import _dispatch_args
    from twinkle.utils.device_mesh import DeviceMesh

    management = _SchedulingManagement()
    management.forward_only = management.forward_backward
    app = FastAPI()
    _register_model_twinkle_routes(app, lambda: management)
    route = next(route for route in app.routes if getattr(route, 'path', None) == '/twinkle/forward_only')
    request = Request({'type': 'http', 'headers': []})
    request.state.session_id = 'session'
    body = types.ForwardOnlyRequest(
        training_id='training-a',
        adapter_name='adapter',
        inputs=[{'input_ids': [10]}, {'input_ids': [20]}],
        loss_kwargs={'output_fields': ['logps', 'entropies']},
    )
    await route.endpoint(request, body, management)
    inputs, _adapter_name, kwargs = management.model_calls[-1]
    mesh = DeviceMesh.from_sizes(device_type='cpu', dp_size=2)
    shards = _dispatch_args([0, 1], 'slice_dp', 'all', mesh, (), dict(kwargs, inputs=inputs))
    assert [shard['inputs'] for _, _, shard in shards] == [[inputs[0]], [inputs[1]]]
    assert [shard['output_fields'] for _, _, shard in shards] == [('logps', 'entropies')] * 2


@pytest.mark.asyncio
async def test_streaming_capability_routes_delegate_to_the_backend():
    management = _SchedulingManagement()
    cancelled = []
    management.streaming_unsupported_reason = lambda adapter_name=None: (
        f'streaming unavailable for {adapter_name}')
    management.cancel_streaming_update = lambda adapter_name=None: cancelled.append(adapter_name)
    app = FastAPI()
    _register_model_twinkle_routes(app, lambda: management)
    routes = {getattr(route, 'path', None): route for route in app.routes}
    request = Request({'type': 'http', 'headers': []})
    request.state.session_id = 'session'
    body = types.AdapterRequest(
        training_id='training-a',
        adapter_name='adapter',
    )

    reason = await routes['/twinkle/streaming_unsupported_reason'].endpoint(request, body, management)
    assert reason.result['result'] == 'streaming unavailable for training-a'

    await routes['/twinkle/cancel_streaming_update'].endpoint(request, body, management)
    assert cancelled == ['training-a']


@pytest.mark.asyncio
async def test_topk_teacher_scores_round_trip_and_follow_uneven_rows():
    from types import SimpleNamespace

    import torch

    from twinkle.infra.collectors import tensor_dict
    from twinkle.infra.dispatch import _dispatch_args
    from twinkle.loss.gkd import GKDLoss
    from twinkle_server.model.backends.transformers_model import _TransformersTinkerCompatMixin
    from twinkle.utils.device_mesh import DeviceMesh
    from twinkle_client._request_builder import build_request

    class Teacher:
        def forward_only(self, *, inputs, adapter_name, output_fields):
            assert output_fields == ('logits',)
            logits = torch.stack([dense[feature['input_ids'][0]] for feature in inputs])
            # InputProcessor tensorizes each row in-place during the real forward.
            for feature in inputs:
                feature['input_ids'] = torch.tensor([feature['input_ids']])
            return {'logits': logits}

    class TeacherWorker(_TransformersTinkerCompatMixin, Teacher):
        device_mesh = None
        optimizer_group = {'training-a': SimpleNamespace(processor=SimpleNamespace(padding_side='right'))}

    dense = torch.randn(4, 4, 5, generator=torch.Generator().manual_seed(7))
    features = [{'input_ids': [i] * length, 'labels': [-100] + [i] * (length - 2) + [-100]}
                for i, length in enumerate([3, 2, 4, 3])]
    mesh = DeviceMesh.from_sizes(device_type='cpu', dp_size=2)
    worker = TeacherWorker()

    def score(**kwargs):
        shards = _dispatch_args([0, 1], 'slice_dp', 'all', mesh, (), kwargs)
        return tensor_dict([worker.forward_only(**shard) for _, _, shard in shards], mesh)

    management = _SchedulingManagement()
    management.backend = 'transformers'
    management.forward_only = score
    app = FastAPI()
    _register_model_twinkle_routes(app, lambda: management)
    routes = {getattr(route, 'path', None): route for route in app.routes}
    request = Request({'type': 'http', 'headers': []})
    request.state.session_id = 'session'
    handle = {'training_id': 'training-a', 'adapter_name': 'adapter', 'inputs': features}
    body = build_request(types.ForwardOnlyRequest, **handle, distillation_topk=3)
    assert body.distillation_topk == 3 and not body.loss_kwargs
    reply = await routes['/twinkle/forward_only'].endpoint(request, body, management)
    result = reply.result['result']
    assert set(result) == {'teacher_topk_indices', 'teacher_topk_logprobs'}
    scores, indices = dense.topk(3, dim=-1)
    logprobs = scores.log_softmax(dim=-1)
    for i, feature in enumerate(features):
        length = len(feature['input_ids'])
        assert result['teacher_topk_indices'][i] == indices[i, :length].tolist()
        torch.testing.assert_close(torch.tensor(result['teacher_topk_logprobs'][i]), logprobs[i, :length])

    body = build_request(types.ForwardBackwardTaskRequest, **handle, **result)
    await routes['/twinkle/forward_backward'].endpoint(request, body, management)
    inputs, _, kwargs = management.model_calls[-1]
    shards = _dispatch_args([0, 1], 'slice_dp', 'all', mesh, (), dict(kwargs, inputs=inputs))
    student = torch.randn_like(dense, requires_grad=True)
    loss = GKDLoss(temperature=0.7)
    for rank, _, shard in shards:
        for local_index, row in enumerate(shard['inputs']):
            i = 2 * rank + local_index
            length = len(row['input_ids'])
            assert row['input_ids'][0].item() == i
            micro_batch = loss.micro_batch_kwargs(shard, [local_index], batch_size=2)
            assert micro_batch.pop('inputs') == [row]
            loss_inputs = {'labels': row['labels'][None, :]}
            outputs = {'logits': student[i:i + 1, :length]}
            sparse = loss(loss_inputs, outputs, **micro_batch)['loss']
            expected = loss(loss_inputs, outputs, teacher_logits=dense[i:i + 1, :length], topk=3)['loss']
            torch.testing.assert_close(sparse, expected)
            sparse.backward()
    assert student.grad.isfinite().all() and student.grad.abs().sum() > 0

    body.loss_kwargs['teacher_topk_indices'][0].pop()
    with pytest.raises(ValueError, match='must match the encoded input length'):
        await routes['/twinkle/forward_backward'].endpoint(request, body, management)


@pytest.mark.asyncio
async def test_response_framed_topk_teacher_s_stay_per_row():
    import torch
    from twinkle_client._request_builder import build_request

    from twinkle.infra.dispatch import _dispatch_args
    from twinkle.loss.gkd import GKDLoss
    from twinkle.processor.trajectory import response_positions
    from twinkle.utils.device_mesh import DeviceMesh

    dense = torch.randn(4, 4, 5, generator=torch.Generator().manual_seed(11))
    features = [{'input_ids': [i] * length, 'labels': [-100] + [i] * (length - 2) + [-100]}
                for i, length in enumerate([3, 3, 4, 3])]
    scores, indices = dense.topk(3, dim=-1)
    logprobs = scores.log_softmax(dim=-1)
    teacher_indices = [indices[i, response_positions(feature)].tolist() for i, feature in enumerate(features)]
    teacher_logprobs = [logprobs[i, response_positions(feature)].tolist() for i, feature in enumerate(features)]

    management = _SchedulingManagement()
    app = FastAPI()
    _register_model_twinkle_routes(app, lambda: management)
    route = next(route for route in app.routes if getattr(route, 'path', None) == '/twinkle/forward_backward')
    request = Request({'type': 'http', 'headers': []})
    request.state.session_id = 'session'
    body = build_request(
        types.ForwardBackwardTaskRequest, training_id='training-a', adapter_name='adapter', inputs=features,
        teacher_topk_indices=teacher_indices, teacher_topk_logprobs=teacher_logprobs)
    await route.endpoint(request, body, management)
    inputs, _, kwargs = management.model_calls[-1]
    assert isinstance(kwargs['teacher_topk_indices'], list)
    assert isinstance(kwargs['teacher_topk_logprobs'], list)
    assert len(kwargs['teacher_topk_indices']) == len(features)

    mesh = DeviceMesh.from_sizes(device_type='cpu', dp_size=2)
    shards = _dispatch_args([0, 1], 'slice_dp', 'all', mesh, (), dict(kwargs, inputs=inputs))
    student = torch.randn_like(dense, requires_grad=True)
    loss = GKDLoss(temperature=0.7)
    for rank, _, shard in shards:
        for local_index, row in enumerate(shard['inputs']):
            i = 2 * rank + local_index
            length = len(row['input_ids'])
            micro_batch = loss.micro_batch_kwargs(shard, [local_index], batch_size=2)
            assert micro_batch.pop('inputs') == [row]
            loss_inputs = {'labels': row['labels'][None, :]}
            outputs = {'logits': student[i:i + 1, :length]}
            sparse = loss(loss_inputs, outputs, **micro_batch)['loss']
            expected = loss(loss_inputs, outputs, teacher_logits=dense[i:i + 1, :length], topk=3)['loss']
            torch.testing.assert_close(sparse, expected)
            sparse.backward()
    assert student.grad.isfinite().all() and student.grad.abs().sum() > 0

    body.loss_kwargs['teacher_topk_indices'][0].pop()
    with pytest.raises(ValueError, match='encoded input length or response frame'):
        await route.endpoint(request, body, management)

    mixed_indices = [row[:] for row in teacher_indices]
    mixed_indices[1] = indices[1, :len(features[1]['input_ids'])].tolist()
    body = build_request(
        types.ForwardBackwardTaskRequest, training_id='training-a', adapter_name='adapter', inputs=features,
        teacher_topk_indices=mixed_indices, teacher_topk_logprobs=teacher_logprobs)
    with pytest.raises(ValueError, match='one representation'):
        await route.endpoint(request, body, management)


@pytest.mark.asyncio
@pytest.mark.parametrize('supports_continuations', [True, False])
async def test_forward_only_encodes_continuations_before_dispatch(supports_continuations):
    management = _SchedulingManagement()
    management.forward_only = management.forward_backward
    encoded = [{'input_ids': [10, 20], 'labels': [20, -100]}]

    def encode_scoring_inputs(inputs, tokens, *, adapter_name):
        assert inputs[0]['messages'][0]['content'] == 'Question'
        assert tokens == [[20]]
        assert adapter_name == 'training-a'
        return encoded

    if supports_continuations:
        management.encode_scoring_inputs = encode_scoring_inputs
    app = FastAPI()
    _register_model_twinkle_routes(app, lambda: management)
    route = next(route for route in app.routes if getattr(route, 'path', None) == '/twinkle/forward_only')
    request = Request({'type': 'http', 'headers': []})
    request.state.session_id = 'session'
    body = types.ForwardOnlyRequest(
        training_id='training-a',
        adapter_name='adapter',
        inputs=[{'messages': [{'role': 'user', 'content': 'Question'}]}],
        continuation_token_ids=[[20]],
    )
    if supports_continuations:
        await route.endpoint(request, body, management)
        assert management.model_calls[-1][0] == encoded
    else:
        with pytest.raises(RequestRejectedError, match='does not support continuation scoring'):
            await route.endpoint(request, body, management)
        assert not management.model_calls


@pytest.mark.asyncio
async def test_forward_backward_resolves_multiple_data_refs_and_field_kwargs() -> None:
    management = _SchedulingManagement()
    app = FastAPI()
    _register_model_twinkle_routes(app, lambda: management)
    route = next(
        route for route in app.routes if getattr(route, 'path', None) == '/twinkle/forward_backward_from_data_plane')
    request = Request({'type': 'http', 'headers': []})
    request.state.session_id = 'session'
    body = types.DataPlaneForwardRequest(
        adapter_name='adapter',
        input_refs=[
            types.DataRef(ref_id='data-a', size=4, num_tokens=4),
            types.DataRef(ref_id='data-b', size=4, num_tokens=4),
        ],
        input_field='train_input',
        kwarg_fields={
            'old_logps': 'sampled_logprobs',
            'advantages': 'advantage',
        }, training_id='training-a',
    )

    await route.endpoint(request, body, management)

    assert management.scheduled[-1]['batch_size'] == 8
    assert management.scheduled[-1]['data_world_size'] == 2
    inputs, adapter_name, forwarded_kwargs = management.model_calls[-1]
    assert adapter_name == 'training-a'
    assert [row['input_ids'] for row in inputs] == [[index] for index in range(8)]
    assert forwarded_kwargs['old_logps'] == [[-0.1]] * 4 + [[-0.2]] * 4
    assert forwarded_kwargs['advantages'] == [1.0] * 4 + [-1.0] * 4


@pytest.mark.asyncio
async def test_forward_backward_binds_nested_dpo_ref_logps_without_coercion() -> None:
    management = _SchedulingManagement()
    management.rows['dpo'] = [
        {
            'input_ids': [1, 2, 3],
            'labels': [-100, 2, 3],
            'ref_logps': [-0.1, -0.2, -0.3],
        },
        {
            'input_ids': [1, 4, 5],
            'labels': [-100, 4, 5],
            'ref_logps': [-0.4, -0.5, -0.6],
        },
    ]
    app = FastAPI()
    _register_model_twinkle_routes(app, lambda: management)
    route = next(
        route for route in app.routes if getattr(route, 'path', None) == '/twinkle/forward_backward_from_data_plane')
    request = Request({'type': 'http', 'headers': []})
    request.state.session_id = 'session'
    body = types.DataPlaneForwardRequest(
        adapter_name='adapter',
        input_refs=[types.DataRef(ref_id='dpo', size=2, num_tokens=6)],
        kwarg_fields={'ref_outputs.logps': 'ref_logps'}, training_id='training-a',
    )

    await route.endpoint(request, body, management)

    inputs, adapter_name, forwarded_kwargs = management.model_calls[-1]
    assert adapter_name == 'training-a'
    assert [row['input_ids'] for row in inputs] == [[1, 2, 3], [1, 4, 5]]
    assert forwarded_kwargs['ref_outputs']['logps'] == [
        [-0.1, -0.2, -0.3],
        [-0.4, -0.5, -0.6],
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize('is_sampler,save_optimizer', [(False, False), (True, True)],
                         ids=['training-no-optimizer', 'sampler-with-optimizer'])
@pytest.mark.parametrize('full_mode', [False, True], ids=['lora', 'full-model'])
async def test_save_forwards_backend_options_and_returns_public_path(
        monkeypatch, tmp_path, is_sampler, save_optimizer, full_mode):
    from pathlib import Path
    from twinkle_server.checkpoint import CheckpointManager, TrainingRunManager
    from twinkle_server.model.app import ModelManagement
    import twinkle_server.model.twinkle_handlers as handlers

    class Management(_SchedulingManagement):
        is_full_mode = ModelManagement.is_full_mode
        resolve_model_adapter_name = ModelManagement.resolve_model_adapter_name

        def save(self, name, output_dir, **kwargs):
            path = Path(output_dir) / name
            path.mkdir(parents=True, exist_ok=True)
            self.model_calls.append((name, kwargs))
            (path / 'weights').write_text(str(len(self.model_calls)))
            return str(path)

    monkeypatch.setattr('twinkle_server.checkpoint.training_run_manager.TWINKLE_DEFAULT_SAVE_DIR', str(tmp_path))
    runs = TrainingRunManager('token')
    runs._write_info('training-a', {'base_model': 'test-model', 'is_lora': True})
    manager = CheckpointManager('token', runs)
    monkeypatch.setattr(handlers, 'create_checkpoint_manager', lambda *args, **kwargs: manager)
    service = Management()
    service.train_mode = 'full' if full_mode else 'lora'
    app = FastAPI()
    _register_model_twinkle_routes(app, lambda: service)
    endpoint = next(r.endpoint for r in app.routes if getattr(r, 'path', '') == '/twinkle/save')
    request = Request({'type': 'http', 'headers': []})
    request.state.session_id = 'session'

    body = types.SaveRequest(adapter_name='adapter', name='step/one', is_sampler=is_sampler,
                             save_optimizer=save_optimizer, consumed_train_samples=7, training_id='training-a')
    response = await endpoint(request, body, service)
    weights_type = 'sampler_weights' if is_sampler else 'weights'
    directory = manager.get_ckpt_dir('training-a', f'{weights_type}/step_one')
    assert response.result == {'twinkle_path': f'twinkle://training-a/{weights_type}/step_one',
                               'checkpoint_dir': str(directory)}
    assert (directory / 'weights').read_text() == '1'
    assert service.model_calls == [('step_one', {'adapter_name': '' if full_mode else 'training-a',
                                                'save_optimizer': save_optimizer, 'consumed_train_samples': 7})]


@pytest.mark.asyncio
async def test_training_save_failure_does_not_publish_checkpoint(monkeypatch, tmp_path):
    from twinkle_server.checkpoint import CheckpointManager, TrainingRunManager
    import twinkle_server.model.twinkle_handlers as handlers

    class Management(_SchedulingManagement):
        def save(self, **kwargs):
            raise RuntimeError('backend save failed')

    monkeypatch.setattr('twinkle_server.checkpoint.training_run_manager.TWINKLE_DEFAULT_SAVE_DIR', str(tmp_path))
    runs = TrainingRunManager('token')
    runs._write_info('training-a', {'base_model': 'test-model'})
    manager = CheckpointManager('token', runs)
    before = runs._read_info('training-a')
    monkeypatch.setattr(handlers, 'create_checkpoint_manager', lambda *args, **kwargs: manager)
    service = Management()
    app = FastAPI()
    _register_model_twinkle_routes(app, lambda: service)
    endpoint = next(r.endpoint for r in app.routes if getattr(r, 'path', '') == '/twinkle/save')
    request = Request({'type': 'http', 'headers': []})
    request.state.session_id = 'session'
    body = types.SaveRequest(adapter_name='adapter', name='failed', training_id='training-a')

    with pytest.raises(RuntimeError, match='backend save failed'):
        await endpoint(request, body, service)
    assert manager.list_checkpoints('training-a').checkpoints == []
    assert runs._read_info('training-a') == before


@pytest.mark.asyncio
@pytest.mark.parametrize('operation', ['load', 'resume_from_checkpoint'])
@pytest.mark.parametrize('local', [False, True], ids=['external', 'checkpoint-uri'])
async def test_checkpoint_consumers_keep_backend_path_and_options(monkeypatch, tmp_path, operation, local):
    from unittest.mock import MagicMock
    import twinkle_server.model.twinkle_handlers as handlers
    from twinkle_server.checkpoint import CheckpointManager, TrainingRunManager

    monkeypatch.setattr('twinkle_server.checkpoint.training_run_manager.TWINKLE_DEFAULT_SAVE_DIR', str(tmp_path))
    manager = CheckpointManager('token', TrainingRunManager('token'))

    async def save(name, output_dir):
        Path(output_dir, name).mkdir()

    # An external filesystem path, not a repo id: a bare id is downloaded by the resume route.
    external = tmp_path / 'external' / 'checkpoint'
    external.mkdir(parents=True)
    path = (await manager.save_training('run', 'step', save))[0] if local else str(external)
    directory = str(manager.get_ckpt_dir('run', 'weights/step')) if local else path
    request_thread = get_ident()
    resolve = manager.resolve_load_path

    def resolve_from_disk(uri):
        assert get_ident() != request_thread
        return resolve(uri)

    monkeypatch.setattr(manager, 'resolve_load_path', resolve_from_disk)
    monkeypatch.setattr(handlers, 'create_checkpoint_manager', lambda *args, **kwargs: manager)
    service = _SchedulingManagement()
    service.backend = 'transformers'
    service.model = MagicMock()
    service.model.checkpoint_io.side_effect = lambda op, *args, **kw: getattr(service.model, op)(*args, **kw)
    app = FastAPI()
    _register_model_twinkle_routes(app, lambda: service)
    endpoint = next(r.endpoint for r in app.routes if getattr(r, 'path', '') == f'/twinkle/{operation}')
    request = Request({'type': 'http', 'headers': []})
    request.state.session_id = 'session'

    if operation == 'load':
        body = types.LoadRequest(adapter_name='adapter', name=path, load_optimizer=True, strict=False, training_id='training-a')
    else:
        body = types.ResumeFromCheckpointRequest(adapter_name='adapter', name=path, resume_only_model=True, training_id='training-a')
        service.model.resume_from_checkpoint.return_value = {'step': 7}
    response = await endpoint(request, body, service)

    if operation == 'load':
        service.model.load.assert_called_once_with(
            name='step' if local else path, output_dir=manager.get_save_dir('run') if local else None,
            load_optimizer=True, adapter_name='training-a', token='token', strict=False)
    else:
        service.model.resume_from_checkpoint.assert_called_once_with(
            directory, resume_only_model=True, adapter_name='training-a')
        assert response.result == {'result': {'step': 7}}


class _PreflightManagement(_SchedulingManagement):

    def __init__(self):
        super().__init__()
        self.preflight_calls = []

    def preflight_loss_inputs(self, *, inputs, adapter_name, **kwargs):
        self.preflight_calls.append((inputs, adapter_name, kwargs))
        self.model_calls.append(('preflight', adapter_name))


@pytest.mark.asyncio
async def test_forward_backward_preflights_loss_inputs_before_backend() -> None:
    """The full batch is validated before the backend call can slice it."""
    management = _PreflightManagement()
    app = FastAPI()
    _register_model_twinkle_routes(app, lambda: management)
    route = next(route for route in app.routes if getattr(route, 'path', None) == '/twinkle/forward_backward')
    request = Request({'type': 'http', 'headers': []})
    request.state.session_id = 'session'
    body = types.ForwardBackwardTaskRequest(
        inputs=[{
            'input_ids': [index, index + 1],
            'labels': [-100, 5],
        } for index in range(3)],
        adapter_name='adapter',
        loss_kwargs={
            'old_logps': [[-0.1], [-0.2], [-0.3]],
            'advantages': [[0.1], [-0.2], [0.3]],
            'teacher_logps': [[-0.4], [-0.5], [-0.6]],
        }, training_id='training-a',
    )

    await route.endpoint(request, body, management)

    assert len(management.preflight_calls) == 1
    preflight_inputs, preflight_adapter, preflight_kwargs = management.preflight_calls[0]
    # Slice-free: a per-rank slice would carry at most one of the three samples.
    assert len(preflight_inputs) == 3
    assert preflight_adapter == 'training-a'
    assert preflight_kwargs['old_logps'] == [[-0.1], [-0.2], [-0.3]]
    assert management.model_calls[0][0] == 'preflight'
    assert management.model_calls[-1][0] != 'preflight'
    assert management.model_calls[-1][1] == 'training-a'
    assert management.model_calls[-1][2] == body.loss_kwargs


@pytest.mark.asyncio
async def test_forward_backward_restores_gkd_logits_before_batch_slicing() -> None:
    import torch

    from twinkle.infra.dispatch import _dispatch_args
    from twinkle.loss.gkd import GKDLoss
    from twinkle.utils.device_mesh import DeviceMesh

    management = _SchedulingManagement()
    app = FastAPI()
    _register_model_twinkle_routes(app, lambda: management)
    route = next(route for route in app.routes if getattr(route, 'path', None) == '/twinkle/forward_backward')
    request = Request({'type': 'http', 'headers': []})
    request.state.session_id = 'session'
    logits = torch.arange(24, dtype=torch.float32).reshape(4, 2, 3)
    body = types.ForwardBackwardTaskRequest(
        inputs=[{'input_ids': [index, index + 1]} for index in range(4)],
        adapter_name='adapter',
        training_id='training-a',
        loss_kwargs={'teacher_logits': logits.tolist()},
    )

    await route.endpoint(request, body, management)

    inputs, _, kwargs = management.model_calls[-1]
    teacher = kwargs['teacher_logits']
    assert teacher.dtype == torch.float32 and teacher.device.type == 'cpu'
    torch.testing.assert_close(teacher, logits)
    mesh = DeviceMesh.from_sizes(device_type='cpu', dp_size=2)
    shards = _dispatch_args([0, 1], 'slice_dp', 'all', mesh, (), dict(kwargs, inputs=inputs))
    for rank, _, shard in shards:
        assert [row['input_ids'][0].item() for row in shard['inputs']] == [2 * rank, 2 * rank + 1]
        torch.testing.assert_close(shard['teacher_logits'], logits[2 * rank:2 * rank + 2])
        micro_batch = GKDLoss().micro_batch_kwargs(shard, [1], batch_size=2)
        assert micro_batch['inputs'] == [shard['inputs'][1]]
        torch.testing.assert_close(micro_batch['teacher_logits'], logits[[2 * rank + 1]])


@pytest.mark.asyncio
async def test_forward_backward_rejects_gkd_logits_with_wrong_batch_size() -> None:
    management = _SchedulingManagement()
    app = FastAPI()
    _register_model_twinkle_routes(app, lambda: management)
    route = next(route for route in app.routes if getattr(route, 'path', None) == '/twinkle/forward_backward')
    request = Request({'type': 'http', 'headers': []})
    request.state.session_id = 'session'
    body = types.ForwardBackwardTaskRequest(
        inputs=[{'input_ids': [1, 2]}, {'input_ids': [2, 3]}],
        adapter_name='adapter',
        training_id='training-a',
        loss_kwargs={'teacher_logits': [[[0.1, 0.2], [0.3, 0.4]]]},
    )

    with pytest.raises(ValueError, match='teacher_logits must have shape'):
        await route.endpoint(request, body, management)

    assert not management.model_calls


@pytest.mark.asyncio
async def test_forward_backward_skips_preflight_without_rl_inputs() -> None:
    """Plain SFT batches carry no ragged targets, so the extra actor round trip is skipped."""
    management = _PreflightManagement()
    app = FastAPI()
    _register_model_twinkle_routes(app, lambda: management)
    route = next(route for route in app.routes if getattr(route, 'path', None) == '/twinkle/forward_backward')
    request = Request({'type': 'http', 'headers': []})
    request.state.session_id = 'session'
    body = types.ForwardBackwardTaskRequest(
        inputs=[{
            'input_ids': [1, 2],
            'labels': [-100, 5],
        }],
        adapter_name='adapter', training_id='training-a',
    )

    await route.endpoint(request, body, management)

    assert management.preflight_calls == []
    assert len(management.model_calls) == 1
    assert management.model_calls[0][1] == 'training-a'

@pytest.mark.asyncio
@pytest.mark.parametrize('is_sampler', [True, False], ids=['sampler', 'training'])
async def test_hybrid_sampler_save_is_rejected_before_enqueue(monkeypatch, tmp_path, is_sampler):
    from twinkle_server.checkpoint import CheckpointManager, TrainingRunManager
    from twinkle_server.exceptions import RequestRejectedError
    import twinkle_server.model.twinkle_handlers as handlers

    monkeypatch.setattr('twinkle_server.checkpoint.training_run_manager.TWINKLE_DEFAULT_SAVE_DIR', str(tmp_path))
    runs = TrainingRunManager('token')
    runs._write_info('training-a', {'base_model': 'test-model', 'is_lora': True})
    manager = CheckpointManager('token', runs)
    monkeypatch.setattr(handlers, 'create_checkpoint_manager', lambda *args, **kwargs: manager)
    service = _SchedulingManagement()
    service.train_mode = 'hybrid'
    saved = []
    def save(name, output_dir, **kwargs):
        saved.append(name)
        directory = Path(output_dir) / name
        directory.mkdir()
        return str(directory)

    service.save = save
    app = FastAPI()
    _register_model_twinkle_routes(app, lambda: service)
    endpoint = next(r.endpoint for r in app.routes if getattr(r, 'path', '') == '/twinkle/save')
    request = Request({'type': 'http', 'headers': []})
    request.state.session_id = 'session'
    body = types.SaveRequest(adapter_name='adapter', name='step', is_sampler=is_sampler, training_id='training-a')

    if is_sampler:
        with pytest.raises(RequestRejectedError, match='Hybrid'):
            await endpoint(request, body, service)
        assert saved == [] and service.scheduled == []
    else:
        await endpoint(request, body, service)
        assert saved == ['step']
