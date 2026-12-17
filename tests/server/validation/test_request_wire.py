# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError

from fastapi.exceptions import RequestValidationError

from twinkle_server.deployment import validation_error_handler
from twinkle.protocol.types import model as model_types
from twinkle.protocol.types import SampleRequest
from twinkle.protocol.types.base import StrictRequest
from twinkle_client._request_builder import request_json


@pytest.fixture(scope='module')
def client() -> TestClient:
    """Real request models plus the shared error handler; stub handlers witness that a bad
    body never reaches one."""
    app = FastAPI()
    app.add_exception_handler(RequestValidationError, validation_error_handler)

    @app.post('/forward')
    async def forward(body: model_types.ForwardRequest):
        return {'reached_handler': True}

    @app.post('/set_loss')
    async def set_loss(body: model_types.SetLossRequest):
        return {'reached_handler': True}

    @app.post('/save')
    async def save(body: model_types.SaveRequest):
        return {'reached_handler': True}

    @app.post('/forward_backward')
    async def forward_backward(body: model_types.ForwardBackwardTaskRequest):
        return {'reached_handler': True}

    return TestClient(app)


def _post(client: TestClient, path: str, body: dict):
    return client.post(path, json=body)


def _valid_forward(**overrides) -> dict:
    return {'training_id': 'training-a', 'inputs': [{'input_ids': [1, 2, 3]}], 'adapter_name': 'a', **overrides}


def test_a_valid_body_reaches_the_handler(client):
    response = _post(client, '/forward', _valid_forward())
    assert response.status_code == 200
    assert response.json() == {'reached_handler': True}

@pytest.mark.parametrize('images', [['data:image/png;base64,AAA='], [[0.25, 0.5]]])
def test_encoded_images_keep_wire_references_or_restore_training_tensors(images):
    from twinkle.protocol.types.data import WireInputFeature
    from twinkle_server.lifecycle.submit import to_backend_inputs

    entry = WireInputFeature.model_validate({'input_ids': [1], 'images': images})
    backend_entry, = to_backend_inputs([entry])
    actual = backend_entry['images']
    if isinstance(images[0], str):
        assert actual == images
    else:
        assert actual.tolist() == images


def test_native_sampling_omits_deployed_adapter_requirement_by_default():
    request = SampleRequest(inputs=[{'input_ids': [1]}])
    assert 'require_deployed_adapter' not in request_json(request)


def test_deployed_adapter_selection_rejects_a_checkpoint_override():
    with pytest.raises(ValidationError, match='Select either the deployed adapter or an explicit adapter_uri'):
        SampleRequest(inputs=[{'input_ids': [1]}], adapter_name='served-lora', adapter_uri='twinkle://checkpoint',
                      require_deployed_adapter=True)


def test_an_unknown_top_level_field_is_rejected(client):
    response = _post(client, '/forward', _valid_forward(adapter_nmae='typo'))
    assert response.status_code == 422
    body = response.json()
    assert body['category'] == 'user'
    assert body['error_code'] == 422
    assert 'adapter_nmae' in body['error']
    assert any(detail['field'] == 'adapter_nmae' for detail in body['details'])
    assert 'reached_handler' not in body


def test_the_error_names_the_client_version_mismatch(client):
    """An unknown top-level field is exactly what an outdated client looks like."""
    response = _post(client, '/forward', _valid_forward(advantages=[0.1]))
    assert response.status_code == 422
    assert 'upgrade' in response.json()['error'].lower()


def test_overlong_validation_summary_is_bounded_without_losing_details(client):
    field = 'unknown_' + ('X' * 2048)
    response = _post(client, '/forward', _valid_forward(**{field: 1}))

    assert response.status_code == 422
    body = response.json()
    assert len(body['error']) == 1024
    assert body['category'] == 'user'
    assert body['details'][0]['field'] == field
    assert 'traceback' not in body


def test_the_error_body_is_an_error_payload_not_fastapi_detail(client):
    """One error shape on the wire, or a client has to learn two."""
    body = _post(client, '/forward', _valid_forward(unknown=1)).json()
    assert set(body) >= {'error', 'category', 'error_code', 'request_id'}
    assert 'detail' not in body


def test_no_traceback_is_returned(client):
    """A rejected body is the caller's problem, not a crash to be dumped at them."""
    assert 'traceback' not in _post(client, '/forward', _valid_forward(unknown=1)).json()


def test_details_locate_the_field_inside_the_body(client):
    body = _post(client, '/forward', {'inputs': [{'input_ids': [1.5]}], 'adapter_name': 'a'}).json()
    assert body['error_code'] == 422
    assert any('inputs' in detail['path'] for detail in body['details'])


def test_a_token_in_the_body_is_rejected(client):
    """``token`` comes from the Authorization header only; declaring it as a body field
    would be a credential-forgery path."""
    assert _post(client, '/forward', _valid_forward(token='stolen')).status_code == 422
    assert 'token' not in model_types.ForwardRequest.model_fields


def test_seq_id_is_still_accepted(client):
    """``seq_id`` must stay declared on the gradient-mutating models: ``extra='forbid'``
    would otherwise reject every retried call, disabling double-apply dedup."""
    assert _post(client, '/forward_backward', _valid_forward(seq_id=4)).status_code == 200
    assert 'seq_id' in model_types.ForwardBackwardTaskRequest.model_fields
    assert 'seq_id' in model_types.AdapterRequest.model_fields
    assert 'seq_id' in model_types.DataPlaneForwardRequest.model_fields


def test_a_dynamic_plugin_argument_is_accepted_inside_its_region(client):
    """Strictness at the top level, freedom inside the declared dict."""
    response = _post(client, '/set_loss', {
        'loss_cls': 'DPOLoss',
        'adapter_name': 'a',
        'training_id': 'training-a',
        'init_kwargs': {'beta': 0.1, 'anything_at_all': [1, 2]},
    })
    assert response.status_code == 200


def test_a_non_json_value_fails_in_the_client_before_any_request():
    """``JsonValue`` rejects non-JSON values in the caller's own process, where the
    offending object and stack trace are still available."""
    from pydantic import ValidationError
    with pytest.raises(ValidationError) as raised:
        model_types.SetLossRequest(loss_cls='DPOLoss', adapter_name='a', init_kwargs={'beta': object()}, training_id='training-a')
    assert 'init_kwargs' in str(raised.value), 'the error must name the field that holds the bad value'


def test_a_checkpoint_dict_without_its_key_is_a_422_not_a_500(client):
    """A malformed checkpoint dict is a client error (422), not a server crash (500)."""
    response = _post(client, '/save', {'adapter_name': 'a', 'checkpoint_dir': {'wrong': 'shape'}})
    assert response.status_code == 422


# Coverage: no twinkle-native route may keep a lax body

# The one twinkle-native route with no request body at all.
_BODYLESS = {('model', 'GET /healthz')}


def test_every_twinkle_route_body_is_strict():
    """Enumerated from the live route table so newly added routes are covered automatically."""
    from fastapi.routing import APIRoute
    from tests.server.contract.client_api_harness import build_model_app, build_processor_app, build_sampler_app

    offenders = []
    for app_name, builder in (('model', build_model_app), ('sampler', build_sampler_app), ('processor',
                                                                                           build_processor_app)):
        for route in builder().routes:
            if not isinstance(route, APIRoute):
                continue
            for method in sorted(route.methods & {'GET', 'POST', 'PUT', 'PATCH', 'DELETE'}):
                key = f'{method} {route.path}'
                if not route.path.startswith(('/twinkle', '/healthz')) or (app_name, key) in _BODYLESS:
                    continue
                for field in route.dependant.body_params:
                    annotation = field.field_info.annotation
                    if not (isinstance(annotation, type) and issubclass(annotation, StrictRequest)):
                        offenders.append(f'{app_name} {key}: {getattr(annotation, "__name__", annotation)}')
    assert not offenders, ('these twinkle-native routes accept a body that is not a StrictRequest, so an unknown '
                           f'field reaches the backend instead of failing: {offenders}')


# Sampler routes must bind the Sampler-prefixed models: bare names collide with model.py's
# same-named classes (``config: str``), which reject the dict a real client sends.


def _body_model(app, path: str):
    from fastapi.routing import APIRoute
    for route in app.routes:
        if isinstance(route, APIRoute) and route.path == path:
            (param, ) = route.dependant.body_params
            return param.field_info.annotation
    raise AssertionError(f'route {path} not found')


def test_sampler_routes_bind_sampler_domain_models():
    from tests.server.contract.client_api_harness import build_sampler_app
    from twinkle.protocol.types import sampler as sampler_types

    app = build_sampler_app()
    assert _body_model(app, '/twinkle/add_adapter_to_sampler') is sampler_types.SamplerAddAdapterRequest
    assert _body_model(app, '/twinkle/set_template') is sampler_types.SamplerSetTemplateRequest


def test_sampler_add_adapter_accepts_a_dict_config_where_model_rejects_it():
    """The sampler model accepts a dict ``config``; model.py's declares ``config: Optional[str]``."""
    from twinkle.protocol.types import model as model_types
    from twinkle.protocol.types import sampler as sampler_types

    # The sampler contract (``config: Any``) accepts the LoRA config dict the client sends.
    ok = sampler_types.SamplerAddAdapterRequest(adapter_name='a', config={'r': 8})
    assert ok.config == {'r': 8}
    # model.py's same-shaped-name model declares ``config: Optional[str]`` and would 422 it;
    # the two must not share a bare class name.
    with pytest.raises(ValidationError):
        model_types.AddAdapterRequest(adapter_name='a', config={'r': 8})


if __name__ == '__main__':
    raise SystemExit(pytest.main([__file__, '-v']))


def test_missing_training_handle_is_rejected_before_handler(client):
    body = _valid_forward()
    body.pop('training_id')
    response = _post(client, '/forward', body)
    assert response.status_code == 422
    assert any(detail['field'] == 'training_id' for detail in response.json()['details'])
    assert 'reached_handler' not in response.json()


def test_swift_training_template_spec_uses_server_model_source(monkeypatch):
    import json
    import sys
    from types import SimpleNamespace

    from twinkle_server.exceptions import RequestRejectedError
    from twinkle_server.model.twinkle_handlers import _bind_swift_template_spec

    model_id = 'Qwen/Qwen4-35B-A3B'
    snapshot = f'/models/{model_id}'
    monkeypatch.setenv('TWINKLE_MODEL_ID_ALIASES', json.dumps({model_id: snapshot}))
    monkeypatch.setitem(sys.modules, 'swift.dev.model.loader.base',
                        SimpleNamespace(match_model_type=lambda name: 'qwen4_moe' if name == model_id else None))
    owner = SimpleNamespace(base_model=snapshot, _telemetry_base_model=model_id, _startup_template=None)
    monkeypatch.setenv('TWINKLE_TRUST_REMOTE_CODE', '0')
    spec = {'model': {'model_id_or_dir': model_id, 'trust_remote_code': True, 'revision': 'other'},
            'model_info': {'model_type': 'other'}, 'template_type': 'qwen4_moe'}

    scoped = _bind_swift_template_spec(owner, {'template_spec': spec})['template_spec']
    assert scoped['model'] == {'model_id_or_dir': snapshot, 'trust_remote_code': False}
    assert scoped['model_info']['model_type'] == 'qwen4_moe'
    with pytest.raises(RequestRejectedError, match='deployed model'):
        different_model = {**spec, 'model': {'model_id_or_dir': 'another-model'}}
        _bind_swift_template_spec(owner, {'template_spec': different_model}, processor=True)
