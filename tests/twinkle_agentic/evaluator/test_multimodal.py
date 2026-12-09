# Copyright (c) ModelScope Contributors. All rights reserved.

import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import json
import pytest

pytest.importorskip('evalscope')

from evalscope.api.messages import ChatMessageUser, ContentAudio, ContentVideo
from evalscope.api.model import GenerateConfig

from twinkle.data_format import SampledSequence, SampleResponse
from twinkle.protocol.json_utils import wire_trajectory
from twinkle.template.contract import MediaBundle
from twinkle_agentic.evaluator import Evaluator
from twinkle_agentic.evaluator.base import BackendContractError, UnsupportedCapabilityError
from twinkle_agentic.evaluator.evalscope_adapter import ProtocolModelAPI, SamplerModelAPI
from twinkle_agentic.protocol.openai import OpenAI


@pytest.fixture
def openai_server():
    requests = []
    choices = [{'index': 0, 'message': {'role': 'assistant', 'content': 'ok'}, 'finish_reason': 'stop'}]

    class Handler(BaseHTTPRequestHandler):

        def do_POST(self):
            requests.append(json.loads(self.rfile.read(int(self.headers['Content-Length']))))
            body = json.dumps({'id': 'test', 'object': 'chat.completion', 'created': 0,
                               'model': 'test-model', 'choices': choices}).encode()
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(('127.0.0.1', 0), Handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        api = OpenAI('test-model', api_key='test', base_url=f'http://127.0.0.1:{server.server_port}/v1')
        try:
            yield api, requests, choices
        finally:
            server.shutdown()
            thread.join()


@pytest.mark.parametrize('audio_source', ['base64', 'data_uri', 'file'])
def test_native_evaluation_sends_openai_media_in_order(tmp_path, monkeypatch, openai_server, audio_source):
    api, requests, _ = openai_server
    image = tmp_path / 'image.png'
    image.write_bytes(b'image payload')
    video = tmp_path / 'video.mp4'
    video.write_bytes(b'video payload')
    audio_bytes = b'audio payload'
    audio = base64.b64encode(audio_bytes).decode()
    if audio_source == 'file':
        monkeypatch.chdir(tmp_path)
        audio_path = tmp_path / 'clip'
        audio_path.write_bytes(audio_bytes)
        audio_input = audio_path.name
    elif audio_source == 'data_uri':
        audio_input = f'data:audio/wav;base64,{audio}'
    else:
        audio_input = audio
    remote_image = 'https://example.test/image.jpg'
    content = [
        {'type': 'text', 'text': 'First'},
        {'type': 'image_url', 'image_url': {'url': str(image), 'detail': 'high'}},
        {'type': 'text', 'text': 'Then'},
        {'type': 'image_url', 'image_url': {'url': remote_image}},
        {'type': 'video_url', 'video_url': {'url': str(video)}},
        {'type': 'input_audio', 'input_audio': {'data': audio_input, 'format': 'wav'}},
    ]
    report = _evaluate(tmp_path, content, api=api)

    assert report.execution_summary.succeeded == 1
    assert report.score == 1.0
    assert len(requests) == 1
    parts = requests[0]['messages'][0]['content']
    assert [part['type'] for part in parts] == [part['type'] for part in content]
    assert parts[0] == content[0]
    assert parts[1]['image_url']['detail'] == 'high'
    assert parts[1]['image_url']['url'] == 'data:image/png;base64,' + base64.b64encode(image.read_bytes()).decode()
    assert parts[2] == content[2]
    assert parts[3]['image_url']['url'] == remote_image
    assert parts[4]['video_url']['url'] == 'data:video/mp4;base64,' + base64.b64encode(video.read_bytes()).decode()
    assert parts[5]['input_audio'] == {'data': audio, 'format': 'wav'}


@pytest.mark.parametrize('host', ['dashscope.aliyuncs.com', 'workspace.cn-beijing.maas.aliyuncs.com'])
@pytest.mark.parametrize('audio', ['YXVkaW8=', 'data:audio/mpeg;base64,YXVkaW8='])
def test_dashscope_audio_uses_data_uri(host, audio):
    api = OpenAI('test-model', api_key='test', base_url=f'https://{host}/compatible-mode/v1')
    adapter = ProtocolModelAPI(api, api.model, set())
    assert adapter._convert_media(ContentAudio(audio=audio, format='mp3')) == {
        'type': 'input_audio', 'input_audio': {'data': 'data:audio/mpeg;base64,YXVkaW8=', 'format': 'mp3'}}


def test_native_sampler_keeps_inline_media_in_trajectory_and_http_wire(tmp_path, recording_sampler):
    image = tmp_path / 'image.png'
    image.write_bytes(b'image payload')
    video = 'data:video/mp4;base64,dmlkZW8='
    content = [
        {'type': 'image_url', 'image_url': {'url': str(image)}},
        {'type': 'text', 'text': 'Describe the image and video.'},
        {'type': 'video_url', 'video_url': {'url': video}},
    ]
    report = _evaluate(tmp_path, content, sampler=recording_sampler, sampler_kwargs={'adapter_path': 'test-lora'})

    assert report.execution_summary.succeeded == 1
    (trajectory,), _, kwargs = recording_sampler.calls[0]
    assert kwargs == {'adapter_path': 'test-lora'}
    assert trajectory['messages'][0]['content'] == [
        {'type': 'image', 'image': str(image)}, content[1], {'type': 'video', 'video': video}]
    wire = MediaBundle.from_sources(wire_trajectory(trajectory))
    assert base64.b64decode(wire.images[0].split(',', 1)[1]) == image.read_bytes()
    assert wire.videos == (video,)


def test_sampler_reports_unsupported_audio_without_calling_model(tmp_path, recording_sampler):
    content = [{'type': 'input_audio', 'input_audio': {'data': 'data:audio/wav;base64,YXVkaW8=', 'format': 'wav'}}]
    with pytest.raises(UnsupportedCapabilityError, match='Audio is unsupported'):
        _evaluate(tmp_path, content, sampler=recording_sampler)

    report = _evaluate(tmp_path, content, sampler=recording_sampler, ignore_errors=True)
    assert report.execution_summary.incomplete
    assert report.execution_summary.errored == 1
    assert report.score is None
    assert not recording_sampler.calls


@pytest.mark.parametrize('hint', [{'start': 0.0}, {'end': 1.0}, {'fps': 1.0}])
def test_video_hints_are_rejected_before_both_backends(hint, openai_server, recording_sampler):
    api, requests, _ = openai_server
    message = ChatMessageUser(content=[ContentVideo(video='video.mp4', format='mp4', **hint)])
    sampler = SamplerModelAPI(recording_sampler, 'test-model', None, set(), batch_size=1, batch_wait_ms=0,
                              sampler_kwargs={})
    try:
        for adapter in (ProtocolModelAPI(api, api.model, set()), sampler):
            with pytest.raises(UnsupportedCapabilityError, match='whole videos'):
                adapter.generate([message], [], 'auto', GenerateConfig())
    finally:
        sampler.batcher.close()
    assert not requests
    assert not recording_sampler.calls


@pytest.mark.parametrize('top_logprobs', [None, 1])
def test_openai_top_k_and_logprobs_round_trip_per_choice(openai_server, top_logprobs):
    api, requests, choices = openai_server
    for index, token in enumerate(('a', 'b')):
        probability = {'token': token, 'bytes': [ord(token)], 'logprob': -0.25 - index}
        choices[index:index + 1] = [{
            'index': index, 'message': {'role': 'assistant', 'content': token}, 'finish_reason': 'stop',
            'logprobs': {'content': [{**probability, 'top_logprobs': [probability] if top_logprobs else []}]},
        }]
    params = {'top_k': 7, 'logprobs': True, 'n': 2, 'extra_body': {'extension': 'kept'}}
    if top_logprobs is not None:
        params['top_logprobs'] = top_logprobs
    adapter = ProtocolModelAPI(api, api.model, set(params))
    result = adapter.generate([ChatMessageUser(content='text')], [], None, GenerateConfig(**params))

    request, = requests
    assert request['top_k'] == 7
    assert request['extension'] == 'kept'
    assert request['logprobs'] is True
    assert request.get('top_logprobs') == top_logprobs
    assert ('top_logprobs' in request) == (top_logprobs is not None)
    assert [choice.logprobs.content[0].logprob for choice in result.choices] == [-0.25, -1.25]
    logprob = result.choices[1].logprobs.content[0]
    assert logprob.token == 'b' and logprob.bytes == [98]
    assert [item.token for item in logprob.top_logprobs] == (['b'] if top_logprobs else [])


def test_openai_rejects_conflicting_top_k_and_missing_requested_logprobs(openai_server):
    api, requests, _ = openai_server
    adapter = ProtocolModelAPI(api, api.model, {'logprobs', 'top_k', 'extra_body'})
    with pytest.raises(UnsupportedCapabilityError, match='top_k conflicts'):
        adapter.generate([ChatMessageUser(content='text')], [], 'auto',
                         GenerateConfig(top_k=7, extra_body={'top_k': 3}))
    assert not requests
    with pytest.raises(BackendContractError, match='without requested logprobs'):
        adapter.generate([ChatMessageUser(content='text')], [], 'auto', GenerateConfig(logprobs=True))
    assert len(requests) == 1


@pytest.mark.parametrize('top_logprobs, expected_request, expected_top', [
    (None, 0, []), (0, 0, []), (1, 2, ['5']), (2, 2, ['5', '6']),
])
def test_sampler_returns_the_sampled_token_and_requested_top_logprobs(top_logprobs, expected_request, expected_top):
    positions = [[(4, -2.0), (6, -1.0), (5, -0.1)]]
    choice, requested = _generate_sampler_logprobs(positions, top_logprobs)

    assert requested == expected_request
    logprob, = choice.logprobs.content
    assert (logprob.token, logprob.logprob) == ('4', -2.0)
    assert [candidate.token for candidate in logprob.top_logprobs] == expected_top


@pytest.mark.parametrize('positions, error, message', [
    (None, BackendContractError, 'without requested logprobs'),
    ([], UnsupportedCapabilityError, 'aligned logprobs'),
    ([[]], BackendContractError, 'empty logprob position'),
    ([[(5, -0.1)]], BackendContractError, 'Sampled token 4 is missing'),
])
def test_sampler_rejects_missing_or_misaligned_logprobs(positions, error, message):
    with pytest.raises(error, match=message):
        _generate_sampler_logprobs(positions, None)


def _generate_sampler_logprobs(positions, top_logprobs):
    class Sampler:
        requested = None

        def sample(self, inputs, sampling_params):
            self.requested = sampling_params.logprobs
            return [SampleResponse(sequences=[SampledSequence(
                stop_reason='stop', tokens=[4], decoded='4', logprobs=positions)])]

    class Template:
        def decode(self, tokens):
            return str(tokens[0])

    sampler = Sampler()
    options = {'logprobs': True}
    if top_logprobs is not None:
        options['top_logprobs'] = top_logprobs
    adapter = SamplerModelAPI(sampler, 'test-model', Template(), set(options), batch_size=1, batch_wait_ms=0,
                              sampler_kwargs={})
    try:
        result = adapter.generate([ChatMessageUser(content='test')], [], 'auto', GenerateConfig(**options))
        return result.choices[0], sampler.requested
    finally:
        adapter.batcher.close()


def _evaluate(tmp_path, content, *, ignore_errors=False, **backend):
    dataset = tmp_path / 'data.jsonl'
    dataset.write_text(json.dumps({'messages': [{'role': 'user', 'content': content}], 'answer': 'ok'}) + '\n',
                       encoding='utf-8')
    evaluator = Evaluator(datasets=['general_vqa'], task_config={
        'dataset_args': {'general_vqa': {'local_path': str(dataset), 'metric_list': ['Rouge']}},
        'dataset_hub': 'Local',
        'work_dir': str(tmp_path / f'run-{ignore_errors}'),
        'no_timestamp': True,
        'ignore_errors': ignore_errors,
    }, **backend)
    return evaluator.run()['general_vqa']
