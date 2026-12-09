# Copyright (c) ModelScope Contributors. All rights reserved.
from types import SimpleNamespace

import pytest
import torch

from twinkle.processor.trajectory import PrivilegedView, encode_privileged_feature
from twinkle.teacher import ModelTeacherScorer, SamplerTeacherScorer, TeacherCluster, TeacherScores
from twinkle.teacher.alignment import sampler_scores


def _row(token=7):
    response_ids = [token - 1, token]
    return {
        'input_ids': [1, 2, 3, 4, 5],
        'labels': [-100, -100, response_ids[0], response_ids[1], -100],
        'completion_mask': [0, 0, 1, 1, 0],
        'response_token_ids': response_ids,
        'teacher_prompt': 'privileged',
        'teacher_images': ['image'],
    }


def test_teacher_scores_omits_none_channels_for_ray_stash():
    scores = TeacherScores(topk_indices=[torch.tensor([1])], topk_logprobs=[torch.tensor([-0.2])])
    assert 'logits' not in scores and 'logps' not in scores
    assert scores.get('field_frames') is None
    assert TeacherScores(logps=[[-0.2]]).get('field_frames') == {'logps': 'response'}


def test_sampler_alignment_ignores_sglang_none_outside_response():
    teacher = _row()
    response = SimpleNamespace(
        prompt_logprobs=[None, -0.1, -0.2, -0.3, -0.4],
        topk_prompt_logprobs=[None, None, {6: -0.2, 8: -1.2}, {7: -0.3, 9: -1.3}, None],
    )
    logps, ids, values = sampler_scores([response], [teacher], [teacher], topk=0)
    assert logps == [[-0.2, -0.3]]
    assert ids == [] and values == []
    _, ids, values = sampler_scores([response], [teacher], [teacher], topk=2)
    assert ids[0].tolist() == [[6, 8], [7, 9]]
    torch.testing.assert_close(values[0], torch.tensor([[-0.2, -1.2], [-0.3, -1.3]]))


def test_sampler_alignment_refuses_missing_response_logp_and_changed_response_ids():
    teacher = _row()
    response = SimpleNamespace(prompt_logprobs=[None, -0.1, None, -0.3, -0.4], topk_prompt_logprobs=None)
    with pytest.raises(ValueError, match='missing sampled-token logp'):
        sampler_scores([response], [teacher], [teacher], topk=0)
    changed = dict(teacher, labels=[-100, -100, 6, 8, -100], response_token_ids=[6, 8])
    with pytest.raises(ValueError, match='response token ids differ'):
        sampler_scores([response], [teacher], [changed], topk=0)


class _RecordingSampler:

    def __init__(self):
        self.calls = []

    def sample(self, **kwargs):
        self.calls.append(kwargs)
        row = kwargs['inputs'][0]
        positions = [i for i, value in enumerate(row['labels']) if value != -100]
        prompt = [None] * len(row['input_ids'])
        topk = [None] * len(row['input_ids'])
        for position in positions:
            prompt[position] = -0.25
            topk[position] = {row['labels'][position]: -0.25, 99: -2.0}
        return [SimpleNamespace(prompt_logprobs=prompt, topk_prompt_logprobs=topk)]


def test_sampler_teacher_uses_zero_tokens_raw_temperature_and_no_empty_logps_channel():
    sampler = _RecordingSampler()
    scorer = SamplerTeacherScorer(sampler, vocab_size=100)
    row = _row()
    scores = scorer.score_gkd([row], [row], topk=2)
    params = sampler.calls[-1]['sampling_params']
    assert params.max_tokens == 0 and params.prompt_logprobs == 2 and params.temperature == 1.0
    assert sampler.calls[-1]['token_only'] is True
    assert 'logps' not in scores
    assert scores.topk_indices[0].tolist() == [[6, 99], [7, 99]]
    with pytest.raises(ValueError, match="teacher_backend='model'"):
        scorer.score_gkd([row], [row], topk=None)
    with pytest.raises(ValueError, match='exceeds the student vocab size'):
        scorer.score_gkd([row], [row], topk=101)


def test_sampler_grpo_logps_refuse_non_unit_temperature_before_sampling():
    sampler = _RecordingSampler()
    scorer = SamplerTeacherScorer(sampler)
    row = _row()
    with pytest.raises(ValueError, match='non-unit temperature'):
        scorer.score_logps([row], [row], temperature=2.0)
    assert sampler.calls == []
    scores = scorer.score_logps([row], [row], temperature=1.0)
    assert scores.logps == [[-0.25, -0.25]]
    assert sampler.calls[-1]['sampling_params'].prompt_logprobs == 0


class _ModelStub:

    def __init__(self, outputs):
        self.outputs = outputs
        self.calls = []

    def forward_only(self, **kwargs):
        self.calls.append(kwargs)
        return self.outputs


def test_model_teacher_requests_response_frame_and_preserves_full_vocab_width():
    row = _row()
    logits = [torch.randn(2, 10), torch.randn(2, 11)]
    model = _ModelStub({'logits': logits, 'field_frames': {'logits': 'response'}})
    scorer = ModelTeacherScorer(model, micro_batch_size=1, vocab_size=10)
    scores = scorer.score_gkd([row, row], [row, row], topk=None)
    assert len(scores.logits) == len(logits)
    for actual, expected in zip(scores.logits, logits, strict=True):
        torch.testing.assert_close(actual, expected)
    assert model.calls[-1]['output_frame'] == 'response'
    assert model.calls[-1]['return_logits'] is True


class _RecordingScorer:

    def __init__(self, index):
        self.index = index
        self.calls = []

    def score_logps(self, inputs, student_features, *, temperature):
        self.calls.append((inputs, student_features, temperature))
        return TeacherScores(logps=[[float(self.index * 10 + row['response_token_ids'][0])] for row in inputs])


def _cluster():
    scorers = [_RecordingScorer(0), _RecordingScorer(1), _RecordingScorer(2)]
    cluster = TeacherCluster(scorers, tags=[['a'], ['b'], ['c']], tag_key='teacher_tag')
    return cluster, scorers


def test_multi_teacher_routes_per_sample_and_restores_original_order():
    cluster, scorers = _cluster()
    rows = [dict(_row(token=token), teacher_tag=tag) for token, tag in [(1, 'c'), (2, 'a'), (3, 'b'), (4, 'a')]]
    result = cluster._score(rows, topk=None, logps_only=True)
    assert result.logps == [[20.0], [1.0], [12.0], [3.0]]
    assert [len(scorer.calls) for scorer in scorers] == [1, 1, 1]
    assert [[row['response_token_ids'][0] for row in call[0]] for call in scorers[0].calls] == [[1, 3]]
    assert result.metrics['teacher_0/scored_samples'] == 2.0
    assert result.metrics['teacher_1/scored_samples'] == 1.0
    assert result.metrics['teacher_2/token_frac'] == 0.25


@pytest.mark.parametrize('tag, message', [(None, 'no teacher route column'), ('unknown', 'unknown teacher tag')])
def test_multi_teacher_refuses_missing_or_unknown_route(tag, message):
    cluster, scorers = _cluster()
    rows = [dict(_row(), teacher_tag=tag), dict(_row(), teacher_tag='a')]
    with pytest.raises(ValueError, match=message):
        cluster._score(rows, topk=None, logps_only=True)
    assert all(not scorer.calls for scorer in scorers)


def test_empty_teacher_subbatch_is_never_called_and_empty_cluster_batch_is_inert():
    cluster, scorers = _cluster()
    result = cluster._score([dict(_row(), teacher_tag='b')], topk=None, logps_only=True)
    assert result.logps == [[16.0]]
    assert not scorers[0].calls and not scorers[2].calls
    empty = cluster._score([], topk=None, logps_only=True)
    assert empty.logps == [] and empty.metrics == {}


class _TemplateStub:

    def set_mode(self, mode):
        assert mode == 'train'

    def encode(self, row):
        assistant = row['messages'][-1]['content']
        if isinstance(assistant, dict):
            response = list(assistant['token_ids'])
        else:
            response = [int(value) for value in assistant]
        prompt_ids = list(range(10, 10 + len(row['messages'][0]['content'])))
        input_ids = prompt_ids + response
        return {
            'input_ids': input_ids,
            'labels': [-100] * len(prompt_ids) + response,
            'completion_mask': [0] * len(prompt_ids) + [1] * len(response),
            'images': row.get('images'),
        }


class _DriftingTemplateStub(_TemplateStub):

    def encode(self, row):
        feature = super().encode(row)
        feature['input_ids'] = feature['input_ids'][:-1]
        feature['labels'] = feature['labels'][:-1]
        feature['completion_mask'] = feature['completion_mask'][:-1]
        return feature


def test_privileged_view_pins_response_ids_and_forwards_teacher_images():
    row = _row()
    row['messages'] = [{'role': 'user', 'content': 'short'}, {'role': 'assistant', 'content': 'ignored'}]
    feature = PrivilegedView(template=_TemplateStub())([row])[0]
    assert feature['labels'][-2:] == [6, 7]
    assert feature['images'] == ['image']
    assert len(feature['input_ids']) == len(row['teacher_prompt']) + 2
    with pytest.raises(RuntimeError, match='changed the response-token count'):
        encode_privileged_feature(_DriftingTemplateStub(), row['messages'][:1], 'x', [6, 7], row)
