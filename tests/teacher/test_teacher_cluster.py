# Copyright (c) ModelScope Contributors. All rights reserved.
from types import SimpleNamespace

import pytest
import torch

from twinkle.loss.gkd import GKDLoss
from twinkle.processor.trajectory import PrivilegedView, encode_privileged_feature, response_positions
from twinkle.teacher import ModelTeacherScorer, SamplerTeacherScorer, TeacherCluster, TeacherScores
from twinkle.teacher.alignment import sampler_scores


def _row(token=7):
    """One encoded row in the SHIFTED frame ``Template.encode`` stores: labels[p] is the token
    at input position p + 1, so the response at input [2, 3] is trained at slots [1, 2]."""
    response_ids = [token - 1, token]
    return {
        'input_ids': [1, 2, response_ids[0], response_ids[1], 5],
        'labels': [-100, response_ids[0], response_ids[1], -100, -100],
        'completion_mask': [0, 1, 1, 0, 0],
        'response_token_ids': response_ids,
        'teacher_prompt': 'privileged',
        'teacher_images': ['image'],
    }


def _engine_lane(logits, input_ids, width):
    """vLLM/SGLang lane over the same causal logits: entry i scores input_ids[i] from logits[i-1]."""
    logp = torch.log_softmax(logits, dim=-1)
    prompt_logps = [None] + [float(logp[i - 1, input_ids[i]]) for i in range(1, len(input_ids))]
    values, indices = logp.topk(width, dim=-1)
    prompt_topk = [None] + [{int(t): float(v) for t, v in zip(indices[i - 1], values[i - 1], strict=True)}
                            for i in range(1, len(input_ids))]
    return prompt_logps, prompt_topk


def test_teacher_scores_omits_none_channels_for_ray_stash():
    scores = TeacherScores(topk_indices=[torch.tensor([1])], topk_logprobs=[torch.tensor([-0.2])])
    assert 'logits' not in scores and 'logps' not in scores
    assert scores.get('field_frames') is None
    assert TeacherScores(logps=[[-0.2]]).get('field_frames') == {'logps': 'response'}


@pytest.mark.parametrize('privileged', [False, True])
def test_sampler_and_model_gkd_scores_match_causal_label_frame(privileged):
    """Both backends read the distribution that predicts each frame slot's label.

    The engine lane is derived from the SAME causal logits the model teacher returns, so the
    assertion fails if the sampler indexes the slot itself (p) instead of the token it predicts
    (p + 1) -- a payload hand-written at p cannot tell the two conventions apart.
    """
    torch.manual_seed(0)
    student = _row()
    teacher = student if not privileged else {
        'input_ids': [8, 9, 10, 11, 6, 7],
        # Same shift as the student row: in-order [-100, -100, -100, -100, 6, 7].
        'labels': [-100, -100, -100, 6, 7, -100],
        'completion_mask': [0, 0, 0, 1, 1, 0],
        'response_token_ids': [6, 7],
    }
    positions = response_positions(teacher)
    logits = torch.randn(len(teacher['input_ids']), 12)
    prompt_logps, prompt_topk = _engine_lane(logits, teacher['input_ids'], 2)
    response = SimpleNamespace(prompt_logprobs=prompt_logps, topk_prompt_logprobs=prompt_topk)
    sampler = SamplerTeacherScorer(SimpleNamespace(sample=lambda **kwargs: [response]), vocab_size=12)
    model = _ModelStub({'logits': [logits[positions]], 'field_frames': {'logits': 'response'}})
    model_scorer = ModelTeacherScorer(model, micro_batch_size=1, vocab_size=12)
    sampler_scores = sampler.score_gkd([teacher], [student], topk=2)
    model_scores = model_scorer.score_gkd([teacher], [student], topk=2)
    torch.testing.assert_close(sampler_scores.topk_indices[0], model_scores.topk_indices[0])
    torch.testing.assert_close(sampler_scores.topk_logprobs[0], model_scores.topk_logprobs[0])
    assert model.calls[-1]['output_frame'] == 'response'
    # Reverse control: reading the engine lane at the slot itself (the pre-shift convention)
    # yields the distribution for the already-consumed token, which differs from the teacher's.
    stale = torch.log_softmax(logits, dim=-1).topk(2, dim=-1).indices[[p - 1 for p in positions]]
    assert not torch.equal(stale, model_scores.topk_indices[0])
    # The sampled-token lane reads the same predicted token: logp(input_ids[p + 1]), not p.
    assert sampler.score_logps([teacher], [student], temperature=1.0).logps[0] == [
        prompt_logps[p + 1] for p in positions]
    student_logits = torch.randn(1, 2, 12, requires_grad=True)
    labels = torch.tensor([[6, 7]])
    loss = GKDLoss(beta=0.5)
    sampler_loss = loss({'labels': labels}, {'logits': student_logits},
                        **sampler_scores.gkd_kwargs(topk=2, apply_sft_loss=False))['loss']
    model_loss = loss({'labels': labels}, {'logits': student_logits},
                      **model_scores.gkd_kwargs(topk=2, apply_sft_loss=False))['loss']
    torch.testing.assert_close(sampler_loss, model_loss)


@pytest.mark.parametrize('mode, expected_keys', [
    ('full', {'teacher_logits', 'topk', 'apply_sft_loss'}),
    ('topk', {'teacher_topk_indices', 'teacher_topk_logprobs', 'topk', 'apply_sft_loss'}),
])
def test_teacher_scores_gkd_kwargs_preserve_distribution_and_sft_gate(mode, expected_keys):
    scores = TeacherScores(logits=[[1.0]]) if mode == 'full' else TeacherScores(
        topk_indices=[[1]], topk_logprobs=[[-0.2]])
    kwargs = scores.gkd_kwargs(topk=None if mode == 'full' else 1, apply_sft_loss=True)
    assert set(kwargs) == expected_keys
    assert kwargs['apply_sft_loss'] is True
    assert kwargs['topk'] == (None if mode == 'full' else 1)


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
    changed = dict(teacher, labels=[-100, 6, 8, -100, -100], response_token_ids=[6, 8])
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
        # The shifted frame reads the entry that scores the label token: position + 1.
        for position in positions:
            prompt[position + 1] = -0.25
            topk[position + 1] = {row['labels'][position]: -0.25, 99: -2.0}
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
    assert '_stash_fields' not in model.calls[-1]
    assert '_keep_logits_on_device' not in model.calls[-1]


def test_model_teacher_full_vocab_ipc_opt_in_marks_logits_for_device_stash():
    row = _row()
    logits = [torch.randn(2, 10)]
    model = _ModelStub({'logits': logits, 'field_frames': {'logits': 'response'}})
    scorer = ModelTeacherScorer(model, micro_batch_size=1, vocab_size=10, logits_ipc=True)
    scorer.score_gkd([row], [row], topk=None)
    assert model.calls[-1]['_stash_fields'] == ('logits', )
    assert model.calls[-1]['_keep_logits_on_device'] is True

    topk_model = _ModelStub({'logits': [torch.randn(2, 10)], 'field_frames': {'logits': 'response'}})
    topk_scorer = ModelTeacherScorer(topk_model, micro_batch_size=1, vocab_size=10, logits_ipc=True)
    topk_scorer.score_gkd([row], [row], topk=2)
    assert '_stash_fields' not in topk_model.calls[-1]
    assert '_keep_logits_on_device' not in topk_model.calls[-1]


def test_model_teacher_releases_eval_cache_only_for_owned_ipc_teacher():
    row = _row()

    class _ReleaseModel(_ModelStub):

        def __init__(self):
            super().__init__({'logits': [torch.randn(2, 10)], 'field_frames': {'logits': 'response'}})
            self.releases = 0

        def release_eval_cache(self):
            self.releases += 1

    shared = _ReleaseModel()
    ModelTeacherScorer(shared, micro_batch_size=1, vocab_size=10, owns_model=False,
                       logits_ipc=True).score_gkd([row], [row], topk=None)
    assert shared.releases == 0

    owned = _ReleaseModel()
    ModelTeacherScorer(owned, micro_batch_size=1, vocab_size=10, logits_ipc=True).score_gkd([row], [row], topk=None)
    assert owned.releases == 1

    host = _ReleaseModel()
    ModelTeacherScorer(host, micro_batch_size=1, vocab_size=10).score_gkd([row], [row], topk=None)
    assert host.releases == 0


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


def test_cluster_skips_privileged_view_when_no_row_has_privileged_context():
    class _Privileged:
        calls = 0

        def __call__(self, rows):
            self.calls += 1
            return rows

    class _LogitsScorer:
        def score_gkd(self, inputs, student_features, *, topk):
            return TeacherScores(logits=[[1.0] for _ in inputs])

    privileged = _Privileged()
    cluster = TeacherCluster([_LogitsScorer()], privileged=privileged)
    plain = _row()
    plain.pop('teacher_prompt')
    plain.pop('teacher_images')
    cluster._score([plain], topk=None, logps_only=False)
    assert privileged.calls == 0
    cluster._score([_row()], topk=None, logps_only=False)
    assert privileged.calls == 1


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
