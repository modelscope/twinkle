import copy
import pytest
from pathlib import Path

from cookbook.rsi.posttrain.review import validate_review
from twinkle.harness.engine import atomic_json, file_sha


@pytest.fixture
def review(tmp_path):

    def write(name, value):
        path = tmp_path / name
        atomic_json(path, value)
        return {'path': str(path), 'sha256': file_sha(path)}

    source = write('input.json', {'rows': 4})
    manifest = write('encoded.json', {'train': {'n_encoded': 4, 'supervised_tokens': 20}})
    cases = write(
        'cases.json', {
            'model': 'selected',
            'datasets': {
                'task': {
                    'n_regressions': 1,
                    'n_improvements': 2,
                    'n_persistent_errors': 0,
                    'n_persistent_correct': 1,
                    'n_matched': 4,
                    'PARENT': .5,
                    'SFT': .75
                }
            }
        })
    tokens = write(
        'tokens.json', {
            'method': 'encoded_labels_mask',
            'encoding_manifest': manifest,
            'sources': [{
                'encoded_rows': 4,
                'supervised_tokens': 20
            }]
        })
    splits = write('splits.json', {
        'passed': True,
        'scanned_inputs': [source],
        'train_dev_overlap': 0,
        'train_test_overlap': 0,
        'dev_test_overlap': 0
    })
    path = tmp_path / 'review.json'
    value = {
        'researcher_checkpoint': 'selected',
        'findings': ['One regression and two recoveries.'],
        'proposed_changes': ['Researcher-chosen change.'],
        'inputs': [source],
        'case_audit': cases,
        'supervision_audit': tokens,
        'split_audit': splits
    }
    atomic_json(path, value)
    artifacts = {x['path']: x['sha256'] for x in (cases, tokens, splits)}
    return path, value, artifacts, write


def test_review_checks_executed_cases_and_true_supervision(review):
    path, value, artifacts, _ = review
    assert validate_review(path, 'selected', artifacts)['sha256'] == file_sha(path)
    with pytest.raises(ValueError, match='CPU'):
        validate_review(path, 'selected', {})
    with pytest.raises(ValueError, match='selected'):
        validate_review(path, 'base', artifacts)


@pytest.mark.parametrize('bad', ['case_count', 'case_accuracy', 'char_estimate', 'token_total', 'split_overlap'])
def test_review_rejects_unmeasured_or_inconsistent_evidence(review, bad):
    path, value, artifacts, write = review
    import json
    key = 'case_audit' if bad.startswith('case') else 'split_audit' if bad == 'split_overlap' else 'supervision_audit'
    ref = value[key]
    data = json.loads(Path(ref['path']).read_text())
    if bad == 'case_count': data['datasets']['task']['n_matched'] = 99
    if bad == 'case_accuracy': data['datasets']['task']['SFT'] = .99
    if bad == 'char_estimate': data['method'] = 'chars_divided_by_four'
    if bad == 'token_total': data['sources'][0]['supervised_tokens'] = 10
    if bad == 'split_overlap': data['train_test_overlap'] = 1
    value[key] = write(Path(ref['path']).name, data)
    artifacts[ref['path']] = value[key]['sha256']
    atomic_json(path, value)
    with pytest.raises(ValueError):
        validate_review(path, 'selected', artifacts)
