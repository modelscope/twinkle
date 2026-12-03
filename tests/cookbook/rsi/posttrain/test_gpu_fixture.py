import importlib.util
import json
import numpy as np
import sys
from pathlib import Path
from types import SimpleNamespace


def test_audit_handles_numpy_labels_and_template_input_mutation(tmp_path, monkeypatch):
    source = Path(__file__).with_name('gpu_fixture.py')
    spec = importlib.util.spec_from_file_location('posttrain_audit_fixture', source)
    fixture = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fixture)

    class Template:

        def __init__(self, *args, **kwargs):
            pass

        def batch_encode(self, rows, **kwargs):
            for row in rows:
                row['messages'][0]['content'] = [{'type': 'text', 'text': row['messages'][0]['content']}]
            return [{'labels': np.array([-100, 1, 2])} for _ in rows]

    monkeypatch.setitem(sys.modules, 'twinkle.template', SimpleNamespace(Qwen3_5Template=Template))
    train = tmp_path / 'train.jsonl'
    dev = tmp_path / 'dev.jsonl'
    train.write_text('\n'.join(json.dumps({'messages': [{'role': 'user', 'content': q}]}) for q in ['a', 'b']))
    dev.write_text('\n'.join(json.dumps({'question': q, 'answer': '5'}) for q in ['c', 'd']))
    (tmp_path / 'predictions.json').write_text(json.dumps({'answers': ['5', '6']}))
    fixture.audit({'parent': str(tmp_path), 'work': str(tmp_path), 'train': str(train), 'dev': str(dev)})
    assert json.loads((tmp_path / 'audit_result.json').read_text()) == {
        'passed': True,
        'encoded_rows': 2,
        'supervised_tokens': 4
    }
    assert json.loads((tmp_path / 'splits.json').read_text())['train_dev_overlap'] == 0
    cases = json.loads((tmp_path / 'cases.json').read_text())['datasets']['arithmetic_fixture']
    assert cases['n_persistent_correct'] == 1 and cases['n_persistent_errors'] == 1
