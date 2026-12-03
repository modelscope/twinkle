import pytest
import sys
import time

from cookbook.rsi.posttrain.backend import AllocationBackend
from twinkle.harness.engine import Harness, file_sha


def test_cpu_dispatch_is_durable_and_failure_returns_to_researcher(tmp_path):
    closed = []
    backend = AllocationBackend(tmp_path, 2, lambda: closed.append(True))
    result = tmp_path / 'result.json'
    script = tmp_path / 'audit.py'
    script.write_text("from pathlib import Path;Path('result.json').write_text('{\"passed\":true}')")
    step = {
        'id': 'audit',
        'kind': 'analysis',
        'gpus': 0,
        'cwd': str(tmp_path),
        'argv': [sys.executable, str(script)],
        'inputs': [{
            'path': str(script),
            'sha256': file_sha(script)
        }],
        'result_path': str(result),
        'artifacts': [{
            'path': str(result)
        }]
    }
    plan = {
        'schema_version': 1,
        'id': 'cpu',
        'run_root': str(tmp_path),
        'capacity': {
            'gpus': 2,
            'cpu_slots': 1
        },
        'steps': [step]
    }
    runner = Harness(tmp_path / 'harness', plan, backend)
    with runner.lease():
        state = runner.tick()
        for _ in range(100):
            if state['status'] == 'completed': break
            time.sleep(.05)
            state = runner.tick()
    assert state['status'] == 'completed' and not closed
    ident = state['steps']['audit']['job_id']
    assert backend.find(state['steps']['audit']['token']) == ident
    assert backend.submit(step, state['steps']['audit']['token']) == ident
    assert backend.status(ident)['exit_code'] == 0


def test_partial_gpu_request_is_rejected_before_launch(tmp_path):
    backend = AllocationBackend(tmp_path, 4, lambda: None)
    with pytest.raises(ValueError, match='capacity'):
        backend.submit({'gpus': 2}, 'new')
