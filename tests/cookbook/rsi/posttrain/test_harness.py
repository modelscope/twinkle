"""Fault injection and real subprocess recovery for the Twinkle experiment harness."""
import copy
import json
import pytest
import sys
import time
from pathlib import Path

from twinkle.harness.engine import Harness, PlanError, atomic_json, file_sha, validate_plan
from twinkle.harness.local import LocalBackend
from twinkle.harness.report import comparison


def make_step(root, ident='prepare', **extra):
    script = root / (ident + '.py')
    output = root / (ident + '.json')
    script.write_text('import json,sys\nopen(sys.argv[1], "w").write(json.dumps({"passed":True}))\n')
    return {
        'id': ident,
        'kind': 'prepare',
        'cwd': str(root),
        'gpus': 0,
        'argv': [sys.executable, str(script), str(output)],
        'result_path': str(output),
        'inputs': [{
            'path': str(script),
            'sha256': file_sha(script)
        }],
        'artifacts': [{
            'path': str(output),
            'json': [{
                'field': '/passed',
                'op': 'eq',
                'value': True
            }]
        }],
        **extra
    }


def make_plan(root, steps=None):
    return {
        'schema_version': 1,
        'id': 'experiment-v1',
        'run_root': str(root),
        'capacity': {
            'gpus': 40,
            'cpu_slots': 2
        },
        'steps': steps or [make_step(root)]
    }


class MemoryBackend:
    """Idempotent fake process registry, surviving controller object recreation."""

    def __init__(self):
        self.tokens, self.jobs, self.launches = {}, {}, 0
        self.external = {'gpus': 0, 'cpu_slots': 0}
        self.crash_after_submit = False

    def find(self, token):
        return self.tokens.get(token)

    def submit(self, step, token):
        if token in self.tokens:
            return self.tokens[token]
        self.launches += 1
        ident = str(self.launches)
        self.tokens[token] = ident
        self.jobs[ident] = {'step': step, 'receipt': {'status': 'running'}}
        if self.crash_after_submit:
            raise RuntimeError('Lost response AFTER actual job launch')
        return ident

    def status(self, ident):
        return self.jobs[ident]['receipt']

    def validate_binding(self, step, ident):
        if step['result_path'] != self.jobs[ident]['step']['result_path']:
            raise ValueError('Different result_path')

    def active_resources(self):
        result = dict(self.external)
        for j in self.jobs.values():
            if j['receipt']['status'] == 'running':
                result['gpus'] += j['step'].get('gpus', 0)
                result['cpu_slots'] += int(not j['step'].get('gpus', 0))
        return result

    def complete(self, ident, value=None):
        job = self.jobs[ident]
        atomic_json(job['step']['result_path'], value or {'passed': True})
        job['receipt'] = {'status': 'succeeded', 'exit_code': 0}


def tick(harness):
    with harness.lease():
        return harness.tick()


def test_restart_and_429_repeated_submissions_launch_once(tmp_path):
    plan = make_plan(tmp_path)
    backend = MemoryBackend()
    runner = Harness(str(tmp_path / 'harness'), plan, backend)
    tick(runner)
    for _ in range(429):
        fresh = Harness(str(tmp_path / 'harness'), copy.deepcopy(plan), backend)
        with fresh.lease():
            assert fresh.tick()['steps']['prepare']['job_id'] == '1'
    assert backend.launches == 1
    backend.complete('1')
    assert tick(fresh)['status'] == 'completed'


def test_launch_response_lost_recovers_actual_job_without_duplicate(tmp_path):
    backend = MemoryBackend()
    backend.crash_after_submit = True
    runner = Harness(str(tmp_path / 'harness'), make_plan(tmp_path), backend)
    assert tick(runner)['steps']['prepare']['job_id'] == '1'
    assert tick(runner)['status'] == 'running'
    assert backend.launches == 1


def test_crash_between_launch_and_snapshot_recovers_token(tmp_path):
    backend = MemoryBackend()
    plan = make_plan(tmp_path)
    runner = Harness(str(tmp_path / 'harness'), plan, backend)
    state = tick(runner)
    del state['steps']['prepare']['job_id']
    state['steps']['prepare']['status'] = 'dispatching'
    atomic_json(runner.state_path, state)
    assert tick(Harness(str(tmp_path / 'harness'), plan, backend))['steps']['prepare']['job_id'] == '1'
    assert backend.launches == 1


def test_success_exit_without_artifact_blocks_dependents(tmp_path):
    first = make_step(tmp_path)
    second = make_step(tmp_path, 'next', depends_on=['prepare'])
    backend = MemoryBackend()
    runner = Harness(str(tmp_path / 'harness'), make_plan(tmp_path, [first, second]), backend)
    tick(runner)
    backend.jobs['1']['receipt'] = {'status': 'succeeded', 'exit_code': 0}
    result = tick(runner)
    assert result['status'] == 'needs_repair'
    assert result['steps']['next']['status'] == 'pending'
    assert 'missing/empty' in result['steps']['prepare']['error']
    assert backend.launches == 1


@pytest.mark.parametrize('receipt', [{
    'status': 'failed',
    'exit_code': 1
}, {
    'status': 'lost'
}, {
    'status': 'succeeded',
    'exit_code': 65
}, {
    'status': 'succeeded'
}])
def test_failed_or_incomplete_receipt_never_counts_success(tmp_path, receipt):
    backend = MemoryBackend()
    runner = Harness(str(tmp_path / 'harness'), make_plan(tmp_path), backend)
    tick(runner)
    backend.jobs['1']['receipt'] = receipt
    assert tick(runner)['status'] == 'needs_repair'
    assert backend.launches == 1


def test_immutable_plan_input_and_completed_artifact_tamper(tmp_path):
    plan = make_plan(tmp_path)
    backend = MemoryBackend()
    runner = Harness(str(tmp_path / 'harness'), plan, backend)
    tick(runner)
    backend.complete('1')
    assert tick(runner)['status'] == 'completed'
    atomic_json(plan['steps'][0]['result_path'], {'passed': True, 'modified': True})
    result = tick(runner)
    assert result['status'] == 'needs_repair'
    assert 'evidence changed' in result['steps']['prepare']['error']
    revised = copy.deepcopy(plan)
    revised['id'] = 'v2'
    with pytest.raises(PlanError, match='immutable'):
        tick(Harness(str(tmp_path / 'harness'), revised, backend))


def test_source_changed_before_submission_blocks_gpu_launch(tmp_path):
    plan = make_plan(tmp_path)
    Path(plan['steps'][0]['inputs'][0]['path']).write_text('changed')
    backend = MemoryBackend()
    result = tick(Harness(str(tmp_path / 'harness'), plan, backend))
    assert result['status'] == 'needs_repair'
    assert backend.launches == 0


def test_external_gpu_ownership_and_cpu_prefetch_capacity(tmp_path):
    gpu = make_step(tmp_path, 'gpu', kind='eval', gpus=40, evaluation_role='independent_dev')
    cpu = make_step(tmp_path, 'cpu')
    backend = MemoryBackend()
    backend.external['gpus'] = 40
    runner = Harness(str(tmp_path / 'harness'), make_plan(tmp_path, [gpu, cpu]), backend)
    result = tick(runner)
    assert result['steps']['gpu']['status'] == 'pending'
    assert result['steps']['cpu']['status'] == 'running'
    backend.external['gpus'] = 0
    result = tick(runner)
    assert result['steps']['gpu']['status'] == 'running'
    assert backend.launches == 2


@pytest.mark.parametrize('uncertain', [True, False])
def test_unknown_resources_or_backend_error_returns_repair_receipt(tmp_path, uncertain):
    backend = MemoryBackend()

    def resources():
        if uncertain:
            return {'uncertain': True}
        raise OSError('NAS receipts unavailable')

    backend.active_resources = resources
    runner = Harness(str(tmp_path / 'harness'), make_plan(tmp_path), backend)
    state = tick(runner)
    assert state['status'] == 'needs_repair'
    assert backend.launches == 0
    assert state['steps']['prepare']['error']


def test_measured_progress_ignores_rewrites_heartbeat_and_gpu_utilization(tmp_path):
    progress = tmp_path / 'progress.json'
    step = make_step(tmp_path, progress={'path': str(progress), 'field': '/optimizer_step', 'stale_seconds': 10})
    entry = {'submitted_at': 100}
    atomic_json(progress, {'optimizer_step': 0, 'gpu_utilization': 100, 'heartbeat': 100})
    Harness.progress(step, entry, 100)
    for t in range(101, 120):
        atomic_json(progress, {'optimizer_step': 0, 'gpu_utilization': 100, 'heartbeat': t})
        Harness.progress(step, entry, t)
    assert entry['last_measured_progress_at'] == 100
    assert entry['stalled'] is True
    atomic_json(progress, {'optimizer_step': 1})
    Harness.progress(step, entry, 120)
    assert entry['stalled'] is False
    atomic_json(progress, {'optimizer_step': 0})
    Harness.progress(step, entry, 121)
    assert 'regressed' in entry['progress_error']


def test_existing_coordinator_lock_prevents_duplicate_executor(tmp_path):
    plan = make_plan(tmp_path)
    a = Harness(str(tmp_path / 'a'), plan, MemoryBackend())
    b = Harness(str(tmp_path / 'b'), plan, MemoryBackend())
    with a.lease():
        with pytest.raises(RuntimeError, match='Existing coordinator'):
            with b.lease():
                pytest.fail('Duplicate lock owner')
    assert not (tmp_path / 'b').exists()


def test_inspect_adopts_existing_job_read_only_without_lock_or_launch(tmp_path):
    step = make_step(tmp_path)
    backend = MemoryBackend()
    ident = backend.submit(step, 'original')
    backend.complete(ident)
    step.pop('argv')
    step['reuse_job_id'] = ident
    runner = Harness(str(tmp_path / 'observer'), make_plan(tmp_path, [step]), backend)
    result = runner.inspect()
    assert result['steps']['prepare']['status'] == 'succeeded'
    assert backend.launches == 1
    assert not (tmp_path / 'observer').exists()
    assert not (tmp_path / '.coordinator.lock').exists()


def test_selection_rejection_stops_final_test(tmp_path):
    dev = make_step(tmp_path, 'dev', kind='eval', evaluation_role='independent_dev')
    select = make_step(tmp_path, 'select', kind='select', depends_on=['dev'])
    select['decision'] = {'path': select['result_path'], 'field': '/selected', 'op': 'nonempty'}
    test = make_step(tmp_path, 'test', kind='eval', evaluation_role='final_test', depends_on=['select'])
    backend = MemoryBackend()
    runner = Harness(str(tmp_path / 'harness'), make_plan(tmp_path, [dev, select, test]), backend)
    tick(runner)
    backend.complete('1')
    tick(runner)
    backend.complete('2', {'passed': True, 'selected': None})
    result = tick(runner)
    assert result['steps']['select']['status'] == 'blocked'
    assert result['steps']['test']['status'] == 'pending'
    assert backend.launches == 2


def test_graph_rejects_cycles_and_final_test_without_selection(tmp_path):
    a = make_step(tmp_path, 'a', depends_on=['b'])
    b = make_step(tmp_path, 'b', depends_on=['a'])
    with pytest.raises(PlanError, match='cycle'):
        validate_plan(make_plan(tmp_path, [a, b]))
    a = make_step(tmp_path, 'test', kind='eval', evaluation_role='final_test')
    with pytest.raises(PlanError, match='selection ancestor'):
        validate_plan(make_plan(tmp_path, [a]))


def test_plan_id_cannot_escape_its_ledger_directory(tmp_path):
    plan = make_plan(tmp_path)
    plan['id'] = '..'
    with pytest.raises(PlanError):
        validate_plan(plan)


def test_real_local_worker_survives_controller_restart_and_runs_dependency(tmp_path):
    first = make_step(tmp_path, 'first')
    second = make_step(tmp_path, 'second', depends_on=['first'])
    plan = make_plan(tmp_path, [first, second])
    runner = Harness(str(tmp_path / 'harness'), plan, LocalBackend(tmp_path))
    tick(runner)
    # Recreate everything except the persisted ledger and detached OS workers.
    runner = Harness(str(tmp_path / 'harness'), plan, LocalBackend(tmp_path))
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        state = tick(runner)
        if state['status'] != 'running':
            break
        time.sleep(.05)
    assert state['status'] == 'completed', state
    assert len(list((tmp_path / 'harness_jobs').glob('*/job.json'))) == 2


def scores(model='base'):
    return {
        'model': model,
        'evaluation_role': 'independent_dev',
        'dev_manifest_sha256': 'manifest',
        'protocol_sha256': 'protocol',
        'scores': {
            'sentiment': {
                'metric': 'accuracy',
                'n': 250,
                'value': .6
            }
        }
    }


def test_paired_comparison_checks_protocol_sample_count_and_role():
    base, candidate = scores(), scores('sft')
    candidate['scores']['sentiment']['value'] = .8
    assert '+0.200000' in comparison(base, candidate)
    candidate['scores']['sentiment']['n'] = 249
    with pytest.raises(PlanError, match='sample count'):
        comparison(base, candidate)
    candidate['protocol_sha256'] = 'different'
    with pytest.raises(PlanError, match='identity'):
        comparison(base, candidate)
