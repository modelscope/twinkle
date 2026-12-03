# Copyright (c) ModelScope Contributors. All rights reserved.
"""Small durable DAG scheduler. Backends own processes; this module owns evidence.

No model, Ray, torch, or accelerator is imported by the scheduler. A successful
process and verified artifacts are both required to complete an experiment step.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import re
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Protocol


class PlanError(ValueError):
    pass


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False,
                   allow_nan=False).encode()).hexdigest()


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.' + path.name, dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        directory = os.open(path.parent, os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def pointer(value, path):
    """RFC6901 JSON pointer; metric names may themselves contain dots/slashes."""
    if path == '':
        return value
    if not path.startswith('/'):
        raise PlanError('JSON fields must use /field/subfield pointers')
    for key in path[1:].split('/'):
        key = key.replace('~1', '/').replace('~0', '~')
        value = value[int(key)] if isinstance(value, list) else value[key]
    return value


def absolute(value):
    if not isinstance(value, str) or not Path(value).is_absolute():
        raise PlanError(f'An absolute path is required: {value!r}')
    return value


def validate_plan(plan):
    """Validate structure without importing a model or mutating the run."""
    if plan.get('schema_version') != 1 or not re.fullmatch(r'[\w][\w.-]*', plan.get('id', '')):
        raise PlanError('Plan requires schema_version=1 and a nonempty id')
    absolute(plan['run_root'])
    capacity = plan.get('capacity', {})
    for key in ('gpus', 'cpu_slots'):
        if type(capacity.get(key)) is not int or capacity[key] < (1 if key == 'cpu_slots' else 0):
            raise PlanError('Capacity requires integer gpus>=0 and cpu_slots>=1')
    steps = plan.get('steps')
    if not isinstance(steps, list) or not steps:
        raise PlanError('Plan needs steps')
    ids = [s.get('id', '') for s in steps]
    if len(set(ids)) != len(ids) or any(not re.fullmatch(r'[\w][\w.-]*', i) for i in ids):
        raise PlanError('Step ids must be unique and nonempty')
    by_id = {s['id']: s for s in steps}
    outputs = []
    for step in steps:
        deps = step.get('depends_on', [])
        if not isinstance(deps, list) or len(set(deps)) != len(deps) or not set(deps) <= by_id.keys():
            raise PlanError('Unknown or repeated dependency: ' + step['id'])
        if step.get('kind') not in ('prepare', 'analysis', 'baseline', 'sft', 'eval', 'select', 'report'):
            raise PlanError('Unsupported step kind: ' + str(step.get('kind')))
        if step.get('kind') in ('baseline', 'eval') and step.get('evaluation_role') not in ('independent_dev',
                                                                                            'final_test'):
            raise PlanError('Evaluation requires an explicit independent_dev/final_test role')
        gpus = step.get('gpus', 0)
        if type(gpus) is not int or not 0 <= gpus <= capacity['gpus']:
            raise PlanError('Step exceeds accelerator capacity: ' + step['id'])
        if step['kind'] == 'sft' and gpus == 0:
            raise PlanError('SFT requires accelerator resources')
        absolute(step['cwd'])
        absolute(step['result_path'])
        outputs.append(step['result_path'])
        if step.get('reuse_job_id'):
            if step.get('argv'):
                raise PlanError('A reused job has no launch command')
        elif (not isinstance(step.get('argv'), list) or not step['argv']
              or any(not isinstance(x, str) or not x for x in step['argv'])):
            raise PlanError('A new task needs a nonempty argv string list')
        if step.get('argv'):
            absolute(step['argv'][0])
        # Freeze every command's entry point/spec/module sources explicitly.
        if not step.get('reuse_job_id') and not step.get('inputs'):
            raise PlanError('Bind executable sources and input/spec SHA256 before submitting')
        for item in step.get('inputs', []):
            absolute(item['path'])
            if not re.fullmatch('[0-9a-f]{64}', item.get('sha256', '')):
                raise PlanError('Input requires SHA256')
        if not step.get('artifacts'):
            raise PlanError('Step needs artifact checks: ' + step['id'])
        if step['result_path'] not in {a['path'] for a in step['artifacts']}:
            raise PlanError('Artifact checks must include the declared result_path')
        for item in step['artifacts']:
            absolute(item['path'])
            if 'json' in item:
                for check in item['json']:
                    if check.get('op') not in ('eq', 'ge', 'gt', 'length', 'nonempty', 'finite'):
                        raise PlanError('Unknown artifact predicate')
                    if check.get('field', '') and not check['field'].startswith('/'):
                        raise PlanError('Use JSON pointers for artifact fields')
        if step.get('progress'):
            absolute(step['progress']['path'])
            if not step['progress'].get('field', '').startswith('/'):
                raise PlanError('Measured progress requires a JSON counter pointer')
            if step['progress'].get('stale_seconds', 600) <= 0:
                raise PlanError('stale_seconds must be positive')
        if step.get('timeout_seconds', 3600) <= 0:
            raise PlanError('timeout_seconds must be positive')
        if step['kind'] == 'select':
            decision = step.get('decision', {})
            if (decision.get('path') not in {a['path']
                                             for a in step['artifacts']}
                    or not decision.get('field', '').startswith('/') or decision.get('op') not in ('nonempty', 'eq')
                    or (decision['op'] == 'eq' and decision.get('value') is not True)):
                raise PlanError('Selection requires an explicit accepted/selected decision predicate')
    if len(outputs) != len(set(outputs)):
        raise PlanError('Each step must have its own result path')

    def ancestors(ident, visiting):
        if ident in visiting:
            raise PlanError('Dependency cycle at ' + ident)
        result = set()
        for dep in by_id[ident].get('depends_on', []):
            result |= {dep} | ancestors(dep, visiting | {ident})
        return result

    for step in steps:
        parents = ancestors(step['id'], set())
        if step.get('evaluation_role') == 'final_test' and not step.get('reuse_job_id'):
            if not any(by_id[p]['kind'] == 'select' for p in parents):
                raise PlanError('Final test requires a completed selection ancestor')
        if step['kind'] == 'select' and not any(by_id[p].get('evaluation_role') == 'independent_dev' for p in parents):
            raise PlanError('Selection requires measured independent dev ancestors')
    return plan


def validate_artifacts(step):
    evidence = {}
    for item in step['artifacts']:
        path = Path(item['path'])
        if not path.is_file() or path.stat().st_size == 0:
            raise PlanError('Artifact missing/empty: ' + str(path))
        sha = file_sha(path)
        if item.get('sha256') and item['sha256'] != sha:
            raise PlanError('Artifact SHA changed: ' + str(path))
        rules = list(item.get('json', []))
        if step.get('decision', {}).get('path') == str(path):
            rules.append(step['decision'])
        if rules:
            data = read_json(path)
            for rule in rules:
                value = pointer(data, rule.get('field', ''))
                op = rule['op']
                numeric = type(value) in (int, float) and math.isfinite(value)
                passed = {
                    'eq': lambda: type(value) is type(rule['value']) and value == rule['value'],
                    'ge': lambda: numeric and value >= rule['value'],
                    'gt': lambda: numeric and value > rule['value'],
                    'length': lambda: len(value) == rule['value'],
                    'nonempty': lambda: bool(value),
                    'finite': lambda: numeric,
                }[op]()
                if not passed:
                    raise PlanError(f'Artifact predicate failed: {path} {rule}')
        evidence[str(path)] = sha
    return evidence


class Backend(Protocol):
    """submit MUST recover an existing token rather than create a second job.

    status must expose succeeded only with a real exit_code=0 receipt. It must
    distinguish a missing worker (lost) from a live job and a failed receipt.
    """

    def find(self, token: str) -> str | None:
        ...

    def submit(self, step: dict, token: str) -> str:
        ...

    def status(self, job_id: str) -> dict:
        ...

    def validate_binding(self, step: dict, job_id: str) -> None:
        ...

    def active_resources(self) -> dict:
        ...


class Harness:

    def __init__(self, directory, plan, backend):
        self.directory = Path(absolute(str(directory)))
        self.plan = validate_plan(plan)
        self.backend = backend
        self.plan_sha = digest(plan)
        self.state_path = self.directory / 'state.json'
        self.locked = False

    def initialize(self):
        self.directory.mkdir(parents=True, exist_ok=True)
        frozen = self.directory / 'plan.json'
        if frozen.exists() and digest(read_json(frozen)) != self.plan_sha:
            raise PlanError('Plan is immutable; create a new plan directory for a repaired attempt')
        if not frozen.exists():
            atomic_json(frozen, self.plan)

    @contextmanager
    def coordinator_lease(self, handle):
        """Reuse the caller's coordinator lock."""
        expected = Path(self.plan['run_root']) / '.coordinator.lock'
        actual, required = os.fstat(handle.fileno()), expected.stat()
        if (actual.st_dev, actual.st_ino) != (required.st_dev, required.st_ino):
            raise PlanError('Coordinator handle belongs to another run')
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if self.locked:
            raise RuntimeError('Harness lease already held')
        self.locked = True
        try:
            self.initialize()
            yield self
        finally:
            self.locked = False  # The calling controller continues to own the lock.

    @contextmanager
    def lease(self):
        """Acquire the run coordinator lock."""
        if self.locked:
            raise RuntimeError('Harness lease is already held by this instance')
        root = Path(self.plan['run_root'])
        root.mkdir(parents=True, exist_ok=True)
        with (root / '.coordinator.lock').open('a') as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError('Existing coordinator owns this allocation; use inspect') from exc
            self.locked = True
            try:
                self.initialize()
                yield self
            finally:
                self.locked = False
                fcntl.flock(handle, fcntl.LOCK_UN)

    def load(self):
        if self.state_path.exists():
            state = read_json(self.state_path)
            if state['plan_sha256'] != self.plan_sha:
                raise PlanError('State belongs to a different plan')
            return state
        return {
            'plan_id': self.plan['id'],
            'plan_sha256': self.plan_sha,
            'steps': {
                s['id']: {
                    'status': 'pending'
                }
                for s in self.plan['steps']
            }
        }

    def save(self, state):
        state['updated_at'] = time.time()
        atomic_json(self.state_path, state)
        # The snapshot is authoritative. Journal entries are observations, not replay commands.
        with (self.directory / 'events.jsonl').open('a') as log:
            log.write(
                json.dumps(
                    {
                        'at': state['updated_at'],
                        'steps': {
                            k: {
                                f: v[f]
                                for f in ('status', 'job_id', 'error') if f in v
                            }
                            for k, v in state['steps'].items()
                        }
                    },
                    ensure_ascii=False) + '\n')

    @staticmethod
    def check_inputs(step):
        for item in step.get('inputs', []):
            if file_sha(item['path']) != item['sha256']:
                raise PlanError('Frozen input changed: ' + item['path'])

    @staticmethod
    def progress(step, entry, now):
        spec = step.get('progress')
        if not spec:
            return
        try:
            value = pointer(read_json(spec['path']), spec['field'])
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError('Progress must be a finite nonnegative counter')
            previous = entry.get('progress_value', -1)
            if value < previous:
                raise ValueError('Measured counter regressed within one attempt')
            if value > previous:
                entry.update(progress_value=value, last_measured_progress_at=now)
            entry.pop('progress_error', None)
        except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
            entry['progress_error'] = str(exc)
        last = entry.get('last_measured_progress_at', entry.get('submitted_at', now))
        entry['stalled'] = now - last >= spec.get('stale_seconds', 600)
        # A stalled task remains alive and owns its resources. Recovery never kills it.

    def reconcile(self, step, entry, now):
        self.backend.validate_binding(step, entry['job_id'])
        receipt = self.backend.status(entry['job_id'])
        entry['receipt'] = receipt
        status = receipt['status']
        if status in ('running', 'pending', 'starting'):
            entry['status'] = 'running'
            self.progress(step, entry, now)
            return
        if status != 'succeeded' or receipt.get('exit_code') != 0:
            entry.update(status='failed', error='Process receipt: ' + json.dumps(receipt, ensure_ascii=False))
            return
        evidence = validate_artifacts(step)
        if entry.get('artifacts') and evidence != entry['artifacts']:
            raise PlanError('Completed evidence changed; preserve the original artifact bytes')
        entry.update(status='succeeded', artifacts=evidence)
        entry.pop('error', None)
        entry.pop('stalled', None)

    def tick(self):
        """Reconcile, then launch ready steps. Never calls the researcher model."""
        if not self.locked:
            raise RuntimeError('Acquire the coordinator lease before executing')
        state = self.load()
        entries = state['steps']
        now = time.time()
        for step in self.plan['steps']:
            entry = entries[step['id']]
            if entry['status'] in ('failed', 'blocked'):
                continue
            try:
                self.check_inputs(step)
                token = 'twinkle-harness:' + self.plan_sha + ':' + step['id']
                entry['token'] = token
                if not entry.get('job_id'):
                    found = step.get('reuse_job_id') or self.backend.find(token)
                    if found:
                        entry.update(job_id=found, status='running', submitted_at=now)
                if entry.get('job_id'):
                    self.reconcile(step, entry, now)
            except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
                entry.update(status='blocked', error=str(exc))
        # Reconciliation of all steps happens before dependency/resource decisions.
        # Failure stops new submissions, but never interrupts another productive worker.
        errors = [k for k, v in entries.items() if v['status'] in ('blocked', 'failed')]
        if not errors:
            for step in self.plan['steps']:
                entry = entries[step['id']]
                if entry['status'] not in ('pending', 'dispatching'):
                    continue
                if not all(entries[d]['status'] == 'succeeded' for d in step.get('depends_on', [])):
                    continue
                try:
                    resources = self.backend.active_resources()
                except Exception as exc:
                    entry.update(status='blocked', error=f'Resource inspection failed: {exc}')
                    break
                if resources.get('uncertain'):
                    entry.update(status='blocked', error='Unresolved worker ownership; inspect original receipts')
                    break
                gpu_busy = resources.get('gpus', 0) + step.get('gpus', 0) > self.plan['capacity']['gpus']
                cpu_busy = (
                    step.get('gpus') and resources.get('gpu_requires_idle_cpu') and resources.get('cpu_slots', 0))
                cpu_slots_full = not step.get('gpus') and resources.get('cpu_slots',
                                                                        0) >= self.plan['capacity']['cpu_slots']
                if gpu_busy or cpu_busy or cpu_slots_full:
                    entry['waiting_for'] = 'resources'
                    continue
                try:
                    self.check_inputs(step)
                    entry.update(status='dispatching', submitted_at=now)
                    self.save(state)  # Durable intent precedes the backend call.
                    job_id = self.backend.submit(step, entry['token'])
                    entry.update(job_id=job_id, status='running')
                    entry.pop('waiting_for', None)
                    self.save(state)
                except Exception as exc:
                    # A launch exception may arrive after Popen: reconcile token first.
                    try:
                        found = self.backend.find(entry['token'])
                    except Exception as lookup_error:
                        entry.update(status='blocked', error=f'Dispatch outcome unknown: {exc}; lookup: {lookup_error}')
                        break
                    if found:
                        entry.update(job_id=found, status='running')
                    else:
                        entry.update(status='blocked', error=f'Dispatch failed: {exc}')
                    break
        state['status'] = ('needs_repair' if any(e['status'] in ('blocked', 'failed')
                                                 for e in entries.values()) else 'completed' if all(
                                                     e['status'] == 'succeeded'
                                                     for e in entries.values()) else 'running')
        state['next_action'] = ('Read failing receipts; submit a repaired immutable plan' if state['status']
                                == 'needs_repair' else 'All declared steps verified' if state['status'] == 'completed'
                                else 'Continue existing workers and launch dependencies as resources become available')
        self.save(state)
        return state

    def inspect(self):
        """Read-only live view. No lease, launch, repair, cancellation, or file writes."""
        state = self.load()
        for step in self.plan['steps']:
            entry = state['steps'][step['id']]
            ident = entry.get('job_id') or step.get('reuse_job_id') or self.backend.find('twinkle-harness:'
                                                                                         + self.plan_sha + ':'
                                                                                         + step['id'])
            if ident:
                entry.update(job_id=ident, submitted_at=entry.get('submitted_at', time.time()))
                try:
                    self.check_inputs(step)
                    self.reconcile(step, entry, time.time())
                except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
                    entry.update(status='blocked', error=str(exc))
        state['live_view'] = True
        return state
