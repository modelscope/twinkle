# Copyright (c) ModelScope Contributors. All rights reserved.
"""CPU subprocess backend for preparation, selectors, and harness integration tests."""
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

from .engine import PlanError, atomic_json, digest, read_json


def process_identity(pid):
    stat = Path(f'/proc/{pid}/stat').read_text().split(') ', 1)[1].split()
    return {'start_ticks': stat[19], 'state': stat[0]}


class LocalBackend:

    def __init__(self, root):
        self.root = Path(root)
        self.jobs = self.root / 'harness_jobs'

    def find(self, token):
        ident = digest(token)
        path = self.jobs / ident / 'job.json'
        if not path.exists():
            return None
        if read_json(path)['token'] != token:
            raise PlanError('Job token collision')
        return ident

    def submit(self, step, token):
        found = self.find(token)
        if found:
            return found
        if step.get('gpus') or step['kind'] not in ('prepare', 'analysis', 'select', 'report'):
            raise PlanError('Local backend executes CPU preparation/selection/reports only; use RSI for GPUs')
        if Path(step['result_path']).exists():
            raise PlanError('New tasks need a fresh result path; explicitly reuse a completed receipt')
        ident = digest(token)
        folder = self.jobs / ident
        folder.mkdir(parents=True, exist_ok=True)
        atomic_json(folder / 'job.json', {
            'job_id': ident,
            'token': token,
            'step': step,
            'host': socket.gethostname(),
            'created_at': time.time()
        })
        # sys.path may have been set by an embedding application rather than PYTHONPATH.
        env = dict(os.environ)
        env['PYTHONPATH'] = os.pathsep.join([str(Path(__file__).parents[2]), env.get('PYTHONPATH', '')])
        with (folder / 'worker.log').open('ab') as log:
            subprocess.Popen([sys.executable, '-m', 'twinkle.harness.worker',
                              str(folder / 'job.json')],
                             stdout=log,
                             stderr=subprocess.STDOUT,
                             start_new_session=True,
                             env=env)
        return ident

    def validate_binding(self, step, job_id):
        job = read_json(self.jobs / job_id / 'job.json')
        original = job['step']
        fields = ('kind', 'gpus', 'cwd', 'result_path', 'evaluation_role')
        if any(original.get(k) != step.get(k) for k in fields):
            raise PlanError('Reused job differs from requested step')
        if step.get('argv') and step['argv'] != original['argv']:
            raise PlanError('Job command differs from requested step')

    def status(self, job_id):
        folder = self.jobs / job_id
        receipt = folder / 'result.json'
        if receipt.exists():
            return read_json(receipt)
        job = read_json(folder / 'job.json')
        if job['host'] != socket.gethostname():
            return {'status': 'unknown', 'error': 'Inspect worker on its original host'}
        if not job.get('worker_pid'):
            return {
                'status': 'starting' if time.time() - job['created_at'] < 10 else 'lost',
                'error': 'Worker has not registered its process identity'
            }
        try:
            identity = process_identity(job['worker_pid'])
            if identity['state'] == 'Z' or identity['start_ticks'] != job['worker_start_ticks']:
                raise ProcessLookupError('Saved PID belongs to an exited/different process')
        except OSError:
            return {'status': 'lost', 'error': 'Worker disappeared without a completion receipt'}
        return {'status': 'running'}

    def active_resources(self):
        active, uncertain = 0, False
        for path in self.jobs.glob('*/job.json'):
            status = self.status(path.parent.name)['status']
            active += status in ('running', 'starting', 'pending')
            uncertain |= status in ('lost', 'unknown')
        return {'gpus': 0, 'cpu_slots': active, 'uncertain': uncertain}
