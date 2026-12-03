# Copyright (c) ModelScope Contributors. All rights reserved.
"""Run frozen Twinkle recipe commands inside an existing allocation."""
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

from twinkle.harness.engine import PlanError, atomic_json, digest, read_json
from twinkle.harness.local import LocalBackend


class AllocationBackend(LocalBackend):

    def __init__(self, root, capacity, release_policy):
        super().__init__(root)
        self.capacity = capacity
        self.release_policy = release_policy

    def submit(self, step, token):
        found = self.find(token)
        if found:
            return found
        if step.get('gpus'):
            if step['gpus'] != self.capacity or self.capacity <= 0:
                raise PlanError('GPU steps use the declared allocation capacity')
            self.release_policy()
        if Path(step['result_path']).exists():
            raise PlanError('Use a fresh attempt output or explicit receipt reuse')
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
        env = dict(os.environ)
        repo = Path(__file__).resolve().parents[3]
        env['PYTHONPATH'] = os.pathsep.join([str(repo / 'src'), str(repo), env.get('PYTHONPATH', '')])
        with (folder / 'worker.log').open('ab') as log:
            subprocess.Popen([sys.executable, '-m', 'twinkle.harness.worker',
                              str(folder / 'job.json')],
                             stdout=log,
                             stderr=subprocess.STDOUT,
                             env=env,
                             start_new_session=True)
        return ident

    def active_resources(self):
        gpu = cpu = 0
        uncertain = False
        for path in self.jobs.glob('*/job.json'):
            status = self.status(path.parent.name)['status']
            if status in ('running', 'starting', 'pending'):
                count = read_json(path)['step'].get('gpus', 0)
                gpu += count
                cpu += not count
            uncertain |= status in ('lost', 'unknown')
        return {'gpus': gpu, 'cpu_slots': cpu, 'uncertain': uncertain, 'gpu_requires_idle_cpu': True}
