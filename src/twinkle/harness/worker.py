# Copyright (c) ModelScope Contributors. All rights reserved.
"""Detached CPU worker. The harness can exit without killing productive work."""
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from .engine import Harness, atomic_json, read_json
from .local import process_identity


def run(path):
    job = read_json(path)
    step = job['step']
    folder = path.parent
    started = time.time()
    job.update(worker_pid=os.getpid(), worker_start_ticks=process_identity(os.getpid())['start_ticks'])
    atomic_json(path, job)
    child = None
    interrupted = False

    def stop(*_):
        nonlocal interrupted
        interrupted = True
        if child is not None and child.poll() is None:
            try:
                os.killpg(child.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    code, error = 127, None
    try:
        Harness.check_inputs(step)  # Close the scheduler-to-worker input-change window.
        with (folder / 'output.log').open('ab', buffering=0) as log:
            child = subprocess.Popen(
                step['argv'], cwd=step['cwd'], stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                code = child.wait(timeout=step.get('timeout_seconds', 3600))
            except subprocess.TimeoutExpired:
                stop()
                try:
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
                code, error = 124, 'Task exceeded timeout_seconds'
        if interrupted and code == 0:
            code, error = 130, 'Worker was interrupted'
    except Exception as exc:
        error = str(exc)
    atomic_json(
        folder / 'result.json', {
            'status': 'succeeded' if code == 0 else 'failed',
            'exit_code': code,
            'error': error,
            'started_at': started,
            'finished_at': time.time()
        })


if __name__ == '__main__':
    run(Path(sys.argv[1]))
