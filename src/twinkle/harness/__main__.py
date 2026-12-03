# Copyright (c) ModelScope Contributors. All rights reserved.
"""Run with python -m twinkle.harness; all command paths are absolute."""
import argparse
import time
from pathlib import Path

from .engine import Harness, PlanError, atomic_json, file_sha, read_json, validate_plan
from .local import LocalBackend
from .report import comparison, status_text


def backend_for(plan, name, local_worker_host=False):
    if name == 'local':
        return LocalBackend(plan['run_root'])
    from cookbook.rsi.posttrain.backend import AllocationBackend
    from cookbook.rsi.posttrain.policy import TwinklePolicy
    policy = TwinklePolicy(plan['run_root'])
    return AllocationBackend(plan['run_root'], plan['capacity']['gpus'], policy.close)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest='command', required=True)
    for name in ('check', 'freeze'):
        sub = subs.add_parser(name)
        sub.add_argument('--plan', type=Path, required=True)
        if name == 'freeze':
            sub.add_argument('--output', type=Path, required=True)
    for name in ('run', 'inspect', 'report'):
        sub = subs.add_parser(name)
        sub.add_argument('--plan', type=Path, required=True)
        sub.add_argument('--directory', type=Path, required=True)
        sub.add_argument('--backend', choices=('local', 'allocation'), default='local')
        if name == 'run':
            sub.add_argument('--poll-seconds', type=float, default=5)
            sub.add_argument('--once', action='store_true')
        if name == 'report':
            sub.add_argument('--output', type=Path, required=True)
    sub = subs.add_parser('compare')
    sub.add_argument('--base', type=Path, required=True)
    sub.add_argument('--candidate', type=Path, required=True)
    sub.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    for key in ('plan', 'directory', 'output', 'base', 'candidate'):
        value = getattr(args, key, None)
        if value is not None and not value.is_absolute():
            parser.error('--' + key + ' must be an absolute path')
    if hasattr(args, 'output') and args.command in ('report', 'compare') and args.output.suffix != '.txt':
        parser.error('Reports use .txt')
    if args.command == 'compare':
        args.output.write_text(comparison(read_json(args.base), read_json(args.candidate)))
        print(str(args.output))
        return 0
    plan = read_json(args.plan)
    if args.command == 'freeze':
        for step in plan['steps']:
            step['inputs'] = [{
                'path': p,
                'sha256': file_sha(p)
            } if isinstance(p, str) else p for p in step.get('inputs', [])]
        validate_plan(plan)
        if args.output.exists():
            raise PlanError('Frozen output already exists; use a new revision path')
        atomic_json(args.output, plan)
        print(str(args.output))
        return 0
    validate_plan(plan)
    if args.command == 'check':
        for step in plan['steps']:
            Harness.check_inputs(step)
        print('Plan and input hashes verified; steps=' + str(len(plan['steps'])))
        return 0
    runner = Harness(str(args.directory), plan, backend_for(plan, args.backend, args.command == 'run'))
    if args.command in ('inspect', 'report'):
        text = status_text(runner.plan, runner.inspect())
        if args.command == 'report':
            args.output.write_text(text)
            print(str(args.output))
        else:
            print(text, end='')
        return 0
    if args.poll_seconds <= 0:
        parser.error('--poll-seconds must be positive')
    with runner.lease():
        while True:
            state = runner.tick()
            print(status_text(runner.plan, state), flush=True)
            if state['status'] in ('needs_repair', 'completed') or args.once:
                return 1 if state['status'] == 'needs_repair' else 0
            time.sleep(args.poll_seconds)


if __name__ == '__main__':
    raise SystemExit(main())
