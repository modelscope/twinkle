# Copyright (c) ModelScope Contributors. All rights reserved.
import argparse
from pathlib import Path

from twinkle.harness.engine import atomic_json, read_json
from .checkpoints import Checkpoints


def main():
    parser = argparse.ArgumentParser(description='Qwen self-review and post-training on Twinkle')
    commands = parser.add_subparsers(dest='command', required=True)
    init = commands.add_parser('init')
    init.add_argument('--root', type=Path, required=True)
    init.add_argument('--checkpoint', required=True)
    init.add_argument('--config', type=Path, required=True)
    run = commands.add_parser('run')
    run.add_argument('--root', type=Path, required=True)
    run.add_argument('--max-turns', type=int)
    inspect = commands.add_parser('inspect')
    inspect.add_argument('--root', type=Path, required=True)
    trace = commands.add_parser('export-trace')
    trace.add_argument('--source', type=Path, required=True)
    trace.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'init':
        config = read_json(args.config)
        if type(config.get('gpus')) is not int or config['gpus'] < 1:
            raise ValueError('Declare the existing GPU allocation capacity')
        inference = config['inference']
        if not 0 < inference['tensor_parallel_size'] <= config['gpus']:
            raise ValueError('Research inference must fit the allocation')
        if not config.get('contracts'):
            raise ValueError('Supply the local interface contracts for the researcher')
        args.root = args.root.resolve()
        Checkpoints(args.root).initialize(args.checkpoint)
        atomic_json(args.root / 'config.json', config)
        print('Initialized selected checkpoint:', Checkpoints(args.root).load()['checkpoint'])
    elif args.command == 'inspect':
        import json
        print(
            json.dumps(
                {
                    'checkpoint': Checkpoints(args.root).load(),
                    'state': read_json(args.root / 'state.json') if (args.root / 'state.json').exists() else None
                },
                indent=2))
    elif args.command == 'export-trace':
        from .trace import export_trace
        print('Exported metadata events:', export_trace(args.source, args.output))
    else:
        from .backend import AllocationBackend
        from .loop import PostTrainLoop
        from .policy import TwinklePolicy
        policy = TwinklePolicy(args.root)
        backend = AllocationBackend(args.root, read_json(args.root / 'config.json')['gpus'], policy.close)
        PostTrainLoop(args.root, policy, backend).run(args.max_turns)


if __name__ == '__main__':
    main()
