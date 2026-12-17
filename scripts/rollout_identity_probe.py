# Copyright (c) ModelScope Contributors. All rights reserved.
"""Diagnostic: record each rollout row's token columns at the trainer's hand-over seam.

The contract being measured is that the response tokens a rollout GENERATED arrive bit-identical in
what the trainer consumes. ``TrainableModel._rollout_features`` is the last seam where both are in
scope: the rows next get filtered to ``InputProcessor.FEATURE_KEYS``, which drops
``response_token_ids`` and the row identity, and the processor then pads/collates, after which a row
can no longer be singled out. This tool wraps that seam from outside the model class; the class
itself carries no probe.

Usage, single process (torchrun / a plain training script)::

    python scripts/rollout_identity_probe.py <root_dir> <training_entry.py> [args...]

Under Ray the hook has to run inside every worker process: pass ``worker_process_setup_hook`` in the
job's ``runtime_env``, pointing at :func:`worker_setup` with ``TWINKLE_ROLLOUT_IDENTITY_PROBE`` set
to the output directory. The file written is ``<root>/identity.<pid>.jsonl``.
"""
import json
import os
import runpy
import sys

ENV_VAR = 'TWINKLE_ROLLOUT_IDENTITY_PROBE'
#: Episode identity a row carries beside the features.
_IDENTITY_KEYS = ('episode_id', 'group_key', 'policy_version', 'role')
#: The token columns the comparison is about, on both sides.
_TOKEN_KEYS = ('response_token_ids', 'input_ids', 'labels', 'completion_mask', 'response_positions')


def record(rows, root: str) -> None:
    """Append one JSON line per row: its identity keys and flattened token columns."""
    os.makedirs(root, exist_ok=True)
    path = os.path.join(root, f'identity.{os.getpid()}.jsonl')
    with open(path, 'a', encoding='utf-8') as handle:
        for row in rows:
            record = {key: row.get(key) for key in _IDENTITY_KEYS}
            for key in _TOKEN_KEYS:
                value = row.get(key)
                if value is not None:
                    record[key] = value.tolist() if hasattr(value, 'tolist') else list(value)
            handle.write(json.dumps(record) + '\n')


def install(root: str) -> None:
    """Wrap ``TrainableModel._rollout_features`` so every rollout hand-over is recorded first."""
    from twinkle.model.base import TrainableModel
    original = TrainableModel._rollout_features.__func__

    def probed(inputs, kwargs, *, lift: bool):
        rows = inputs if isinstance(inputs, list) else [inputs]
        if rows and isinstance(rows[0], dict) and 'response_token_ids' in rows[0]:
            record(rows, root)
        return original(inputs, kwargs, lift=lift)

    TrainableModel._rollout_features = staticmethod(probed)


def worker_setup(worker_info=None) -> None:
    """The Ray ``worker_process_setup_hook`` form: installs when the env var names a directory."""
    root = os.environ.get(ENV_VAR)
    if root:
        install(root)


if __name__ == '__main__':
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    install(sys.argv[1])
    sys.argv = sys.argv[2:]
    runpy.run_path(sys.argv[0], run_name='__main__')
