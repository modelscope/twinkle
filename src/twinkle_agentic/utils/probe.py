# Copyright (c) ModelScope Contributors. All rights reserved.
"""Env-gated probe files: diagnostic JSON lines a user opts into when debugging a run."""
import json
import os

from twinkle.utils import get_logger

logger = get_logger()

#: Probe variables whose last write failure was already logged, so a mount that stays unwritable
#: is reported once per process instead of once per event.
_reported: set = set()


def append_probe(env_var: str, filename: str, record: dict) -> None:
    """Append ``record`` as one JSON line to ``$<env_var>/<filename>``; a no-op when ``env_var`` is unset.

    A probe explains a run, it is never part of it: a write that fails -- a full or read-only mount,
    a directory that cannot be created -- is logged (once per variable) and dropped. Raising here
    would let a debugging aid fail the step or drop the completion event it was recording.
    """
    root = os.environ.get(env_var)
    if not root:
        return
    try:
        os.makedirs(root, exist_ok=True)
        with open(os.path.join(root, filename), 'a', encoding='utf-8') as handle:
            handle.write(json.dumps(record, default=str) + '\n')
    except OSError:
        if env_var not in _reported:
            _reported.add(env_var)
            logger.warning(f'{env_var}={root!r}: could not write {filename!r}; further failures of this probe '
                           'are not logged.', exc_info=True)
