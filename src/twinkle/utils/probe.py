# Copyright (c) ModelScope Contributors. All rights reserved.
"""Env-gated diagnostic JSON-lines probes; write failures are dropped and logged once, never raised."""
import json
import os

from .logger import get_logger

logger = get_logger()

#: Probe variables whose last write failure was already logged, so a mount that stays unwritable
#: is reported once per process instead of once per event.
_reported: set = set()


class ProbeFile:
    """One JSON-lines file under the directory ``$<env_var>`` names.

    Enter to open for appending; an unset variable or unopenable file yields a closed probe
    whose writes are no-ops, so a debugging aid never fails the step.
    """

    def __init__(self, env_var: str, filename: str):
        self.env_var = env_var
        self.filename = filename
        self._handle = None

    @property
    def opened(self) -> bool:
        """Whether records written now reach the file."""
        return self._handle is not None

    def __enter__(self) -> 'ProbeFile':
        root = os.environ.get(self.env_var)
        if root:
            try:
                os.makedirs(root, exist_ok=True)
                self._handle = open(os.path.join(root, self.filename), 'a', encoding='utf-8')
            except OSError:
                self._report(root)
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    def write(self, record: dict) -> None:
        """Append ``record`` as one JSON line; a no-op while the file is closed.

        A write that fails closes the probe, so the rest of the batch is dropped without retrying.
        """
        if self._handle is None:
            return
        try:
            self._handle.write(json.dumps(record, default=str) + '\n')
        except OSError:
            self._report(os.environ.get(self.env_var))
            self.close()

    def close(self) -> None:
        """Flush and close the file; a failure on flush is logged, not raised."""
        handle, self._handle = self._handle, None
        if handle is None:
            return
        try:
            handle.close()
        except OSError:
            self._report(os.environ.get(self.env_var))

    def _report(self, root) -> None:
        if self.env_var not in _reported:
            _reported.add(self.env_var)
            logger.warning(
                f'{self.env_var}={root!r}: could not write {self.filename!r}; further failures of this '
                'probe are not logged.',
                exc_info=True)


def append_probe(env_var: str, filename: str, record: dict) -> None:
    """Append ``record`` as one JSON line to ``$<env_var>/<filename>``; a no-op when ``env_var`` is unset.

    For one record per call; batch writers should reuse one :class:`ProbeFile`.
    """
    with ProbeFile(env_var, filename) as probe:
        probe.write(record)
