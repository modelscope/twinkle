# Copyright (c) ModelScope Contributors. All rights reserved.
"""Env-gated probe files: diagnostic JSON lines a user opts into when debugging a run.

One environment variable names a directory; every probe that shares it appends its own JSON-lines file
under it. A probe explains a run, it is never part of it: when there is nowhere to write -- the variable
is unset, the mount is full or read-only, the directory cannot be created -- the record is dropped and the
failure is logged once per variable per process.
"""
import json
import os

from .logger import get_logger

logger = get_logger()

#: Probe variables whose last write failure was already logged, so a mount that stays unwritable
#: is reported once per process instead of once per event.
_reported: set = set()


class ProbeFile:
    """One JSON-lines file a probe appends to, under the directory ``$<env_var>`` names.

    Enter it to create the directory and open the file for appending; a variable that is unset or a file
    that cannot be opened yields a closed probe whose :meth:`write` is a no-op. Raising here would let a
    debugging aid fail the step or drop the completion event it was recording.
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
            logger.warning(f'{self.env_var}={root!r}: could not write {self.filename!r}; further failures of this '
                           'probe are not logged.', exc_info=True)


def append_probe(env_var: str, filename: str, record: dict) -> None:
    """Append ``record`` as one JSON line to ``$<env_var>/<filename>``; a no-op when ``env_var`` is unset.

    For one record per call. A probe that writes a batch reuses one :class:`ProbeFile` instead of
    reopening the file per record.
    """
    with ProbeFile(env_var, filename) as probe:
        probe.write(record)
