# Copyright (c) ModelScope Contributors. All rights reserved.
"""Static guards: deleted symbols occur zero times in the server tree, TaskEnvelope has
exactly one construction site, and client HTTP timeout <= 120 and > server long-poll window.
"""
from __future__ import annotations
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[3]
_SRC = _REPO_ROOT / 'twinkle_cs' / 'server' / 'src' / 'twinkle_server'

# Symbols the refactor removed. A wildcard search (not a per-file list) must find
# each of them zero times across the whole server tree.
_FORBIDDEN_SYMBOLS = (
    'schedule_task_and_wait',
    'run_task',
    'persist_status',
    '_complete_result',
    '_complete_error',
)


@pytest.mark.parametrize('symbol', _FORBIDDEN_SYMBOLS)
def test_deleted_symbol_has_zero_occurrences(symbol):
    hits = []
    for path in _SRC.rglob('*.py'):
        text = path.read_text(encoding='utf-8')
        if symbol in text:
            hits.append(str(path.relative_to(_REPO_ROOT)))
    assert hits == [], f'{symbol!r} still occurs in: {hits}'


def test_client_http_timeout_bounds():
    from twinkle_server.lifecycle.poll_config import long_poll_window
    from twinkle_client.http.client import _HTTP_TIMEOUT

    assert _HTTP_TIMEOUT <= 120
    assert _HTTP_TIMEOUT > long_poll_window()


def test_task_envelope_has_exactly_one_construction_site():
    """One mapping point, mechanically enforced: envelope_from_record is the only place a
    FutureRecord becomes a TaskEnvelope, so `failed` always lands in `error`, never `result`.
    A handler constructing TaskEnvelope itself would silently reintroduce payload loss.
    """
    sites = []
    for path in _SRC.rglob('*.py'):
        text = path.read_text(encoding='utf-8')
        for lineno, line in enumerate(text.splitlines(), start=1):
            if 'TaskEnvelope(' in line and 'class TaskEnvelope' not in line:
                sites.append(f'{path.relative_to(_REPO_ROOT)}:{lineno}')

    offenders = [site for site in sites if 'twinkle_server/lifecycle/envelope.py' not in site]
    assert offenders == [], ('TaskEnvelope must only be constructed in lifecycle/envelope.py '
                             f'(via envelope_from_record); found: {offenders}')
    assert sites, 'expected to find the construction sites inside envelope.py'


def test_client_future_layer_is_not_imported_by_the_server():
    """The server must not import the client's private polling layer (_future.py):
    that would make the server depend on client retry policy, which its long-poll already owns.
    """
    offenders = []
    for path in _SRC.rglob('*.py'):
        text = path.read_text(encoding='utf-8')
        if 'twinkle_client._future' in text or 'from twinkle_client import _future' in text:
            offenders.append(str(path.relative_to(_REPO_ROOT)))
    assert offenders == [], f'server must not import the client future layer: {offenders}'
