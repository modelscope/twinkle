# Copyright (c) ModelScope Contributors. All rights reserved.
"""F17 rows 18-F-1 (rollout._open wraps any env failure) and 21-S-1 (append_probe warn-once).

Kills: 18-F-1 -- only TimeoutError was wrapped; an env whose sandbox cannot start crashed the
whole batch. Reverse: narrow the except back to TimeoutError and the RuntimeError case goes red.
Kills: 21-S-1 -- a probe write failure used to raise into the completion event / training step.
Reverse: re-raise the OSError and the no-raise / warn-once assertions go red.
"""
import json
import logging
import os
from types import SimpleNamespace as NS

import pytest

from twinkle.utils.probe import _reported, append_probe
from twinkle_agentic.rollout.multi_turn import EpisodeError, MultiTurnRollout, _Episode


def _rollout_with_env(reset):
    rollout = MultiTurnRollout.__new__(MultiTurnRollout)
    rollout.env = NS(reset=reset)
    rollout.harness = None
    return rollout


def _episode():
    return _Episode('e0', {'episode_id': 'e0'}, None)


@pytest.mark.parametrize('exc', [TimeoutError('slot deadline'), RuntimeError('sandbox died')])
def test_open_wraps_any_env_failure_as_this_episodes_error(exc):
    def reset(episode_id, trajectory, wait=None):
        raise exc

    rollout = _rollout_with_env(reset)
    with pytest.raises(EpisodeError, match='could not open an env session') as caught:
        rollout._open(_episode())
    assert caught.value.__cause__ is exc


def test_open_success_marks_the_episode_open():
    seen = {}

    def reset(episode_id, trajectory, wait=None):
        seen['id'] = episode_id
        return {'observation': 'hi'}

    rollout = _rollout_with_env(reset)
    rollout._with_observation = lambda traj, result: {**traj, **result}
    rollout._episode_tools = lambda episode_id: None
    rollout._new_ledger = lambda episode_id: NS(open=lambda traj, tools=None: None)
    rollout.max_turns = 4
    ep = _episode()
    assert rollout._open(ep) is False
    assert ep.env_open is True
    assert ep.budget == 4
    assert seen['id'] == 'e0'


@pytest.fixture
def twinkle_caplog(caplog):
    logger = logging.getLogger('twinkle')
    logger.addHandler(caplog.handler)
    caplog.set_level(logging.WARNING, logger='twinkle')
    try:
        yield caplog
    finally:
        logger.removeHandler(caplog.handler)


def test_append_probe_writes_one_json_line(tmp_path, monkeypatch):
    monkeypatch.setenv('F17_PROBE_OK', str(tmp_path))
    append_probe('F17_PROBE_OK', 'events.jsonl', {'a': 1})
    append_probe('F17_PROBE_OK', 'events.jsonl', {'a': 2})
    lines = (tmp_path / 'events.jsonl').read_text().splitlines()
    assert [json.loads(line) for line in lines] == [{'a': 1}, {'a': 2}]


def test_append_probe_unwritable_root_warns_once_and_never_raises(tmp_path, monkeypatch, twinkle_caplog):
    # a regular file where the directory should be: makedirs raises OSError
    blocker = tmp_path / 'not-a-dir'
    blocker.write_text('x')
    monkeypatch.setenv('F17_PROBE_BAD', str(blocker))
    _reported.discard('F17_PROBE_BAD')
    append_probe('F17_PROBE_BAD', 'events.jsonl', {'a': 1})
    append_probe('F17_PROBE_BAD', 'events.jsonl', {'a': 2})
    warnings = [r for r in twinkle_caplog.records if 'F17_PROBE_BAD' in r.message]
    assert len(warnings) == 1
    assert 'further failures' in warnings[0].message


def test_append_probe_unset_env_is_a_noop(monkeypatch):
    monkeypatch.delenv('F17_PROBE_UNSET', raising=False)
    append_probe('F17_PROBE_UNSET', 'events.jsonl', {'a': 1})
