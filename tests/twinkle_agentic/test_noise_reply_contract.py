# Copyright (c) ModelScope Contributors. All rights reserved.
"""The ``noise_reply`` contract and idempotent replay in ``_serve``: an identical retry replays
``last_reply`` verbatim (the replay predicate is checked before noise); a noise reply is served
verbatim and recorded masked, without sampling."""
from __future__ import annotations

import pytest

from twinkle.data_format.sampling import SampledSequence, SamplingParams
from twinkle_agentic.rollout.endpoint import EndpointRequest
from twinkle_agentic.rollout.multi_turn import MultiTurnRollout, _Episode


class _Engine:
    """The sampling oracle: counts calls and returns a fixed plain-stop reply."""

    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, view, state, params) -> SampledSequence:
        self.calls += 1
        return SampledSequence(stop_reason='stop', tokens=[], decoded='ok')


class _Harness:
    """A harness whose noise_reply answer is programmed per request."""

    def __init__(self) -> None:
        self.noise = None
        self.calls = 0

    def noise_reply(self, messages, tools, params):
        self.calls += 1
        return self.noise


def _noise(content: str) -> dict:
    return {'message': {'role': 'assistant', 'content': content}, 'finish_reason': 'stop', 'usage': {}}


def _make(segment_policy: str = 'drop', harness=None):
    engine = _Engine()
    rollout = MultiTurnRollout(response_callback=engine, template=None, segment_policy=segment_policy)
    # Set after construction: _serve reads self.harness directly; the constructor's harness
    # validation (env/protocol) belongs to _open, not to the serving contract under test.
    rollout.harness = harness
    return rollout, engine


def _ep(messages):
    return _Episode('e0', {'messages': list(messages), 'episode_id': 'e0'}, SamplingParams())


def _serve(rollout, ep, messages, tools=None):
    request = EndpointRequest(messages=list(messages), tools=list(tools or []), params={})
    rollout._serve(ep, request)
    return request.reply.result()


U1 = {'role': 'user', 'content': 'hello'}
U2 = {'role': 'user', 'content': 'tool result'}
OK = {'role': 'assistant', 'content': 'ok'}


def test_none_generates():
    harness = _Harness()  # noise_reply -> None
    rollout, engine = _make(harness=harness)
    ep = _ep([U1])
    reply = _serve(rollout, ep, [U1])
    assert engine.calls == 1
    assert ep.segments == 1
    assert reply['message']['content'] == 'ok'
    assert ep.ledger.messages == [U1, OK]
    assert harness.calls == 1  # the filter was consulted


def test_replay_idempotent():
    rollout, engine = _make(harness=_Harness())
    ep = _ep([U1])
    first = _serve(rollout, ep, [U1])
    ledger_before = ep.ledger.messages
    segments_before = ep.segments
    again = _serve(rollout, ep, [U1])  # identical retry
    assert again == first
    assert engine.calls == 1  # no second sampling
    assert ep.segments == segments_before  # no new segment
    assert ep.ledger.messages == ledger_before  # no re-record


def test_replay_requires_identical():
    rollout, engine = _make(harness=_Harness())
    ep = _ep([U1])
    _serve(rollout, ep, [U1])
    _serve(rollout, ep, [{'role': 'user', 'content': 'different'}])  # rewritten, not a retry
    assert engine.calls == 2  # a changed payload is served, not replayed


def test_noise_extends_masked_no_sample():
    harness = _Harness()
    rollout, engine = _make(harness=harness)
    ep = _ep([U1])
    _serve(rollout, ep, [U1])  # generation: ep.sent = [U1, OK]
    harness.noise = _noise('PONG')
    reply = _serve(rollout, ep, [U1, OK, U2])  # extends by U2
    assert reply == harness.noise
    assert engine.calls == 1  # noise costs no sampling
    assert ep.segments == 1  # an append does not swap the segment
    assert ep.ledger.messages == [U1, OK, U2, {'role': 'assistant', 'content': 'PONG'}]
    assert ep.last_reply == harness.noise


def test_noise_rewrite_opens_segment():
    harness = _Harness()
    rollout, engine = _make(harness=harness)
    ep = _ep([U1])
    _serve(rollout, ep, [U1])  # segments=1, ep.sent=[U1, OK]
    harness.noise = _noise('PONG2')
    # A genuine rewrite: [U2] differs from ep.sent[:-1]=[U1] (so it is NOT a replay) and does
    # not extend (len 1 <= 2) -> the noise swaps in a fresh segment.
    reply = _serve(rollout, ep, [U2])
    assert reply == harness.noise
    assert engine.calls == 1  # still no sampling
    assert ep.segments == 2  # the compaction swapped the segment
    assert ep.ledger.messages == [U2, {'role': 'assistant', 'content': 'PONG2'}]


def test_none_vs_absent_bit_identical():
    # harness=None and a harness whose noise_reply returns None must serve identically.
    r_absent, e_absent = _make(harness=None)
    r_none, e_none = _make(harness=_Harness())
    ep_a, ep_n = _ep([U1]), _ep([U1])
    reply_a = _serve(r_absent, ep_a, [U1])
    reply_n = _serve(r_none, ep_n, [U1])
    assert reply_a == reply_n
    assert ep_a.ledger.messages == ep_n.ledger.messages
    assert ep_a.segments == ep_n.segments
    assert e_absent.calls == e_none.calls == 1


def test_replay_after_noise():
    harness = _Harness()
    rollout, engine = _make(harness=harness)
    ep = _ep([U1])
    _serve(rollout, ep, [U1])
    harness.noise = _noise('PONG')
    first = _serve(rollout, ep, [U1, OK, U2])  # noise served
    segments_before = ep.segments
    again = _serve(rollout, ep, [U1, OK, U2])  # identical retry of the noise request
    assert again == first  # the noise reply is replayed verbatim
    assert engine.calls == 1
    assert ep.segments == segments_before


def test_record_sync_after_noise():
    from twinkle_agentic.rollout.multi_turn import _canonical
    harness = _Harness()
    rollout, _ = _make(harness=harness)
    ep = _ep([U1])
    _serve(rollout, ep, [U1])
    harness.noise = _noise('PONG')
    request_messages = [U1, OK, U2]
    _serve(rollout, ep, request_messages)
    expected = [_canonical(m) for m in request_messages] + [_canonical(harness.noise['message'])]
    assert ep.sent == expected  # a drift here would misfire the next extend/replay


def test_collect_freeze_on_noise_rewrite():
    harness = _Harness()
    rollout, engine = _make(segment_policy='collect', harness=harness)
    ep = _ep([U1])
    _serve(rollout, ep, [U1])  # segment 0 banked
    harness.noise = _noise('PONG2')
    _serve(rollout, ep, [U2])  # genuine rewrite freezes segment 0 into closed_rows
    assert ep.segments == 2
    assert len(ep.closed_rows) == 1  # the written-out segment was frozen, not dropped
    assert ep.closed_rows[0]['messages'] == [U1, OK]
    assert engine.calls == 1


def test_replay_takes_precedence_over_noise():
    # An identical retry is replayed even when the harness would now answer noise: the replay
    # predicate is checked first, so a retry never re-serves (the agent gets the reply it saw).
    harness = _Harness()
    rollout, engine = _make(harness=harness)
    ep = _ep([U1])
    first = _serve(rollout, ep, [U1])  # generation 'ok'
    harness.noise = _noise('PONG')  # filter changed its mind
    again = _serve(rollout, ep, [U1])  # identical retry
    assert again == first  # replayed the generation, NOT the new noise
    assert engine.calls == 1
    assert ep.segments == 1