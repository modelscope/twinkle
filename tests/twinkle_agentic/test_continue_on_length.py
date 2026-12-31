# Copyright (c) ModelScope Contributors. All rights reserved.
"""Chat-protocol continue-on-length in ``MultiTurnRollout._serve``: a continuation extends the
open turn from ledger state (never re-encodes), and merged echoes follow the send-time strip
recurrence ``echo_k = strip(echo_{k-1} + piece_k)``, not raw concatenation."""
from __future__ import annotations

import inspect
import textwrap
from types import SimpleNamespace

import pytest

from twinkle.data_format.sampling import SampledSequence, SamplingParams
from twinkle.template.base import Template
from twinkle_agentic.rollout.endpoint import EndpointRequest
from twinkle_agentic.rollout.multi_turn import MultiTurnRollout, _Episode
from twinkle_agentic.tools.base import Tool
from twinkle_agentic.tools.tool_manager import ToolManager

U1 = {'role': 'user', 'content': 'hello'}
U2 = {'role': 'user', 'content': 'tool result'}


def _a(content):
    return {'role': 'assistant', 'content': content}


class _Engine:
    """Scripted sampling oracle; token_face builds new_input_feature (prompt + sampled ids,
    labelled, post-pipeline shifted order), else the message-level path."""

    def __init__(self, script, token_face=False, tokenizer=None):
        self.script = list(script)
        self.token_face = token_face
        self.tokenizer = tokenizer
        self.calls = 0

    def __call__(self, view, state, params):
        text, stop = self.script[self.calls]
        self.calls += 1
        if not self.token_face:
            return SampledSequence(stop_reason=stop, tokens=[], decoded=text)
        tokens = self.tokenizer.encode(text, add_special_tokens=False)
        feature = dict(state)
        feature['input_ids'] = list(state['input_ids']) + tokens
        # shifted order: drop the trailing -100, append the new labels, re-mask the tail
        feature['labels'] = list(state.get('labels') or [])[:-1] + tokens + [-100]
        # The ledger validates completion_mask, derived from labels exactly like the product.
        feature['completion_mask'] = [0 if label == -100 else 1 for label in feature['labels']]
        feature['messages'] = list(state.get('messages') or []) + [_a(text)]
        return SampledSequence(stop_reason=stop, tokens=tokens, decoded=text,
                               new_input_feature=feature, logprobs=[-0.5] * len(tokens))


class _CharTokenizer:
    SPECIALS = ('<|im_start|>', '<|im_end|>')

    def __init__(self):
        self._s2i, self._i2s = {}, {}
        for s in self.SPECIALS:
            self._add(s)

    def _add(self, tok):
        if tok not in self._s2i:
            i = len(self._s2i)
            self._s2i[tok] = i
            self._i2s[i] = tok
        return self._s2i[tok]

    def encode(self, text, add_special_tokens=False):
        ids, i = [], 0
        while i < len(text):
            for sp in self.SPECIALS:
                if text.startswith(sp, i):
                    ids.append(self._add(sp))
                    i += len(sp)
                    break
            else:
                ids.append(self._add(text[i]))
                i += 1
        return ids

    def decode(self, ids, skip_special_tokens=False):
        toks = [self._i2s[int(i)] for i in ids]
        if skip_special_tokens:
            toks = [t for t in toks if t not in self.SPECIALS]
        return ''.join(toks)

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, **_):
        s = ''
        for m in messages:
            s += f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n"
        if add_generation_prompt:
            s += '<|im_start|>assistant\n'
        return self.encode(s) if tokenize else s


class _FakeTemplate:
    """Char-level template enforcing the real encode contract: an assistant-ending conversation
    refuses add_generation_prompt=True; finalize_appended_features shifts labels left by one."""
    model_id = 'qwen-fake'
    truncation_strategy = 'right'
    enable_thinking = False
    # Template.render_delta gates enable_thinking on this flag.
    _explicit_enable_thinking = False
    max_length = None
    render_delta = Template.render_delta
    decode_tool_calls = staticmethod(Template.decode_tool_calls)
    _collapse_system_messages = staticmethod(Template._collapse_system_messages)
    _engine_input_ids = Template._engine_input_ids
    # token_utils.extend_with_bridge stamps reasoning_started via the template hook.
    _reasoning_started = staticmethod(lambda input_ids: False)

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.encode_calls = 0

    def encode_prompt(self, trajectory, *, backend='vllm', add_generation_prompt=True):
        # ledger.open encodes via the public template.encode_prompt contract
        # (backend/add_generation_prompt keywords); delegate to the fake's encode unchanged.
        return self.encode(trajectory, add_generation_prompt=add_generation_prompt)

    def encode(self, trajectory, add_generation_prompt=False):
        self.encode_calls += 1
        messages = trajectory.get('messages', [])
        if add_generation_prompt and messages and messages[-1].get('role') == 'assistant':
            raise ValueError('add_generation_prompt=True but the conversation already ends with an '
                             'assistant turn; drop the trailing response or encode it as a complete conversation.')
        s = self.tokenizer.apply_chat_template(messages, tokenize=False,
                                               add_generation_prompt=add_generation_prompt)
        input_ids = self.tokenizer.encode(s)
        pif = dict(trajectory)
        pif['input_ids'] = input_ids
        pif['labels'] = [-100] * len(input_ids)
        return self.finalize_appended_features([pif])[0]

    def finalize_appended_features(self, inputs):
        out = []
        for pif in inputs:
            pif = dict(pif)
            n = len(pif['input_ids'])
            labels = list(pif.get('labels') or [])
            if len(labels) != n:
                raise RuntimeError('labels length != input_ids length')
            pif['labels'] = labels[1:] + labels[:1]  # np.roll(labels, -1): shifted order
            pif['completion_mask'] = [0 if label == -100 else 1 for label in pif['labels']]
            pif['attention_mask'] = [1] * n
            pif['position_ids'] = list(range(n))
            pif['length'] = n
            out.append(pif)
        return out

    def parse_tool_call(self, decoded):
        return []

    def tool_call_errors(self, decoded):
        return []

    def clean_tool_call(self, text):
        return text


def _make(script, token_face=False, segment_policy='drop', max_length=None, merge_strips=False):
    tokenizer = _CharTokenizer() if token_face else None
    template = _FakeTemplate(tokenizer) if token_face else None
    if template is not None:
        template.max_length = max_length
    engine = _Engine(script, token_face=token_face, tokenizer=tokenizer)
    rollout = MultiTurnRollout(response_callback=engine, template=template, segment_policy=segment_policy)
    # Stripped merged echoes require a harness whose echo_fold strips, else the continuation
    # reads as a rewrite; noise_reply=None keeps every request a generation.
    rollout.harness = (SimpleNamespace(echo_fold=str.strip, noise_reply=lambda *a, **k: None)
                       if merge_strips else None)
    return rollout, engine, template, tokenizer


def _ep(messages, max_tokens=None):
    return _Episode('e0', {'messages': list(messages), 'episode_id': 'e0'},
                    SamplingParams(max_tokens=max_tokens))


def _serve(rollout, ep, messages):
    request = EndpointRequest(messages=list(messages), tools=[], params={})
    rollout._serve(ep, request)
    return request.reply.result()


# ---------------------------------------------------------------- message face

def test_m1_continue_merges():
    rollout, engine, _, _ = _make([('p1', 'length'), ('p2', 'stop')])
    ep = _ep([U1])
    first = _serve(rollout, ep, [U1])
    assert first['finish_reason'] == 'length' and first['message']['content'] == 'p1'
    reply = _serve(rollout, ep, [U1, _a('p1')])
    assert reply['message']['content'] == 'p2', 'reply must carry ONLY the continuation'
    assert reply['finish_reason'] == 'stop'
    assert engine.calls == 2 and ep.segments == 1 and ep.ledger.turns == 1
    assert ep.ledger.messages == [U1, _a('p1p2')]


def test_m2_repeated_continuation():
    rollout, engine, _, _ = _make([('p1', 'length'), ('p2', 'length'), ('p3', 'stop')])
    ep = _ep([U1])
    _serve(rollout, ep, [U1])
    _serve(rollout, ep, [U1, _a('p1')])
    reply = _serve(rollout, ep, [U1, _a('p1p2')])  # the agent's MERGED echo
    assert reply['message']['content'] == 'p3' and reply['finish_reason'] == 'stop'
    assert engine.calls == 3 and ep.segments == 1 and ep.ledger.turns == 1
    assert ep.ledger.messages == [U1, _a('p1p2p3')]


def test_m3_continuation_retry_replays():
    rollout, engine, _, _ = _make([('p1', 'length'), ('p2', 'stop')])
    ep = _ep([U1])
    _serve(rollout, ep, [U1])
    first = _serve(rollout, ep, [U1, _a('p1')])
    again = _serve(rollout, ep, [U1, _a('p1')])  # identical retry of the continuation
    assert again == first
    assert engine.calls == 2 and ep.segments == 1 and ep.ledger.turns == 1
    assert ep.ledger.messages == [U1, _a('p1p2')]


def test_m4_merged_suffix_same_segment():
    rollout, engine, _, _ = _make([('p1', 'length'), ('p2', 'stop'), ('ok', 'stop')])
    ep = _ep([U1])
    _serve(rollout, ep, [U1])
    _serve(rollout, ep, [U1, _a('p1')])
    reply = _serve(rollout, ep, [U1, _a('p1p2'), U2])  # merged turn + environment suffix
    assert reply['message']['content'] == 'ok'
    assert engine.calls == 3 and ep.segments == 1
    assert ep.ledger.turns == 2
    assert ep.ledger.messages == [U1, _a('p1p2'), U2, _a('ok')]


def test_m5_length_then_user_direct():
    rollout, engine, _, _ = _make([('p1', 'length'), ('ok', 'stop')])
    ep = _ep([U1])
    _serve(rollout, ep, [U1])
    reply = _serve(rollout, ep, [U1, _a('p1'), U2])  # agent treats the partial as final
    assert reply['message']['content'] == 'ok'
    assert ep.segments == 1 and ep.ledger.turns == 2
    assert ep.ledger.messages == [U1, _a('p1'), U2, _a('ok')]


def test_m6_foreign_assistant_rewrite():
    rollout, engine, _, _ = _make([('ok', 'stop'), ('ok2', 'stop')])
    ep = _ep([U1])
    _serve(rollout, ep, [U1])
    _serve(rollout, ep, [U1, _a('other')])  # rewritten assistant content: not our reply
    assert ep.segments == 2 and engine.calls == 2
    assert ep.ledger.messages == [U1, _a('other'), _a('ok2')]


def test_m7_normal_two_turn():
    rollout, engine, _, _ = _make([('ok', 'stop'), ('ok2', 'stop')])
    ep = _ep([U1])
    _serve(rollout, ep, [U1])
    _serve(rollout, ep, [U1, _a('ok'), U2])
    assert ep.segments == 1 and ep.ledger.turns == 2
    assert ep.ledger.messages == [U1, _a('ok'), U2, _a('ok2')]


def test_m8_whitespace_boundary_repeated():
    # ms-agent strips stored content at send time, so the merged echo loses boundary whitespace;
    # a raw-concatenation merged view reads the second continuation as a rewrite.
    rollout, engine, _, _ = _make([('answer = ', 'length'), ('42 and ', 'length'), ('done.', 'stop')],
                                  merge_strips=True)
    ep = _ep([U1])
    _serve(rollout, ep, [U1])
    r2 = _serve(rollout, ep, [U1, _a('answer =')])  # echo_1 = strip(partial)
    assert r2['message']['content'] == '42 and ' and r2['finish_reason'] == 'length'
    r3 = _serve(rollout, ep, [U1, _a('answer =42 and')])  # echo_2 = strip(echo_1 + piece_2)
    assert r3['message']['content'] == 'done.' and r3['finish_reason'] == 'stop'
    assert engine.calls == 3 and ep.segments == 1 and ep.ledger.turns == 1
    assert ep.ledger.messages == [U1, _a('answer = 42 and done.')]  # ledger keeps the RAW stream


def test_m9_whitespace_boundary_merged_suffix():
    rollout, engine, _, _ = _make([('answer = ', 'length'), ('42.', 'stop'), ('ok', 'stop')], merge_strips=True)
    ep = _ep([U1])
    _serve(rollout, ep, [U1])
    _serve(rollout, ep, [U1, _a('answer =')])
    reply = _serve(rollout, ep, [U1, _a('answer =42.'), U2])  # merged echo + environment suffix
    assert reply['message']['content'] == 'ok'
    assert ep.segments == 1 and ep.ledger.turns == 2
    assert ep.ledger.messages == [U1, _a('answer = 42.'), U2, _a('ok')]


# ------------------------------------------------------------------ token face

def test_t1_token_accounting():
    rollout, engine, template, tok = _make([('p1', 'length'), ('p2', 'stop')], token_face=True)
    ep = _ep([U1])
    prompt_ids = tok.encode(tok.apply_chat_template([U1], add_generation_prompt=True))
    _serve(rollout, ep, [U1])
    reply = _serve(rollout, ep, [U1, _a('p1')])
    assert reply['message']['content'] == 'p2'
    p1, p2 = tok.encode('p1'), tok.encode('p2')
    feature = ep.ledger.input_feature
    assert feature['input_ids'] == prompt_ids + p1 + p2
    input_order_labels = [-100] * len(prompt_ids) + p1 + p2
    assert feature['labels'] == input_order_labels[1:] + input_order_labels[:1]
    assert ep.ledger._logprobs == [-0.5] * (len(p1) + len(p2))
    assert ep.ledger.turns == 1 and ep.segments == 1
    assert ep.ledger.messages == [U1, _a('p1p2')]
    assert template.encode_calls == 1, 'continuation must generate from state, never re-encode'


def test_t2_no_reencode_crash():
    # A continuation must not re-encode an assistant-ending prompt (the template contract
    # raises); assert no raise and no second encode.
    rollout, engine, template, _ = _make([('p1', 'length'), ('p2', 'stop')], token_face=True)
    ep = _ep([U1])
    _serve(rollout, ep, [U1])
    _serve(rollout, ep, [U1, _a('p1')])
    assert template.encode_calls == 1 and engine.calls == 2


def test_t3_merged_suffix_token_bridge():
    rollout, engine, template, tok = _make([('p1', 'length'), ('p2', 'stop'), ('ok', 'stop')],
                                           token_face=True)
    ep = _ep([U1])
    prompt_len = len(tok.encode(tok.apply_chat_template([U1], add_generation_prompt=True)))
    _serve(rollout, ep, [U1])
    _serve(rollout, ep, [U1, _a('p1')])
    before = list(ep.ledger.input_feature['input_ids'])
    reply = _serve(rollout, ep, [U1, _a('p1p2'), U2])
    assert reply['message']['content'] == 'ok'
    feature = ep.ledger.input_feature
    assert len(feature['input_ids']) > len(before), 'the observation bridge must add tokens'
    # unshift to input order: prompt masked, p1+p2 trainable, bridge masked, ok trainable
    labels = feature['labels']
    input_order = [labels[-1]] + labels[:-1]
    p1, p2, ok = tok.encode('p1'), tok.encode('p2'), tok.encode('ok')
    bridge_len = len(feature['input_ids']) - prompt_len - len(p1) - len(p2) - len(ok)
    assert bridge_len > 0
    assert input_order == [-100] * prompt_len + p1 + p2 + [-100] * bridge_len + ok
    assert ep.ledger.turns == 2 and ep.segments == 1
    assert template.encode_calls == 1, 'merged suffix must observe, not re-encode'
    assert ep.ledger.messages == [U1, _a('p1p2'), U2, _a('ok')]


def _prompt_tokens(tokenizer):
    return len(tokenizer.encode(tokenizer.apply_chat_template([U1], add_generation_prompt=True)))


def test_t4_unfit_continuation_capped_to_the_room():
    """A continuation whose full budget overruns is capped to the room left and still generates (the
    tool loop's rule): 2 tokens of room after the banked 'p1' let 'p2' (stop) finish the turn, so the
    episode is not truncated and the merged turn reads 'p1p2'."""
    tokenizer = _CharTokenizer()
    rollout, engine, _, _ = _make([('p1', 'length'), ('p2', 'stop')], token_face=True,
                                  max_length=_prompt_tokens(tokenizer) + 4)
    ep = _ep([U1], max_tokens=64)
    _serve(rollout, ep, [U1])  # first turn capped to the 4-token room, banks 'p1' (2 tokens)
    assert ep.ledger.turns == 1
    reply = _serve(rollout, ep, [U1, _a('p1')])
    assert reply['message']['content'] == 'p2' and reply['finish_reason'] == 'stop'
    assert engine.calls == 2 and not ep.truncated
    assert ep.ledger.messages == [U1, _a('p1p2')]


def test_t4b_continuation_with_no_room_truncates():
    """No room at all (the banked turn already fills max_length) ends the episode truncated on what
    is recorded, without a generation."""
    tokenizer = _CharTokenizer()
    rollout, engine, _, _ = _make([('p1', 'length'), ('p2', 'stop')], token_face=True,
                                  max_length=_prompt_tokens(tokenizer) + 2)
    ep = _ep([U1], max_tokens=64)
    _serve(rollout, ep, [U1])  # 'p1' (2 tokens) fills the room exactly
    request = EndpointRequest(messages=[U1, _a('p1')], tools=[], params={})
    rollout._serve(ep, request)
    try:
        request.reply.result()
        raise AssertionError('continuation with no room must end the episode truncated')
    except RuntimeError as error:
        assert 'length limit' in str(error)
    assert ep.truncated and engine.calls == 1
    assert ep.ledger.messages == [U1, _a('p1')], 'the banked turn survives truncation'


def test_t5_continuation_retry_token():
    rollout, engine, template, _ = _make([('p1', 'length'), ('p2', 'stop')], token_face=True)
    ep = _ep([U1])
    _serve(rollout, ep, [U1])
    first = _serve(rollout, ep, [U1, _a('p1')])
    again = _serve(rollout, ep, [U1, _a('p1')])
    assert again == first
    assert engine.calls == 2 and template.encode_calls == 1
    assert ep.ledger.turns == 1 and ep.segments == 1


def test_t6_normal_two_turn_token():
    rollout, engine, template, _ = _make([('ok', 'stop'), ('ok2', 'stop')], token_face=True)
    ep = _ep([U1])
    _serve(rollout, ep, [U1])
    _serve(rollout, ep, [U1, _a('ok'), U2])
    assert ep.ledger.turns == 2 and ep.segments == 1 and template.encode_calls == 1
    assert ep.ledger.messages == [U1, _a('ok'), U2, _a('ok2')]


def test_t7_whitespace_boundary_token():
    # Token face of the whitespace-boundary case: the second continuation must not re-encode
    # an assistant-ending prompt.
    rollout, engine, template, tok = _make([('answer = ', 'length'), ('42 and ', 'length'), ('done.', 'stop')],
                                           token_face=True, merge_strips=True)
    ep = _ep([U1])
    prompt_ids = tok.encode(tok.apply_chat_template([U1], add_generation_prompt=True))
    _serve(rollout, ep, [U1])
    _serve(rollout, ep, [U1, _a('answer =')])
    reply = _serve(rollout, ep, [U1, _a('answer =42 and')])
    assert reply['message']['content'] == 'done.'
    pieces = tok.encode('answer = ') + tok.encode('42 and ') + tok.encode('done.')
    assert ep.ledger.input_feature['input_ids'] == prompt_ids + pieces
    assert ep.ledger.turns == 1 and ep.segments == 1 and template.encode_calls == 1
    assert ep.ledger.messages == [U1, _a('answer = 42 and done.')]



# ------------------------------------------------ tool-loop budget truncation


class _WriteTool(Tool):
    """A single-episode file writer: the model's tool call lands as one recorded turn."""

    def __call__(self, tool_name, arguments):
        return 'ok'

    def tool_info(self):
        return {'function': {'name': 'write', 'description': 'write a file'}}


class _ToolTemplate(_FakeTemplate):
    """A template whose every ``CALL`` generation is one write tool call; anything else is plain text."""

    def parse_tool_call(self, decoded):
        return [{'function': {'name': 'write', 'arguments': {}}}] if 'CALL' in decoded else []


def _tool_rollout(engine, template, max_length, max_tokens=64):
    """A tool-loop episode ready for ``_tool_step``: ledger open, tools bound, budget set."""
    rollout = MultiTurnRollout(response_callback=engine, template=template,
                               tool_manager=ToolManager([_WriteTool()]), max_turns=8,
                               max_trajectory_tokens=max_length)
    ep = _ep([U1], max_tokens=max_tokens)
    ep.ledger = rollout._new_ledger(ep.episode_id)
    ep.ledger.open(ep.trajectory)
    ep.tool_manager = rollout._episode_tools(ep.episode_id)
    ep.budget = rollout.max_turns
    return rollout, ep


def test_tool_loop_banked_turn_capped_not_truncated():
    """A tool-loop turn reached after a natural-stop turn attempts the next turn with a capped
    budget instead of flagging a complete reply truncated. Turn 1 writes a complete page via a
    tool (stop='stop'); turn 2's full budget no longer fits under max_length but room remains, so
    the model is allowed to finish naturally -> not truncated. Reverting to pre-emptive truncation
    on a banked unfit turn ends the episode at turn 1 (truncated=True, engine.calls==1) and fails."""
    tokenizer = _CharTokenizer()
    template = _ToolTemplate(tokenizer)
    prompt_len = len(tokenizer.encode(tokenizer.apply_chat_template([U1], add_generation_prompt=True)))
    max_tokens = 64
    # Turn 1 fits exactly (prompt + max_tokens == max_length, unfit is strict >); after the tool
    # observation is appended, turn 2's full budget overruns but a positive room remains.
    template.max_length = prompt_len + max_tokens
    engine = _Engine([('CALL', 'stop'), ('done', 'stop')], token_face=True, tokenizer=tokenizer)
    rollout, ep = _tool_rollout(engine, template, template.max_length, max_tokens)

    rollout._tool_step(ep)  # turn 1: write the page via the tool, stop naturally
    assert ep.ledger.turns == 1 and ep.stop_reason == 'stop' and not ep.truncated
    assert ep.ledger.unfit(ep.params), 'turn 2 full budget must overrun so the cap path is exercised'

    rollout._tool_step(ep)  # turn 2: capped attempt, model finishes naturally
    assert engine.calls == 2, 'a banked turn must attempt a capped next turn, not end pre-emptively'
    assert not ep.truncated, 'a naturally completed reply is not truncated'
    assert ep.stop_reason == 'stop'


def test_tool_loop_completion_overflow_ends_truncated_not_crash():
    """A banked turn whose served completion re-tokenizes past max_length raises MaxLengthError
    from the sampler; the tool loop must end the episode truncated on the recorded turns rather
    than propagate the error and crash the driver. Reverse: without the MaxLengthError handler
    the error propagates out of _tool_step (the driver stops and drops the remaining prompts)."""
    from twinkle.template.contract.types import MaxLengthError

    class _OverflowEngine(_Engine):
        def __call__(self, view, state, params):
            if self.calls >= 1:
                raise MaxLengthError('appended completion exceeds max_length under delete truncation strategy')
            return super().__call__(view, state, params)

    tokenizer = _CharTokenizer()
    template = _ToolTemplate(tokenizer)
    template.max_length = 4096
    engine = _OverflowEngine([('CALL', 'stop')], token_face=True, tokenizer=tokenizer)
    rollout, ep = _tool_rollout(engine, template, template.max_length)

    rollout._tool_step(ep)  # turn 1: tool call, stop naturally
    assert ep.ledger.turns == 1 and not ep.truncated
    rollout._tool_step(ep)  # turn 2: completion overflow -> graceful truncation, no raise
    assert ep.truncated and ep.stop_reason == 'length'
    assert engine.calls == 1, 'the overflow turn raised before banking a second generation'


# ------------------------------------------- mid-episode appended system (fix1)

SYS = {'role': 'system', 'content': 'new developer instruction'}


def test_a6_midepisode_system_appended_opens_fresh_segment():
    """fix1: a system message appended after ep.sent (a responses `developer` item the endpoint
    maps to system) collapses into the head on re-render, so render_delta refuses the append.
    _serve must read it as a rewrite (extends=False) and open a fresh segment, not crash."""
    rollout, engine, template, _ = _make([('ok', 'stop'), ('ok2', 'stop')], token_face=True)
    ep = _ep([U1])
    _serve(rollout, ep, [U1])  # ep.sent = [U1, ok]; segment 1
    assert ep.segments == 1 and template.encode_calls == 1
    reply = _serve(rollout, ep, [U1, _a('ok'), SYS, U2])  # prefix extends, but delta carries system
    assert reply['message']['content'] == 'ok2'
    assert ep.segments == 2, 'appended system must swap in a fresh segment, not extend'
    assert template.encode_calls == 2, 'the fresh segment re-encodes from the head'
    assert engine.calls == 2
    assert ep.ledger.messages == [U1, _a('ok'), SYS, U2, _a('ok2')]


def test_a11_without_guard_midepisode_system_raises(monkeypatch):
    """Reverse control for fix1: revert the `and not appended_system` guard in _serve (test-local
    source revert, product untouched); the same request then extends and render_delta raises."""
    import twinkle_agentic.rollout.multi_turn as mt

    src = inspect.getsource(mt._AgentProgramMixin._serve)
    marker = ' and not appended_system'
    assert marker in src, 'fix1 guard absent from product source; the reverse control cannot be installed'
    namespace = dict(vars(mt))
    exec(compile(textwrap.dedent(src.replace(marker, '')), '<reverted _serve>', 'exec'), namespace)
    reverted = namespace['_serve']
    monkeypatch.setattr(mt._AgentProgramMixin, '_serve', reverted)
    assert mt.MultiTurnRollout._serve is reverted, 'reverse control not installed'

    rollout, _, _, _ = _make([('ok', 'stop'), ('ok2', 'stop')], token_face=True)
    ep = _ep([U1])
    _serve(rollout, ep, [U1])
    with pytest.raises(ValueError, match='render_delta cannot append a system message'):
        _serve(rollout, ep, [U1, _a('ok'), SYS, U2])
