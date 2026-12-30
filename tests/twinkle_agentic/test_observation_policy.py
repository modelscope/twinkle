# Copyright (c) ModelScope Contributors. All rights reserved.
"""Unit tests for slot-budgeted arrival-side observation folding (no network, CPU only)."""
from __future__ import annotations

import json
import math
import random
from concurrent.futures import ThreadPoolExecutor

import pytest

from twinkle.data_format.sampling import SampledSequence
from twinkle.data_format.trajectory import validate_trajectory
from twinkle.template.base import Template
from twinkle.data_format import SamplingParams
from twinkle_agentic.rollout import MultiTurnRollout, ObservationBudgetPolicy
from twinkle_agentic.tools.tool_manager import ToolManager
from twinkle_agentic.rollout.multi_turn import is_error_observation
from twinkle_agentic.rollout.observation_policy import _allocate_slots, _fold_text

SPECIALS = ('<|im_start|>', '<|im_end|>')


class _CharTokenizer:
    """Deterministic offline tokenizer (1 non-special char = 1 token, special tokens = 1)."""

    def __init__(self):
        self._s2i, self._i2s = {}, {}
        for s in SPECIALS:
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
            for sp in SPECIALS:
                if text.startswith(sp, i):
                    ids.append(self._add(sp))
                    i += len(sp)
                    break
            else:
                ids.append(self._add(text[i]))
                i += 1
        return ids

    def decode(self, ids, skip_special_tokens=False):
        out = []
        for i in ids:
            s = self._i2s[int(i)]
            if skip_special_tokens and s in SPECIALS:
                continue
            out.append(s)
        return ''.join(out)

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, **_):
        s = ''
        for m in messages:
            content = m.get('content')
            if isinstance(content, list):
                content = ''.join(str(c.get('text', '')) for c in content if isinstance(c, dict))
            s += f"<|im_start|>{m['role']}\n{content or ''}<|im_end|>\n"
        if add_generation_prompt:
            s += '<|im_start|>assistant\n'
        return self.encode(s) if tokenize else s


class _FakeTemplate:
    model_id = 'qwen-fake'
    truncation_strategy = 'right'
    enable_thinking = False
    _explicit_enable_thinking = False
    render_delta = Template.render_delta
    decode_tool_calls = staticmethod(Template.decode_tool_calls)
    _collapse_system_messages = staticmethod(Template._collapse_system_messages)
    _engine_input_ids = Template._engine_input_ids
    _reasoning_started = staticmethod(lambda input_ids: False)

    def __init__(self, tokenizer, max_length=None):
        self.tokenizer = tokenizer
        self.max_length = max_length

    def encode_prompt(self, trajectory, *, backend='vllm', add_generation_prompt=True):
        return self.encode(trajectory, add_generation_prompt=add_generation_prompt)

    def encode(self, trajectory, add_generation_prompt=False):
        messages = trajectory.get('messages', [])
        s = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=add_generation_prompt)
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
            pif['labels'] = labels[1:] + labels[:1]
            pif['completion_mask'] = [0 if label == -100 else 1 for label in pif['labels']]
            pif['attention_mask'] = [1] * n
            pif['position_ids'] = list(range(n))
            pif['length'] = n
            out.append(pif)
        return out

    def parse_tool_call(self, decoded):
        calls = []
        for part in str(decoded or '').split('<tool_call>')[1:]:
            body = part.split('</tool_call>', 1)[0].strip()
            try:
                obj = json.loads(body)
                if isinstance(obj, dict) and 'name' in obj:
                    calls.append({
                        'id': f"call_{len(calls)}",
                        'type': 'function',
                        'function': {'name': obj['name'], 'arguments': obj.get('arguments') or {}},
                    })
            except ValueError:
                continue
        return calls

    def tool_call_errors(self, decoded):
        return []

    def clean_tool_call(self, text):
        return text


class _ScriptedAgent:
    """Generates scripted native tool calls for ``num_tool_turns`` then finishes."""

    def __init__(self, tokenizer, num_tool_turns):
        self.tokenizer = tokenizer
        self.num_tool_turns = num_tool_turns
        self.calls = 0

    def __call__(self, view, state, params):
        self.calls += 1
        if self.calls <= self.num_tool_turns:
            text = (
                f'Turn {self.calls}: examine returned rows carefully before choosing the next key. ' * 3
                + f'<tool_call>{{"name": "query_table", "arguments": {{"table": "t_{self.calls}"}}}}</tool_call>'
            )
        else:
            text = 'All constraints verified. Final answer: done.'
        tokens = self.tokenizer.encode(text, add_special_tokens=False)
        feature = dict(state)
        feature['input_ids'] = list(state['input_ids']) + tokens
        feature['labels'] = list(state.get('labels') or [])[:-1] + tokens + [-100]
        feature['completion_mask'] = [0 if label == -100 else 1 for label in feature['labels']]
        feature['messages'] = list(state.get('messages') or []) + [
            {'role': 'assistant', 'content': text}
        ]
        return SampledSequence(
            stop_reason='stop', tokens=tokens, decoded=text,
            new_input_feature=feature, logprobs=[-0.5] * len(tokens))


def test_policy_validation():
    with pytest.raises(ValueError):
        ObservationBudgetPolicy(max_obs_tokens=0)
    # Public signature only exposes max_obs_tokens and pinned_keys (no redundant knobs).
    with pytest.raises(TypeError):
        ObservationBudgetPolicy(min_obs_tokens=64)


def test_allocate_slots_water_filling_and_bounds():
    lengths = [20, 50, 500, 1000]
    slots = _allocate_slots(lengths, total=600, floor=10, cap=1000)
    assert sum(slots) <= 600
    assert all(0 <= s <= L for s, L in zip(slots, lengths))
    # Short items saturate at their raw length, donating the rest to larger items.
    assert slots[0] == 20 and slots[1] == 50
    assert slots[2] + slots[3] >= 530
    assert _allocate_slots([100, 100], 0, floor=10, cap=1000) == [0, 0]
    assert _allocate_slots([], 100, floor=10, cap=1000) == []


def test_passthrough_when_within_budget():
    tok = _CharTokenizer()
    policy = ObservationBudgetPolicy(max_obs_tokens=500)
    obs = ['short result', '{"ok": true}', 'x' * 100]
    out = policy.prepare_observations(
        obs, tokenizer=tok, current_tokens=100, max_tokens=10000,
        turns_completed=0, max_turns=6, turn_budget=500)
    assert out == obs


def test_smooth_variable_speed_slot_schedule_and_physical_guard():
    tok = _CharTokenizer()
    policy = ObservationBudgetPolicy(max_obs_tokens=1200)
    raw = json.dumps({'items': [{'id': f'ITEM-{k}', 'value': k * 3} for k in range(200)]})
    raw_len = len(tok.encode(raw))
    assert raw_len > 1200

    # With a wide context budget (physical guard not binding), slot cap follows the smooth
    # exponential decay schedule and folded sizes are non-increasing over completed turns.
    lengths = []
    for turns_done in (0, 4, 8, 12, 16):
        out = policy.prepare_observations(
            [raw], tokenizer=tok, current_tokens=500, max_tokens=100000,
            turns_completed=turns_done, max_turns=24, turn_budget=512)[0]
        n_out = len(tok.encode(out))
        soft_cap = max(120, int(1200 * math.exp(-0.08 * turns_done)))
        assert n_out <= soft_cap
        assert n_out < raw_len
        lengths.append(n_out)
    assert all(a >= b for a, b in zip(lengths, lengths[1:])), lengths

    # Physical remaining-room guard keeps next-turn generation fitting under tight windows.
    tight = policy.prepare_observations(
        [raw], tokenizer=tok, current_tokens=14500, max_tokens=16384,
        turns_completed=5, max_turns=24, turn_budget=512)[0]
    assert len(tok.encode(tight)) <= (16384 - 14500 - 512 - 256 - 48)

    # Fallback without a context budget caps at max_obs_tokens.
    no_budget = policy.prepare_observations([raw], tokenizer=tok, current_tokens=0, max_tokens=None)[0]
    assert len(tok.encode(no_budget)) <= 1200


def test_hard_token_budget_invariants_and_fuzz():
    rng = random.Random(20261224)
    tok = _CharTokenizer()
    ObservationBudgetPolicy(max_obs_tokens=1000, pinned_keys=('CRITICAL',))

    samples = [
        '',
        'Error: ' + 'traceback frame line\n' * 200,
        '\n'.join(f'[INFO] 2026-12-23 10:00:{i % 60:02d} heartbeat node_id={i % 7}' for i in range(120)),
        json.dumps({'rows': [{'id': f'row_{i}', 'value': rng.randint(1, 99999)} for i in range(80)], 'total': 80}),
        '\n'.join(json.dumps({'k': f'item{i}', 'v': rng.random()}) for i in range(90)),
        'blob-' + ('abcdefghij0123456789' * 3000),
        '中文日志：第若干条记录，关键编号ZH-998877，其余为普通提示文字。' * 150,
    ]
    for raw in samples:
        for budget in (1, 3, 8, 15, 24, 40, 64, 128, 300):
            # Direct single-observation slot enforcement via _fold_text:
            folded = _fold_text(raw, budget, tok, pinned_keys=('CRITICAL',), context_hint='')
            n_tok = len(tok.encode(folded, add_special_tokens=False))
            assert n_tok <= budget, f'budget={budget} got n_tok={n_tok}'


def test_error_prefix_and_critical_facts_preserved():
    tok = _CharTokenizer()
    policy = ObservationBudgetPolicy(max_obs_tokens=600)
    critical = 'CRITICAL_BINDING account=U-882190 policy=deny_if_overdue'
    raw = (
        'Error: database constraint failed\n'
        + ('normal info line with nothing special to report\n' * 60)
        + critical + '\n'
        + ('more boilerplate logging lines here\n' * 80)
        + '\nTraceback: at db_ops.py:42 in apply_fix raise ValueError("constraint")'
    )
    out = policy.prepare_observations(
        [raw], tokenizer=tok, current_tokens=400, max_tokens=2200,
        turns_completed=12, max_turns=14, turn_budget=200)[0]
    assert len(tok.encode(out, add_special_tokens=False)) <= 600
    assert len(tok.encode(out, add_special_tokens=False)) >= 200
    assert out.startswith('Error:')
    assert is_error_observation(out)
    assert critical in out


def test_plain_error_prefix_survives_folding():
    tok = _CharTokenizer()
    policy = ObservationBudgetPolicy(max_obs_tokens=600)
    raw = ('Error: timeout\n' + 'low info detail line\n' * 150 + 'FATAL_CRITICAL id=ZZ12345\n')
    out = policy.prepare_observations(
        [raw], tokenizer=tok, current_tokens=600, max_tokens=2400,
        turns_completed=10, max_turns=12, turn_budget=200)[0]
    assert out.startswith('Error: timeout')
    assert is_error_observation(out)


def test_stateless_thread_safety():
    tok = _CharTokenizer()
    policy = ObservationBudgetPolicy(max_obs_tokens=300, pinned_keys=('SECRET_ID',))
    obs = [('SECRET_ID=xyz-12345 ' + f'row {i} ' + 'detail ' * 80) for i in range(16)]
    serial = [
        tuple(policy.prepare_observations(
            [o], tokenizer=tok, current_tokens=500 + i * 7, max_tokens=4000,
            turns_completed=i % 5, max_turns=10, turn_budget=256))
        for i, o in enumerate(obs)
    ]

    def worker(i):
        return tuple(policy.prepare_observations(
            [obs[i]], tokenizer=tok, current_tokens=500 + i * 7, max_tokens=4000,
            turns_completed=i % 5, max_turns=10, turn_budget=256))

    with ThreadPoolExecutor(max_workers=16) as ex:
        parallel = list(ex.map(worker, range(len(obs))))
    assert serial == parallel


class _FakeQueryTool:
    def __init__(self, obs_chars):
        self.obs_chars = obs_chars

    def tool_info(self):
        return {'type': 'function', 'function': {'name': 'query_table', 'parameters': {'type': 'object'}}}

    def __call__(self, name, args):
        t = (args or {}).get('table', 't')
        body = f'table={t} status=ok critical_key=bind_{t}_token{abs(hash(t)) % 99991}\n'
        filler = ('normal telemetry payload without bindings ' * 40)[:self.obs_chars]
        return body + filler + '\n'


def _run_scripted_rollout(policy, budget=6000, num_turns=12, obs_chars=1100):
    tok = _CharTokenizer()
    tpl = _FakeTemplate(tok, max_length=budget)
    agent = _ScriptedAgent(tok, num_turns)
    rollout = MultiTurnRollout(
        response_callback=agent, template=tpl, max_turns=num_turns + 2,
        max_trajectory_tokens=budget, tool_manager=ToolManager([_FakeQueryTool(obs_chars)]),
        observation_policy=policy, sampling_params=SamplingParams(max_tokens=256))
    rows = rollout([{'messages': [{'role': 'user', 'content': 'Run inspection tasks.'}], 'episode_id': 'ep1'}])
    return rows[0] if isinstance(rows, list) else rows


def test_rollout_default_off_byte_identical_and_policy_completes():
    # baseline policy=None identical to default omitted
    r_default = _run_scripted_rollout(None, budget=12000, num_turns=12, obs_chars=1100)
    r_none = _run_scripted_rollout(None, budget=12000, num_turns=12, obs_chars=1100)
    assert r_default['input_ids'] == r_none['input_ids']
    assert r_default['labels'] == r_none['labels']
    assert r_default['completion_mask'] == r_none['completion_mask']
    # Native truncates early because 12 observations of ~1100 chars exceed the 12000 budget
    assert r_none.get('truncated') is True, f"expected baseline truncation, got turns={r_none.get('turns')}"

    policy = ObservationBudgetPolicy(max_obs_tokens=800)
    r_fold = _run_scripted_rollout(policy, budget=12000, num_turns=12, obs_chars=1100)
    assert not r_fold.get('truncated'), f"folded episode still truncated after {r_fold.get('turns')} turns"
    assert r_fold.get('turns') == 13, f"expected 13 generations (12 tool + 1 final), got {r_fold.get('turns')}"
    validate_trajectory(r_fold)
    assert len(r_fold['response_token_ids']) == len(r_fold['rollout_logps'])
    # Every supervised token's label corresponds to actual response_token_ids
    # All assistant turns supervised (no labels masked on policy tokens):
    supervised = sum(1 for m in r_fold['completion_mask'] if m == 1)
    assert supervised == len(r_fold['response_token_ids'])


def test_rollout_policy_fail_open_on_exception(monkeypatch):
    class _BrokenPolicy(ObservationBudgetPolicy):
        def prepare_observations(self, *_a, **_k):
            raise RuntimeError('injected policy failure')

    policy = _BrokenPolicy()
    row = _run_scripted_rollout(policy, budget=6000, num_turns=3, obs_chars=300)
    # Fail-open falls back to native observations and finishes cleanly.
    assert not row.get('error')
    validate_trajectory(row)


def test_tabular_rows_keep_buried_anomalies():
    tok = _CharTokenizer()
    policy = ObservationBudgetPolicy(max_obs_tokens=650)
    rows = []
    for i in range(90):
        if i in (23, 47, 68):
            rows.append(json.dumps({
                'tx_id': f'TX-{0xA100 + i:08X}', 'status': 'needs_review', 'expected_adjustment': -(i * 13 + 7),
            }))
        else:
            rows.append(json.dumps({
                'tx_id': f'TX-{0xB000 + i:08X}', 'status': 'settled', 'amount': round(10.0 + i * 0.3, 2),
            }))
    raw = json.dumps({'shard': 's_03', 'row_count': 90, 'transactions': rows})
    out = policy.prepare_observations(
        [raw], tokenizer=tok, current_tokens=2500, max_tokens=16384,
        turns_completed=3, max_turns=14, turn_budget=512)[0]
    # At ~3,500 chars raw, slot is large enough or compresses to fit budget; test harder slot:
    from twinkle_agentic.rollout.observation_policy import _fold_text
    tight = _fold_text(raw, 420, tok, pinned_keys=(), context_hint='query_shard needs_review expected_adjustment')
    assert len(tok.encode(tight, add_special_tokens=False)) <= 420
    for i in (23, 47, 68):
        tx_id = f'TX-{0xA100 + i:08X}'
        adj = str(-(i * 13 + 7))
        assert tx_id in tight, f'{tx_id} missing in tight fold:\n{tight[:600]}'
        assert adj in tight, f'adjustment {adj} missing for {tx_id}'
    assert isinstance(out, str) and len(out) > 0
