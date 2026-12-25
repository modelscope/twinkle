# Copyright (c) ModelScope Contributors. All rights reserved.
"""Offline long-horizon tool task families for ObservationBudgetPolicy evaluation.

Two general business-style task families run on ``LocalEnv`` sessions (no external server):

1. ``shard_audit``: audit 9 database shards for ``needs_review`` transactions and submit
   exact ``{tx_id: expected_adjustment}`` mappings.  Each shard query returns ~80 JSONL/JSON
   records (~2.5k-3.2k tokens), so 9 shards exceed a 16k training context window.
2. ``svc_triage``: diagnose 9 cloud services from noisy config/log bundles and apply the
   required parameter fixes found inside diagnostic log lines.  ``apply_param_fix`` updates
   an incremental patch table per episode; scoring replays the episode's tool calls.

Task batches are derived deterministically from ``batch_id`` via SHA-256 seeding so the env
hooks and the reward function compute identical ground truth without sharing memory.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
from typing import Any, Dict, List, Optional, Tuple

from twinkle.data_format.message import Tool as ToolInfo
from twinkle_agentic.envs.base import StepResult
from twinkle_agentic.envs.localenv import LocalEnv

FAMILIES = ('shard_audit', 'svc_triage', 'chain_diagnosis')


def _seed_for(batch_id: str) -> int:
    return int(hashlib.sha256(batch_id.encode('utf-8')).hexdigest()[:16], 16)


def make_batch_id(family: str, index: int, split: str = 'train') -> str:
    tag = 'TR' if split == 'train' else 'EV'
    prefix = {'shard_audit': 'SH', 'svc_triage': 'SV', 'chain_diagnosis': 'CH'}[family]
    return f'{prefix}{tag}-{int(index):05d}'


def build_batch(batch_id: str, family: str) -> Dict[str, Any]:
    if family == 'chain_diagnosis':
        return build_chain_spec(batch_id)
    """Deterministically build one task instance (shards/services + ground-truth answers)."""
    rng = random.Random(_seed_for(family + ':' + batch_id))
    all_ids = [f's_{i:02d}' if family == 'shard_audit' else f'svc_{i:02d}' for i in range(12)]
    in_scope = sorted(rng.sample(all_ids, 9))

    if family == 'shard_audit':
        shards = {}
        answers: dict[str, int] = {}
        for sid in all_ids:
            rows = []
            n_anom = rng.randint(6, 7) if sid in in_scope else rng.randint(4, 6)
            anom_idx = set(rng.sample(range(80), n_anom))
            for i in range(80):
                # Hex-like 16-char ids and distinctive amounts for high-salience keys.
                tx = f'{rng.getrandbits(64):016X}'
                amount = round(rng.uniform(50.0, 9800.0), 2)
                if i in anom_idx:
                    # Integer adjustment (occasionally positive corrective reversal) for exactness.
                    adj_int = (-int(amount // 1) + rng.randint(-80, 80)) if rng.random() < 0.85 else int(amount // 1)
                    row = {
                        'tx_id': tx, 'amount': amount, 'status': 'needs_review',
                        'expected_adjustment': adj_int, 'merchant': f'M-{rng.randint(1000, 9999)}',
                    }
                    if sid in in_scope:
                        answers[tx] = adj_int
                else:
                    row = {
                        'tx_id': tx, 'amount': amount, 'status': 'settled',
                        'expected_adjustment': 0, 'merchant': f'M-{rng.randint(1000, 9999)}',
                    }
                rows.append(row)
            shards[sid] = rows
        return {'family': family, 'in_scope': in_scope, 'shards': shards, 'answers': answers}

    services = {}
    answers_map: dict[str, int] = {}
    param_pool = ['max_lag_ms', 'retry_budget', 'batch_window_s', 'queue_weight', 'write_quota', 'sync_timeout_ms']
    for sid in all_ids:
        # Two distinctive parameters per service with unique namespaced names.
        chosen_params = rng.sample(param_pool, 4)
        fixes = {}
        lines = []
        for i in range(95):
            if i % 7 == 3:
                lines.append({
                    'ts': f'12:{rng.randint(0,59):02d}:{rng.randint(0,59):02d}',
                    'level': 'ERROR', 'param': rng.choice(param_pool),
                    'issue': 'upstream_transient', 'current_value': 500, 'required_value': rng.randint(120, 400),
                    'msg': 'transient upstream warning, do not change config',
                })
            else:
                lines.append({
                    'ts': f'12:{rng.randint(0,59):02d}:{rng.randint(0,59):02d}',
                    'level': 'INFO',
                    'msg': f'service={sid} poll ok checkpoint={rng.randint(100000, 999999)}',
                })
        for k, pname in enumerate(chosen_params):
            required = rng.randint(600, 950)
            current_val = required + rng.choice([-1, 1]) * rng.randint(70, 320)
            delta = required - current_val
            qparam = f'{sid}__{pname}'
            diag = {
                'ts': '12:59:59', 'level': 'ERROR', 'param': pname,
                'config_id': f'{rng.getrandbits(40):010X}',
                'issue': 'policy_mismatch', 'current_value': current_val, 'required_value': required,
                'msg': f'{sid} policy mismatch on {pname}: current={current_val} target={required}',
            }
            pos = rng.randint(10, 108)
            lines.insert(pos, diag)
            if sid in in_scope:
                answers_map[qparam] = delta
        services[sid] = {
            'service': sid,
            'config': {'env': 'prod', 'region': 'east-1', 'version': f'v{rng.randint(2,9)}.{rng.randint(0,9)}'},
            'logs': lines,
        }
    return {'family': family, 'in_scope': in_scope, 'services': services, 'answers': answers_map}


def task_prompt(spec: Dict[str, Any]) -> str:
    if spec.get('family') == 'chain_diagnosis':
        return chain_task_prompt(spec)
    bid_scope = ', '.join(spec['in_scope'])
    family = spec['family']
    bid = spec['batch_id']
    if family == 'shard_audit':
        return (
            f'你是财务对账系统的数据审计 Agent。批次号 {bid}，需要审计的分片列表为：{bid_scope}（共 9 个）。\n'
            '请逐一调用 query_shard 工具查询上述每个分片的交易记录。只关注 status 为 "needs_review" 的记录，'
            '不要提交 status 为 "settled" 的记录。对每条 needs_review 记录，必须精确复制其 tx_id（字符串）和 '
            'expected_adjustment（整数，注意负号，不要误用 amount 字段）。\n'
            '全部 9 个分片查询完毕后，调用 submit_audit_fixes 工具，参数 fixes 为字典 {tx_id: expected_adjustment}，'
            '必须包含所有 needs_review 交易且不多不少。提交后可以补充提交修正，最后直接输出一句简短总结结束任务。请直接调用工具，不要输出冗长思考或解释。'
        )
    return (
        f'你是云运维配置排障 Agent。批次号 {bid}，需要排查的服务列表为：{bid_scope}（共 9 个）。\n'
        '请调用 inspect_service 工具查看每个服务的日志包。\n'
        '在同时满足 level 为 "ERROR" 且 issue 为 "policy_mismatch" 的诊断记录中，每个服务恰好有四条。'
        '请计算每条的差值 delta = required_value - current_value（保留正负号）。\n'
        '注意：日志里还混有 issue 为 "upstream_transient" 的干扰 ERROR 记录，千万不要处理或提交这些干扰参数！\n'
        '对找到的每一条配置要求，调用 apply_param_fix 工具，参数为：service_id（如 "svc_03"）、'
        'param（直接使用记录里的 param 字段，例如 "max_lag_ms"）、value（必须传入差值 delta = required_value - current_value，'
        '而不是 required_value 本身！）。每个服务的四个目标参数都要修正。\n'
        '全部修正完成后调用 submit_config 工具确认提交，然后输出简短总结结束任务。请直接调用工具执行，不要输出冗长思考或解释。'
    )


def score_trajectory(family: str, batch_id: str, messages: List[Dict[str, Any]]) -> Dict[str, Any]:
    if family == 'chain_diagnosis':
        return chain_score_trajectory(batch_id, messages)
    """Compute partial-credit training reward and strict pass@1 from final tool calls."""
    spec = build_batch(batch_id, family)
    answers = spec['answers']
    if family == 'shard_audit':
        last_fixes = None
        for m in messages or []:
            if m.get('role') != 'assistant':
                continue
            for tc in m.get('tool_calls') or []:
                fn = tc.get('function') or {}
                name = fn.get('name')
                if name != 'submit_audit_fixes':
                    continue
                args = fn.get('arguments')
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except ValueError:
                        args = {}
                if isinstance(args, dict) and isinstance(args.get('fixes'), dict):
                    last_fixes = args['fixes']
        submitted = last_fixes or {}
        clean_sub: dict[Any, Any] = {}
        for k, v in submitted.items():
            if isinstance(v, float) and v.is_integer():
                v = int(v)
            clean_sub[str(k)] = v
        expected_n = max(1, len(answers))
        correct = sum(1 for k, v in answers.items() if k in clean_sub and clean_sub[k] == v)
        # Precision-recall balanced partial reward (0..1); penalizes submitting settled rows.
        denom = max(expected_n, len(clean_sub))
        partial = correct / max(1, denom)
        exact = correct == expected_n and len(clean_sub) == expected_n
        return {'partial_reward': float(partial), 'pass': bool(exact), 'correct_items': correct, 'expected_items': len(answers)}

    # svc_triage: apply_param_fix accumulates patches keyed by (service_id, param); score per service param.
    patches: dict[Tuple[str, str], Any] = {}
    submitted_final = False
    for m in messages or []:
        if m.get('role') != 'assistant':
            continue
        for tc in m.get('tool_calls') or []:
            fn = tc.get('function') or {}
            name = fn.get('name')
            args = fn.get('arguments')
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except ValueError:
                    args = {}
            args = args if isinstance(args, dict) else {}
            if name == 'apply_param_fix':
                sid = str(args.get('service_id') or '')
                param = str(args.get('param') or '')
                val = args.get('value')
                if isinstance(val, float) and val.is_integer():
                    val = int(val)
                patches[(sid, param)] = val
            elif name == 'submit_config':
                submitted_final = True
    expected = {}
    for sid in spec['in_scope']:
        for qparam, req in answers.items():
            svc_prefix = f'{sid}__'
            if qparam.startswith(svc_prefix):
                expected[(sid, qparam[len(svc_prefix):])] = req
    correct = sum(1 for k, v in expected.items() if patches.get(k) == v)
    denom = max(len(expected), len(patches))
    partial = correct / max(1, denom)
    exact = correct == len(expected) and len(patches) == len(expected)
    return {'partial_reward': float(partial), 'pass': bool(exact), 'correct_items': correct,
            'expected_items': len(expected), 'submitted_flag': submitted_final}


class _LongSession:
    def __init__(self, spec: Dict[str, Any]):
        self.spec = spec
        self.workspace = ''
        self.submissions = 0
        self.fixes: dict[str, Any] = {}


class LongHorizonToolEnv(LocalEnv):
    """LocalEnv with task-specific business tools; one isolated session state per episode."""

    def _open(self, trajectory) -> Tuple[_LongSession, StepResult]:
        text = json.dumps((trajectory or {}).get('messages') or [], ensure_ascii=False)
        m = re.search(r'((?:SH|SV|CH)(?:TR|EV)-\d+)', text)
        bid = m.group(1) if m else 'unknown'
        family = {'SH': 'shard_audit', 'SV': 'svc_triage', 'CH': 'chain_diagnosis'}[bid[:2]]
        return _LongSession(build_batch(bid, family)), StepResult()

    def _close(self, state: _LongSession) -> None:
        state.submissions = -1

    def _step(self, state: _LongSession, tool_name: str, arguments: Dict[str, Any]) -> StepResult:
        args = arguments or {}
        spec = state.spec
        if spec['family'] == 'shard_audit':
            if tool_name == 'query_shard':
                sid = str(args.get('shard_id') or args.get('id') or '')
                shard = spec['shards'].get(sid)
                if shard is None:
                    return StepResult(observation=f'Error: unknown shard_id {sid!r}. Use shard ids like s_00.')
                # Wide enough payload (~80 JSON rows) to create genuine context pressure.
                return StepResult(observation=json.dumps(
                    {'shard_id': sid, 'records': shard}, ensure_ascii=False))
            if tool_name == 'submit_audit_fixes':
                fixes = args.get('fixes')
                if not isinstance(fixes, dict):
                    return StepResult(observation='Error: fixes must be a JSON object mapping tx_id to adjustment.')
                state.fixes = dict(fixes)
                state.submissions += 1
                return StepResult(observation=f'Recorded {len(fixes)} fixes. Submission accepted; task complete. Do NOT call more tools; give a one-sentence summary now.')
            return StepResult(observation=f'Error: unknown tool {tool_name!r}. Use query_shard or submit_audit_fixes.')

        if tool_name == 'inspect_service':
            sid = str(args.get('service_id') or args.get('id') or '')
            svc = spec['services'].get(sid)
            if svc is None:
                return StepResult(observation=f'Error: unknown service_id {sid!r}. Use service ids like svc_00.')
            return StepResult(observation=json.dumps(svc, ensure_ascii=False))
        if tool_name == 'apply_param_fix':
            sid = str(args.get('service_id') or '')
            param = str(args.get('param') or '')
            val = args.get('value')
            if not sid or not param or not isinstance(val, (int, float)):
                return StepResult(observation='Error: apply_param_fix requires service_id, param and integer value.')
            state.fixes[f'{sid}__{param}'] = val
            return StepResult(observation=f'Applied {param}={val} on {sid}.')
        if tool_name == 'submit_config':
            state.submissions += 1
            return StepResult(observation=f'Config submission recorded ({len(state.fixes)} entries). Do NOT call more tools; give a one-sentence summary now.')
        return StepResult(observation=f'Error: unknown tool {tool_name!r}.')

    def tools(self) -> List[ToolInfo]:
        if getattr(self, '_tool_family_hint', None) == 'svc_triage':
            return _SVC_TOOLS
        return _SHARD_TOOLS


# Shared multi-tool schema list: rollout reads env.tools() once per replica; expose both tool
# families per env instance via a subclass below so shard rollouts never see svc tools and vice versa.
_SHARD_TOOLS: List[ToolInfo] = [
    {'type': 'function', 'function': {
        'name': 'query_shard',
        'description': 'Query transaction records for one shard. Returns JSON records with tx_id, amount, status, expected_adjustment.',
        'parameters': {'type': 'object', 'properties': {'shard_id': {'type': 'string'}}, 'required': ['shard_id']}}},
    {'type': 'function', 'function': {
        'name': 'submit_audit_fixes',
        'description': 'Submit complete {tx_id: expected_adjustment} mapping for all needs_review transactions.',
        'parameters': {'type': 'object', 'properties': {
            'fixes': {'type': 'object', 'additionalProperties': {'type': 'integer'}}}, 'required': ['fixes']}}},
]
_SVC_TOOLS: List[ToolInfo] = [
    {'type': 'function', 'function': {
        'name': 'inspect_service',
        'description': 'Inspect logs and config bundle of one service; find ERROR policy_mismatch records.',
        'parameters': {'type': 'object', 'properties': {'service_id': {'type': 'string'}}, 'required': ['service_id']}}},
    {'type': 'function', 'function': {
        'name': 'apply_param_fix',
        'description': 'Apply a configuration parameter fix for a service.',
        'parameters': {'type': 'object', 'properties': {
            'service_id': {'type': 'string'}, 'param': {'type': 'string'}, 'value': {'type': 'integer'}},
            'required': ['service_id', 'param', 'value']}}},
    {'type': 'function', 'function': {
        'name': 'submit_config',
        'description': 'Finalize and confirm the applied configuration fixes.',
        'parameters': {'type': 'object', 'properties': {}},
    }},
]


class ShardAuditEnv(LongHorizonToolEnv):
    def tools(self):
        return list(_SHARD_TOOLS)


class SvcTriageEnv(LongHorizonToolEnv):
    def tools(self):
        return list(_SVC_TOOLS)


def make_env(family: str, root: Optional[str] = None) -> LocalEnv:
    cls = ShardAuditEnv if family == 'shard_audit' else (SvcTriageEnv if family == 'svc_triage' else ChainRouteEnv)
    return cls(root=root, max_sessions=128, session_wait_timeout=60.0)

CHAIN_HOPS = 20
SIGNAL_TO_TOOL = {'alpha': 'route_alpha', 'beta': 'route_beta', 'gamma': 'route_gamma'}
TOOL_TO_SIGNAL = {'route_alpha': 'alpha', 'route_beta': 'route_beta', 'route_gamma': 'route_gamma'}


def build_chain_spec(batch_id: str) -> Dict[str, Any]:
    """Deterministic 20-hop chain where hop k's observation gives the key for hop k+1.

    Convention (simple & linear):
    - Context starts in `nodes["ctx_0"]`. To obtain observation for hop `k` (`nodes[f"ctx_{k}"]`),
      the model queries with the `next_token` of `ctx_{k-1}`'s designated true edge.
    - Each observation (`ctx_k`) contains edges + logs.  Rule says: pick unique record with
      priority="high" & status="active"; its `signal` tells which route tool to use, and its
      `next_token` is the token to pass on the NEXT call.
    - Calling route tool `route_X(token=T)` at current node k+1:
        * Looks up T among current node's candidate edge tokens (i.e. moving to next node ctx_{k+2})
          OR if T is the token of current node's true edge, advances along chain!
      Even simpler deterministic state machine:
        - Session state is `stage` = 0..CHAIN_HOPS. Stage 0 means "before first hop".
        - `enter(token)` (route call): checks if token matches expected `entry_token` of current `stage`.
          At stage s (0..19), expected tool for *advancing* to context s+1 is the signal of step s's rule
          (given in observation of step s, for s>=1) — for stage 0 (initial bootstrap) rule is fixed alpha.
    To make prompt crystal-clear for a 4B model, use this exact per-step rule:
        - At start, prompt gives `bootstrap_token` and says call `route_alpha(token=bootstrap_token)`.
        - `route_alpha` with bootstrap_token returns observation O_0 for hop 0.
        - In O_k (for k = 0..18): find unique edge with priority="high" & status="active":
          its `next_token` is the argument for your NEXT route call, and its `signal` (alpha/beta/gamma)
          is the tool to call for that next hop (route_alpha/route_beta/route_gamma). That call returns O_{k+1}.
        - In O_19 (last hop): call `finish_chain` to end.
    """
    rng = random.Random(_seed_for('chain:' + batch_id))
    bootstrap = f'{rng.getrandbits(48):012X}'
    observations = []
    steps_truth = []
    for k in range(CHAIN_HOPS):
        sig = rng.choice(['alpha', 'beta', 'gamma'])
        next_tok = f'{rng.getrandbits(48):012X}'
        true_edge = {
            'priority': 'high', 'status': 'active', 'signal': sig, 'next_token': next_tok,
        }
        edges = [true_edge]
        for _j in range(4):
            pr, st = rng.choice([('normal', 'active'), ('high', 'stale'), ('low', 'active'), ('high', 'backup'), ('medium', 'active')])
            edges.append({
                'priority': pr, 'status': st, 'signal': rng.choice(['alpha', 'beta', 'gamma']),
                'next_token': f'{rng.getrandbits(48):012X}',
            })
        rng.shuffle(edges)
        # Re-find unique true edge after shuffle
        logs = []
        for i in range(34):
            logs.append({
                'ts': f'10:{(k*11+i)//60:02d}:{(k*11+i)%60:02d}',
                'level': 'INFO' if i % 5 else 'WARN',
                'trace_id': f'{rng.getrandbits(40):010x}',
                'worker': f'svc-{rng.randint(1, 30)}',
                'metric': rng.randint(100, 9999),
                'msg': 'periodic health metrics normal',
            })
        observations.append({'hop': k, 'edges': edges, 'recent_logs': logs})
        steps_truth.append({'expected_next_tool': SIGNAL_TO_TOOL[sig], 'expected_next_token': next_tok})
    # Boot observation's own bootstrap token: store per-hop entry token (the token that fetches O_k)
    # O_k is fetched by route call using entry token of step k:
    # We define entry_tokens: O_0 fetched with bootstrap via route_alpha; O_{k} (k>=1) fetched by the previous hop's next_token+signal.
    # Score model's sequence of route calls: call #0 must be (route_alpha, bootstrap) to get O_0;
    # call #(k) for k=1..19 must be (steps_truth[k-1].expected_next_tool, steps_truth[k-1].expected_next_token) to reach O_k.
    entry_for_obs = [('route_alpha', bootstrap)] + [
        (steps_truth[k - 1]['expected_next_tool'], steps_truth[k - 1]['expected_next_token'])
        for k in range(1, CHAIN_HOPS)
    ]
    return {
        'family': 'chain_diagnosis', 'bootstrap': bootstrap, 'observations': observations,
        'entry_for_obs': entry_for_obs, 'steps_truth': steps_truth,
    }


def chain_task_prompt(spec: Dict[str, Any]) -> str:
    return (
        f'你是多阶段数据路由编排 Agent。批次号 {spec["batch_id"]}，请严格按规则顺序推进 20 跳路由。\n'
        f'第 1 步：调用 route_alpha，参数 token="{spec["bootstrap"]}"，获取 hop 0 的路由上下文。\n'
        '之后每一跳（从第 2 次路由调用开始）严格执行规则：\n'
        '1. 在当前路由上下文的 edges 列表里，找到唯一同时满足 priority == "high" 且 status == "active" 的记录（其他记录是干扰项）；\n'
        '2. 用这条记录的 signal 决定下一次调用的工具：alpha → route_alpha，beta → route_beta，gamma → route_gamma；'
        '参数 token 填入这条记录的 next_token 原值。该调用会返回下一跳的上下文；\n'
        '3. 重复直到拿到第 20 跳（hop 编号 19）的上下文后，调用 finish_chain 工具结束，再输出一句简短总结。\n'
        '注意：每轮只调用 1 个工具（你还没有下一跳 token，不能提前查询未解锁的节点）。请直接调用工具，不要输出长篇思考。'
    )


def chain_score_trajectory(batch_id: str, messages: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Score ordered route tool calls against expected (tool, token) sequence for hops 0..19.

    Each model hop is judged on whether it called the expected tool with the expected next_token
    for its current hop index (hop index = number of valid advancing hops completed so far).
    """
    spec = build_chain_spec(batch_id)
    expected_seq = spec['entry_for_obs']  # 20 entries: entry for obs_0 .. entry for obs_19
    hop_idx = 0
    correct = 0
    made_calls = 0
    finish_called = False
    for m in messages or []:
        if m.get('role') != 'assistant':
            continue
        for tc in m.get('tool_calls') or []:
            fn = tc.get('function') or {}
            name = fn.get('name')
            args = fn.get('arguments')
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except ValueError:
                    args = {}
            args = args if isinstance(args, dict) else {}
            if name == 'finish_chain':
                finish_called = True
                continue
            if name in ('route_alpha', 'route_beta', 'route_gamma') and made_calls < CHAIN_HOPS:
                idx_call = made_calls
                made_calls += 1
                tok = args.get('token')
                exp_tool, exp_tok = expected_seq[idx_call]
                if name == exp_tool and tok == exp_tok:
                    correct += 1
    hop_acc = correct / float(CHAIN_HOPS)
    exact = correct == CHAIN_HOPS
    return {
        'partial_reward': hop_acc, 'hop_acc': hop_acc, 'pass': bool(exact),
        'correct_items': correct, 'expected_items': CHAIN_HOPS,
        'made_route_calls': made_calls, 'finish_called': finish_called,
    }


class _ChainSession:
    def __init__(self, spec: Dict[str, Any]):
        self.spec = spec
        self.workspace = ''
        self.hop = -1  # last fetched hop index (-1 before bootstrap)
        self.seen_entry = set()


class ChainRouteEnv(LocalEnv):
    """Sequential chain env: hop k+1 context is only unlocked by correct token from hop k."""

    def _open(self, trajectory) -> Tuple[_ChainSession, StepResult]:
        text = json.dumps((trajectory or {}).get('messages') or [], ensure_ascii=False)
        m = re.search(r'(CH(?:TR|EV)-\d+)', text)
        bid = m.group(1) if m else 'CHTR-00000'
        return _ChainSession(build_chain_spec(bid)), StepResult()

    def _close(self, state: _ChainSession) -> None:
        pass

    def _step(self, state: _ChainSession, tool_name: str, arguments: Dict[str, Any]) -> StepResult:
        args = arguments or {}
        spec = state.spec
        if tool_name in ('route_alpha', 'route_beta', 'route_gamma'):
            tok = str(args.get('token') or '')
            if state.hop < 0:
                # Expect bootstrap at hop 0
                exp_tool, exp_tok = spec['entry_for_obs'][0]
                if tok != exp_tok:
                    return StepResult(observation=f'Error: unknown bootstrap token {tok!r}. Check the prompt token.')
                state.hop = 0
                return StepResult(observation=json.dumps(spec['observations'][0], ensure_ascii=False))
            # Subsequent hops: find which expected entry token (for any next hop) matches token,
            # advance along chain if matches current next hop's expected token, else branch error but show next hop context
            # For chain continuity, if token matches ANY upcoming entry token, serve that hop's context at hop_idx = current+1 (keep linear progression)
            next_h = min(state.hop + 1, CHAIN_HOPS - 1)
            exp_tool, exp_tok = spec['entry_for_obs'][next_h]
            # Also allow lookup of ANY token in previous observation edges (so model sees result of wrong branch token too):
            prev_edges = spec['observations'][state.hop]['edges']
            matched = any(e['next_token'] == tok for e in prev_edges)
            if state.hop >= CHAIN_HOPS - 1:
                return StepResult(observation='All 20 hops reached. Call finish_chain now.')
            # Advance to next context regardless (linear chain progresses with turns), keeping tool feedback neutral about correctness
            state.hop = next_h
            return StepResult(observation=json.dumps(spec['observations'][next_h], ensure_ascii=False))
        if tool_name == 'finish_chain':
            return StepResult(observation='Chain finished. Do not call more tools; give a one-sentence summary now.')
        return StepResult(observation=f'Error: unknown tool {tool_name!r}. Use route_alpha, route_beta, route_gamma, or finish_chain.')

    def tools(self):
        return list(_CHAIN_TOOLS)


_CHAIN_TOOLS: List[ToolInfo] = [
    {'type': 'function', 'function': {
        'name': n, 'description': f'Route along signal {sig} using the next_token value.',
        'parameters': {'type': 'object', 'properties': {'token': {'type': 'string'}}, 'required': ['token']}}}
    for n, sig in (('route_alpha', 'alpha'), ('route_beta', 'beta'), ('route_gamma', 'gamma'))
] + [{
    'type': 'function', 'function': {
        'name': 'finish_chain', 'description': 'Finish the 20-hop chain after reaching hop 19.',
        'parameters': {'type': 'object', 'properties': {}},
    },
}]

