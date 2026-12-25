#!/usr/bin/env python3
# Copyright (c) ModelScope Contributors. All rights reserved.
"""真实公开工具输出语料的事实保留率基准（纯 CPU，不占训练 NPU）。

对比 ``ObservationBudgetPolicy``（纯默认 / 带自然查询 ``context_hint``）与同槽位
``head_tail``、纯前缀截断 ``head_only``，在 4 类真实公开工具返回上的目标事实召回率：

1. LogHub HDFS 真实日志（指定组件名检索、WARN 告警提取）；
2. GitHub 真实 Issue JSON（按 label 筛选 issue）；
3. GitHub 公开 Issue 中的真实 Python Traceback（异常根因行提取）。

观测包中的每条记录均来自公开真实数据，按固定随机种子混合组成单个工具返回包，
目标事实由客观字段规则确定并以精确子串召回判定，对四个方法完全公平。

用法（离线模式，直接用预生成样本包）：
    python observation_retention_bench.py --bundle retention_samples.json \
        --model-id /path/to/Qwen3 --output-dir ./retention_results

用法（在线拉取公开源并缓存，首次运行需要能访问 GitHub）：
    python observation_retention_bench.py --cache ./public_corpus_cache.json \
        --model-id /path/to/Qwen3 --output-dir ./retention_results
"""
from __future__ import annotations

import argparse
import json
import random
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

from transformers import AutoTokenizer

from twinkle_agentic.rollout.observation_policy import ObservationBudgetPolicy


def fetch_public_bundle(cache_path: Path | None = None) -> dict:
    """Fetch public real tool-output corpora (or load local cache)."""
    if cache_path is not None and cache_path.exists():
        return json.loads(cache_path.read_text(encoding='utf-8'))
    headers = {'User-Agent': 'twinkle-obs-budget-benchmark'}

    def get(url: str) -> bytes:
        last_exc = None
        for _ in range(4):
            try:
                return urllib.request.urlopen(
                    urllib.request.Request(url, headers=headers), timeout=60).read()
            except Exception as exc:  # noqa: BLE001 - retry transient network errors
                last_exc = exc
                time.sleep(3)
        raise RuntimeError(f'Failed to fetch {url}: {last_exc}')

    hdfs = get(
        'https://raw.githubusercontent.com/logpai/loghub/master/HDFS/HDFS_2k.log'
    ).decode('utf-8', 'replace').splitlines()
    issues = []
    for repo in ('modelscope/ms-swift', 'modelscope/twinkle', 'verl-project/verl'):
        q = urllib.parse.quote(f'repo:{repo} type:issue')
        data = json.loads(get(f'https://api.github.com/search/issues?q={q}&per_page=80').decode('utf-8'))
        for x in data.get('items', []):
            issues.append({
                'number': x['number'], 'title': x['title'], 'state': x['state'],
                'labels': [lbl['name'] for lbl in x.get('labels', [])],
                'author': x['user']['login'],
                'summary': (x.get('body') or '').replace('\r\n', '\n')[:220],
            })
    q = urllib.parse.quote('"Traceback (most recent call last)" RuntimeError in:body language:python')
    tb_raw = get(f'https://api.github.com/search/issues?q={q}&per_page=30').decode('utf-8')
    tb_items = json.loads(tb_raw).get('items', [])
    tracebacks, fillers = [], []
    for x in tb_items:
        body = (x.get('body') or '').replace('\r\n', '\n')
        for m in re.finditer(r'Traceback \(most recent call last\):[\s\S]{60,2500}', body):
            blk = m.group(0).split('```')[0].strip()
            lines = [ln.rstrip() for ln in blk.splitlines() if ln.strip()]
            if len(lines) >= 4:
                tracebacks.append('\n'.join(lines[:45]))
        for para in body.split('\n\n'):
            p = para.strip()
            if 80 <= len(p) <= 900 and 'Traceback' not in p:
                fillers.append(p)
    bundle = {'hdfs': hdfs, 'issues': issues, 'tracebacks': tracebacks, 'fillers': fillers[:200]}
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(bundle, ensure_ascii=False), encoding='utf-8')
    return bundle


def build_samples(bundle):
    rng = random.Random(20261224)
    samples = []

    # 1. hdfs_component_hint: specific component name in query context (context_hint)
    hdfs = bundle['hdfs']
    comps = ['FSNamesystem', 'DataXceiver', 'FSDataset', 'PacketResponder']
    for i in range(24):
        start = (i * 73) % (len(hdfs) - 160)
        win = hdfs[start:start + 150]
        comp = comps[i % len(comps)]
        facts = sorted({ln for ln in win if comp in ln})
        raw = '\n'.join(win)
        samples.append({'family': 'hdfs_component_hint', 'id': f'hc_{i}', 'raw': raw, 'facts': facts,
                        'context_hint': f'query_component_logs component={comp}'})

    # 2. hdfs_warn: WARN-level lines (no specific entity hint)
    for i in range(24):
        start = (i * 61) % (len(hdfs) - 170)
        win = hdfs[start:start + 150]
        facts = sorted({ln for ln in win if len(ln.split()) > 3 and ln.split()[3] in ('WARN', 'ERROR')})
        samples.append({'family': 'hdfs_warn', 'id': f'hw_{i}', 'raw': '\n'.join(win), 'facts': facts,
                        'context_hint': 'query_node_logs level=WARN'})

    # 3. github_label: target issues by label among real issues
    issues = bundle['issues']
    labels_pool = ['bug', 'enhancement', 'question']
    by_label = {lb: [x for x in issues if lb in x['labels']] for lb in labels_pool}
    for i in range(24):
        lb = labels_pool[i % len(labels_pool)]
        pos = by_label[lb]
        neg = [x for x in issues if lb not in x['labels']]
        need = 5
        chosen = rng.sample(pos, min(need, len(pos)))
        fillers = rng.sample(neg, 36 - len(chosen))
        mix = chosen + fillers
        rng.shuffle(mix)
        raw = json.dumps(mix, ensure_ascii=False, separators=(',', ':'))
        facts = [f'"number":{x["number"]}' for x in chosen]
        samples.append({'family': 'github_label', 'id': f'gl_{i}', 'raw': raw, 'facts': facts,
                        'context_hint': f'list_issues label={lb}'})

    # 4. traceback_fact: real tracebacks mixed with real issue discussion text
    tbs, fills = bundle['tracebacks'], bundle['fillers']
    for i in range(24):
        sel_tb = [tbs[(i * 5 + j) % len(tbs)] for j in range(7)]
        sel_fill = [fills[(i * 11 + j * 3) % len(fills)] for j in range(26)]
        # Interleave real discussion text and real tracebacks, target facts from first 3 tracebacks
        parts = []
        for j in range(26):
            parts.append(sel_fill[j])
            if j % 4 == 1 and (j // 4) < len(sel_tb):
                parts.append(sel_tb[j // 4])
        raw = '\n\n'.join(parts)
        facts = []
        for tb in sel_tb[:4]:
            lines = [ln.strip() for ln in tb.splitlines() if ln.strip()]
            exc = next(
                (ln for ln in reversed(lines) if re.match(
                    r'^[A-Za-z_][\w.]*(Error|Exception|Warning|Exit)\b.*:', ln)
                 or re.match(r'^[A-Za-z_]+Error\b', ln)), lines[-1])
            if len(exc) > 150:
                exc = exc[:150]
            if len(exc) >= 8 and exc not in facts:
                facts.append(exc)
        samples.append({'family': 'traceback_fact', 'id': f'tb_{i}', 'raw': raw, 'facts': facts,
                        'context_hint': 'extract_exception root_cause traceback'})

    return [s for s in samples if len(s['facts']) >= 2]


def head_only_cut(text: str, budget: int, tokenizer) -> str:
    ids = tokenizer.encode(text, add_special_tokens=False)
    if len(ids) <= budget:
        return text
    return tokenizer.decode(ids[:budget])


def head_tail_cut(text: str, budget: int, tokenizer) -> str:
    if len(tokenizer.encode(text, add_special_tokens=False)) <= budget:
        return text
    lo, hi, best = 0, len(text), ''
    while lo <= hi:
        mid = (lo + hi) // 2
        kh, kt = max(1, mid // 2), max(1, mid - max(1, mid // 2))
        cand = text[:kh] + ' [...] ' + (text[-kt:] if kt < len(text) else '')
        if len(tokenizer.encode(cand, add_special_tokens=False)) <= budget:
            best = cand
            lo = mid + 1
        else:
            hi = mid - 1
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bundle', default=None, help='Optional pre-built samples JSON (offline mode)')
    ap.add_argument('--cache', default=None, help='Cache file for downloaded public raw corpus')
    ap.add_argument('--model-id', default='/workspace/models/Qwen3-4B-Instruct-2507')
    ap.add_argument('--output-dir', required=True)
    ap.add_argument('--budgets', default='200,400,800,1200')
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model_id)
    samples = (json.loads(Path(args.bundle).read_text(encoding='utf-8')) if args.bundle
               else build_samples(fetch_public_bundle(Path(args.cache) if args.cache else None)))
    budgets = [int(x) for x in args.budgets.split(',') if x.strip()]

    def run_arm(arm: str, s: dict, budget: int) -> str:
        if arm == 'obp_default':
            pol = ObservationBudgetPolicy(max_obs_tokens=budget)
            return pol.prepare_observations([s['raw']], tokenizer=tok, current_tokens=0, max_tokens=None)[0]
        if arm == 'obp_context':
            pol = ObservationBudgetPolicy(max_obs_tokens=budget)
            return pol.prepare_observations(
                [s['raw']], tokenizer=tok, current_tokens=0, max_tokens=None,
                context_hint=s['context_hint'])[0]
        if arm == 'head_tail':
            return head_tail_cut(s['raw'], budget, tok)
        if arm == 'head_only':
            return head_only_cut(s['raw'], budget, tok)
        raise ValueError(arm)

    arms = ('obp_default', 'obp_context', 'head_tail', 'head_only')
    raw_tokens = {s['id']: len(tok.encode(s['raw'], add_special_tokens=False)) for s in samples}
    out = {}
    for family in sorted({s['family'] for s in samples}):
        fam_s = [s for s in samples if s['family'] == family]
        out[family] = {}
        for b in budgets:
            row = {}
            for arm in arms:
                recalls, t_lens, compliant = [], [], 0
                for s in fam_s:
                    folded = run_arm(arm, s, b)
                    n_tok = len(tok.encode(folded, add_special_tokens=False))
                    compliant += int(n_tok <= b)
                    t_lens.append(n_tok)
                    facts = s['facts']
                    hit = sum(1 for f in facts if f in folded)
                    recalls.append(hit / max(1, len(facts)))
                row[arm] = {
                    'fact_recall': round(sum(recalls) / len(recalls), 4),
                    'mean_out_tokens': round(sum(t_lens) / len(t_lens), 1),
                    'budget_compliance': round(compliant / len(fam_s), 4),
                }
            row['mean_raw_tokens'] = round(sum(raw_tokens[s['id']] for s in fam_s) / len(fam_s), 1)
            out[family][str(b)] = row
            print(f'RETENTION {family} budget={b} ' + ' '.join(
                f'{a}={row[a]["fact_recall"]:.4f}' for a in arms), flush=True)

    dst = Path(args.output_dir)
    dst.mkdir(parents=True, exist_ok=True)
    (dst / 'retention_results.json').write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding='utf-8')
    print('DONE ->', dst / 'retention_results.json')


if __name__ == '__main__':
    main()
