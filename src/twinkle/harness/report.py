# Copyright (c) ModelScope Contributors. All rights reserved.
"""Text-only status and paired metric comparisons from actual score artifacts."""
import math

from .engine import PlanError


def status_text(plan, state):
    rows = [
        f'Twinkle harness: {plan["id"]}', f'Run: {plan["run_root"]}', f'Plan SHA256: {state["plan_sha256"]}',
        f'Status: {state.get("status", "live_view")}',
        'Step                     State          GPUs  Job / measured progress'
    ]
    for step in plan['steps']:
        entry = state['steps'][step['id']]
        progress = f' counter={entry["progress_value"]}' if 'progress_value' in entry else ''
        rows.append(f'{step["id"]:<24} {entry["status"]:<14} {step.get("gpus", 0):>4}  '
                    f'{entry.get("job_id", "-")}{progress}')
        for field in ('error', 'progress_error', 'waiting_for'):
            if entry.get(field):
                rows.append(f'  {field}: {entry[field]}')
        if entry.get('stalled'):
            rows.append('  stalled: measured counter has not advanced; existing worker preserved')
        if entry.get('receipt', {}).get('liveness') == 'not_checked':
            rows.append('  receipt pending; worker process identity requires inspection on the allocation head')
        rows.append('  result: ' + step['result_path'])
    rows += [
        '', 'Execution completion verifies declared steps. Scientific acceptance follows the researcher selection.'
    ]
    return '\n'.join(rows) + '\n'


def comparison(base, candidate):
    for field in ('evaluation_role', 'dev_manifest_sha256', 'protocol_sha256'):
        if not base.get(field) or candidate.get(field) != base[field]:
            raise PlanError('Comparison identity missing/different: ' + field)
    if base['evaluation_role'] not in ('independent_dev', 'final_test'):
        raise PlanError('Unknown evaluation data role')
    a, b = base['scores'], candidate['scores']
    if not a or set(a) != set(b):
        raise PlanError('Paired comparison requires the same complete metric set')
    rows = [
        'BASE / SFT paired comparison', 'Role: ' + base['evaluation_role'], 'BASE: ' + base['model'],
        'SFT: ' + candidate['model'], 'Values: native metric units; delta = SFT - BASE', '',
        f'{"Dataset / metric":<48} {"N":>7} {"BASE":>12} {"SFT":>12} {"Delta":>12}'
    ]
    counts = {'up': 0, 'equal': 0, 'down': 0}
    for name, before in a.items():
        after = b[name]
        if before['metric'] != after['metric'] or before['n'] != after['n'] or before['n'] <= 0:
            raise PlanError('Metric/sample count differs: ' + name)
        if before['metric'] in ('loss', 'token_loss', 'mixed_loss'):
            raise PlanError('Capability comparisons require scored metrics')
        values = [before['value'], after['value']]
        if any(type(v) not in (int, float) or not math.isfinite(v) for v in values):
            raise PlanError('Non-finite/missing score: ' + name)
        delta = values[1] - values[0]
        counts['up' if delta > 0 else 'down' if delta < 0 else 'equal'] += 1
        label = name + '/' + before['metric']
        rows.append(f'{label:<48} {before["n"]:>7} {values[0]:>12.6f} {values[1]:>12.6f} {delta:>+12.6f}')
    rows += [
        '', f'Metrics={len(a)}; increased={counts["up"]}; unchanged={counts["equal"]}; decreased={counts["down"]}',
        'Manifest SHA256: ' + base['dev_manifest_sha256'], 'Protocol SHA256: ' + base['protocol_sha256']
    ]
    return '\n'.join(rows) + '\n'
