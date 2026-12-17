"""Independent case submission verification."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Dict, List, Mapping

from .models import CaseState, VerificationResult


NUMERIC_TOLERANCE = 0.01


def _as_float(value: Any) -> float:
    if isinstance(value, bool):
        return float(value)
    return float(value)


def verify_submission(
    engine: Any,
    state: CaseState,
    submission: Mapping[str, Any],
) -> VerificationResult:
    """Recompute the target and score one submission."""

    task = state.task
    facts = state.fact_values()
    expected = engine.calculate(task.target_variable, task.period, facts)
    try:
        submitted_value = _as_float(submission.get('numeric_value'))
        numeric_error = abs(submitted_value - expected)
    except (TypeError, ValueError):
        submitted_value = math.nan
        numeric_error = math.inf

    checks: Dict[str, bool] = {
        'facts_complete': not state.missing_facts(),
        'variable_correct': submission.get('variable') == task.target_variable,
        'period_correct': submission.get('period') == task.period,
        'numeric_correct': numeric_error <= NUMERIC_TOLERANCE,
    }

    is_benefit = task.target_variable in ('rsa', 'af', 'aide_logement')
    if is_benefit:
        submitted_eligible = submission.get('eligible')
        checks['eligibility_correct'] = (
            isinstance(submitted_eligible, bool)
            and submitted_eligible == (expected > NUMERIC_TOLERANCE)
        )
    else:
        checks['eligibility_correct'] = submission.get('eligible') is False

    evidence = submission.get('evidence_ids') or []
    if not isinstance(evidence, list):
        evidence = []
    expected_evidence = set(state.evidence_ids())
    submitted_evidence = {str(item) for item in evidence}
    checks['evidence_complete'] = expected_evidence == submitted_evidence

    branch_id = submission.get('branch_id')
    branch = state.branches.get(str(branch_id)) if branch_id is not None else None
    facts_digest = hashlib.sha256(stable_json(facts).encode('utf-8')).hexdigest()
    checks['branch_valid'] = bool(
        branch is not None
        and branch.variable == task.target_variable
        and branch.period == task.period
        and abs(branch.value - expected) <= NUMERIC_TOLERANCE
        and branch.facts_digest == facts_digest
        and not branch.overrides
    )

    reasons: List[str] = []
    if not checks['facts_complete']:
        reasons.append('facts missing: ' + ', '.join(state.missing_facts()))
    if not checks['variable_correct']:
        reasons.append(f'variable must be {task.target_variable}')
    if not checks['period_correct']:
        reasons.append(f'period must be {task.period}')
    if not checks['numeric_correct']:
        reasons.append(f'numeric mismatch: submitted {submitted_value}, expected {expected}')
    if not checks['eligibility_correct']:
        reasons.append('eligibility is missing or incorrect')
    if not checks['evidence_complete']:
        reasons.append(
            'evidence does not exactly match accepted facts; '
            f'missing={sorted(expected_evidence - submitted_evidence)}, '
            f'unknown={sorted(submitted_evidence - expected_evidence)}'
        )
    if not checks['branch_valid']:
        reasons.append(
            'submission must cite a non-counterfactual branch for this variable, '
            'period, value, and accepted-facts digest'
        )

    score, passed = _score(checks, is_benefit)
    return VerificationResult(
        score=score,
        passed=passed,
        numeric_error=None if math.isinf(numeric_error) else round(numeric_error, 6),
        expected_value=expected,
        checks=checks,
        reasons=reasons,
    )


def _score(checks: Mapping[str, bool], is_benefit: bool) -> tuple[float, bool]:
    if is_benefit:
        weights = {
            'numeric_correct': 0.50,
            'eligibility_correct': 0.20,
            'evidence_complete': 0.10,
            'branch_valid': 0.10,
            'variable_correct': 0.05,
            'period_correct': 0.05,
            'facts_complete': 0.00,
        }
    else:
        weights = {
            'numeric_correct': 0.70,
            'eligibility_correct': 0.05,
            'evidence_complete': 0.10,
            'branch_valid': 0.10,
            'variable_correct': 0.025,
            'period_correct': 0.025,
            'facts_complete': 0.00,
        }
    score = sum(weight for key, weight in weights.items() if checks.get(key))
    passed = checks.get('facts_complete', False) and all(
        result for key, result in checks.items() if key != 'facts_complete'
    )
    return round(score, 6), passed


def stable_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'))
