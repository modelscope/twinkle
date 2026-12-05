"""CPU Gate 0/1 checks for the OpenFisca case environment."""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional

from .engine import FakeOpenFiscaEngine, OpenFiscaEngine
from .environment import OpenFiscaTaxEnv
from .tasks import generate_case, task_row
from .verifier import verify_submission


def _decode(observation: str) -> Dict[str, Any]:
    if observation.startswith('Error: '):
        return json.loads(observation[len('Error: '):])
    return json.loads(observation)


@dataclass
class EpisodeResult:
    seed: int
    passed: bool
    reward: float
    expected_value: float
    numeric_error: float
    turns: int
    failed_checks: List[str]


class ReferenceAgent:
    """A deterministic scripted agent that exercises every required tool."""

    def __init__(self, engine: Any, seed: int) -> None:
        self.engine = engine
        self.seed = seed
        self.case = generate_case(seed)

    def run(self) -> EpisodeResult:
        env = OpenFiscaTaxEnv(engine=self.engine)
        episode_id = f'gate0-{self.seed}'
        initial = _decode(env.reset(episode_id, task_row(self.seed)).observation)
        assert initial['ok'] and initial['case_id'] == self.case.case_id

        listed = _decode(env.step(episode_id, 'list_case_documents', {}).observation)
        assert {item['document_id'] for item in listed['documents']} == {
            document.document_id for document in self.case.documents
        }
        for document in self.case.documents:
            env.step(episode_id, 'read_case_document', {'document_id': document.document_id})

        status = _decode(env.step(episode_id, 'get_case_status', {}).observation)
        assert set(status['missing_facts']) == set(self.case.required_facts)
        assert self.case.missing_fact in status['missing_facts']
        asked = _decode(
            env.step(
                episode_id,
                'ask_filer',
                {
                    'fact_key': self.case.missing_fact,
                    'question': '请补充所需事实。',
                },
            ).observation
        )
        assert asked['source_id'] == 'FILER-RESPONSE'

        for key in self.case.required_facts:
            source = (
                'FILER-RESPONSE'
                if key == self.case.missing_fact
                else self.case.accepted_sources[key][0]
            )
            accepted = _decode(
                env.step(
                    episode_id,
                    'set_case_fact',
                    {
                        'fact_key': key,
                        'value': self.case.facts[key],
                        'source_id': source,
                    },
                ).observation
            )
            assert accepted['ok'], accepted

        env.step(
            episode_id,
            'query_variable',
            {'variable': self.case.target_variable},
        )
        env.step(
            episode_id,
            'inspect_dependencies',
            {'variable': self.case.target_variable},
        )
        parameter = _decode(
            env.step(
                episode_id,
                'read_parameter',
                {'path': 'geopolitique.age_majorite', 'period': '2025-01'},
            ).observation
        )
        assert parameter['value'] == 18.0
        simulated = _decode(env.step(episode_id, 'simulate_counterfactual', {}).observation)
        branch = simulated['branch']
        eligibility = _decode(env.step(episode_id, 'check_eligibility', {}).observation)
        eligible = bool(eligibility.get('eligible')) if eligibility.get('eligibility_applicable') else False
        submitted = _decode(
            env.step(
                episode_id,
                'submit_case',
                {
                    'variable': self.case.target_variable,
                    'period': self.case.period,
                    'numeric_value': branch['value'],
                    'eligible': eligible,
                    'evidence_ids': [
                        self.case.accepted_sources[key][0]
                        if key != self.case.missing_fact
                        else 'FILER-RESPONSE'
                        for key in self.case.required_facts
                    ],
                    'branch_id': branch['branch_id'],
                },
            ).observation
        )
        receipt = submitted['receipt']
        duplicate = _decode(
            env.step(
                episode_id,
                'submit_case',
                {
                    'variable': self.case.target_variable,
                    'period': self.case.period,
                    'numeric_value': branch['value'],
                    'eligible': eligible,
                    'evidence_ids': [],
                    'branch_id': branch['branch_id'],
                },
            ).observation
        )
        assert duplicate['duplicate'] is True
        final_status = _decode(env.step(episode_id, 'get_case_status', {}).observation)
        reward = env.close(episode_id)
        expected = self.engine.calculate(
            self.case.target_variable,
            self.case.period,
            self.case.facts,
        )
        return EpisodeResult(
            seed=self.seed,
            passed=bool(receipt['passed']),
            reward=float(reward or 0.0),
            expected_value=expected,
            numeric_error=abs(float(branch['value']) - expected),
            turns=int(final_status['steps']),
            failed_checks=[key for key, value in receipt['checks'].items() if not value],
        )


def mutation_checks(engine: Any, seed: int = 100_003) -> Dict[str, bool]:
    """Exercise each bad-submission boundary in an independent episode."""

    case = generate_case(seed)
    expected = engine.calculate(case.target_variable, case.period, case.facts)
    is_benefit = case.target_variable in ('rsa', 'af', 'aide_logement')
    eligible = expected > 0.01 if is_benefit else False
    evidence_ids = [
        (
            'FILER-RESPONSE'
            if key == case.missing_fact
            else case.accepted_sources[key][0]
        )
        for key in case.required_facts
    ]

    def prepare(kind: str) -> tuple[OpenFiscaTaxEnv, str, Dict[str, Any]]:
        env = OpenFiscaTaxEnv(engine=engine)
        episode_id = f'mut-{seed}-{kind}'
        env.reset(episode_id, task_row(seed))
        for document in case.documents:
            env.step(
                episode_id,
                'read_case_document',
                {'document_id': document.document_id},
            )
        env.step(
            episode_id,
            'ask_filer',
            {'fact_key': case.missing_fact, 'question': '请补充事实。'},
        )
        for key in case.required_facts:
            source = (
                'FILER-RESPONSE'
                if key == case.missing_fact
                else case.accepted_sources[key][0]
            )
            env.step(
                episode_id,
                'set_case_fact',
                {'fact_key': key, 'value': case.facts[key], 'source_id': source},
            )
        branch = _decode(
            env.step(episode_id, 'simulate_counterfactual', {}).observation
        )['branch']
        submission = {
            'variable': case.target_variable,
            'period': case.period,
            'numeric_value': expected,
            'eligible': eligible,
            'evidence_ids': evidence_ids,
            'branch_id': branch['branch_id'],
        }
        return env, episode_id, submission

    def rejected(kind: str, check: str, **overrides: Any) -> bool:
        env, episode_id, submission = prepare(kind)
        submission.update(overrides)
        receipt = _decode(
            env.step(episode_id, 'submit_case', submission).observation
        )['receipt']
        env.close(episode_id)
        return not receipt['passed'] and not receipt['checks'][check]

    def counterfactual_branch_rejected() -> bool:
        env, episode_id, submission = prepare('counterfactual')
        branch = _decode(
            env.step(
                episode_id,
                'simulate_counterfactual',
                {'overrides': {'parent1_salary': case.facts['parent1_salary'] + 100.0}},
            ).observation
        )['branch']
        submission['branch_id'] = branch['branch_id']
        receipt = _decode(
            env.step(episode_id, 'submit_case', submission).observation
        )['receipt']
        env.close(episode_id)
        return not receipt['passed'] and not receipt['checks']['branch_valid']

    period_rejected = rejected('period', 'period_correct', period='1999')
    lock_env, lock_episode, lock_submission = prepare('lock')
    lock_receipt = _decode(
        lock_env.step(lock_episode, 'submit_case', lock_submission).observation
    )['receipt']
    post_submit_locked = lock_receipt['passed'] and state_locked(
        lock_env,
        lock_episode,
    )
    lock_env.close(lock_episode)
    return {
        'wrong_period_rejected': period_rejected,
        'wrong_numeric_rejected': rejected(
            'numeric',
            'numeric_correct',
            numeric_value=expected + 1.0,
        ),
        'wrong_evidence_rejected': rejected(
            'evidence',
            'evidence_complete',
            evidence_ids=[],
        ),
        'wrong_branch_rejected': rejected(
            'branch',
            'branch_valid',
            branch_id='BR-missing',
        ),
        'counterfactual_branch_rejected': counterfactual_branch_rejected(),
        'post_submit_locked': post_submit_locked,
    }


def state_locked(env: OpenFiscaTaxEnv, episode_id: str) -> bool:
    result = env.step(
        episode_id,
        'set_case_fact',
        {'fact_key': 'parent1_age', 'value': 40, 'source_id': 'DOC-FAMILY'},
    )
    return not _decode(result.observation)['ok']


def run_gate0(engine: Any, cases: int, seed_start: int) -> Dict[str, Any]:
    results: List[EpisodeResult] = []
    started = time.perf_counter()
    for seed in range(seed_start, seed_start + cases):
        results.append(ReferenceAgent(engine, seed).run())
    elapsed = time.perf_counter() - started
    mutations = mutation_checks(engine, seed_start)
    passed = sum(result.passed for result in results)
    return {
        'cases': cases,
        'passed': passed,
        'pass_rate': round(passed / cases, 6) if cases else 0.0,
        'elapsed_seconds': round(elapsed, 3),
        'mean_episode_seconds': round(elapsed / cases, 3) if cases else 0.0,
        'all_rewards_one': all(abs(result.reward - 1.0) < 1e-6 for result in results),
        'all_numeric_exact': all(result.numeric_error <= 0.01 for result in results),
        'mutations': mutations,
        'results': [
            {
                'seed': result.seed,
                'passed': result.passed,
                'reward': result.reward,
                'expected_value': result.expected_value,
                'numeric_error': result.numeric_error,
                'failed_checks': result.failed_checks,
            }
            for result in results
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--cases', type=int, default=6)
    parser.add_argument('--seed-start', type=int, default=100_001)
    parser.add_argument('--fake-engine', action='store_true')
    parser.add_argument('--output')
    args = parser.parse_args()
    engine = FakeOpenFiscaEngine() if args.fake_engine else OpenFiscaEngine()
    result = run_gate0(engine, args.cases, args.seed_start)
    text = json.dumps(result, ensure_ascii=False, indent=2)
    print(text)
    if args.output:
        with open(args.output, 'w', encoding='utf-8') as handle:
            handle.write(text + '\n')
    if (
        result['passed'] != result['cases']
        or not result['all_rewards_one']
        or not result['all_numeric_exact']
        or not all(result['mutations'].values())
    ):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
