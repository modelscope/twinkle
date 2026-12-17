import json
import math
import threading
from concurrent.futures import ThreadPoolExecutor

from twinkle.data_format import user_data_get

from cookbook.rl.openfisca_tax_cases.engine import FakeOpenFiscaEngine, OpenFiscaEngine
from cookbook.rl.openfisca_tax_cases.environment import OpenFiscaTaxEnv
from cookbook.rl.openfisca_tax_cases import evaluate as evaluate_module
from cookbook.rl.openfisca_tax_cases.evaluate import _episode_summary, _failure_counts
from cookbook.rl.openfisca_tax_cases.gate0 import ReferenceAgent, mutation_checks
from cookbook.rl.openfisca_tax_cases.tasks import (
    TARGET_NAMES,
    TaskRows,
    evaluation_row,
    generate_case,
    task_row,
)


def _decode(observation):
    if observation.startswith('Error: '):
        return json.loads(observation[len('Error: '):])
    return json.loads(observation)


def _assert_reward(actual, expected):
    assert math.isclose(actual, expected, rel_tol=0.0, abs_tol=1e-9)


def test_task_row_packs_driver_metadata():
    row = task_row(100_001)
    eval_row = evaluation_row(200_001)

    assert user_data_get(row['user_data'], 'case_seed') == 100_001
    assert user_data_get(row['user_data'], 'split') == 'train'
    assert eval_row['group_key'] == 200_001
    assert eval_row['sample_index'] == 0
    assert eval_row['group_attempt'] == 0
    assert len(list(TaskRows('train', 3, batch_size=2))) == 2


def test_fake_engine_reference_solution_passes_gate0():
    result = ReferenceAgent(FakeOpenFiscaEngine(), 100_001).run()

    assert result.passed
    assert result.reward == 1.0
    assert result.numeric_error <= 0.01
    assert not result.failed_checks


def test_fake_engine_rejects_bad_submission_and_locks_case():
    checks = mutation_checks(FakeOpenFiscaEngine(), seed=100_003)

    assert checks == {
        'wrong_period_rejected': True,
        'wrong_numeric_rejected': True,
        'wrong_evidence_rejected': True,
        'wrong_branch_rejected': True,
        'counterfactual_branch_rejected': True,
        'post_submit_locked': True,
    }


def test_income_submission_requires_explicit_false_eligibility():
    seed = next(
        seed
        for seed in range(100_001, 100_500)
        if generate_case(seed).target_variable == 'revenu_disponible'
    )
    case = generate_case(seed)

    def prepare(episode_id):
        env = OpenFiscaTaxEnv(engine=FakeOpenFiscaEngine())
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
            'numeric_value': branch['value'],
            'evidence_ids': [
                (
                    'FILER-RESPONSE'
                    if key == case.missing_fact
                    else case.accepted_sources[key][0]
                )
                for key in case.required_facts
            ],
            'branch_id': branch['branch_id'],
        }
        return env, submission

    missing_env, missing_submission = prepare('income-missing-eligibility')
    missing_receipt = _decode(
        missing_env.step(
            'income-missing-eligibility',
            'submit_case',
            missing_submission,
        ).observation
    )['receipt']
    assert missing_receipt['checks']['eligibility_correct'] is False
    assert missing_receipt['passed'] is False
    assert missing_receipt['score'] < 1.0
    missing_env.close('income-missing-eligibility')

    explicit_env, explicit_submission = prepare('income-explicit-eligibility')
    explicit_submission['eligible'] = False
    explicit_receipt = _decode(
        explicit_env.step(
            'income-explicit-eligibility',
            'submit_case',
            explicit_submission,
        ).observation
    )['receipt']
    assert explicit_receipt['checks']['eligibility_correct'] is True
    assert explicit_receipt['passed'] is True
    assert explicit_receipt['score'] == 1.0
    explicit_env.close('income-explicit-eligibility')


def test_case_facts_require_ground_truth_and_prior_document_read():
    seed = 100_001
    case = generate_case(seed)
    key = 'parent1_age'
    source_id = case.accepted_sources[key][0]

    unread_env = OpenFiscaTaxEnv(engine=FakeOpenFiscaEngine())
    unread_id = 'unread-source'
    unread_env.reset(unread_id, task_row(seed))
    unread = _decode(
        unread_env.step(
            unread_id,
            'set_case_fact',
            {'fact_key': key, 'value': case.facts[key], 'source_id': source_id},
        ).observation
    )
    assert unread['ok'] is False
    unread_env.close(unread_id)

    wrong_env = OpenFiscaTaxEnv(engine=FakeOpenFiscaEngine())
    wrong_id = 'wrong-fact-value'
    wrong_env.reset(wrong_id, task_row(seed))
    wrong_env.step(
        wrong_id,
        'read_case_document',
        {'document_id': source_id},
    )
    wrong = _decode(
        wrong_env.step(
            wrong_id,
            'set_case_fact',
            {'fact_key': key, 'value': 99, 'source_id': source_id},
        ).observation
    )
    assert wrong['ok'] is False
    wrong_env.close(wrong_id)


def test_interleaved_sessions_keep_fact_ledgers_isolated():
    seeds = [
        seed
        for seed in range(100_001, 100_100)
        if generate_case(seed).missing_fact != 'parent1_age'
    ][:2]
    cases = [generate_case(seed) for seed in seeds]
    env = OpenFiscaTaxEnv(engine=FakeOpenFiscaEngine(), max_sessions=4)
    episode_ids = [f'isolation-{seed}' for seed in seeds]
    barrier = threading.Barrier(len(seeds))

    for seed, episode_id in zip(seeds, episode_ids, strict=True):
        env.reset(episode_id, task_row(seed))

    def write_age(episode_id, case):
        source = case.accepted_sources['parent1_age'][0]
        barrier.wait()
        env.step(
            episode_id,
            'read_case_document',
            {'document_id': source},
        )
        barrier.wait()
        env.step(
            episode_id,
            'set_case_fact',
            {
                'fact_key': 'parent1_age',
                'value': case.facts['parent1_age'],
                'source_id': source,
            },
        )

    with ThreadPoolExecutor(max_workers=len(seeds)) as executor:
        futures = [
            executor.submit(write_age, episode_id, case)
            for episode_id, case in zip(episode_ids, cases, strict=True)
        ]
        for future in futures:
            future.result()

    for episode_id, case in zip(episode_ids, cases, strict=True):
        status = _decode(
            env.step(episode_id, 'get_case_status', {}).observation
        )
        assert status['accepted_facts'] == ['parent1_age']
        state = env._sessions[episode_id].state
        assert state.fact_values()['parent1_age'] == case.facts['parent1_age']
        assert set(status['missing_facts']) == set(case.required_facts) - {
            'parent1_age'
        }
        env.close(episode_id)


def test_case_generation_is_deterministic_and_hides_document_bodies():
    first = generate_case(100_005)
    second = generate_case(100_005)

    assert first == second
    assert all('body' not in document for document in first.visible_documents)
    assert first.missing_fact in first.required_facts


def test_dependency_progress_is_limited_to_the_target_variable():
    seed = 100_001
    case = generate_case(seed)
    other_variable = next(name for name in TARGET_NAMES if name != case.target_variable)
    env = OpenFiscaTaxEnv(engine=FakeOpenFiscaEngine())
    episode_id = 'non-target-dependency-test'
    env.reset(episode_id, task_row(seed))

    other = env.step(
        episode_id,
        'inspect_dependencies',
        {'variable': other_variable},
    )
    target = env.step(
        episode_id,
        'inspect_dependencies',
        {'variable': case.target_variable},
    )

    _assert_reward(other.reward, 0.0)
    _assert_reward(target.reward, 0.025)
    env.close(episode_id)


def test_evaluation_diagnostics_extract_verifier_checks():
    receipt = {
        'passed': False,
        'checks': {
            'facts_complete': True,
            'numeric_correct': False,
            'evidence_complete': False,
        },
        'reasons': ['numeric mismatch'],
    }
    trajectory = {
        'messages': [
            {
                'role': 'tool',
                'content': json.dumps({'ok': True, 'receipt': receipt}),
            },
        ],
        'rewards': {'env': 0.6},
        'turns': 9,
        'truncated': False,
        'stop_reason': 'stop',
    }

    episode = _episode_summary(200_001, trajectory)

    assert episode['submitted'] is True
    assert episode['failed_checks'] == ['evidence_complete', 'numeric_correct']
    assert _failure_counts([episode]) == {
        'evidence_complete': 1,
        'numeric_correct': 1,
    }


def test_evaluation_summary_uses_requested_split(monkeypatch):
    calls = []

    class Case:
        target_variable = 'af'
        task_family = 'family_benefit'

    def fake_generate_case(seed, split):
        calls.append((seed, split))
        return Case()

    monkeypatch.setattr(evaluate_module, 'generate_case', fake_generate_case)
    summary = evaluate_module._episode_summary(
        300_001,
        {'rewards': {'env': 0.5}, 'turns': 3},
        'test',
    )

    assert calls == [(300_001, 'test')]
    assert summary['target_variable'] == 'af'


def test_filer_response_marks_empty_children_list_as_complete():
    seed = next(
        seed
        for seed in range(100_001, 100_500)
        if generate_case(seed).missing_fact == 'children_ages'
        and not generate_case(seed).filer_answer
    )
    case = generate_case(seed)
    env = OpenFiscaTaxEnv(engine=FakeOpenFiscaEngine())
    episode_id = 'empty-filer-answer-test'
    env.reset(episode_id, task_row(seed))
    response = env.step(
        episode_id,
        'ask_filer',
        {'fact_key': case.missing_fact, 'question': '请确认子女情况。'},
    )
    payload = _decode(response.observation)

    assert payload['answer'] == []
    assert payload['answer_complete'] is True
    assert 'no children' in payload['instruction']
    env.close(episode_id)


def test_progress_rewards_are_idempotent_and_successful_episode_scores_one():
    seed = 100_001
    case = generate_case(seed)
    env = OpenFiscaTaxEnv(engine=FakeOpenFiscaEngine())
    episode_id = 'progress-reward-test'
    env.reset(episode_id, task_row(seed))

    document_id = case.documents[0].document_id
    first_read = env.step(
        episode_id,
        'read_case_document',
        {'document_id': document_id},
    )
    repeated_read = env.step(
        episode_id,
        'read_case_document',
        {'document_id': document_id},
    )
    _assert_reward(first_read.reward, 0.05)
    _assert_reward(repeated_read.reward, 0.0)
    for document in case.documents[1:]:
        env.step(
            episode_id,
            'read_case_document',
            {'document_id': document.document_id},
        )

    first_ask = env.step(
        episode_id,
        'ask_filer',
        {'fact_key': case.missing_fact, 'question': '请补充事实。'},
    )
    repeated_ask = env.step(
        episode_id,
        'ask_filer',
        {'fact_key': case.missing_fact, 'question': '请再次补充事实。'},
    )
    _assert_reward(first_ask.reward, 0.05)
    _assert_reward(repeated_ask.reward, 0.0)

    for key in case.required_facts:
        source = (
            'FILER-RESPONSE'
            if key == case.missing_fact
            else case.accepted_sources[key][0]
        )
        arguments = {
            'fact_key': key,
            'value': case.facts[key],
            'source_id': source,
        }
        first_set = env.step(episode_id, 'set_case_fact', arguments)
        repeated_set = env.step(episode_id, 'set_case_fact', arguments)
        _assert_reward(first_set.reward, 0.025)
        _assert_reward(repeated_set.reward, 0.0)

    first_query = env.step(
        episode_id,
        'query_variable',
        {'variable': case.target_variable},
    )
    repeated_query = env.step(
        episode_id,
        'query_variable',
        {'variable': case.target_variable},
    )
    _assert_reward(first_query.reward, 0.025)
    _assert_reward(repeated_query.reward, 0.0)

    first_inspect = env.step(
        episode_id,
        'inspect_dependencies',
        {'variable': case.target_variable},
    )
    repeated_inspect = env.step(
        episode_id,
        'inspect_dependencies',
        {'variable': case.target_variable},
    )
    _assert_reward(first_inspect.reward, 0.025)
    _assert_reward(repeated_inspect.reward, 0.0)

    first_branch = env.step(episode_id, 'simulate_counterfactual', {})
    repeated_branch = env.step(episode_id, 'simulate_counterfactual', {})
    _assert_reward(first_branch.reward, 0.10)
    _assert_reward(repeated_branch.reward, 0.0)

    first_eligibility = env.step(episode_id, 'check_eligibility', {})
    repeated_eligibility = env.step(episode_id, 'check_eligibility', {})
    _assert_reward(first_eligibility.reward, 0.10)
    _assert_reward(repeated_eligibility.reward, 0.0)

    progress_reward = round(
        0.05
        + 0.05
        + len(case.required_facts) * 0.025
        + 0.025
        + 0.025
        + 0.10
        + 0.10,
        6,
    )
    branch = _decode(first_branch.observation)['branch']
    eligibility = _decode(first_eligibility.observation)
    submission = env.step(
        episode_id,
        'submit_case',
        {
            'variable': case.target_variable,
            'period': case.period,
            'numeric_value': branch['value'],
            'eligible': bool(eligibility['eligible']),
            'evidence_ids': [
                (
                    'FILER-RESPONSE'
                    if key == case.missing_fact
                    else case.accepted_sources[key][0]
                )
                for key in case.required_facts
            ],
            'branch_id': branch['branch_id'],
        },
    )
    _assert_reward(submission.reward, round(1.0 - progress_reward, 6))
    assert _decode(submission.observation)['receipt']['passed'] is True

    duplicate = env.step(
        episode_id,
        'submit_case',
        {
            'variable': case.target_variable,
            'period': case.period,
            'numeric_value': branch['value'],
            'eligible': bool(eligibility['eligible']),
            'evidence_ids': [],
            'branch_id': branch['branch_id'],
        },
    )
    _assert_reward(duplicate.reward, 0.0)
    _assert_reward(env.close(episode_id), 1.0)


def test_real_openfisca_reads_scalar_parameter_and_income_target():
    engine = OpenFiscaEngine()
    assert engine.parameter('geopolitique.age_majorite', '2025-01') == 18.0

    case = next(
        case
        for seed in range(100_001, 100_100)
        if (case := generate_case(seed)).target_variable == 'af'
    )
    facts = {key: case.facts[key] for key in case.required_facts}
    assert engine.calculate(case.target_variable, case.period, facts) >= 0.0


def test_openfisca_engine_serializes_scenario_construction():
    engine = OpenFiscaEngine.__new__(OpenFiscaEngine)
    engine._calculation_lock = threading.Lock()
    active = 0
    max_active = 0
    active_lock = threading.Lock()

    class Scenario:
        def new_simulation(self, debug=False):
            del debug

            class Simulation:
                def calculate(self, variable, period):
                    del variable, period
                    return 0.0

            return Simulation()

    class System:
        def new_scenario(self):
            return Scenario()

    def init_single_entity(*args, **kwargs):
        nonlocal active, max_active
        del args, kwargs
        with active_lock:
            active += 1
            max_active = max(max_active, active)
        threading.Event().wait(0.01)
        with active_lock:
            active -= 1

    engine.system = System()
    engine._init_single_entity = init_single_entity
    facts = {
        'parent1_age': 38,
        'parent2_age': 36,
        'children_ages': [],
        'parent1_salary': 0.0,
        'parent2_salary': 0.0,
        'rent': 0.0,
        'zone_apl': 'zone_1',
        'housing_status': 'locataire_vide',
    }

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(
            lambda _: engine.calculate('af', '2025-01', facts),
            range(2),
        ))

    assert results == [0.0, 0.0]
    assert max_active == 1
