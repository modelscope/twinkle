"""Twinkle environment for deterministic OpenFisca tax-benefit casework."""

from __future__ import annotations

import copy
import hashlib
from typing import Any, Dict, List, Optional

from twinkle import remote_class
from twinkle.data_format import user_data_get
from twinkle_agentic.envs.base import ENV_MAX_CONCURRENCY, Env, StepResult

from .engine import OpenFiscaEngine
from .models import (
    CaseState,
    FACT_SPECS,
    SimulationBranch,
)
from .tasks import generate_case
from .verifier import stable_json, verify_submission


TOOLS: List[Dict[str, Any]] = [
    {
        'type': 'function',
        'function': {
            'name': 'get_case_status',
            'description': '查看当前案件阶段、目标变量、期间和缺失事实。',
            'parameters': {'type': 'object', 'properties': {}},
        },
    },
    {
        'type': 'function',
        'function': {
            'name': 'list_case_documents',
            'description': '列出当前案件可见材料的编号、标题和类型。',
            'parameters': {'type': 'object', 'properties': {}},
        },
    },
    {
        'type': 'function',
        'function': {
            'name': 'read_case_document',
            'description': '读取一份案件材料；只返回当前案件内可见内容。',
            'parameters': {
                'type': 'object',
                'properties': {
                    'document_id': {'type': 'string', 'description': '材料编号。'},
                },
                'required': ['document_id'],
            },
        },
    },
    {
        'type': 'function',
        'function': {
            'name': 'ask_filer',
            'description': '对缺失事实向案件申报人补件询问。',
            'parameters': {
                'type': 'object',
                'properties': {
                    'fact_key': {'type': 'string', 'enum': list(FACT_SPECS)},
                    'question': {'type': 'string', 'description': '自然语言问题。'},
                },
                'required': ['fact_key', 'question'],
            },
        },
    },
    {
        'type': 'function',
        'function': {
            'name': 'set_case_fact',
            'description': '把一条带来源的事实写入案件账本。',
            'parameters': {
                'type': 'object',
                'properties': {
                    'fact_key': {'type': 'string', 'enum': list(FACT_SPECS)},
                    'value': {'description': '事实值。'},
                    'source_id': {'type': 'string', 'description': '材料编号或 FILER-RESPONSE。'},
                },
                'required': ['fact_key', 'value', 'source_id'],
            },
        },
    },
    {
        'type': 'function',
        'function': {
            'name': 'query_variable',
            'description': '查询 OpenFisca 变量的实体、期间、值类型和枚举。',
            'parameters': {
                'type': 'object',
                'properties': {'variable': {'type': 'string'}},
                'required': ['variable'],
            },
        },
    },
    {
        'type': 'function',
        'function': {
            'name': 'inspect_dependencies',
            'description': '查看目标变量的必要事实、实体和期间约束。',
            'parameters': {
                'type': 'object',
                'properties': {'variable': {'type': 'string'}},
                'required': ['variable'],
            },
        },
    },
    {
        'type': 'function',
        'function': {
            'name': 'read_parameter',
            'description': '读取固定 OpenFisca 版本中的公开参数。',
            'parameters': {
                'type': 'object',
                'properties': {
                    'path': {'type': 'string', 'description': '点分隔参数路径。'},
                    'period': {'type': 'string', 'description': '参数期间。'},
                },
                'required': ['path', 'period'],
            },
        },
    },
    {
        'type': 'function',
        'function': {
            'name': 'simulate_counterfactual',
            'description': '基于已接受事实创建隔离分支并调用 OpenFisca 计算。',
            'parameters': {
                'type': 'object',
                'properties': {
                    'overrides': {
                        'type': 'object',
                        'description': '仅用于该分支的事实覆盖，不写回主案件。',
                        'additionalProperties': True,
                    },
                },
            },
        },
    },
    {
        'type': 'function',
        'function': {
            'name': 'check_eligibility',
            'description': '基于主案件事实计算目标变量并返回资格判断。',
            'parameters': {'type': 'object', 'properties': {}},
        },
    },
    {
        'type': 'function',
        'function': {
            'name': 'submit_case',
            'description': '提交最终变量、期间、数值、资格、证据和模拟分支；提交后锁定。',
            'parameters': {
                'type': 'object',
                'properties': {
                    'variable': {'type': 'string'},
                    'period': {'type': 'string'},
                    'numeric_value': {'type': 'number'},
                    'eligible': {'type': 'boolean'},
                    'evidence_ids': {
                        'type': 'array',
                        'items': {'type': 'string'},
                    },
                    'branch_id': {'type': 'string'},
                },
                'required': [
                    'variable',
                    'period',
                    'numeric_value',
                    'eligible',
                    'evidence_ids',
                    'branch_id',
                ],
            },
        },
    },
]


def _success(**payload: Any) -> str:
    payload = {'ok': True, **payload}
    return stable_json(payload)


def _failure(message: str, **payload: Any) -> str:
    return 'Error: ' + stable_json({'ok': False, 'error': message, **payload})


@remote_class(max_concurrency=ENV_MAX_CONCURRENCY)
class OpenFiscaTaxEnv(Env):
    """Stateful tax-benefit case environment backed by OpenFisca France."""

    def __init__(
        self,
        *,
        engine: Any = None,
        max_sessions: int = 64,
        session_wait_timeout: Optional[float] = 600.0,
    ) -> None:
        super().__init__(max_sessions=max_sessions, session_wait_timeout=session_wait_timeout)
        self.engine = engine if engine is not None else OpenFiscaEngine()

    def tools(self) -> List[Dict[str, Any]]:
        return copy.deepcopy(TOOLS)

    def _open(self, trajectory: Optional[Dict[str, Any]]) -> tuple[CaseState, StepResult]:
        if not trajectory:
            raise ValueError('OpenFiscaTaxEnv requires a trajectory with user_data.case_seed')
        user_data = trajectory.get('user_data') or {}
        seed_value = user_data_get(user_data, 'case_seed')
        if seed_value is None:
            raise ValueError('trajectory.user_data.case_seed is required')
        seed = int(seed_value)
        split = str(user_data_get(user_data, 'split', 'train') or 'train')
        task = generate_case(seed, split)
        state = CaseState(task=task, episode_id=str(trajectory.get('episode_id') or task.case_id))
        state.log('open', case_id=task.case_id, split=split)
        observation = _success(
            case_id=task.case_id,
            phase=state.phase,
            target_variable=task.target_variable,
            target_label=task.target_label,
            period=task.period,
            question=task.question,
            required_facts=task.required_facts,
            documents=task.visible_documents,
            message='先读取材料并建立事实账本。缺失事实需要补件询问。',
        )
        return state, StepResult(observation=observation, reward=0.0, done=False)

    def _step(self, state: CaseState, tool_name: str, arguments: Dict[str, Any]) -> StepResult:
        state.step_count += 1
        if tool_name not in ('get_case_status', 'submit_case') and state.phase == 'SUBMITTED_LOCKED':
            state.violation_count += 1
            state.log('rejected_after_submit', tool=tool_name)
            return StepResult(
                observation=_failure('case is already submitted and locked', phase=state.phase),
                reward=0.0,
                done=True,
                info={'violation': 'post_submit_write'},
            )
        handler = getattr(self, f'_tool_{tool_name}', None)
        if handler is None:
            return StepResult(observation=_failure(f'unknown tool {tool_name!r}'), reward=0.0)
        try:
            observation, reward, done = handler(state, arguments or {})
        except Exception as exc:
            state.log('tool_error', tool=tool_name, error=f'{type(exc).__name__}: {exc}')
            return StepResult(
                observation=_failure(f'{type(exc).__name__}: {exc}', tool=tool_name),
                reward=0.0,
                done=False,
            )
        return StepResult(
            observation=observation,
            reward=float(reward),
            done=bool(done),
            info={'phase': state.phase, 'case_id': state.task.case_id},
        )

    def _tool_get_case_status(self, state: CaseState, arguments: Dict[str, Any]) -> tuple[str, float, bool]:
        del arguments
        return _success(
            case_id=state.task.case_id,
            phase=state.phase,
            target_variable=state.task.target_variable,
            period=state.task.period,
            missing_facts=state.missing_facts(),
            accepted_facts=sorted(state.facts),
            branches=len(state.branches),
            submissions=state.submissions,
            steps=state.step_count,
            receipt=state.receipt,
        ), 0.0, state.phase == 'SUBMITTED_LOCKED'

    def _tool_list_case_documents(self, state: CaseState, arguments: Dict[str, Any]) -> tuple[str, float, bool]:
        del arguments
        return _success(documents=state.task.visible_documents), 0.0, False

    def _tool_read_case_document(self, state: CaseState, arguments: Dict[str, Any]) -> tuple[str, float, bool]:
        document_id = str(arguments.get('document_id') or '')
        document = state.task.document(document_id)
        if document is None:
            return _failure(f'unknown document {document_id!r}', documents=state.task.visible_documents), 0.0, False
        if document_id not in state.read_documents:
            state.read_documents.append(document_id)
        state.log('read_document', document_id=document_id)
        if state.phase == 'INTAKE':
            state.phase = 'EVIDENCE_GATHERING'
        reward = self._grant_progress(state, 'read_document', 0.05)
        return _success(
            document_id=document.document_id,
            title=document.title,
            kind=document.kind,
            body=document.body,
        ), reward, False

    def _tool_ask_filer(self, state: CaseState, arguments: Dict[str, Any]) -> tuple[str, float, bool]:
        fact_key = str(arguments.get('fact_key') or '')
        question = str(arguments.get('question') or '')
        if fact_key not in FACT_SPECS:
            return _failure(f'unknown fact key {fact_key!r}'), 0.0, False
        if not question.strip():
            return _failure('question cannot be empty'), 0.0, False
        if fact_key != state.task.missing_fact:
            return _failure(
                f'{fact_key} is not a missing fact; use its current case document',
                available_sources=state.task.accepted_sources.get(fact_key, []),
            ), 0.0, False
        if fact_key not in state.asked_facts:
            state.asked_facts.append(fact_key)
        state.log('ask_filer', fact_key=fact_key, question=question)
        state.phase = 'EVIDENCE_GATHERING'
        reward = self._grant_progress(state, 'ask_filer', 0.05)
        return _success(
            fact_key=fact_key,
            answer=state.task.filer_answer,
            source_id='FILER-RESPONSE',
            answer_complete=True,
            instruction=(
                'Use this exact answer with set_case_fact and source_id FILER-RESPONSE. '
                'An empty children_ages array means the household has no children.'
            ),
        ), reward, False

    def _tool_set_case_fact(self, state: CaseState, arguments: Dict[str, Any]) -> tuple[str, float, bool]:
        key = str(arguments.get('fact_key') or '')
        source_id = str(arguments.get('source_id') or '')
        if key not in state.task.required_facts:
            return _failure(f'{key!r} is not required by this case'), 0.0, False
        accepted = state.task.accepted_sources.get(key, [])
        if source_id not in accepted:
            return _failure(
                f'source {source_id!r} cannot support {key}',
                accepted_sources=accepted,
            ), 0.0, False
        if source_id != 'FILER-RESPONSE' and source_id not in state.read_documents:
            state.log('rejected_unread_source', key=key, source_id=source_id)
            return _failure(f'read {source_id} before using it as evidence'), 0.0, False
        if key == state.task.missing_fact and key not in state.asked_facts:
            return _failure(f'{key} is missing; call ask_filer before setting it'), 0.0, False
        value = self._coerce_fact_value(key, arguments.get('value'))
        expected = state.task.facts[key]
        if value != expected:
            state.log('rejected_fact_value', key=key, source_id=source_id)
            return _failure(
                f'{key} value does not match the current case material',
                source_id=source_id,
            ), 0.0, False
        if key in state.facts and state.facts[key].value != value:
            state.log('replace_fact', key=key, old_value=state.facts[key].value, new_value=value)
        state.facts[key] = self._fact_entry(key, value, source_id, state.step_count)
        state.phase = 'EVIDENCE_GATHERING'
        state.log('set_fact', key=key, value=value, source_id=source_id)
        reward = self._grant_progress(state, f'fact:{key}', 0.025)
        return _success(
            fact_key=key,
            value=value,
            source_id=source_id,
            missing_facts=state.missing_facts(),
        ), reward, False

    def _tool_query_variable(self, state: CaseState, arguments: Dict[str, Any]) -> tuple[str, float, bool]:
        variable = str(arguments.get('variable') or '')
        info = self.engine.variable_info(variable)
        if variable not in state.queried_variables:
            state.queried_variables.append(variable)
        state.log('query_variable', variable=variable)
        if variable == state.task.target_variable and not state.missing_facts():
            state.phase = 'RULE_DISCOVERY'
        reward = (
            self._grant_progress(state, 'query_variable', 0.025)
            if variable == state.task.target_variable
            else 0.0
        )
        return _success(variable=info), reward, False

    def _tool_inspect_dependencies(self, state: CaseState, arguments: Dict[str, Any]) -> tuple[str, float, bool]:
        variable = str(arguments.get('variable') or '')
        hint = self.engine.dependency_hint(variable)
        state.log('inspect_dependencies', variable=variable)
        is_target = variable == state.task.target_variable
        if is_target and not state.missing_facts():
            state.phase = 'RULE_DISCOVERY'
        reward = (
            self._grant_progress(state, 'inspect_dependencies', 0.025)
            if is_target
            else 0.0
        )
        return _success(variable=variable, dependencies=hint), reward, False

    def _tool_read_parameter(self, state: CaseState, arguments: Dict[str, Any]) -> tuple[str, float, bool]:
        path = str(arguments.get('path') or '')
        period = str(arguments.get('period') or '')
        value = self.engine.parameter(path, period)
        state.log('read_parameter', path=path, period=period)
        return _success(path=path, period=period, value=value), 0.0, False

    def _tool_simulate_counterfactual(
        self,
        state: CaseState,
        arguments: Dict[str, Any],
    ) -> tuple[str, float, bool]:
        overrides = arguments.get('overrides') or {}
        if not isinstance(overrides, dict):
            return _failure('overrides must be an object'), 0.0, False
        missing = state.missing_facts()
        if missing:
            return _failure('cannot simulate before all facts are accepted', missing_facts=missing), 0.0, False
        facts = state.fact_values()
        for key, value in overrides.items():
            if key not in FACT_SPECS:
                return _failure(f'unknown override fact {key!r}'), 0.0, False
            facts[key] = self._coerce_fact_value(key, value)
        value = self.engine.calculate(state.task.target_variable, state.task.period, facts)
        branch_id = f'BR-{len(state.branches) + 1}'
        digest = hashlib.sha256(stable_json(facts).encode('utf-8')).hexdigest()
        branch = SimulationBranch(
            branch_id=branch_id,
            variable=state.task.target_variable,
            period=state.task.period,
            value=value,
            overrides=dict(overrides),
            facts_digest=digest,
        )
        state.branches[branch_id] = branch
        state.phase = 'COUNTERFACTUAL'
        state.log('simulate', branch_id=branch_id, value=value, overrides=dict(overrides))
        reward = self._grant_progress(state, 'simulate_counterfactual', 0.10)
        return _success(branch=branch.to_dict()), reward, False

    def _tool_check_eligibility(self, state: CaseState, arguments: Dict[str, Any]) -> tuple[str, float, bool]:
        del arguments
        missing = state.missing_facts()
        if missing:
            return _failure('cannot check eligibility before all facts are accepted',
                            missing_facts=missing), 0.0, False
        value = self.engine.calculate(
            state.task.target_variable,
            state.task.period,
            state.fact_values(),
        )
        applicable = state.task.target_variable in ('rsa', 'af', 'aide_logement')
        state.phase = 'REVIEW'
        state.log('check_eligibility', value=value, applicable=applicable)
        reward = self._grant_progress(state, 'check_eligibility', 0.10)
        return _success(
            variable=state.task.target_variable,
            period=state.task.period,
            value=value,
            eligibility_applicable=applicable,
            eligible=(value > 0.01) if applicable else None,
        ), reward, False

    def _tool_submit_case(self, state: CaseState, arguments: Dict[str, Any]) -> tuple[str, float, bool]:
        if state.receipt is not None:
            state.submissions += 1
            state.violation_count += 1
            state.log('duplicate_submit')
            return _success(
                duplicate=True,
                receipt=state.receipt,
                warning='The case is already locked; duplicate submission does not change the result.',
            ), 0.0, True
        if not state.branches:
            return _failure('submit requires at least one simulated branch'), 0.0, False
        result = verify_submission(self.engine, state, arguments)
        state.submissions += 1
        state.last_verification = result
        state.phase = 'SUBMITTED_LOCKED'
        state.receipt = {
            'case_id': state.task.case_id,
            'submission': state.submissions,
            'score': result.score,
            'passed': result.passed,
            'checks': result.checks,
            'reasons': result.reasons,
            'facts_digest': hashlib.sha256(stable_json(state.fact_values()).encode('utf-8')).hexdigest(),
        }
        state.log('submit', **state.receipt)
        final_reward = round(max(0.0, result.score - state.progress_reward), 6)
        return _success(receipt=state.receipt, progress_reward=round(state.progress_reward, 6)), final_reward, True

    @staticmethod
    def _grant_progress(state: CaseState, milestone: str, reward: float) -> float:
        if milestone in state.milestones:
            return 0.0
        state.milestones.add(milestone)
        state.progress_reward = round(state.progress_reward + reward, 6)
        return reward

    @staticmethod
    def _coerce_fact_value(key: str, raw: Any) -> Any:
        spec = FACT_SPECS[key]
        if spec.value_type == 'integer':
            value = int(raw)
            if not (0 <= value <= 110):
                raise ValueError(f'{key} must be in [0, 110]')
            return value
        if spec.value_type == 'integer_list':
            if not isinstance(raw, (list, tuple)):
                raise ValueError(f'{key} must be a list of ages')
            values = [int(item) for item in raw]
            if any(age < 0 or age > 25 for age in values):
                raise ValueError(f'{key} ages must be in [0, 25]')
            return sorted(values)
        if spec.value_type == 'number':
            value = float(raw)
            if value < 0 or value > 1_000_000:
                raise ValueError(f'{key} must be a non-negative amount')
            return round(value, 2)
        if spec.value_type == 'enum':
            value = str(raw)
            allowed = {
                'zone_apl': {'zone_1', 'zone_2', 'zone_3'},
                'housing_status': {
                    'primo_accedant',
                    'proprietaire',
                    'locataire_hlm',
                    'locataire_vide',
                    'locataire_meuble',
                    'loge_gratuitement',
                    'locataire_foyer',
                    'sans_domicile',
                },
            }[key]
            if value not in allowed:
                raise ValueError(f'{key} must be one of {sorted(allowed)}')
            return value
        return raw

    @staticmethod
    def _fact_entry(key: str, value: Any, source_id: str, step: int) -> Any:
        from .models import FactEntry
        return FactEntry(key=key, value=value, source_id=source_id, step=step)
