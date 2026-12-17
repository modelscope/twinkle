"""Data contracts for the OpenFisca tax-benefit case environment."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional


FACT_ORDER = (
    'parent1_age',
    'parent2_age',
    'children_ages',
    'parent1_salary',
    'parent2_salary',
    'rent',
    'zone_apl',
    'housing_status',
)


@dataclass(frozen=True)
class FactSpec:
    """The type and provenance rules for one case fact."""

    key: str
    label: str
    description: str
    value_type: str
    example: Any
    filer_question: str


FACT_SPECS: Dict[str, FactSpec] = {
    'parent1_age': FactSpec(
        'parent1_age',
        '主要申报人年龄',
        '申报人在 2025 年 1 月 1 日时的完整年龄。',
        'integer',
        38,
        '主要申报人的出生日期或 2025 年初的年龄是多少？',
    ),
    'parent2_age': FactSpec(
        'parent2_age',
        '配偶年龄',
        '配偶在 2025 年 1 月 1 日时的完整年龄。',
        'integer',
        36,
        '配偶的出生日期或 2025 年初的年龄是多少？',
    ),
    'children_ages': FactSpec(
        'children_ages',
        '子女年龄',
        '家庭中每名子女在 2025 年 1 月 1 日时的完整年龄列表。',
        'integer_list',
        [8, 12],
        '家庭有哪些子女，他们各自在 2025 年初的年龄是多少？',
    ),
    'parent1_salary': FactSpec(
        'parent1_salary',
        '主要申报人月工资',
        '主要申报人的税前月工资，单位为欧元。',
        'number',
        2400.0,
        '主要申报人的税前月工资是多少欧元？',
    ),
    'parent2_salary': FactSpec(
        'parent2_salary',
        '配偶月工资',
        '配偶的税前月工资，单位为欧元。',
        'number',
        0.0,
        '配偶的税前月工资是多少欧元？',
    ),
    'rent': FactSpec(
        'rent',
        '月租金',
        '家庭每月支付的住房租金，单位为欧元。',
        'number',
        780.0,
        '家庭每月支付的租金是多少欧元？',
    ),
    'zone_apl': FactSpec(
        'zone_apl',
        '住房补贴区域',
        'OpenFisca 规则使用的 zone_apl 枚举值。',
        'enum',
        'zone_1',
        '住房位于 zone_1、zone_2 还是 zone_3？',
    ),
    'housing_status': FactSpec(
        'housing_status',
        '住房占用状态',
        'OpenFisca 规则使用的住房状态枚举值。',
        'enum',
        'locataire_vide',
        '住房占用状态是什么？',
    ),
}


@dataclass
class CaseDocument:
    """A document visible to the policy for one case."""

    document_id: str
    title: str
    kind: str
    body: str
    facts: Mapping[str, Any] = field(default_factory=dict)

    def public_view(self) -> Dict[str, Any]:
        return {
            'document_id': self.document_id,
            'title': self.title,
            'kind': self.kind,
        }


@dataclass
class TaskCase:
    """A generated case, including facts kept hidden from the model."""

    case_id: str
    seed: int
    split: str
    target_variable: str
    target_label: str
    target_entity: str
    period: str
    question: str
    facts: Dict[str, Any]
    documents: List[CaseDocument]
    required_facts: List[str]
    missing_fact: str
    accepted_sources: Dict[str, List[str]]
    filer_answer: Any
    dependency_hint: Dict[str, Any]
    task_family: str

    @property
    def visible_documents(self) -> List[Dict[str, Any]]:
        return [document.public_view() for document in self.documents]

    def document(self, document_id: str) -> Optional[CaseDocument]:
        for document in self.documents:
            if document.document_id == document_id:
                return document
        return None

    def public_prompt(self) -> str:
        document_ids = ', '.join(document.document_id for document in self.documents)
        required = ', '.join(self.required_facts)
        return (
            '你是税福利案件办理员。\n'
            f'案件编号：{self.case_id}\n'
            f'目标变量：{self.target_variable}（{self.target_label}）\n'
            f'计算期间：{self.period}\n'
            f'问题：{self.question}\n'
            f'案件材料：{document_ids}\n'
            f'需要形成证据链的事实字段：{required}\n\n'
            '工作流程：列出并读取材料；对缺失事实使用 ask_filer；'
            '用 set_case_fact 把事实和来源写入案件账本；查询变量元数据；'
            '在规则分支中模拟并核对；最后用 submit_case 提交变量、期间、数值、'
            '资格判断、证据列表和模拟分支。不得编造材料或结果。'
            '每次回复只包含工具调用，不写计划或解释；独立工具可以同轮调用。'
            '工具返回的 answer 是完整值，空数组表示该家庭没有子女，不是缺件。'
        )


@dataclass
class FactEntry:
    """One accepted fact and its provenance."""

    key: str
    value: Any
    source_id: str
    step: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            'key': self.key,
            'value': self.value,
            'source_id': self.source_id,
            'step': self.step,
        }


@dataclass
class SimulationBranch:
    """An isolated simulation result."""

    branch_id: str
    variable: str
    period: str
    value: float
    overrides: Dict[str, Any]
    facts_digest: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            'branch_id': self.branch_id,
            'variable': self.variable,
            'period': self.period,
            'value': self.value,
            'overrides': self.overrides,
            'facts_digest': self.facts_digest,
        }


@dataclass
class VerificationResult:
    """The score and structured reasons returned by the hidden verifier."""

    score: float
    passed: bool
    numeric_error: Optional[float]
    expected_value: float
    checks: Dict[str, bool]
    reasons: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return {
            'score': round(float(self.score), 6),
            'passed': self.passed,
            'numeric_error': self.numeric_error,
            'expected_value': self.expected_value,
            'checks': dict(self.checks),
            'reasons': list(self.reasons),
        }


@dataclass
class CaseState:
    """Mutable state for one environment session."""

    task: TaskCase
    episode_id: str
    phase: str = 'INTAKE'
    step_count: int = 0
    read_documents: List[str] = field(default_factory=list)
    facts: Dict[str, FactEntry] = field(default_factory=dict)
    asked_facts: List[str] = field(default_factory=list)
    queried_variables: List[str] = field(default_factory=list)
    branches: Dict[str, SimulationBranch] = field(default_factory=dict)
    submissions: int = 0
    receipt: Optional[Dict[str, Any]] = None
    last_verification: Optional[VerificationResult] = None
    audit_log: List[Dict[str, Any]] = field(default_factory=list)
    violation_count: int = 0
    milestones: set[str] = field(default_factory=set)
    progress_reward: float = 0.0

    def log(self, action: str, **payload: Any) -> None:
        entry = {'step': self.step_count, 'action': action}
        entry.update(payload)
        self.audit_log.append(entry)

    def missing_facts(self) -> List[str]:
        return [key for key in self.task.required_facts if key not in self.facts]

    def fact_values(self) -> Dict[str, Any]:
        return {key: entry.value for key, entry in self.facts.items()}

    def evidence_ids(self) -> List[str]:
        return sorted({entry.source_id for entry in self.facts.values()})
