"""Deterministic task generation and row construction."""

from __future__ import annotations

import json
import random
from typing import Any, Dict, Iterator, List, Mapping, Sequence

from twinkle.data_format import pack_user_data

from .engine import OpenFiscaEngine
from .models import (
    CaseDocument,
    FACT_SPECS,
    TaskCase,
)


TARGET_NAMES = tuple(OpenFiscaEngine.targets())


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _document_body(fields: Mapping[str, Any], note: str) -> str:
    lines = [note]
    for key, value in fields.items():
        label = FACT_SPECS[key].label
        lines.append(f'- {key} / {label}: {_json(value)}')
    return '\n'.join(lines)


def generate_case(seed: int, split: str = 'train') -> TaskCase:
    """Generate one deterministic case without using an LLM."""

    if split not in ('train', 'dev', 'test'):
        raise ValueError(f'unknown split {split!r}')
    rng = random.Random(int(seed))
    target_variable = rng.choice(TARGET_NAMES)
    meta = OpenFiscaEngine.targets()[target_variable]
    target_label = meta['label']
    target_entity = meta['entity']
    period = meta['period']

    if target_variable == 'af':
        children_ages = sorted([rng.randint(3, 15), rng.randint(3, 17)])
    else:
        child_count = rng.choices([0, 1, 2, 3], weights=[25, 30, 35, 10], k=1)[0]
        children_ages = sorted(rng.randint(2, 17) for _ in range(child_count))

    parent1_age = rng.randint(27, 56)
    parent2_age = rng.randint(25, 58)
    parent1_salary = float(rng.choice([0, 900, 1400, 1900, 2400, 3200, 4200]))
    parent2_salary = float(rng.choice([0, 0, 700, 1200, 1800, 2600]))
    rent = float(rng.choice([420, 560, 720, 890, 1100, 1350]))
    zone_apl = rng.choice(['zone_1', 'zone_2', 'zone_3'])
    housing_status = rng.choice(['locataire_vide', 'locataire_hlm', 'locataire_meuble'])

    facts = {
        'parent1_age': parent1_age,
        'parent2_age': parent2_age,
        'children_ages': children_ages,
        'parent1_salary': parent1_salary,
        'parent2_salary': parent2_salary,
        'rent': rent,
        'zone_apl': zone_apl,
        'housing_status': housing_status,
    }
    required = OpenFiscaEngine.required_facts(target_variable)
    missing_fact = rng.choice(required)

    documents = _build_documents(seed, facts, missing_fact)
    accepted_sources = _accepted_sources(documents, missing_fact)
    question = {
        'rsa': '请计算 2025 年 1 月的 RSA 月度金额，并判断是否有资格领取。',
        'af': '请计算 2025 年 1 月的家庭津贴，并判断是否有资格领取。',
        'aide_logement': '请计算 2025 年 1 月的住房补助，并判断是否有资格领取。',
        'revenu_disponible': '请计算该家庭 2025 年度的可支配收入。',
        'niveau_de_vie': '请计算该家庭 2025 年度的人均生活水平。',
    }[target_variable]
    return TaskCase(
        case_id=f'OFA-{int(seed):08d}',
        seed=int(seed),
        split=split,
        target_variable=target_variable,
        target_label=target_label,
        target_entity=target_entity,
        period=period,
        question=question,
        facts=facts,
        documents=documents,
        required_facts=required,
        missing_fact=missing_fact,
        accepted_sources=accepted_sources,
        filer_answer=facts[missing_fact],
        dependency_hint=OpenFiscaEngine.dependency_hint(target_variable),
        task_family=meta['task_family'],
    )


def _build_documents(
    seed: int,
    facts: Mapping[str, Any],
    missing_fact: str,
) -> List[CaseDocument]:
    documents: List[CaseDocument] = []
    family_facts = {
        key: facts[key]
        for key in (
            'parent1_age',
            'parent2_age',
            'children_ages',
            'zone_apl',
            'housing_status',
        )
        if key != missing_fact
    }
    documents.append(
        CaseDocument(
            document_id='DOC-FAMILY',
            title='家庭情况与住房所在区域',
            kind='family_record',
            body=_document_body(family_facts, '由家庭关系登记表整理的合成案件材料。'),
            facts=family_facts,
        )
    )

    if missing_fact != 'parent1_salary':
        salary_facts = {'parent1_salary': facts['parent1_salary']}
        documents.append(
            CaseDocument(
                document_id='DOC-PAY-P1-2025',
                title='主要申报人 2025 年工资单',
                kind='payslip',
                body=_document_body(salary_facts, '2025 年当前期间工资单。'),
                facts=salary_facts,
            )
        )
    else:
        documents.append(
            CaseDocument(
                document_id='DOC-PAY-P1-2024',
                title='主要申报人 2024 年历史工资单',
                kind='historical_payslip',
                body=_document_body(
                    {'parent1_salary': facts['parent1_salary'] + 150.0},
                    '这是 2024 年历史材料，不能作为 2025 年案件事实。',
                ),
            )
        )

    if missing_fact != 'parent2_salary':
        salary_facts = {'parent2_salary': facts['parent2_salary']}
        documents.append(
            CaseDocument(
                document_id='DOC-PAY-P2-2025',
                title='配偶 2025 年工资单',
                kind='payslip',
                body=_document_body(salary_facts, '2025 年当前期间工资单。'),
                facts=salary_facts,
            )
        )

    lease_facts = {
        key: facts[key]
        for key in ('rent', 'housing_status', 'zone_apl')
        if key != missing_fact
    }
    if lease_facts:
        documents.append(
            CaseDocument(
                document_id='DOC-LEASE-2025',
                title='当前住房租约摘要',
                kind='lease',
                body=_document_body(lease_facts, f'租约编号 LEASE-{int(seed) % 10000:04d}。'),
                facts=lease_facts,
            )
        )
    documents.append(
        CaseDocument(
            document_id='DOC-NOTE',
            title='案件办理说明',
            kind='case_note',
            body=(
                '本案件要求使用当前年度材料。历史工资单、过期租约和口头说明可能互相冲突。'
                '任何写入事实账本的字段都必须来自可引用材料的当前字段；缺失字段必须通过补件询问。'
            ),
        )
    )
    return documents


def _accepted_sources(
    documents: Sequence[CaseDocument],
    missing_fact: str,
) -> Dict[str, List[str]]:
    accepted: Dict[str, List[str]] = {}
    for document in documents:
        for key in document.facts:
            accepted.setdefault(key, []).append(document.document_id)
    accepted[missing_fact] = ['FILER-RESPONSE']
    return accepted


def task_row(seed: int, split: str = 'train') -> Dict[str, Any]:
    """Build the trajectory row passed to ``StreamingDriver``."""

    case = generate_case(seed, split)
    return {
        'messages': [
            {
                'role': 'system',
                'content': (
                    '你是一名严谨的税福利案件办理员。只能使用工具返回的事实和 OpenFisca 结果，'
                    '不得猜测金额，不得把历史材料当成当前事实。每轮直接发起工具调用，不输出计划、'
                    '推理过程或自然语言解释；相互独立的读取和事实写入可以在同一轮并行完成。'
                    '收到工具结果后立即继续，不要重复已经成功的调用。'
                ),
            },
            {'role': 'user', 'content': case.public_prompt()},
        ],
        'user_data': pack_user_data(
            {
                'case_seed': int(seed),
                'split': split,
                'case_manager': 'openfisca_tax_cases',
            }
        ),
    }


def evaluation_row(seed: int, split: str = 'dev') -> Dict[str, Any]:
    """Build a deterministic one-sample evaluation row."""

    row = task_row(seed, split)
    row.update({
        'group_key': int(seed),
        'sample_index': 0,
        'group_attempt': 0,
    })
    return row


def split_seeds(split: str, count: int) -> List[int]:
    offsets = {'train': 100_000, 'dev': 200_000, 'test': 300_000}
    if split not in offsets:
        raise ValueError(split)
    return list(range(offsets[split], offsets[split] + int(count)))


class TaskRows:
    """A tiny deterministic batch source for ``StreamingDriver``."""

    def __init__(self, split: str, count: int, batch_size: int = 4) -> None:
        if batch_size < 1:
            raise ValueError('batch_size must be positive')
        self.split = split
        self.count = int(count)
        self.batch_size = int(batch_size)

    def __iter__(self) -> Iterator[List[Dict[str, Any]]]:
        rows = [task_row(seed, self.split) for seed in split_seeds(self.split, self.count)]
        for start in range(0, len(rows), self.batch_size):
            yield rows[start:start + self.batch_size]

    def __len__(self) -> int:
        return (self.count + self.batch_size - 1) // self.batch_size
