"""Thin, deterministic adapter around OpenFisca France."""

from __future__ import annotations

import datetime as dt
import threading
from typing import Any, Dict, List, Mapping, Optional

import numpy as np


TARGETS: Dict[str, Dict[str, Any]] = {
    'rsa': {
        'label': 'RSA 月度补助',
        'entity': 'famille',
        'period': '2025-01',
        'kind': 'benefit',
        'task_family': 'minimum_income',
    },
    'af': {
        'label': '家庭津贴',
        'entity': 'famille',
        'period': '2025-01',
        'kind': 'benefit',
        'task_family': 'family_benefit',
    },
    'aide_logement': {
        'label': '住房补助',
        'entity': 'famille',
        'period': '2025-01',
        'kind': 'benefit',
        'task_family': 'housing_benefit',
    },
    'revenu_disponible': {
        'label': '年度可支配收入',
        'entity': 'menage',
        'period': '2025',
        'kind': 'income',
        'task_family': 'household_income',
    },
    'niveau_de_vie': {
        'label': '年度生活水平',
        'entity': 'menage',
        'period': '2025',
        'kind': 'income',
        'task_family': 'living_standard',
    },
}


REQUIRED_FACTS: Dict[str, List[str]] = {
    'rsa': [
        'parent1_age',
        'parent2_age',
        'children_ages',
        'parent1_salary',
        'parent2_salary',
        'rent',
        'zone_apl',
        'housing_status',
    ],
    'af': [
        'parent1_age',
        'parent2_age',
        'children_ages',
    ],
    'aide_logement': [
        'parent1_age',
        'parent2_age',
        'children_ages',
        'parent1_salary',
        'parent2_salary',
        'rent',
        'zone_apl',
        'housing_status',
    ],
    'revenu_disponible': [
        'parent1_age',
        'parent2_age',
        'children_ages',
        'parent1_salary',
        'parent2_salary',
        'rent',
        'zone_apl',
        'housing_status',
    ],
    'niveau_de_vie': [
        'parent1_age',
        'parent2_age',
        'children_ages',
        'parent1_salary',
        'parent2_salary',
        'rent',
        'zone_apl',
        'housing_status',
    ],
}


DEPENDENCY_HINTS: Dict[str, Dict[str, Any]] = {
    'rsa': {
        'required_inputs': REQUIRED_FACTS['rsa'],
        'summary': 'RSA 使用家庭实体和月度资源；工资、配偶和子女情况会参与资格与金额计算。',
        'period_rule': 'definition_period=month，不能请求年度期间。',
    },
    'af': {
        'required_inputs': REQUIRED_FACTS['af'],
        'summary': '家庭津贴使用 famille 实体；子女人数和年龄影响资格与金额。',
        'period_rule': 'definition_period=month。',
    },
    'aide_logement': {
        'required_inputs': REQUIRED_FACTS['aide_logement'],
        'summary': '住房补助组合 apl/als/alf；收入、租金、zone_apl 和住房状态共同决定结果。',
        'period_rule': 'definition_period=month。',
    },
    'revenu_disponible': {
        'required_inputs': REQUIRED_FACTS['revenu_disponible'],
        'summary': '年度可支配收入由家庭资源、税收、社会转移和住房支出共同派生。',
        'period_rule': '年度变量，使用 2025。',
    },
    'niveau_de_vie': {
        'required_inputs': REQUIRED_FACTS['niveau_de_vie'],
        'summary': '生活水平是可支配收入按消费单位调整后的派生变量。',
        'period_rule': '年度变量，使用 2025。',
    },
}


class OpenFiscaEngine:
    """Load France rules once per process and calculate one case at a time."""

    def __init__(self) -> None:
        from openfisca_france import FranceTaxBenefitSystem
        from openfisca_france.scenarios import init_single_entity

        self._init_single_entity = init_single_entity
        self.system = FranceTaxBenefitSystem()
        self._calculation_lock = threading.Lock()

    @staticmethod
    def targets() -> Dict[str, Dict[str, Any]]:
        return {name: dict(value) for name, value in TARGETS.items()}

    @staticmethod
    def required_facts(variable: str) -> List[str]:
        return list(REQUIRED_FACTS.get(variable, []))

    @staticmethod
    def dependency_hint(variable: str) -> Dict[str, Any]:
        value = DEPENDENCY_HINTS.get(variable)
        if value is None:
            raise KeyError(f'unknown target variable {variable!r}')
        return {
            **value,
            'required_inputs': list(value['required_inputs']),
        }

    def variable_info(self, variable: str) -> Dict[str, Any]:
        item = self.system.variables.get(variable)
        if item is None:
            raise KeyError(f'unknown OpenFisca variable {variable!r}')
        possible = []
        enum = getattr(item.__class__, 'possible_values', None)
        if enum is not None:
            possible = list(getattr(enum, '__members__', {}))
        return {
            'name': item.name,
            'label': item.label,
            'entity': item.entity.key,
            'value_type': getattr(item.value_type, '__name__', str(item.value_type)),
            'definition_period': getattr(item.definition_period, 'name', str(item.definition_period)).lower(),
            'possible_values': possible,
            'documentation': (item.documentation or '').strip()[:1200],
            'reference': list(item.reference or [])[:5],
        }

    def parameter(self, path: str, period: str) -> Any:
        """Read one public parameter by dotted path."""

        with self._calculation_lock:
            return self._parameter(path, period)

    def _parameter(self, path: str, period: str) -> Any:
        parameters = self.system.parameters(period)
        try:
            node = parameters
            for part in path.split('.'):
                node = node._children[part]
        except (AttributeError, KeyError) as exc:
            raise KeyError(f'unknown parameter path {path!r}: {exc}') from exc
        value = self._scalar(node)
        if value is None and hasattr(node, 'value'):
            value = self._scalar(node.value)
        if value is None:
            raise KeyError(f'parameter path {path!r} does not resolve to a scalar value')
        return value

    def calculate(self, variable: str, period: str, facts: Mapping[str, Any]) -> float:
        """Calculate one target from accepted facts."""

        with self._calculation_lock:
            return self._calculate(variable, period, facts)

    def _calculate(self, variable: str, period: str, facts: Mapping[str, Any]) -> float:
        scenario = self.system.new_scenario()
        parent1 = {
            'date_naissance': self._birth_date(int(facts['parent1_age'])),
            'salaire_de_base': float(facts.get('parent1_salary') or 0.0),
            'effectif_entreprise': 25,
            'categorie_salarie': 'prive_non_cadre',
        }
        parent2 = {
            'date_naissance': self._birth_date(int(facts['parent2_age'])),
            'salaire_de_base': float(facts.get('parent2_salary') or 0.0),
            'effectif_entreprise': 25,
            'categorie_salarie': 'prive_non_cadre',
        }
        children = [
            {'date_naissance': self._birth_date(int(age))}
            for age in list(facts.get('children_ages') or [])
        ]
        menage = {
            'zone_apl': str(facts.get('zone_apl') or 'zone_1'),
            'statut_occupation_logement': str(facts.get('housing_status') or 'locataire_vide'),
            'loyer': float(facts.get('rent') or 0.0),
        }
        self._init_single_entity(
            scenario,
            period=2025,
            parent1=parent1,
            parent2=parent2,
            enfants=children,
            menage=menage,
        )
        simulation = scenario.new_simulation(debug=False)
        result = simulation.calculate(variable, period)
        value = self._scalar(result)
        if value is None:
            raise ValueError(f'OpenFisca returned no scalar for {variable} {period}')
        return round(float(value), 6)

    def calculate_many(
        self,
        variables: List[str],
        period: str,
        facts: Mapping[str, Any],
    ) -> Dict[str, float]:
        return {variable: self.calculate(variable, period, facts) for variable in variables}

    @staticmethod
    def _birth_date(age: int) -> dt.date:
        if age < 0 or age > 110:
            raise ValueError(f'age must be in [0, 110], got {age}')
        return dt.date(2025 - age, 1, 1)

    @staticmethod
    def _scalar(value: Any) -> Optional[float]:
        if hasattr(value, 'tolist'):
            value = value.tolist()
        while isinstance(value, (list, tuple)):
            if not value:
                return None
            value = value[0]
        if isinstance(value, np.generic):
            value = value.item()
        if isinstance(value, bool):
            return float(value)
        if isinstance(value, (int, float)):
            return float(value)
        return None


class FakeOpenFiscaEngine:
    """Deterministic engine used by unit tests that should not load national rules."""

    targets = staticmethod(OpenFiscaEngine.targets)
    required_facts = staticmethod(OpenFiscaEngine.required_facts)
    dependency_hint = staticmethod(OpenFiscaEngine.dependency_hint)

    def variable_info(self, variable: str) -> Dict[str, Any]:
        meta = TARGETS.get(variable)
        if meta is None:
            raise KeyError(variable)
        return {
            'name': variable,
            'label': meta['label'],
            'entity': meta['entity'],
            'value_type': 'float',
            'definition_period': 'year' if meta['period'] == '2025' else 'month',
            'possible_values': [],
            'documentation': 'test engine',
            'reference': [],
        }

    def parameter(self, path: str, period: str) -> Any:
        del period
        if path == 'geopolitique.age_majorite':
            return 18.0
        return 1.0

    def calculate(self, variable: str, period: str, facts: Mapping[str, Any]) -> float:
        base = (
            float(facts.get('parent1_salary') or 0.0)
            + float(facts.get('parent2_salary') or 0.0)
            + float(facts.get('rent') or 0.0)
            + len(facts.get('children_ages') or []) * 100.0
        )
        adjustments = {
            'rsa': 1100.0,
            'af': 150.0,
            'aide_logement': 220.0,
            'revenu_disponible': 12000.0,
            'niveau_de_vie': 9000.0,
        }
        if variable not in adjustments:
            raise KeyError(variable)
        if period not in ('2025', '2025-01'):
            raise ValueError(period)
        return round(base + adjustments[variable], 6)
