# Copyright (c) ModelScope Contributors. All rights reserved.
from .base import Advantage, weighted_score
from .arq_ppo import ARQPPOAdvantage, compute_arq_turn_targets
from .estimate import ESTIMATORS, SCALINGS, compute_advantages
from .gae import GAEAdvantage
from .gpg import GPGAdvantage
from .grpo import GRPOAdvantage
from .grpo_passk import GRPOPassKAdvantage
from .opo import OPOAdvantage
from .reinforce_plus_plus import ReinforcePlusPlusAdvantage
from .reinforce_pp_baseline import ReinforcePPBaselineAdvantage
from .remax import ReMaxAdvantage
from .rloo import RLOOAdvantage
from .teacher_signal import TeacherReweight
# Public so callers gating groups use the same reward fold and NaN-aware std as the estimator.
from ._utils import nanstd, reduce_rewards

__all__ = [
    'Advantage',
    'ARQPPOAdvantage',
    'ESTIMATORS',
    'GAEAdvantage',
    'GPGAdvantage',
    'GRPOAdvantage',
    'GRPOPassKAdvantage',
    'OPOAdvantage',
    'ReinforcePlusPlusAdvantage',
    'ReinforcePPBaselineAdvantage',
    'ReMaxAdvantage',
    'RLOOAdvantage',
    'SCALINGS',
    'TeacherReweight',
    'compute_advantages',
    'compute_arq_turn_targets',
    'nanstd',
    'reduce_rewards',
    'weighted_score',
]
