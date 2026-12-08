# Copyright (c) ModelScope Contributors. All rights reserved.
from .base import Loss
from .chunked_cross_entropy import ChunkedCrossEntropyLoss
from .cross_entropy import CrossEntropyLoss
from .dpo import CPOLoss, DPOLoss, ORPOLoss, SimPOLoss
from .gkd import GKDLoss
from .grpo import BNPOLoss, CISPOLoss, DRGRPOLoss, GRPOLoss, GSPOLoss, PPOLoss, SAPOLoss
from .infonce import InfonceLoss
from .liger_fused_linear_cross_entropy import LigerFusedLinearCrossEntropyLoss
from .mse import MSELoss
from .value import PPOValueLoss


from .opsd import OPSDLoss
from .gold import GOLDLoss
from .cross_token import CrossTokenLoss

torch_loss_mapping = {
    'mse': MSELoss,
    'chunked_cross_entropy': ChunkedCrossEntropyLoss,
    'cross_entropy': CrossEntropyLoss,
    'liger_fused_linear_cross_entropy': LigerFusedLinearCrossEntropyLoss,
    # KD losses
    'gkd': GKDLoss,
    # RL losses
    'grpo': GRPOLoss,
    'ppo': PPOLoss,
    'ppo_value': PPOValueLoss,
    'gspo': GSPOLoss,
    'sapo': SAPOLoss,
    'cispo': CISPOLoss,
    'bnpo': BNPOLoss,
    'dr_grpo': DRGRPOLoss,
    # Self-distillation losses
    'opsd': OPSDLoss,
    # DPO family losses
    'dpo': DPOLoss,
    'simpo': SimPOLoss,
    'cpo': CPOLoss,
    'orpo': ORPOLoss,
    # Embedding / contrastive losses
    'infonce': InfonceLoss,
    'gold': GOLDLoss,
    'cross_token': CrossTokenLoss
}
