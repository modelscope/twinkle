# Copyright (c) ModelScope Contributors. All rights reserved.
# Adapted from https://github.com/AMAP-ML/GPG (VisualThinker-R1-Zero).

from typing import TYPE_CHECKING

from .grpo import GRPOLoss

if TYPE_CHECKING:
    import torch


class GPGLoss(GRPOLoss):
    """REINFORCE-style policy gradient loss: ``-log_prob × advantage``.

    Uses the raw log probability directly (no importance ratio, no clipping); the advantage
    sign alone determines the gradient direction.
    """

    def _compute_per_token_loss(
        self,
        ratio: 'torch.Tensor',
        advantages: 'torch.Tensor',
        per_token_logps: 'torch.Tensor',
    ) -> 'torch.Tensor':
        """Pure REINFORCE: -log_prob * advantage (ratio is ignored)."""
        return -per_token_logps * advantages
