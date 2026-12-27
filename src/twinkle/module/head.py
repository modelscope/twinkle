# Copyright (c) ModelScope Contributors. All rights reserved.
"""The standard per-tenant task heads built by the task specs themselves.

Decision-family heads stay in the dev family loaders; the heads here implement the same readout
interface (``needs_lm_logits`` / ``encoder_backbone`` / ``keep_fp32`` flags and the
``forward(hidden_states, lm_logits, meta)`` signature) so the readout paths feed them identically.
"""
import torch
import torch.nn as nn
from typing import Any, Dict, Optional


class SeqClsHead(nn.Module):
    """The sequence-classification head: ``Linear(hidden, num_labels)`` over the base
    model's last hidden states.

    ``squeeze_single``: True (the value task) surfaces per-token ``[B, T]``; False keeps
    ``[B, T, num_labels]`` and leaves last-valid-token pooling to the downstream readout.

    ``num_labels`` may be smaller than the classifier's capacity (a multi-LoRA slot pre-allocates
    at the deployment's label capacity): only the first ``num_labels`` outputs are read, but the
    classifier still runs over all its rows.
    """

    #: readout-interface flags, same names the decision ScoringHead families declare.
    needs_lm_logits = False
    needs_output_embeddings = False
    keep_fp32 = False
    encoder_backbone = False

    def __init__(self, hidden_size: int, num_labels: int, squeeze_single: bool = False, bias: bool = True):
        super().__init__()
        # ``bias`` mirrors the family's native classification head (e.g. Qwen3_5 score has bias=False)
        # so an attached-head checkpoint is key- and shape-identical to the native modules_to_save one.
        self.classifier = nn.Linear(hidden_size, num_labels, bias=bias)
        self.num_labels = num_labels
        self.squeeze_single = squeeze_single

    def forward(self,
                hidden_states: torch.Tensor,
                lm_logits: Optional[torch.Tensor] = None,
                meta: Optional[Dict[str, Any]] = None) -> torch.Tensor:
        # The base may surface fp32 hidden states while this non-keep_fp32 head sits in the backbone
        # dtype; cast the input to the classifier's dtype (keep_fp32 heads upcast themselves).
        out = self.classifier(hidden_states.to(self.classifier.weight.dtype))
        # Narrow to the tenant's label count BEFORE any loss / softmax sees the logits.
        out = out[..., :self.num_labels]
        if self.squeeze_single and out.dim() == 3 and out.shape[-1] == 1:
            out = out[..., 0]
        return out
