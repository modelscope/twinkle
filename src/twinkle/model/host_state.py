# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

import torch
from typing import MutableMapping, Protocol, runtime_checkable


@runtime_checkable
class HostStateProtocol(Protocol):
    """Checkpoint state held outside ``nn.Module.state_dict()``."""

    def collect_host_state(self, prefix: str = '') -> dict[str, torch.Tensor]:
        ...

    def load_host_state(self, state: MutableMapping[str, torch.Tensor], prefix: str = '') -> None:
        ...


def load_host_state(model: torch.nn.Module, state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Load host-resident tensors without mutating the caller's state dict."""
    remaining = dict(state_dict)
    for name, module in model.named_modules():
        if isinstance(module, HostStateProtocol):
            module.load_host_state(remaining, f'{name}.' if name else '')
    return remaining
