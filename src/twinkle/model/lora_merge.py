# Copyright (c) ModelScope Contributors. All rights reserved.
"""Bit-exact LoRA merge for dense weight publication.

PEFT merges adapters into the base parameters in place and unmerges by subtracting the same
delta. In low precision that round trip is not an identity: every publication leaves rounding
residue on frozen base weights the optimizer never touches, so a sync without any training
update still changes the model. The helper below keeps the merged view for the duration of the
export and copies the pre-merge local shards back, which is exact and costs one shard of the
adapter's target modules.
"""

import torch
from contextlib import contextmanager
from peft import PeftModel
from peft.tuners.lora import LoraLayer
from typing import Iterable, Iterator, List, Tuple


def _lora_base_parameters(model) -> Iterator[torch.nn.Parameter]:
    """Yield each base parameter a merge writes, once per parameter object.

    A merge touches the base layer's direct parameters: ``weight``/``bias`` of a
    Linear/Embedding/Conv, the named tensor of a ``ParamWrapper``, and ``weight0..N`` of a
    grouped linear. Tied weights are yielded once so the snapshot does not duplicate them.
    """
    seen = set()
    for module in model.modules():
        if not isinstance(module, LoraLayer):
            continue
        for _, parameter in module.get_base_layer().named_parameters(recurse=False):
            if id(parameter) not in seen:
                seen.add(id(parameter))
                yield parameter


@contextmanager
def merge_and_restore_base(models: Iterable, *, restore: bool = False):
    """Merge every PEFT adapter in ``models``; optionally restore the exact pre-merge base bytes.

    ``restore=False`` (default) relies on ``unmerge_adapter`` and does not allocate a snapshot.
    ``restore=True`` snapshots the affected base parameters to host memory (keeping an extra
    copy off the accelerator) and copies the snapshot back after unmerge. ``restore=False`` is
    also used for strategies whose read buffer is discarded instead of copied back (DeepSpeed
    ZeRO-3: a merge writes the gathered buffer and re-partitions without writeback, so the
    optimizer's shard is untouched and only the buffer would be snapshotted).
    """
    peft_models: List[PeftModel] = [model for model in models if isinstance(model, PeftModel)]
    snapshots: List[Tuple[torch.nn.Parameter, torch.Tensor]] = []
    if restore:
        snapshots = [(parameter, parameter.detach().to('cpu', copy=True)) for model in peft_models
                     for parameter in _lora_base_parameters(model)]
    try:
        for model in peft_models:
            model.merge_adapter()
        yield
    finally:
        for model in peft_models:
            model.unmerge_adapter()
        for parameter, snapshot in snapshots:
            parameter.data.copy_(snapshot)
        snapshots.clear()
